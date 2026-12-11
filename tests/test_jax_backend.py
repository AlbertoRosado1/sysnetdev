import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from sysnet.sources.io import MyDataLoader, MyDataSet
from sysnet.sources.lr_finder import LRFinder
from sysnet.sources.models import DNNPoisson
from sysnet.sources.train import evaluate, train

try:
    from sysnet.sources.train_jax import (
        JAXTrainer, _batched_loader, _initial_state,
    )
except ImportError as exc:
    if not isinstance(exc.__cause__, ModuleNotFoundError):
        raise
    JAXTrainer = None


@unittest.skipIf(JAXTrainer is None, 'requires the JAX extra')
class TestJAXBackend(unittest.TestCase):
    def test_shared_loader_preserves_samples_and_model_outputs(self):
        dtype = [('features', 'f4', (2,)), ('label', 'f4'),
                 ('hpix', 'i8'), ('fracgood', 'f4')]
        loss_fn = torch.nn.PoissonNLLLoss(log_input=False, reduction='none')
        torch_config = {'device': 'cpu', 'l1_alpha': -1}
        lr = 1e-3
        for train_size, batch_size, expected_sizes in (
            (6, 4, [4, 2]), (9, 4, [4, 3, 2]), (5, 2, [2, 3]),
        ):
            with self.subTest(train_size=train_size, batch_size=batch_size):
                splits = []
                for offset, size in enumerate((train_size, batch_size + 1, batch_size + 1)):
                    split = np.zeros(size, dtype=dtype)
                    rows = np.arange(size)
                    split['features'] = np.column_stack((rows, rows % 3))
                    split['label'] = rows % 3 + 1
                    split['hpix'] = rows + 100 * offset
                    split['fracgood'] = 1
                    splits.append(split)
                source = MyDataLoader.__new__(MyDataLoader)
                source.do_kfold = False
                source.df_split = splits
                loaders = source.load_data(batch_size=batch_size)
                legacy = {'stats': loaders['stats']}
                dropped = train_size % batch_size == 1
                for name, split in zip(('train', 'valid', 'test'), splits):
                    loader = loaders[name]
                    legacy[name] = torch.utils.data.DataLoader(
                        loader.dataset, batch_size=batch_size, shuffle=name != 'test',
                        drop_last=dropped,
                    )
                    for batches in (loader, _batched_loader(loader)):
                        torch.manual_seed(81)
                        pixels = [np.asarray(batch[-1]) for batch in batches]
                        sizes = expected_sizes if name == 'train' else [batch_size, 1]
                        self.assertEqual([len(batch) for batch in pixels], sizes)
                        self.assertEqual(len(batches), len(sizes))
                        np.testing.assert_array_equal(np.sort(np.concatenate(pixels)), split['hpix'])
                        reference = torch.utils.data.DataLoader(
                            loader.dataset, batch_size=batch_size, shuffle=name != 'test',
                        )
                        torch.manual_seed(81)
                        reference_pixels = np.concatenate([batch[-1] for batch in reference])
                        np.testing.assert_array_equal(np.concatenate(pixels), reference_pixels)

                trainer = self._trainer(batch_size=batch_size, learning_rate=lr, scheduler='none')
                torch_outputs, jax_outputs = [], []
                with TemporaryDirectory() as directory:
                    for label, current in (('before', legacy), ('after', loaders)):
                        model = DNNPoisson(2, 3, input_dim=2, seed=42)
                        _, pixels, prediction = evaluate(
                            model, loss_fn, current['test'], torch_config, return_ypred=True,
                        )
                        params, stats = _initial_state(model)
                        _, jax_pixels, jax_prediction = trainer._evaluate(
                            params, stats, current['test'], collect_predictions=True,
                        )
                        np.testing.assert_array_equal(jax_pixels, pixels)
                        np.testing.assert_allclose(jax_prediction, prediction, rtol=1e-5, atol=1e-6)
                        if label == 'before':
                            old_pixels, old_prediction = pixels, prediction
                            old_jax_prediction = jax_prediction
                        else:
                            np.testing.assert_array_equal(pixels[:len(old_pixels)], old_pixels)
                            np.testing.assert_array_equal(prediction[:len(old_pixels)], old_prediction)
                            np.testing.assert_array_equal(jax_prediction[:len(old_pixels)], old_jax_prediction)

                        torch.manual_seed(81)
                        path = Path(directory) / f'{label}.npz'
                        jax_losses = trainer.train(model, current, path)
                        jax_test = trainer.evaluate_checkpoint(current['test'], path, num_layers=2)
                        jax_outputs.append((*jax_losses, *jax_test))

                        torch.manual_seed(81)
                        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
                        train_loss = train(model, optimizer, loss_fn, current['train'], torch_config, 0)
                        valid_loss, = evaluate(model, loss_fn, current['valid'], torch_config)
                        test = evaluate(model, loss_fn, current['test'], torch_config, return_ypred=True)
                        torch_outputs.append((train_loss, valid_loss, *test))

                        np.testing.assert_array_equal(jax_test[1], test[1])
                        self.assertTrue(np.isfinite(jax_test[2]).all())
                        self.assertTrue(torch.isfinite(test[2]).all())
                        self.assertTrue(np.isfinite([train_loss, valid_loss, test[0], jax_test[0]]).all())

                if not dropped:
                    for before, after in zip(*torch_outputs):
                        np.testing.assert_array_equal(before, after)
                    for before, after in zip(*jax_outputs):
                        np.testing.assert_array_equal(before, after)
                else:
                    for before, after in (torch_outputs, jax_outputs):
                        old_prediction, prediction = before[-1], after[-1]
                        self.assertEqual(len(prediction), batch_size + 1)
                        self.assertFalse(np.allclose(old_prediction, prediction[:len(old_prediction)]))

    def test_array_batches_preserve_sample_order_and_types(self):
        data = MyDataSet(
            np.arange(14, dtype=np.float32).reshape(7, 2),
            np.arange(7, dtype=np.float32), np.arange(2**32, 2**32 + 7),
            np.ones(7, dtype=np.float32),
        )
        loader = torch.utils.data.DataLoader(data, batch_size=3, shuffle=True, drop_last=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(81)
            expected = list(loader)
            for as_numpy in (True, False):
                torch.manual_seed(81)
                actual = list(_batched_loader(loader, as_numpy=as_numpy))
                self.assertEqual(len(actual), len(expected))
                for actual_batch, expected_batch in zip(actual, expected):
                    for actual_array, expected_tensor in zip(actual_batch, expected_batch):
                        self.assertIsInstance(actual_array, np.ndarray if as_numpy else torch.Tensor)
                        self.assertEqual(np.asarray(actual_array).dtype, expected_tensor.numpy().dtype)
                        np.testing.assert_array_equal(actual_array, expected_tensor)

    def _trainer(self, **overrides):
        config = dict(
            model='dnnp', optim='adamw', loss='pnll', l1_alpha=-1,
            batch_size=4, nepochs=1, find_lr=False, find_structure=False,
            find_l1=False, do_rfe=False, snapshot_ensemble=False,
            restore_model=None,
        )
        return JAXTrainer(Namespace(**{**config, **overrides}))

    def test_learning_rate_sweep_matches_legacy_finder(self):
        trainer = self._trainer(find_lr=True, loss='mse', l1_alpha=0.2)
        x = np.arange(12, dtype=np.float32).reshape(6, 2) / 6
        target = np.arange(6, dtype=np.float32) / 3
        fpix = np.linspace(0.3, 1.0, 6, dtype=np.float32)
        data = MyDataSet(x, target, np.arange(6), fpix)
        loader = torch.utils.data.DataLoader(data, batch_size=4)
        model = DNNPoisson(2, 3, input_dim=2, seed=42)
        reference = DNNPoisson(2, 3, input_dim=2, seed=42)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-7, weight_decay=0)
        torch_finder = LRFinder(reference, optimizer, torch.nn.MSELoss(reduction='none'))
        torch_finder.range_test(loader, end_lr=1, num_iter=300)

        rates, losses = trainer.find_lr(model, loader)

        np.testing.assert_array_equal(rates, torch_finder.history['lr'])
        self.assertGreaterEqual(len(losses), 8)
        np.testing.assert_allclose(losses[:8], torch_finder.history['loss'][:8], rtol=1e-6)
        initial = DNNPoisson(2, 3, input_dim=2, seed=42).state_dict()
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, initial[name], rtol=0, atol=0)

    def test_learning_rate_sweep_stops_on_divergence(self):
        trainer = self._trainer(find_lr=True)
        data = MyDataSet(np.ones((4, 2)), np.ones(4), np.arange(4), np.ones(4))
        loader = torch.utils.data.DataLoader(data, batch_size=4)
        model = DNNPoisson(2, 3, input_dim=2, seed=42)

        for batch_losses, expected in (([4, 4, 400], [4, 4, 23.8]), ([-4], [-4])):
            with self.subTest(batch_losses=batch_losses):
                with patch.object(trainer, 'train_step', side_effect=[
                    (None, None, None, loss) for loss in batch_losses
                ]) as train_step:
                    rates, losses = trainer.find_lr(model, loader)
                self.assertEqual(train_step.call_count, len(batch_losses))
                self.assertEqual(len(rates), len(expected))
                np.testing.assert_allclose(losses, expected)

    def test_snapshot_checkpoints_follow_cosine_cycles(self):
        trainer = self._trainer(
            snapshot_ensemble=True, nepochs=14, scheduler='cosann',
            scheduler_kwargs={'T_0': 2, 'T_mult': 2}, learning_rate=1e-3, eta_min=1e-5,
        )
        x = np.array([[1., 2.], [3., 1.], [-1., -2.], [2., -1.]], dtype=np.float32)
        y = np.array([1., 2., 0., 3.], dtype=np.float32)
        pixels = np.arange(4)
        data = MyDataSet(x, y, pixels, np.ones(4, dtype=np.float32))
        loader = torch.utils.data.DataLoader(data, batch_size=4)
        loaders = {'train': loader, 'valid': loader, 'stats': {'x': (np.zeros(2), np.ones(2))}}

        with TemporaryDirectory() as directory:
            best_path = Path(directory) / 'best.npz'
            # An older run may have saved checkpoints beyond this run's epochs.
            (best_path.parent / 'snapshot_29.npz').touch()
            model = DNNPoisson(2, 3, input_dim=2, seed=42)
            best_loss, _, validation = trainer.train(model, loaders, best_path)
            self.assertTrue(best_path.is_file())
            self.assertEqual(best_loss, min(validation))
            snapshots = trainer.snapshot_paths(best_path)
            self.assertEqual(list(snapshots), [1, 5, 13])
            self.assertEqual({p.name for p in best_path.parent.glob('snapshot_*.npz')},
                             {'snapshot_1.npz', 'snapshot_5.npz', 'snapshot_13.npz', 'snapshot_29.npz'})
            for epoch, path in snapshots.items():
                with np.load(path) as checkpoint:
                    self.assertEqual(checkpoint['epoch'].item(), epoch + 1)
                    self.assertEqual(checkpoint['best_val_loss'].item(), validation[epoch])
                loss, hpix, prediction = trainer.evaluate_checkpoint(loader, path, num_layers=2)
                self.assertEqual(loss, validation[epoch])
                np.testing.assert_array_equal(hpix, pixels)
                self.assertEqual(prediction.shape, (4, 1))

    def _parameter_pairs(self, model, jax_layers):
        for i, (dense, layer) in enumerate(zip(model.fc, jax_layers)):
            yield f'fc.{i}.weight', dense.weight, layer['weight']
            yield f'fc.{i}.bias', dense.bias, layer['bias']
            if i < len(model.bn):
                yield f'bn.{i}.weight', model.bn[i].weight, layer['scale']
                yield f'bn.{i}.bias', model.bn[i].bias, layer['offset']

    def test_forward_gradients_running_stats_and_adamw(self):
        import jax

        trainer = self._trainer(l1_alpha=0.125)
        model = DNNPoisson(2, 3, input_dim=2, seed=42)
        with torch.no_grad():
            # Exercise active and inactive ReLUs in every hidden channel.
            model.fc[0].weight.copy_(torch.tensor([[0.5, 0.0], [-0.5, 0.25], [0.25, -0.75]]))
            model.fc[0].bias.copy_(torch.tensor([0.125, -0.25, 0.125]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
        x = torch.tensor([[1., 2.], [3., 1.], [-1., -2.], [2., -1.]])
        y = torch.tensor([[1.], [2.], [0.], [3.]])
        fpix = torch.tensor([[0.25], [0.5], [1.], [0.75]])
        loss_fn = torch.nn.PoissonNLLLoss(log_input=False, reduction='none')
        initial_params, _ = _initial_state(model)
        opt_state = trainer.optimizer.init(initial_params)
        objective_grad = jax.jit(trainer._objective_grad)

        for step, lr in enumerate((1e-3, 5e-4, 2e-4)):
            with self.subTest(step=step):
                # Start each comparison from exactly the same model and BN state.
                # Both optimizers carry their own moments across all three steps.
                params, stats = _initial_state(model)
                batch = (x.numpy(), y.numpy(), fpix.numpy())
                optimizer.param_groups[0]['lr'] = lr
                optimizer.zero_grad()
                prediction = model(x)
                loss = (loss_fn(prediction * fpix, y) * fpix).sum()
                objective = loss + 0.125 * torch.norm(model.fc[0].weight, p=1)
                objective.backward()

                (jax_objective, (jax_loss, jax_stats, jax_prediction)), grads = (
                    objective_grad(params, stats, *batch)
                )
                np.testing.assert_allclose(jax_prediction, prediction.detach().numpy(),
                                           rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(jax_loss, loss.item(), rtol=1e-6)
                np.testing.assert_allclose(jax_objective, objective.item(), rtol=1e-6)
                for name, parameter, gradient in self._parameter_pairs(model, grads):
                    np.testing.assert_allclose(gradient, parameter.grad.numpy(),
                                               rtol=1e-5, atol=2e-6, err_msg=name)

                updated, step_stats, opt_state, _ = trainer.train_step(
                    params, stats, opt_state, *batch, np.float32(lr),
                )
                optimizer.step()
                old_layers = self._parameter_pairs(model, params)
                new_layers = self._parameter_pairs(model, updated)
                for (name, parameter, previous), (_, _, new_value) in zip(old_layers, new_layers):
                    expected = parameter.detach().numpy() - np.asarray(previous)
                    actual = np.asarray(new_value) - np.asarray(previous)
                    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-7, err_msg=name)
                for bn, gradient_stats, training_stats in zip(model.bn, jax_stats, step_stats):
                    for state in (gradient_stats, training_stats):
                        np.testing.assert_allclose(state['mean'], bn.running_mean.numpy(),
                                                   rtol=1e-6, atol=1e-7)
                        np.testing.assert_allclose(state['variance'], bn.running_var.numpy(),
                                                   rtol=1e-6, atol=1e-7)

        model.eval()
        params, _ = _initial_state(model)
        jax_loss, prediction = trainer.eval_step(params, step_stats, *batch)
        with torch.no_grad():
            expected = model(x)
            loss = (loss_fn(expected * fpix, y) * fpix).sum()
        np.testing.assert_allclose(prediction, expected.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(jax_loss, loss.item(), rtol=1e-6)

    def test_l1_penalty_has_zero_subgradient_at_zero(self):
        trainer = self._trainer(l1_alpha=0.5)
        model = DNNPoisson(2, 3, input_dim=2, seed=42)
        with torch.no_grad():
            model.fc[0].weight.zero_()
        params, stats = _initial_state(model)
        x = np.ones((4, 2), dtype=np.float32)
        zeros = np.zeros((4, 1), dtype=np.float32)

        torch.norm(model.fc[0].weight, p=1).backward()
        _, grads = trainer._objective_grad(params, stats, x, zeros, zeros)
        np.testing.assert_array_equal(grads[0]['weight'], model.fc[0].weight.grad.numpy())
        updated, _, _, _ = trainer.train_step(
            params, stats, trainer.optimizer.init(params), x, zeros, zeros, np.float32(1e-3),
        )
        np.testing.assert_array_equal(updated[0]['weight'], params[0]['weight'])
