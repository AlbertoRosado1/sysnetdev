import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from sysnet.sources.io import MyDataSet
from sysnet.sources.models import DNNPoisson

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
