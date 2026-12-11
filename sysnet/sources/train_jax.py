"""JAX training and inference for the serial SYSNet dense models."""

import logging
from math import cos, pi
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from .train import compute_baseline_losses, did_restart

try:
    import jax
    import jax.numpy as jnp
    import optax
except ModuleNotFoundError as exc:
    if exc.name not in {'jax', 'jaxlib', 'optax'}:
        raise
    raise ImportError("Install SYSNet with the JAX extra: pip install '.[jax]'") from exc


def _forward(params, stats, x, training):
    updated_stats = []
    for layer, running in zip(params[:-1], stats):
        x = jax.nn.relu(x @ layer['weight'].T + layer['bias'])
        if training:
            mean = x.mean(axis=0)
            variance = x.var(axis=0)
            # Normalize with the population variance and track sample variance.
            sample_variance = variance * (x.shape[0] / (x.shape[0] - 1))
            updated_stats.append({
                'mean': 0.9 * running['mean'] + 0.1 * mean,
                'variance': 0.9 * running['variance'] + 0.1 * sample_variance,
            })
        else:
            mean, variance = running['mean'], running['variance']
        x = jax.nn.standardize(x, axis=0, mean=mean, variance=variance)
        x = x * layer['scale'] + layer['offset']

    output = params[-1]
    return x @ output['weight'].T + output['bias'], tuple(updated_stats)


def _initial_state(model):
    # Reuse SYSNet's seeded initialization for matched backend comparisons.
    params, stats = [], []
    for index, dense in enumerate(model.fc):
        layer = {
            'weight': jnp.asarray(dense.weight.detach().numpy().copy()),
            'bias': jnp.asarray(dense.bias.detach().numpy().copy()),
        }
        if index < len(model.bn):
            bn = model.bn[index]
            layer.update(scale=jnp.asarray(bn.weight.detach().numpy().copy()),
                         offset=jnp.asarray(bn.bias.detach().numpy().copy()))
            stats.append({'mean': jnp.asarray(bn.running_mean.numpy().copy()),
                          'variance': jnp.asarray(bn.running_var.numpy().copy())})
        params.append(layer)
    return tuple(params), tuple(stats)


class _NumpyBatchDataset:
    def __init__(self, dataset):
        self.arrays = (dataset.x.numpy(), dataset.y.numpy(), dataset.w.numpy(), dataset.p)

    def __getitem__(self, indices):
        return tuple(array[indices] for array in self.arrays)


def _batched_loader(loader, as_numpy=True):
    # Keep the DataLoader's RNG consumption and existing sampler, and fetch
    # each batch with array indexing instead of collating individual rows.
    return DataLoader(
        _NumpyBatchDataset(loader.dataset), sampler=loader.batch_sampler,
        generator=loader.generator, batch_size=None,
        collate_fn=(lambda batch: batch) if as_numpy else None,
    )


def _save_checkpoint(path, params, stats, data_stats, epoch, best_loss):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {'epoch': epoch, 'best_val_loss': best_loss,
              'features_offset': data_stats['x'][0], 'features_scale': data_stats['x'][1]}
    for group, layers in [('params', params), ('stats', stats)]:
        for index, layer in enumerate(layers):
            for name, value in layer.items():
                arrays[f'{group}_{index}_{name}'] = np.asarray(value)
    np.savez(path, **arrays)


class JAXTrainer:
    def __init__(self, config, local_rank=0):
        unsupported = [name for name in (
            'find_structure', 'find_l1', 'do_rfe',
            'restore_model',
        ) if getattr(config, name)]
        if unsupported:
            raise ValueError(f'JAX backend does not support {", ".join(unsupported)}.')
        if config.model not in {'dnn', 'dnnp'} or config.optim.lower() != 'adamw':
            raise ValueError('The JAX backend supports dnn and dnnp with AdamW.')
        if config.nepochs < 1 or config.batch_size < 2:
            raise ValueError('The JAX backend requires nepochs >= 1 and batch_size >= 2.')

        self.config = config
        devices = jax.local_devices()
        self.device = devices[local_rank % len(devices)]
        positive_output = config.model == 'dnnp'
        poisson = config.loss.lower() == 'pnll'
        l1_alpha = config.l1_alpha
        # Apply SYSNet's per-batch learning rate to the Optax update.
        self.optimizer = optax.adamw(learning_rate=1.0, weight_decay=0.0)

        def predict(params, stats, x, training):
            output, new_stats = _forward(params, stats, x, training)
            if positive_output:
                output = jax.nn.softplus(output)
            return output, new_stats

        def pixel_loss(rate, target):
            if poisson:
                return rate - target * jnp.log(rate + 1e-8)
            return (rate - target) ** 2

        def data_loss(output, target, fpix):
            return (pixel_loss(output * fpix, target) * fpix).sum()

        def objective(params, stats, x, target, fpix):
            output, new_stats = predict(params, stats, x, training=True)
            if fpix is None:
                # The legacy finder uses the batch sum without pixel weights or L1.
                loss = pixel_loss(output, target).sum()
                return loss, (loss, new_stats, output)
            loss = data_loss(output, target, fpix)
            objective_loss = loss
            if l1_alpha > 0:
                weights = params[0]['weight']
                # |w| = relu(w) + relu(-w). JAX ReLU has a zero gradient at zero.
                l1_norm = (jax.nn.relu(weights) + jax.nn.relu(-weights)).sum()
                objective_loss += l1_alpha * l1_norm
            return objective_loss, (loss, new_stats, output)

        self._objective_grad = jax.value_and_grad(objective, has_aux=True)

        @jax.jit
        def train_step(params, stats, opt_state, x, target, fpix, lr):
            (_, (loss, stats, _)), grads = self._objective_grad(params, stats, x, target, fpix)
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            updates = jax.tree_util.tree_map(lambda update: lr * update, updates)
            return optax.apply_updates(params, updates), stats, opt_state, loss

        @jax.jit
        def eval_step(params, stats, x, target, fpix):
            output, _ = predict(params, stats, x, training=False)
            return data_loss(output, target, fpix), output

        self.train_step = train_step
        self.eval_step = eval_step

    def get_base_losses(self, dataloaders, loss_fn):
        loaders = {
            split: _batched_loader(dataloaders[split], as_numpy=False)
            for split in ('train', 'valid', 'test')
        }
        return compute_baseline_losses(loaders, loss_fn)

    def _next_lr(self, progress):
        base_lr = self.config.learning_rate
        if self.config.scheduler.lower() == 'none':
            return base_lr

        progress, period = self._cosine_cycle(progress)
        minimum = self.config.eta_min
        return minimum + (base_lr - minimum) * (1 + cos(pi * progress / period)) / 2

    def _cosine_cycle(self, progress):
        period = self.config.scheduler_kwargs['T_0']
        while progress >= period:
            progress -= period
            period *= self.config.scheduler_kwargs['T_mult']
        return progress, period

    def _snapshot_epochs(self):
        if not self.config.snapshot_ensemble or self.config.scheduler.lower() == 'none':
            return ()
        # Cycle boundaries are integer epochs, so the final batch of an epoch
        # is in the same cycle and restart window as its first batch.
        return tuple(epoch for epoch in range(self.config.nepochs)
                     if did_restart(*self._cosine_cycle(epoch)))

    def snapshot_paths(self, checkpoint_path):
        directory = Path(checkpoint_path).parent
        return {epoch: directory / f'snapshot_{epoch}.npz' for epoch in self._snapshot_epochs()}

    def find_lr(self, model, loader):
        """Run the legacy exponential range test with JAX updates."""
        train_loader = _batched_loader(loader)
        if not len(train_loader):
            raise ValueError('The training split must contain at least one usable batch.')

        rates, losses = [], []
        start_lr, end_lr, num_iter = 1e-7, 1.0, 300
        lr_ratio = end_lr / start_lr
        with jax.default_device(self.device):
            params, stats = _initial_state(model)
            opt_state = self.optimizer.init(params)
            batches = iter(train_loader)
            for step in range(1, num_iter + 1):
                batch = next(batches, None)
                if batch is None:
                    batches = iter(train_loader)
                    batch = next(batches)
                x, target, _, _ = batch
                lr = start_lr * lr_ratio ** (step / num_iter)
                params, stats, opt_state, loss = self.train_step(
                    params, stats, opt_state, x, target, None, np.float32(lr))
                loss = float(loss)
                if losses:
                    loss = 0.05 * loss + 0.95 * losses[-1]
                    best_loss = min(best_loss, loss)
                else:
                    best_loss = loss
                # The legacy history records the rate after stepping the scheduler.
                rates.append(start_lr * lr_ratio ** ((step + 1) / num_iter))
                losses.append(loss)
                if loss > 5 * best_loss:
                    logging.info('Stopping learning-rate sweep at %.3g due to rising loss.', lr)
                    break

        return rates, losses

    def train(self, model, dataloaders, checkpoint_path):
        with jax.default_device(self.device):
            return self._train(model, dataloaders, checkpoint_path)

    def _train(self, model, dataloaders, checkpoint_path):
        params, stats = _initial_state(model)
        opt_state = self.optimizer.init(params)
        train_loader = _batched_loader(dataloaders['train'])
        if not len(train_loader):
            raise ValueError('The training split must contain at least one usable batch.')
        lr = self.config.learning_rate
        train_losses, valid_losses = [], []
        best_loss = float('inf')
        snapshots = self.snapshot_paths(checkpoint_path)
        for epoch in range(self.config.nepochs):
            batch_losses = []
            count = 0
            for index, (x, target, fpix, _) in enumerate(train_loader):
                params, stats, opt_state, loss = self.train_step(
                    params, stats, opt_state, x, target, fpix, np.float32(lr))
                batch_losses.append(loss)
                count += len(x)
                lr = self._next_lr(epoch + index / len(train_loader))

            train_loss = float(np.sum(jax.device_get(batch_losses)) / count)
            valid_loss, _, _ = self._evaluate(params, stats, dataloaders['valid'])
            train_losses.append(train_loss)
            valid_losses.append(valid_loss)
            logging.info('Epoch %d/%d train loss: %.6f valid loss: %.6f lr: %.6f',
                         epoch, self.config.nepochs - 1, train_loss, valid_loss, lr)
            if epoch in snapshots:
                _save_checkpoint(snapshots[epoch], params, stats, dataloaders['stats'],
                                 epoch + 1, valid_loss)
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_state = params, stats, epoch + 1

        if not np.isfinite(best_loss):
            raise FloatingPointError('JAX training produced no finite validation loss.')
        params, stats, epoch = best_state
        _save_checkpoint(checkpoint_path, params, stats, dataloaders['stats'], epoch, best_loss)
        return best_loss, train_losses, valid_losses

    def _evaluate(self, params, stats, loader, collect_predictions=False):
        batch_losses, pixels, predictions = [], [], []
        count = 0
        for x, target, fpix, hpix in _batched_loader(loader):
            loss, output = self.eval_step(params, stats, x, target, fpix)
            batch_losses.append(loss)
            count += len(x)
            if collect_predictions:
                pixels.append(hpix)
                predictions.append(output)

        if not count:
            raise ValueError('The evaluation split must contain at least one usable batch.')
        loss = float(np.sum(jax.device_get(batch_losses)) / count)
        if collect_predictions:
            return loss, np.concatenate(pixels), np.concatenate(jax.device_get(predictions))
        return loss, None, None

    def evaluate_checkpoint(self, loader, path, num_layers):
        with jax.default_device(self.device):
            return self._evaluate_checkpoint(loader, path, num_layers)

    def _evaluate_checkpoint(self, loader, path, num_layers):
        with np.load(path, allow_pickle=False) as checkpoint:
            params = tuple({
                name: jnp.asarray(checkpoint[f'params_{index}_{name}'])
                for name in ('weight', 'bias', 'scale', 'offset')
                if f'params_{index}_{name}' in checkpoint
            } for index in range(num_layers))
            stats = tuple({
                name: jnp.asarray(checkpoint[f'stats_{index}_{name}'])
                for name in ('mean', 'variance')
            } for index in range(num_layers - 1))
        return self._evaluate(params, stats, loader, collect_predictions=True)
