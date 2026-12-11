SYSNet: an end-to-end imaging systematics cleaning pipeline
===========================================================

[![arXiv](https://img.shields.io/badge/arXiv-1907.11355-b31b1b.svg)](https://arxiv.org/pdf/1907.11355)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**SYSNet** is an open source software based on Python for modeling the imaging systematics in large-scale structure data. The observed galaxy density maps are a combination of true signal and systematic noise. The latter is inevitably unknown, however, we do have a set of templates for observational realities that may be the potential sources of systematic error. SYSNet uses a fully connected neural network to model the response to the templates. The methodology is decribed in [Rezaie, Seo, Ross, Bunescu (2020)](https://doi.org/10.1093/mnras/staa1231). The code incorporates:

1. Cyclic Learning Rate (Loshchilov & Hutter 2016 / ICLR 2017)
2. Batch Normalization (Ioffe, Sergey; Szegedy, Christian 2015)
3. Different Cost functions: Mean Squared Error and Poisson Negative log-likelihood.
4. Different Optimizers (e.g., SGD, AdamW, Adam)

Relevant Literature
===================
Here are the papers that would help understanding this code. Read them in this order:               
1. Sections 1-3, 4.1, 4.6, 4.9, 4.10 from https://arxiv.org/pdf/1609.04747.pdf               
2. Sections 2-3.2 from https://arxiv.org/pdf/1907.11355.pdf (if this is hard to follow, read this Medium article first: https://purnasaigudikandula.medium.com/a-beginner-intro-to-neural-networks-543267bda3c8)               
3. Sections 1-3 from https://arxiv.org/pdf/1608.03983.pdf               
4. Sections 1-3 from https://arxiv.org/pdf/1506.01186.pdf               

If you have time and or are interested in learning more (order doesn't matter):   
a. https://www.nature.com/articles/nature14539               
b. https://arxiv.org/pdf/1502.03167.pdf               
c. https://arxiv.org/pdf/1704.00109.pdf               


Quick Setup
===========
There are two ways.
1. execute `python -m pip install git+https://github.com/mehdirezaie/sysnetdev.git` from your terminal (Thanks to Arnaud De-Mattia).

2. First clone the repository with `git clone https://github.com/mehdirezaie/sysnetdev.git`, and then add the (absolute) path to PYTHONPATH. For instance,
```bash
export PYTHONPATH=/Users/rezaie/github/sysnetdev:$PYTHONPATH
```

Optional JAX backend
====================
Install the JAX extra in a Python environment supported by JAX and Optax.
From the repository root, run the bundled example with either backend:

```bash
python -m pip install -e '.[jax]'
cd scripts
python -m sysnet config.yaml --backend torch -o ../output/example-torch
python -m sysnet config.yaml --backend jax -o ../output/example-jax
```

PyTorch is the default. You can also select JAX with `backend: jax` in the
YAML file. JAX handles training and inference and shares SYSNet's PyTorch data
loader, seeded initialization, and baseline calculation. Both runs write
`nn-weights.fits` and `metrics.npz` with the same schema.

The JAX backend supports `dnn` and `dnnp` models with AdamW, the
`pnll` and `mse` losses, and either `cosann` or `none` scheduling.
It saves the best validation model in `best.npz` for the pipeline's test-set
evaluation. Training resume, structure and L1 searches, and recursive feature
elimination currently require PyTorch.

Run the JAX learning-rate finder from `scripts/` with `--find_lr` or set
`find_lr: true` in YAML:

```bash
python -m sysnet config.yaml --backend jax --find_lr -o ../output/example-jax-lr
```

The finder sweeps from `1e-7` to `1` over at most 300 training batches on the
first partition. It follows the PyTorch finder's unweighted batch-loss sum,
smoothing, divergence threshold, and plot trimming. It writes
`loss_vs_lr_0.png` and exits.
For MPI runs, rank 0 performs the sweep. Use the curve to choose a
`learning_rate` for a separate training run with `find_lr` disabled.

With `mpi4py` and a compatible MPI launcher, run four chains on two ranks
from the `scripts` directory:

```bash
mpiexec -n 2 python app-mpi.py --backend jax --nchains 4 -o ../output/example-jax-mpi
```

Each rank trains complete fold–chain pairs on a local JAX device. When several
devices are visible to a rank, its node-local rank selects a device in round-robin
order. Rank 0 merges the weights and metrics in fold and chain order.

For JAX snapshot ensembles, use the serial or MPI ensemble scripts from
`scripts` with the cosine scheduler and `--snapshot_ensemble`:

```bash
python appensemble.py --backend jax --snapshot_ensemble --nepochs 10 --nchains 2 -o ../output/snapshots-jax
mpiexec -n 2 python appensemble-mpi.py --backend jax --snapshot_ensemble --nepochs 10 --nchains 2 -o ../output/snapshots-jax-mpi
```

These scripts use five-epoch cosine cycles. JAX writes a `snapshot_<epoch>.npz`
checkpoint at the end of each cycle, with zero-based epoch indices in filenames.
The FITS output has one column per snapshot, ordered by chain and then by epoch.

DESI DR1: four pairs on one CPU node
=====================================

For the DESI DR1 ELG comparison, `scripts/desi-dr1-one-node.sh` launches the
North and South samples in both redshift bins concurrently. Each sample uses
25 MPI ranks, two logical CPUs per rank, and a 100G Slurm memory reservation.
From an MPI-enabled environment on Perlmutter, request one CPU node and run one
backend at a time with a fresh `$SCRATCH` output directory:

```bash
salloc -C cpu -q interactive -N 1 -n 100 -c 2 -t 04:00:00
run_dir=$(mktemp -d "$SCRATCH/sysnet-one-node.XXXXXXXX")
bash scripts/desi-dr1-one-node.sh torch "$run_dir"
# In a separate allocation, use `jax` with another fresh directory.
```

The launcher checks the MPI communicator and verifies each FITS and metrics
output. The sample directories and `timings.tsv` are under `$run_dir/torch` or
`$run_dir/jax`. The completed one-node comparison and observed wall times are
in `notebooks/target_density_one_node_parallel_comparison.ipynb`; a copy is in
`jax-validation/`. That notebook points to the specific benchmark outputs in
`$SCRATCH`, so update its two root paths if those outputs move or are purged.

Demo
=====
Detailed: For installation and a demo of SYSNet, check out [this demo](https://nbviewer.jupyter.org/github/mehdirezaie/sysnetdev/blob/master/notebooks/demo_decalsdr7.ipynb).


Build Status
============
We plan to perform integrated tests of the code, including all models in a miniconda environment for Python 3.8.

[![Build Status](https://travis-ci.org/mehdirezaie/sysnetdev.svg?branch=master)](https://travis-ci.org/mehdirezaie/sysnetdev)


Please email me at mr095415@ohio.edu if you encounter any issues.

Core developers: Mehdi Rezaie, Reza Katebi
