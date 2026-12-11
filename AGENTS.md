# SYSNet development guide

SYSNet models imaging systematics in galaxy density maps using neural networks. PyTorch is the default backend. JAX and MPI are optional.

## Working on Perlmutter

Follow the NERSC Agent Guidance in the Codex home directory
(`~/.codex/AGENTS.md` by default). If any repository instruction
conflicts with NERSC guidance, follow NERSC guidance.

Use login nodes for editing and lightweight checks. Run training, GPU
work, and resource-intensive validation in a Slurm compute allocation.
Get explicit approval before submitting, canceling, requeueing, or
modifying a job or allocation. Use `$SCRATCH` for temporary run outputs
and checkpoints. `scripts/submit.sh` is a legacy PBS example that needs
porting before use with Slurm.

## Where to work

- `pyproject.toml` defines dependencies, the `jax` extra, and the `sysnet-app` console script. `sysnet/__main__.py` implements the package CLI and `sysnet/cli.py` parses YAML and command-line options.
- `sysnet/lab.py` orchestrates training, evaluation, snapshot ensembles, and MPI. The scripts under `scripts/` provide direct entry points for serial, MPI, and ensemble runs.
- `sysnet/sources/io.py` handles configuration and data loading. `models.py` and `losses.py` define the models and losses. `train.py`, `trainmp.py`, and `train_jax.py` contain the training implementations.
- Start in `tests/` for backend regression tests. `run-tests.py` is the model smoke suite referenced by `.travis.yml`.

## Setup and checks

Run these commands from the repository root in an activated Python environment. For JAX changes, install the extra with `python -m pip install -e '.[jax]'` in an environment supported by JAX and Optax. The JAX tests skip when the optional backend is unavailable.

```sh
python -m pip install -e .
python run-tests.py
python -m unittest discover -s tests
```

For changes to configuration, data flow, or output, run the bundled two-epoch example from `scripts/` so the relative input path in `config.yaml` resolves. Use a fresh output directory for each run.

```sh
cd scripts
python -m sysnet config.yaml --backend torch -o "$(mktemp -d)"
```

Use `--backend jax` to exercise the JAX path. For MPI changes, use `mpiexec -n 2 python app-mpi.py --nchains 4 -o "$(mktemp -d)"` from `scripts/` with `mpi4py` and a compatible MPI launcher installed.

## Compatibility

- Keep optional JAX and MPI dependencies confined to the paths that use them so base installs can run PyTorch.
- For shared pipeline changes, preserve seeded initialization, data split and sample ordering, and batch handling. Check both backends when changing shared loading, losses, or evaluation.
- Preserve the schemas of `nn-weights.fits` and `metrics.npz` and the ordering of folds, chains, and snapshot epochs where applicable. Check the serial and MPI paths when modifying aggregation.
- Update the README or `scripts/config.yaml` when changing public options or the documented example. Keep generated checkpoints, plots, logs, and benchmark results out of unrelated changes.
- When documenting a code change, preserve existing docstrings and add
  only what readers need to understand the new options or behavior.
  Edit existing wording only where the change makes it inaccurate or
  the user asks for a rewrite.

## Scientific changes and validation

- Call out changes to equations, normalization, units, weights, or modeling assumptions. Explain their expected effect on training or predictions and report what you measured.
- Report which validation checks ran, what they showed, and which relevant checks could not run. State assumptions that affect how to interpret the results.

## Approvals and workspace

- Inspect the working tree before editing and preserve existing user changes, including untracked experiment outputs.
- Give every commit a descriptive subject and a non-empty body that explains the change. Include validation results when relevant.
- End each commit Codex contributes to with a blank line followed by `Co-Authored-By: OpenAI Codex (<model name>)`, using the model that contributed to the commit. If the model name is unknown, use `Co-Authored-By: OpenAI Codex`.
- Get explicit approval before pushing, merging, or creating a pull request.
- Get explicit approval before submitting HPC jobs, modifying shared environments (including installing dependencies there), or deleting or overwriting existing scientific outputs. Install local dependencies in an isolated environment.
