# Portable DESI DR1 backend comparison

Open `target_density_backend_comparison.ipynb` from the repository root or this directory. Select a Python kernel with `numpy`, `matplotlib`, `fitsio`, and `IPython`. For a new local environment, install those packages and Jupyter with:

```sh
python -m pip install numpy matplotlib fitsio ipython jupyterlab
```

Run all cells to display and save a separate relative-density plot and per-feature RMS table for each of the four redshift-bin and region pairs. The notebook reads only files in this folder. SYSNet, MPI, JAX, PyTorch, and NERSC access are unnecessary for this analysis.

`data/catalogs/` holds the four prepared DESI DR1 ELG FITS catalogs. `data/predictions/{torch,jax}/{redshift_bin}_{region}/nn-weights.fits` holds the matching model predictions. The predictions and `timings.tsv` come from the 2026-12-11 benchmark using the shared `cosmodesi_environment.sh main` environment: PyTorch Slurm job `63002973`, JAX Slurm job `63002974`, SYSNet branch `codex/jax-backend` at commit `221b6d2`. Both jobs used one Perlmutter CPU node, 25 MPI ranks, four CPUs per rank, and the interactive QOS. The source catalogs were the prepared `prep_ELG_LOPnotqso*.fits` files in the DESI DR1 Y1 LSS v1.5 sysnet catalog directory. `SHA256SUMS` records checksums for all bundled data and results files.

The notebook averages the five prediction columns, selects common valid HEALPix pixels, and applies the same quantile bins and RMS calculation as the original notebook in `notebooks/`. The prepared catalog labels are weighted counts, so the Poisson band uses them as an illustrative proxy. `metrics.npz` is omitted because the notebook does not read it. Precomputed plots and RMS tables for all four samples are in `results/`.

The notebook's timing table reads `timings.tsv` and defines JAX speedup as PyTorch wall time divided by JAX wall time. Across the four catalogs, PyTorch took 562 seconds and JAX took 211 seconds, a **2.66× speedup** (62.5% less summed wall time). The two allocations ran concurrently; each backend processed its four catalogs in sequence.

The separate `target_density_one_node_parallel_comparison.ipynb` records the
2026-12-11 four-step one-node benchmark, its density analysis, and wall-time
comparison with the sequential runs. It is an exact copy of the notebook in
`notebooks/`. It reads the benchmark predictions from `$SCRATCH` rather than
the bundled `data/` directory, so update its Torch and JAX root paths if those
scratch outputs move or are purged.
