# Portable DESI DR1 backend comparison

Open `target_density_backend_comparison.ipynb` from the repository root or this directory. Select a Python kernel with `numpy`, `matplotlib`, `fitsio`, and `IPython`. For a new local environment, install those packages and Jupyter with:

```sh
python -m pip install numpy matplotlib fitsio ipython jupyterlab
```

Choose a redshift bin (`0.8_1.1` or `1.1_1.6`) and region (`N` or `S`) in the first code cell, then run all cells. The notebook reads only files in `data/`. SYSNet, MPI, JAX, PyTorch, and NERSC access are unnecessary for this analysis.

`data/catalogs/` holds the four prepared DESI DR1 ELG FITS catalogs. `data/predictions/{torch,jax}/{redshift_bin}_{region}/nn-weights.fits` holds the matching model predictions. These are copies of the files used for the 2026-12-10 benchmark: PyTorch Slurm job `63000166`, JAX Slurm job `63000174`, SYSNet commit `65feba6`. The source catalogs were the prepared `prep_ELG_LOPnotqso*.fits` files in the DESI DR1 Y1 LSS v1.5 sysnet catalog directory. `SHA256SUMS` records checksums for the twelve bundled FITS files.

The notebook averages the five prediction columns, selects common valid HEALPix pixels, and applies the same quantile bins and RMS calculation as the original notebook in `notebooks/`. The prepared catalog labels are weighted counts, so the Poisson band uses them as an illustrative proxy. `metrics.npz` is omitted because the notebook does not read it.
