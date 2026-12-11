#!/bin/bash
#SBATCH --job-name=sysnet-desi-dr1
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=sysnet-desi-dr1-%j.log

# From the repository root, activate a Python environment with SYSNet's JAX
# extra and Perlmutter-compatible mpi4py. Supply the CPU allocation at submission:
# sbatch --account=<cpu-allocation> scripts/desi-dr1-nersc.sh
set -euo pipefail

repo=${SLURM_SUBMIT_DIR:?Run this script through Slurm from the repository root}
python_bin=${SYSNET_PYTHON:-python}
desi_root=${DESI_SYSNET_DIR:-/dvs_ro/cfs/cdirs/desi/survey/catalogs/Y1/LSS/iron/LSScats/v1.5/sysnet}
sample=ELG_LOPnotqso1.1_1.6
output_dir="$repo/output"
ranks=5
chains=5
epochs=100

cd "$repo/scripts"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
launch=(srun --ntasks="$ranks" --cpu-bind=cores --kill-on-bad-exit=1)

for region in N S; do
    catalog="$desi_root/prep_${sample}_${region}.fits"
    run_dir="$output_dir/desi-dr1-$region"
    if [[ ! -r "$catalog" ]]; then
        echo "Cannot read DESI catalog: $catalog" >&2
        exit 1
    fi
    if [[ -e "$run_dir" || -L "$run_dir" ]]; then
        echo "Output path already exists: $run_dir" >&2
        exit 1
    fi
done

# Catch an MPI environment that starts independent single-rank processes.
"${launch[@]}" "$python_bin" -c '
import sys
from mpi4py import MPI
from sysnet.sources.train_jax import JAXTrainer

size = MPI.COMM_WORLD.Get_size()
if size != int(sys.argv[1]):
    sys.exit(f"Expected {sys.argv[1]} MPI ranks, got {size}.")
' "$ranks"

mkdir -p "$output_dir"
for region in N S; do
    # DESI LSS scripts/Y1_sysnetELG_zbins_new.sh and run_sysnetELG_cd_new.sh
    case "$region" in
        N) nn_structure=(3 10); batch_size=256; learning_rate=0.009 ;;
        S) nn_structure=(4 20); batch_size=1024; learning_rate=0.007 ;;
    esac
    catalog="$desi_root/prep_${sample}_${region}.fits"
    run_dir="$output_dir/desi-dr1-$region"
    mkdir "$run_dir"

    for backend in torch jax; do
        echo "Training DESI DR1 $region with $backend"
        "${launch[@]}" "$python_bin" app-mpi.py --backend "$backend" \
            --input_path "$catalog" --axes all --nn_structure "${nn_structure[@]}" \
            --batch_size "$batch_size" --learning_rate "$learning_rate" --eta_min 0.00001 \
            --model dnnp --loss pnll --optim adamw --scheduler cosann --normalization z-score \
            --nchains "$chains" --do_kfold --nepochs "$epochs" \
            --output_path "$run_dir/$backend"
    done

    "$python_bin" - "$run_dir" "$chains" <<'PY'
from pathlib import Path
import sys

import fitsio
import numpy as np

run_dir = Path(sys.argv[1])
chains = int(sys.argv[2])
pixels = []
for backend in ("torch", "jax"):
    backend_dir = run_dir / backend
    table = fitsio.read(str(backend_dir / "nn-weights.fits"))
    weights = table["weight"]
    if not len(table) or weights.shape != (len(table), chains):
        sys.exit(f"Unexpected prediction dimensions for {backend_dir}.")
    if not np.all(np.isfinite(weights) & (weights > 0)):
        sys.exit(f"Nonfinite or nonpositive predictions for {backend_dir}.")
    if not (backend_dir / "metrics.npz").is_file():
        sys.exit(f"Missing metrics.npz for {backend_dir}.")
    pixels.append(table["hpix"])

if not np.array_equal(*pixels) or np.unique(pixels[0]).size != len(pixels[0]):
    sys.exit(f"Prediction pixel IDs are duplicated or differ between backends in {run_dir}.")
print(f"Verified {len(pixels[0]):,} matched pixels with {chains} weights per backend in {run_dir}.")
PY
done
