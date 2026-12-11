#!/bin/bash
# In each of two Perlmutter terminals, activate the same MPI-enabled environment
# and request one node with 25 ranks. Use the same scratch directory in both.
# salloc --constraint=cpu --qos=interactive --nodes=1 --ntasks=25 --cpus-per-task=4 --time=04:00:00
# bash scripts/desi-dr1-nersc.sh <torch|jax> <scratch-run-directory>
set -euo pipefail

if [[ $# -ne 2 || ( $1 != torch && $1 != jax ) ]]; then
    echo "Usage: $0 <torch|jax> <scratch-run-directory>" >&2
    exit 2
fi

backend=$1
output_dir=$2
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${SYSNET_PYTHON:-python}
desi_root=${DESI_SYSNET_DIR:-/dvs_ro/cfs/cdirs/desi/survey/catalogs/Y1/LSS/iron/LSScats/v1.5/sysnet}
ranks=25
chains=5
epochs=100
redshift_bins=(0.8_1.1 1.1_1.6)
regions=(N S)

: "${SLURM_JOB_ID:?Start a Perlmutter interactive allocation first}"
: "${SLURM_CPUS_PER_TASK:?Set --cpus-per-task when requesting the allocation}"
if [[ ${SLURM_JOB_NUM_NODES:-0} != 1 || ${SLURM_NTASKS:-0} != "$ranks" ]]; then
    echo "Expected one Slurm node and $ranks tasks." >&2
    exit 1
fi
if [[ "$output_dir" != /* ]]; then
    echo "Provide an absolute output directory under \$SCRATCH." >&2
    exit 2
fi

cd "$repo/scripts"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
launch=(srun --nodes=1 --ntasks="$ranks" --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --kill-on-bad-exit=1)

for redshift in "${redshift_bins[@]}"; do
    for region in "${regions[@]}"; do
        catalog="$desi_root/prep_ELG_LOPnotqso${redshift}_${region}.fits"
        if [[ ! -r "$catalog" ]]; then
            echo "Cannot read DESI catalog: $catalog" >&2
            exit 1
        fi
    done
done

# Catch an MPI environment that starts independent single-rank processes.
"${launch[@]}" "$python_bin" -c '
import sys
from mpi4py import MPI
from sysnet import SYSNetMPI

backend, ranks = sys.argv[1:]
if backend == "jax":
    from sysnet.sources.train_jax import JAXTrainer

size = MPI.COMM_WORLD.Get_size()
if size != int(ranks):
    sys.exit(f"Expected {ranks} MPI ranks, got {size}.")
' "$backend" "$ranks"

mkdir -p -- "$output_dir"
backend_dir="$output_dir/$backend"
# Each backend claims its own directory so simultaneous jobs cannot overwrite runs.
mkdir -- "$backend_dir"
timings="$backend_dir/timings.tsv"
printf 'backend\tredshift_bin\tregion\tjob_id\tseconds\n' > "$timings"

for redshift in "${redshift_bins[@]}"; do
    for region in "${regions[@]}"; do
        case "$region" in
            N) nn_structure=(3 10); batch_size=256; learning_rate=0.009 ;;
            S) nn_structure=(4 20); batch_size=1024; learning_rate=0.007 ;;
        esac
        catalog="$desi_root/prep_ELG_LOPnotqso${redshift}_${region}.fits"
        run_dir="$backend_dir/${redshift}_${region}"
        mkdir -- "$run_dir"

        printf 'Training DESI DR1 %s %s with %s\n' "$redshift" "$region" "$backend"
        start=$SECONDS
        "${launch[@]}" "$python_bin" app-mpi.py --backend "$backend" \
            --input_path "$catalog" --axes all --nn_structure "${nn_structure[@]}" \
            --batch_size "$batch_size" --learning_rate "$learning_rate" --eta_min 0.00001 \
            --model dnnp --loss pnll --optim adamw --scheduler cosann --normalization z-score \
            --nchains "$chains" --do_kfold --nepochs "$epochs" \
            --output_path "$run_dir" 2>&1 | tee "$run_dir/slurm-step.log"
        printf '%s\t%s\t%s\t%s\t%s\n' \
            "$backend" "$redshift" "$region" "$SLURM_JOB_ID" "$((SECONDS - start))" >> "$timings"

        "$python_bin" - "$run_dir" "$chains" <<'PY'
from pathlib import Path
import sys

import fitsio
import numpy as np

run_dir = Path(sys.argv[1])
chains = int(sys.argv[2])
table = fitsio.read(str(run_dir / "nn-weights.fits"))
weights = table["weight"]
if not len(table) or weights.shape != (len(table), chains):
    sys.exit(f"Unexpected prediction dimensions for {run_dir}.")
if not np.all(np.isfinite(weights) & (weights > 0)):
    sys.exit(f"Nonfinite or nonpositive predictions for {run_dir}.")
if np.unique(table["hpix"]).size != len(table):
    sys.exit(f"Duplicate prediction pixel IDs for {run_dir}.")
if not (run_dir / "metrics.npz").is_file():
    sys.exit(f"Missing metrics.npz for {run_dir}.")
print(f"Verified {len(table):,} pixels with {chains} weights per pixel in {run_dir}.")
PY
    done
done
