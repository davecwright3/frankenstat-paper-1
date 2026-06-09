#!/usr/bin/env sh

#SBATCH --ntasks 126
#SBATCH --array=0-49%2
#SBATCH --cpus-per-task 1
#SBATCH --mem-per-cpu 2G
#SBATCH --partition hazboun.q,dri.q
#SBATCH --account hazboun
#SBATCH --time 00:30:00
#SBATCH --job-name refit-tm-spna-pta-1
#SBATCH --mail-user=wrightd2@oregonstate.edu
#SBATCH --mail-type=ALL
#SBATCH --output ../logs/refit-tm-spna-pta-1-%A-%a-stdout.log
#SBATCH --error ../logs/refit-tm-spna-pta-1-%A-%a-stderr.log

mkdir -p ../logs/

# Detect the CPU architecture
ARCH=$(uname -m)

# Choose the appropriate binary based on architecture
if [[ "$ARCH" == "arm"* || "$ARCH" == "aarch64" ]]; then
    PIXI="pixi-arm"
elif [[ "$ARCH" == "x86_64" || "$ARCH" == "amd64" ]]; then
    PIXI="pixi"
else
    echo "Unsupported architecture: $ARCH" >&2
    exit 1
fi

module purge
module load git
module load gnu12
module load openmpi4

DATADIR="$HOME/novus/codes/frankenstat-likelihood/outputs/2026-04-07-referee-response/realization-$((SLURM_ARRAY_TASK_ID + 51))"

$PIXI run mpirun --mca pml ob1 -n $SLURM_NTASKS  python ../simulation.py update-timing-models \
    --fake-psrs "$DATADIR/fake_feathers_pta_1/fake_psrs.pkl" \
    --map-params "$DATADIR/fake_feathers_pta_1/spna-max-likelihood-estimate.json" \
    --outdir "$DATADIR" \
    --pta-suffix "pta_1" \
    --use-mpi
    
