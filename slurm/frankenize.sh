#!/usr/bin/env sh

#SBATCH --ntasks 1
#SBATCH --array=0-49
#SBATCH --cpus-per-task 1
#SBATCH --mem-per-cpu 2G
#SBATCH --partition hazboun.q,dri.q
#SBATCH --account hazboun
#SBATCH --time 00:30:00
#SBATCH --job-name frankenize
#SBATCH --mail-user=wrightd2@oregonstate.edu
#SBATCH --mail-type=ALL
#SBATCH --output ../logs/frankenize-%A-%a-stdout.log
#SBATCH --error ../logs/frankenize-%A-%a-stderr.log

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
mkdir -p ../logs/

module purge
module load git
module load gnu12
module load openmpi4

DATADIR="$HOME/novus/codes/frankenstat-likelihood/outputs/2026-04-07-referee-response/realization-$((SLURM_ARRAY_TASK_ID + 51))"

$PIXI run python ../simulation.py frankenize-split-pta \
    --data-dir "$DATADIR"
