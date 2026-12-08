#!/bin/bash
# Step 7 (a): write the synthetic recruitment-curve shards -- train 100,000 / validation 1,000 / test 10,002 tasks
# (counts from the experiment YAML) -- to <shard_root>/<generator_id>/ (data/synthetic-recruitment/, a scratch symlink).
#
# Resource estimate (CPU only, one process): measured 0.002 s and 5.2 kB per task on one local core (300 tasks of the
# declared prior), so 111,002 tasks take about 4 minutes and write about 0.6 GB; shards are written one at a time (1,000
# tasks in memory), so memory is small. Requested: 2 CPUs, 4 GB (unmeasured, deliberately small), 30 minutes (7x margin).
# Refuses to overwrite existing splits (re-run with OVERWRITE=1 to replace them).
#
# Usage (the USER runs sbatch, from the repo root; scripts/submit_recruitment_step7.sh chains all three jobs):
#   sbatch $(bash scripts/cluster.sh flags cpu) scripts/run_recruitment_generate.sh
#SBATCH --job-name=rcft-generate
#SBATCH --output=logs/rcft_generate_%j.out
#SBATCH --error=logs/rcft_generate_%j.err
# Partition/account are cluster-specific and come from the command line (scripts/cluster.sh flags cpu).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_DIR}"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_job_common.sh"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_recruitment_step7.sh"

echo "[rcft_generate] node=$(hostname) job=${SLURM_JOB_ID:-none} config=${RECRUITMENT_CONFIG}"
recruitment_prepare
job_activate
FLAGS=()
if [ "${OVERWRITE:-0}" = "1" ]; then FLAGS+=(--overwrite); fi
srun python -m pfns4neurostim finetune_recruitment generate --config "${RECRUITMENT_CONFIG}" ${FLAGS[@]+"${FLAGS[@]}"}
echo "[rcft_generate] done"
