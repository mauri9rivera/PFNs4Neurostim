#!/bin/bash
# Step 7 (a): write the synthetic recruitment-curve shards -- train 100,000 / validation 1,000 / test 10,002 tasks
# (counts from the experiment YAML) -- to <shard_root>/<generator_id>/ (data/synthetic-recruitment/, a scratch symlink).
#
# Resources, measured on Narval 2026-12-08 (job 11810167): 111,002 tasks in 6 min 6 s, peak RSS 1.3 GB (seff); about
# 0.6 GB of shards, written one at a time (1,000 tasks in memory). Requested: 2 CPUs, 2 GB (1.5x the peak), 30 minutes
# (5x).
# Refuses to overwrite existing splits (re-run with OVERWRITE=1 to replace them).
#
# Usage (the USER runs sbatch, from the repo root; scripts/submit_recruitment_step7.sh chains all three jobs):
#   sbatch $(bash scripts/cluster.sh flags cpu) scripts/run_recruitment_generate.sh
# Arguments (key=value ...) are passed to --set, e.g. another prior:
#   ... scripts/run_recruitment_generate.sh generator_config=configs/generator/recruitment_prior_noise_free.yaml
# The shared test split already exists then: train and validation are written first, and the job ends with FileExistsError.
#SBATCH --job-name=rcft-generate
#SBATCH --output=logs/rcft_generate_%j.out
#SBATCH --error=logs/rcft_generate_%j.err
# Partition/account are cluster-specific and come from the command line (scripts/cluster.sh flags cpu).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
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
SETS=()
if [ "$#" -gt 0 ]; then SETS+=(--set "$@"); fi
if [ "${OVERWRITE:-0}" = "1" ]; then FLAGS+=(--overwrite); fi
srun python -m pfns4neurostim finetune_recruitment generate --config "${RECRUITMENT_CONFIG}" ${SETS[@]+"${SETS[@]}"} ${FLAGS[@]+"${FLAGS[@]}"}
echo "[rcft_generate] done"
