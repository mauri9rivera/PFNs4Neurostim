#!/bin/bash
# Step 7 (b): finetune TabPFN-2.5 on the synthetic shards, ONE JOB PER LEARNING RATE (array task i = RECRUITMENT_TAGS[i] in
# scripts/_recruitment_step7.sh: 3.0e-7, 1.0e-6, 1.0e-5). Run tag lr_<lr>; the run dir
# <output_root>/<generator_id>/lr_<lr>/ holds train_log.csv, validation_log.csv, best.ckpt, final.ckpt and the resolved
# config.yaml.
#
# Resources, measured on Narval 2026-12-08/09 (jobs 11810168_1, 11818094_0, 11818094_2; one a100_2g.10gb slice each):
# 6,113 steps of 16 tasks (100,000 tasks; 2.2 % flagged flat and skipped) at 3.3-3.4 s per step, plus 14 validation
# passes of 1,000 tasks at about 115 s each: 5 h 55 min to 6 h 10 min per learning rate. Peak RSS 2.0-2.2 GB; CPU
# efficiency 24 % of 4 cores (about one busy core: the per-task preprocessing is single-threaded). GPU memory 0.5 GiB
# (local RTX 3060 shadow test), so a 2g MIG slice is ample: NARVAL_GPU=a100_2g.10gb. Requested: 2 CPUs, 4 GB (1.8x the
# peak), 09:00:00 (1.45x the slowest run). The loop has no resume, so there is no --requeue and no --signal: a job that
# hits the limit loses its final checkpoint; best.ckpt is rewritten at every validation improvement, so a killed run
# still leaves the best checkpoint so far.
# Narval compute nodes are offline: pre-download the base checkpoint on the login node first
# (bash scripts/narval_setup.sh weights main).
#
# Usage (the USER runs sbatch; scripts/submit_recruitment_step7.sh adds the dependency on the generate job):
#   sbatch $(bash scripts/cluster.sh flags gpu) --array=0-2 --dependency=afterok:<generate job id> scripts/run_recruitment_finetune.sh
#   sbatch $(bash scripts/cluster.sh flags gpu) --array=1 scripts/run_recruitment_finetune.sh
# The second line runs the middle learning rate only. A finished run is never overwritten; OVERWRITE=1 replaces it.
# Step 9 (CRPS arms, 2026-12-10): RECRUITMENT_SWEEP=crps selects tags lr_1.0e-5 / crps_0.5 / crps_1.0 (see
# scripts/_recruitment_step7.sh); only array tasks 1-2 are trained (task 0 is the finished Step 7 run). Same resources.
#   RECRUITMENT_SWEEP=crps sbatch $(bash scripts/cluster.sh flags gpu) --array=1-2 scripts/run_recruitment_finetune.sh
#SBATCH --job-name=rcft-finetune
#SBATCH --output=logs/rcft_finetune_%A_%a.out
#SBATCH --error=logs/rcft_finetune_%A_%a.err
# Partition/account/GPU type are cluster-specific and come from the command line (scripts/cluster.sh flags gpu).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=09:00:00
set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_DIR}"
# Outside an array (one job per `narval.sh do sbatch` call, which has no --array): pass the run as arguments,
#   <sweep> <index> [--overwrite] [key=value ...]   e.g.  crps 1 output_root=output/recruitment_prior/finetune
# The key=value pairs are appended to --set. With no arguments the array task id selects the run, as before.
EXTRA_SETS=()
if [ "$#" -gt 0 ]; then
  [ "$#" -ge 2 ] || { echo "usage: $0 <sweep> <index> [--overwrite] [key=value ...]" >&2; exit 2; }
  export RECRUITMENT_SWEEP="$1" RECRUITMENT_INDEX="$2"; shift 2
  if [ "${1:-}" = "--overwrite" ]; then OVERWRITE=1; shift; fi
  EXTRA_SETS=("$@")
fi

# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_job_common.sh"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_recruitment_step7.sh"

TAG="$(recruitment_tag)"
read -r -a SETS <<< "$(recruitment_sets)"
echo "[rcft_finetune] node=$(hostname) job=${SLURM_JOB_ID:-none} array_task=${SLURM_ARRAY_TASK_ID:-none} index=$(recruitment_index) sweep=${RECRUITMENT_SWEEP} tag=${TAG} sets=${SETS[*]} config=${RECRUITMENT_CONFIG}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
recruitment_prepare
job_activate
FLAGS=()
if [ "${OVERWRITE:-0}" = "1" ]; then FLAGS+=(--overwrite); fi
srun python -m pfns4neurostim finetune_recruitment finetune --config "${RECRUITMENT_CONFIG}" --set "${SETS[@]}" "tag=${TAG}" ${EXTRA_SETS[@]+"${EXTRA_SETS[@]}"} ${FLAGS[@]+"${FLAGS[@]}"}
echo "[rcft_finetune] done: ${TAG}"
