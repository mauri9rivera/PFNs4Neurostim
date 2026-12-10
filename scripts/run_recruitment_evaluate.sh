#!/bin/bash
# Step 7 (c): evaluate one finetuned run on the held-out synthetic TEST split, ONE JOB PER LEARNING RATE (array task i =
# RECRUITMENT_TAGS[i]; the same index as the finetune task it follows).
#
# Resources, measured on Narval 2026-12-09 (job 11866721, array 0-2, one a100_2g.10gb slice each): 0.27 s per task and
# model (fit + predict on context, query and grid), 10,002 x 2 pairs in 1 h 31-34 min; peak RSS 1.7-1.9 GB; CPU
# efficiency 52 % of 2 cores (the earlier run on 4 cores was 28 % and only 3 % faster). Requested: 1 GPU (2g slice is
# ample: NARVAL_GPU=a100_2g.10gb), 2 CPUs, 4 GB (2x the peak), 02:30:00 (1.6x).
#
# The command is complete as written: evaluate reads its settings from the `evaluate:` block of the experiment YAML and
# scores <run_dir>/best.ckpt of the run named by tag=lr_<lr> (evaluate.checkpoint: null). Off-the-shelf TabPFN-2.5 is
# re-scored in each of the three jobs (same numbers each time; about 47 min of each job).
#
# Usage (the USER runs sbatch; scripts/submit_recruitment_step7.sh adds --dependency=aftercorr on the finetune array):
#   sbatch $(bash scripts/cluster.sh flags gpu) --array=0-2 --dependency=aftercorr:<finetune job id> scripts/run_recruitment_evaluate.sh
# Step 9 (RECRUITMENT_SWEEP=crps): task 0 re-scores the finished lr_1.0e-5 run with the CRPS and coverage metrics and needs
# OVERWRITE=1 (its Step 7 evaluate/ is replaced); tasks 1-2 follow finetune tasks 1-2. scripts/submit_recruitment_step9.sh
# submits both. The CRPS and coverage add a bar-quantile pass per task: expect a few minutes more than Step 7's 1 h 35 min.
#SBATCH --job-name=rcft-evaluate
#SBATCH --output=logs/rcft_evaluate_%A_%a.out
#SBATCH --error=logs/rcft_evaluate_%A_%a.err
# Partition/account/GPU type are cluster-specific and come from the command line (scripts/cluster.sh flags gpu).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=02:30:00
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

# Extra flags for evaluate, one word per element (e.g. --set evaluate.checkpoint=<path> to score final.ckpt).
EVALUATE_FLAGS=()
if [ "${OVERWRITE:-0}" = "1" ]; then EVALUATE_FLAGS+=(--overwrite); fi

TAG="$(recruitment_tag)"
echo "[rcft_evaluate] node=$(hostname) job=${SLURM_JOB_ID:-none} array_task=${SLURM_ARRAY_TASK_ID:-none} index=$(recruitment_index) sweep=${RECRUITMENT_SWEEP} tag=${TAG} config=${RECRUITMENT_CONFIG}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
recruitment_prepare
job_activate
srun python -m pfns4neurostim finetune_recruitment evaluate --config "${RECRUITMENT_CONFIG}" --set "tag=${TAG}" ${EXTRA_SETS[@]+"${EXTRA_SETS[@]}"} ${EVALUATE_FLAGS[@]+"${EVALUATE_FLAGS[@]}"}
echo "[rcft_evaluate] done: ${TAG}"
