#!/bin/bash
# Step 7 (c): evaluate one finetuned run on the held-out synthetic TEST split, ONE JOB PER LEARNING RATE (array task i =
# RECRUITMENT_LRS[i]; the same index as the finetune task it follows).
#
# Resource estimate (measured 2026-12-08 on a local RTX-class GPU, real TabPFN-2.5, 120 test tasks): about 0.28 s per
# task and model (fit + predict on context, query and grid), so 10,002 x 2 x 0.28 s = about 95 min. Requested: 1 GPU,
# 4 CPUs, 6 GB, 04:00:00 (about 2.5x). Adjust after the first run's seff.
#
# The command is complete as written: evaluate reads its settings from the `evaluate:` block of the experiment YAML and
# scores <run_dir>/best.ckpt of the run named by tag=lr_<lr> (evaluate.checkpoint: null). Off-the-shelf TabPFN-2.5 is
# re-scored in each of the three jobs (same numbers each time; about 47 min of each job).
#
# Usage (the USER runs sbatch; scripts/submit_recruitment_step7.sh adds --dependency=aftercorr on the finetune array):
#   sbatch $(bash scripts/cluster.sh flags gpu) --array=0-2 --dependency=aftercorr:<finetune job id> scripts/run_recruitment_evaluate.sh
#SBATCH --job-name=rcft-evaluate
#SBATCH --output=logs/rcft_evaluate_%A_%a.out
#SBATCH --error=logs/rcft_evaluate_%A_%a.err
# Partition/account/GPU type are cluster-specific and come from the command line (scripts/cluster.sh flags gpu).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_DIR}"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_job_common.sh"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_recruitment_step7.sh"

# Extra flags for evaluate, one word per element (e.g. --set evaluate.checkpoint=<path> to score final.ckpt).
EVALUATE_FLAGS=()

LR="$(recruitment_lr)"
echo "[rcft_evaluate] node=$(hostname) job=${SLURM_JOB_ID:-none} array_task=${SLURM_ARRAY_TASK_ID} learning_rate=${LR} config=${RECRUITMENT_CONFIG}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
recruitment_prepare
job_activate
srun python -m pfns4neurostim finetune_recruitment evaluate --config "${RECRUITMENT_CONFIG}" --set "tag=lr_${LR}" ${EVALUATE_FLAGS[@]+"${EVALUATE_FLAGS[@]}"}
echo "[rcft_evaluate] done: lr_${LR}"
