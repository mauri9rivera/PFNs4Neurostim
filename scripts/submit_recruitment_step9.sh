#!/bin/bash
# Submits plan Step 9 (CRPS term in the finetuning loss, user 2026-12-10) with RECRUITMENT_SWEEP=crps:
#   * finetune array 1-2: crps_0.5 and crps_1.0 (crps_alpha 0.5 / 1 at learning rate 1.0e-5, crps_scale from the YAML);
#   * evaluate array 1-2, task i after finetune task i (aftercorr);
#   * evaluate task 0 with OVERWRITE=1: re-scores the finished Step 7 run lr_1.0e-5 (crps_alpha 0) with the new CRPS and
#     coverage metrics, so the three arms share one table. No dependency.
# The shards of Step 7 are reused (no generate job). The agent never submits: the USER runs this ONCE on the login node,
# from the repo root, after pulling the branch that carries the CRPS code and the declared crps_scale:
#
#   bash scripts/submit_recruitment_step9.sh
#
# Resources as Step 7 (headers of run_recruitment_finetune.sh / run_recruitment_evaluate.sh): about 6 h per finetune and
# 1 h 40 min per evaluation on one a100_2g.10gb slice (NARVAL_GPU=a100_2g.10gb): about 12 + 5 = 17 GPU-hours in all.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export RECRUITMENT_SWEEP=crps
# shellcheck disable=SC1091
source scripts/_recruitment_step7.sh
read -r -a GPU_FLAGS <<< "$(bash scripts/cluster.sh flags gpu)"
mkdir -p logs

FT=$(sbatch --parsable --export=ALL ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} --array=1-2 scripts/run_recruitment_finetune.sh)
FT="${FT%%;*}"
echo "submitted: finetune array 1-2 (job ${FT}); tags ${RECRUITMENT_TAGS[1]} ${RECRUITMENT_TAGS[2]}"
EV=$(sbatch --parsable --export=ALL ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} --array=1-2 --dependency="aftercorr:${FT}" scripts/run_recruitment_evaluate.sh)
echo "submitted: evaluate array 1-2 (job ${EV%%;*}, after finetune ${FT})"
EV0=$(OVERWRITE=1 sbatch --parsable --export=ALL ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} --array=0 scripts/run_recruitment_evaluate.sh)
echo "submitted: evaluate array 0 (job ${EV0%%;*}): re-score ${RECRUITMENT_TAGS[0]} with OVERWRITE=1"
echo "Done. Check with: squeue --me"
