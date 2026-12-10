#!/bin/bash
# Submits the Step 7 chain: generate (CPU) -> finetune (GPU array, one task per learning rate) -> evaluate (GPU array,
# task i after finetune task i). The agent never submits: the USER runs this ONCE on the login node, from the repo root.
#
#   bash scripts/submit_recruitment_step7.sh
#   SKIP_GENERATE=1 bash scripts/submit_recruitment_step7.sh      # shards already written: no generate job, no dependency
#
# Runs unchanged on Mila and Narval: the cluster-specific sbatch flags come from scripts/cluster.sh. Resource estimates are
# in the header of each run_recruitment_*.sh, measured on Narval (generate 6 min; finetune about 6 h per learning rate;
# evaluate about 1 h 35 min). On Narval submit with NARVAL_GPU=a100_2g.10gb: the jobs use 0.5 GiB of GPU memory.
# On Mila `main` caps a user at 2 GPUs, so the third finetune task waits in the queue. Watch with `squeue --me`.
# Dependencies: finetune needs generate to finish OK (afterok); evaluate i needs finetune i to finish OK (aftercorr), so a
# failed learning rate does not cancel the other two.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source scripts/_recruitment_step7.sh
read -r -a GPU_FLAGS <<< "$(bash scripts/cluster.sh flags gpu)"
read -r -a CPU_FLAGS <<< "$(bash scripts/cluster.sh flags cpu)"
RANGE="$(recruitment_array_range)"
mkdir -p logs

DEP=()
if [ "${SKIP_GENERATE:-0}" != "1" ]; then
  GEN=$(sbatch --parsable ${CPU_FLAGS[@]+"${CPU_FLAGS[@]}"} scripts/run_recruitment_generate.sh)
  GEN="${GEN%%;*}"
  DEP=(--dependency="afterok:${GEN}")
  echo "submitted: generate (job ${GEN})"
fi
FT=$(sbatch --parsable ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} --array="${RANGE}" ${DEP[@]+"${DEP[@]}"} scripts/run_recruitment_finetune.sh)
FT="${FT%%;*}"
echo "submitted: finetune array ${RANGE} (job ${FT}); learning rates: ${RECRUITMENT_LRS[*]}"
EV=$(sbatch --parsable ${GPU_FLAGS[@]+"${GPU_FLAGS[@]}"} --array="${RANGE}" --dependency="aftercorr:${FT}" scripts/run_recruitment_evaluate.sh)
echo "submitted: evaluate array ${RANGE} (job ${EV%%;*}, after finetune ${FT})"
echo "Done. Check with: squeue --me"
