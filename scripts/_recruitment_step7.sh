#!/bin/bash
# Shared settings of the Step 7 jobs (finetuning plan, docs/recruitment_curve_finetuning/plan.md): sourced by
# run_recruitment_{generate,finetune,evaluate}.sh and submit_recruitment_step7.sh, never run directly.
#
# The learning-rate sweep is declared in plan Step 5 "Settled before the build" (3.0e-7 / 1.0e-6 / 1.0e-5) and chosen on
# held-out SYNTHETIC validation only. The array index of the finetune and evaluate jobs selects one value of
# RECRUITMENT_LRS; the run tag is lr_<lr> (run dir: <output_root>/<generator_id>/lr_<lr>). Written as 3.0e-7, not 3e-7:
# YAML reads the latter as a string.

RECRUITMENT_CONFIG="${RECRUITMENT_CONFIG:-configs/experiment/finetune_recruitment_mvp.yaml}"
RECRUITMENT_LRS=(3.0e-7 1.0e-6 1.0e-5)

recruitment_array_range() {   # the --array range covering every learning rate, e.g. 0-2
  echo "0-$((${#RECRUITMENT_LRS[@]} - 1))"
}

recruitment_lr() {   # the learning rate of this array task (SLURM_ARRAY_TASK_ID indexes RECRUITMENT_LRS)
  local idx="${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=0-2 ...}"
  if [ "${idx}" -lt 0 ] || [ "${idx}" -ge "${#RECRUITMENT_LRS[@]}" ]; then
    echo "array index ${idx} outside 0-$((${#RECRUITMENT_LRS[@]} - 1))" >&2
    return 1
  fi
  echo "${RECRUITMENT_LRS[${idx}]}"
}

recruitment_prepare() {   # directories the jobs write to (data/ and output/ are symlinks into scratch on the clusters)
  mkdir -p logs data output
  # Compute nodes are offline on Narval: the TabPFN telemetry decorators would only wait on the network.
  export TABPFN_DISABLE_TELEMETRY=1
}
