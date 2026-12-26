#!/bin/bash
# Shared settings of the Step 7 jobs (finetuning plan, .research_assistant/docs/ideas/recruitment-curve-finetuning/plan.md): sourced by
# run_recruitment_{generate,finetune,evaluate}.sh and submit_recruitment_step7.sh, never run directly.
#
# The learning-rate sweep is declared in plan Step 5 "Settled before the build" (3.0e-7 / 1.0e-6 / 1.0e-5) and chosen on
# held-out SYNTHETIC validation only. The array index of the finetune and evaluate jobs selects one value of
# RECRUITMENT_TAGS (sweep lr); the run tag is lr_<lr> (run dir: <output_root>/<generator_id>/lr_<lr>). Written as 3.0e-7, not 3e-7:
# YAML reads the latter as a string.

#
# RECRUITMENT_SWEEP selects the run list (array index i = run i):
#   lr    (default, Step 7): lr_3.0e-7, lr_1.0e-6, lr_1.0e-5, the learning-rate sweep.
#   lr_high (2026-12-15): lr_3.0e-5, lr_1.0e-4. The Step 7 winner 1.0e-5 was the largest value tried, so the optimum was
#         not bracketed. Same rule: chosen on held-out SYNTHETIC validation only.
#   crps  (Step 9, user 2026-12-10): lr_1.0e-5 (crps_alpha 0, the Step 7 run: evaluate only, with --overwrite to add the
#         CRPS and coverage metrics), crps_0.5 and crps_1.0 (crps_alpha 0.5 / 1 at learning rate 1.0e-5; crps_scale is
#         declared in the experiment YAML).

RECRUITMENT_CONFIG="${RECRUITMENT_CONFIG:-configs/experiment/finetune_recruitment_mvp.yaml}"
RECRUITMENT_SWEEP="${RECRUITMENT_SWEEP:-lr}"
case "${RECRUITMENT_SWEEP}" in
  lr)
    RECRUITMENT_TAGS=(lr_3.0e-7 lr_1.0e-6 lr_1.0e-5)
    RECRUITMENT_SETS=("finetune.learning_rate=3.0e-7" "finetune.learning_rate=1.0e-6" "finetune.learning_rate=1.0e-5") ;;
  crps)
    RECRUITMENT_TAGS=(lr_1.0e-5 crps_0.5 crps_1.0)
    RECRUITMENT_SETS=("finetune.learning_rate=1.0e-5"
                      "finetune.learning_rate=1.0e-5 finetune.crps_alpha=0.5"
                      "finetune.learning_rate=1.0e-5 finetune.crps_alpha=1.0") ;;
  lr_high)
    RECRUITMENT_TAGS=(lr_3.0e-5 lr_1.0e-4)
    RECRUITMENT_SETS=("finetune.learning_rate=3.0e-5" "finetune.learning_rate=1.0e-4") ;;
  *)
    echo "RECRUITMENT_SWEEP must be lr, lr_high or crps, got ${RECRUITMENT_SWEEP}" >&2
    return 1 2>/dev/null || exit 1 ;;
esac

recruitment_array_range() {   # the --array range covering every run of the sweep, e.g. 0-2
  echo "0-$((${#RECRUITMENT_TAGS[@]} - 1))"
}

recruitment_index() {   # this job's index into the sweep (RECRUITMENT_INDEX, else SLURM_ARRAY_TASK_ID), checked
  local idx="${RECRUITMENT_INDEX:-${SLURM_ARRAY_TASK_ID:?submit as an array (sbatch --array=0-2 ...) or pass <sweep> <index>}}"
  if [ "${idx}" -lt 0 ] || [ "${idx}" -ge "${#RECRUITMENT_TAGS[@]}" ]; then
    echo "array index ${idx} outside 0-$((${#RECRUITMENT_TAGS[@]} - 1))" >&2
    return 1
  fi
  echo "${idx}"
}

recruitment_tag() {   # the run tag of this array task
  local idx; idx="$(recruitment_index)" || return 1
  echo "${RECRUITMENT_TAGS[${idx}]}"
}

recruitment_sets() {   # the --set overrides of this array task's finetune run (space-separated key=value)
  local idx; idx="$(recruitment_index)" || return 1
  echo "${RECRUITMENT_SETS[${idx}]}"
}

recruitment_prepare() {   # directories the jobs write to (data/ and output/ are symlinks into scratch on the clusters)
  mkdir -p logs data output
  # Compute nodes are offline on Narval: the TabPFN telemetry decorators would only wait on the network.
  export TABPFN_DISABLE_TELEMETRY=1
}
