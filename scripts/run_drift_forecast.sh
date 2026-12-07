#!/bin/bash
# SLURM dispatcher for `drift_forecast` (Hyp E): LANES work-pool lanes over one config (scripts/_job_common.sh::job_run_pool).
#
# Every lane runs the full config with `--cells-only --claim-ttl ${CLAIM_TTL}` and claims a cell before computing it, so
# several jobs (and a local run on another machine) can share one grid without a shard split. Assemble afterwards, once
# every cell exists, with a plain run of the same config (no flags): it reads the cache and writes the tables.
#
# Data: `dataset: synthetic` sessions are generated from the config (no file, nothing staged); `dataset: spinal` stages
# data/spinal to $SLURM_TMPDIR and points the top-level `data_root` at it.
#
# Usage (Narval through `narval.sh do sbatch`, which adds account and partition; GP rows on CPU, one lane per core):
#   bash scripts/narval.sh do sbatch cpu --cpus 16 --mem 24G --time 03:00:00 --job-name drift-gp -- scripts/run_drift_forecast.sh configs/experiment/drift_forecast_synthetic.yaml "run_models=[gp_static,gp_drift,gp_forget,persistence]" "model_devices={gp_static: cpu, gp_drift: cpu, gp_forget: cpu, persistence: cpu}"
#
# Everything after the config path is forwarded to `--set`. `device` / `model_devices` are recorded in each cell's identity;
# keep cpu in the config's `accept_devices` so the assembly takes these cells whatever device it would itself use.
#SBATCH --job-name=drift
#SBATCH --output=logs/drift_%j.out
#SBATCH --error=logs/drift_%j.err
# Partition/account/GPU type are cluster-specific and come from the command line: sbatch $(bash scripts/cluster.sh flags cpu) ...
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=03:00:00
set -euo pipefail

CONFIG="${1:?usage: sbatch scripts/run_drift_forecast.sh <drift_forecast config.yaml> [key=value ...]}"
shift || true
OVERRIDES=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_DIR}"
# shellcheck disable=SC1091
source "${REPO_DIR}/scripts/_job_common.sh"

export LANES="${LANES:-${SLURM_CPUS_PER_TASK:-8}}"
# 10x the slowest measured cell (CPU GP, 43 s on the in-vivo rat1 / rat2 sessions, 2026-12-07).
export CLAIM_TTL="${CLAIM_TTL:-600}"
echo "[run_drift_forecast] node=$(hostname) job=${SLURM_JOB_ID:-none} config=${CONFIG} lanes=${LANES} claim_ttl=${CLAIM_TTL}"

job_activate
DATASET=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['dataset'])" "${CONFIG}")
DATA_SET=()
case "${DATASET}" in
  synthetic) echo "[run_drift_forecast] synthetic sessions: generated from the config, nothing staged" ;;
  spinal)
    STAGED_ROOT="${SLURM_TMPDIR:-${REPO_DIR}}/data"
    mkdir -p "${STAGED_ROOT}"
    echo "[run_drift_forecast] staging data/spinal -> ${STAGED_ROOT}"
    cp -r "${REPO_DIR}/data/spinal" "${STAGED_ROOT}/"
    DATA_SET=("data_root=${STAGED_ROOT}") ;;
  *) echo "[run_drift_forecast] unknown dataset '${DATASET}' in ${CONFIG}" >&2; exit 2 ;;
esac

job_run_pool drift_forecast "${CONFIG}" ${DATA_SET[@]+"${DATA_SET[@]}"} ${OVERRIDES[@]+"${OVERRIDES[@]}"}
echo "[run_drift_forecast] done: ${CONFIG}"
