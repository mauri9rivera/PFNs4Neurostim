#!/bin/bash
# Local work-pool lanes of drift_forecast_sessions (synthetic drift v2, Stage 1) on this machine: the clusters' work pool
# (--cells-only --claim-ttl) run as N single-threaded processes; lanes on one device never compute the same cell.
#
#   bash scripts/local_queue_drift_sessions.sh <cuda|cpu> <lanes> <row,row,...> [key=value ...]
#
# Claims are per device. To share rows between the GPU and the CPU, pass "accept_devices=[cuda,cpu]" so a lane skips cells
# finished on the other device, and give the two sides different conditions or patients (implants=[...] muscles=[...]):
# where they meet, a cell in progress on one device is computed again on the other. The 95 Stage 1 cells computed on both
# agree to 3e-13 (2026-12-24). Timed 2026-12-22 on the RTX 3060 / i5 6-core: a GP cell at the 2,500 cap takes ~47 s on the
# GPU (two GPU lanes: ~57 s per cell, so ONE GP lane per GPU) and 186-247 s on one CPU thread (5 CPU lanes ~ one GPU lane).
# Afterwards assemble every row with
#   python -m pfns4neurostim drift_forecast_sessions --config <config>
# Env: PY (python of the main env, default python), CONFIG (default the Stage 1 config), CLAIM_TTL (s, default 900: longer
# than the slowest cell), LABEL (log prefix, default drift_sessions).
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${1:?usage: local_queue_drift_sessions.sh <cuda|cpu> <lanes> <rows> [key=value ...]}"
LANES="${2:?lanes}"
ROWS="${3:?rows}"
shift 3 || true

PY="${PY:-python}"
CONFIG="${CONFIG:-configs/experiment/drift_forecast_sessions_synthetic.yaml}"
CLAIM_TTL="${CLAIM_TTL:-900}"
LABEL="${LABEL:-drift_sessions}"
mkdir -p output/logs/drift_sessions_local
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="src${PYTHONPATH:+:${PYTHONPATH}}"
pids=()
for ((i = 0; i < LANES; i++)); do
  log="output/logs/drift_sessions_local/${LABEL}_${DEVICE}_${ROWS//,/-}_lane${i}.log"
  "${PY}" -u -m pfns4neurostim drift_forecast_sessions --config "${CONFIG}" --cells-only --claim-ttl "${CLAIM_TTL}" --set "run_models=[${ROWS}]" "device=${DEVICE}" "accept_devices=[${DEVICE}]" "$@" > "${log}" 2>&1 &
  pids+=($!)
done
echo "[drift_sessions] $(date '+%F %T') ${LANES} ${DEVICE} lane(s) of ${ROWS}"
failed=0
for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
echo "[drift_sessions] $(date '+%F %T') done ${ROWS} (failed=${failed})"
exit "${failed}"
