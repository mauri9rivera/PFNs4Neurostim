#!/bin/bash
# Supervised, read-only access to the Mila cluster over an SSH control socket.
#
# Mila requires an OTP per SSH connection, so no unattended connection can be opened.
# The USER authenticates once (`open`), which creates a persistent control socket; the
# agent then reuses it with no prompt. Every `sbatch` stays with the user: `submit`
# only PRINTS the line to run.
#
#   bash scripts/mila.sh open                 # prints the command the USER runs (OTP)
#   bash scripts/mila.sh status               # is the socket live?
#   bash scripts/mila.sh close                # tear the socket down
#   bash scripts/mila.sh run -- <read-only cmd>
#   bash scripts/mila.sh logs <jobid> [--tail N]
#   bash scripts/mila.sh queue | sacct <jobid> | avail | quota
#   bash scripts/mila.sh eff <jobid>          # did the job USE what it asked for: sacct + sstat +
#                                             # the per-lane CLUSTER DIAGNOSTICS block (the only GPU source)
#   bash scripts/mila.sh share                # your fairshare and the priority of your pending jobs
#   bash scripts/mila.sh report [YYYY-MM-DD]  # raw rows for the per-job efficiency table: pipe into scripts/cluster_report.py
#   bash scripts/mila.sh watch [seconds] | watch --once   # terminal dashboard (default 60 s, floor 30 s), read-only
#   bash scripts/mila.sh submit <script> <config> [extra args]   # prints only
set -euo pipefail

MILA_HOST="${MILA_HOST:-mila}"
MILA_SOCKET="${MILA_SOCKET:-$HOME/.ssh/cm-mila.sock}"
MILA_REMOTE_ROOT="${MILA_REMOTE_ROOT:-\$SCRATCH/pfns4neurostim}"
#: Where the clone with logs/ lives (the job scripts cd into it), as opposed to the scratch data root.
# Overridden by scripts/narval.sh, which reuses this file for Narval.
REMOTE_CODE_DIR="${REMOTE_CODE_DIR:-~/projects/PFNs4Neurostim}"
REMOTE_QUOTA_CMD="${REMOTE_QUOTA_CMD:-disk-quota}"
MILA_REMOTE_REPO="${MILA_REMOTE_REPO:-${REMOTE_CODE_DIR}}"
# Defence in depth: `run` refuses anything that mutates state or submits work.
MILA_DENY_REGEX='(^|[;&|[:space:]])(sbatch|salloc|srun|scancel|scontrol|rm|mv|cp|chmod|kill|pkill|tee|dd)([[:space:]]|$)|pip[[:space:]]+(install|uninstall)|conda[[:space:]]+(create|install|remove|update|uninstall|env[[:space:]]+(create|update|remove))|>'

log() { printf '[mila] %s\n' "$*" >&2; }

# Fails within seconds (never hangs on an invisible OTP prompt) when the socket is down.
remote() {
  ssh -S "${MILA_SOCKET}" -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=10 "${MILA_HOST}" "$@"
}

cmd_open() {
  log "Run this yourself (it asks for your OTP once), then use 'status':"
  printf 'ssh -M -S %s -o ControlPersist=8h -Nf %s\n' "${MILA_SOCKET}" "${MILA_HOST}"
}

cmd_status() { ssh -S "${MILA_SOCKET}" -O check "${MILA_HOST}"; }
cmd_close() { ssh -S "${MILA_SOCKET}" -O exit "${MILA_HOST}"; }

cmd_run() {
  [ "${1:-}" = "--" ] && shift
  [ "$#" -ge 1 ] || { log "usage: run -- <command>"; exit 2; }
  local command="$*"
  # Harmless stderr redirects are not writes; strip them before the check.
  local check="${command//2>&1/}"
  check="${check//2>\/dev\/null/}"
  if [[ "${check}" =~ ${MILA_DENY_REGEX} ]]; then
    log "refused: '${command}' is not read-only. Ask the user to run it."
    exit 3
  fi
  remote "${command}"
}

cmd_logs() {
  local jobid="${1:-}" tail_n=""
  [[ "${jobid}" =~ ^[0-9]+$ ]] || { log "usage: logs <numeric jobid> [--tail N]"; exit 2; }
  shift
  if [ "${1:-}" = "--tail" ]; then
    tail_n="${2:?--tail needs a line count}"
    [[ "${tail_n}" =~ ^[0-9]+$ ]] || { log "--tail needs an integer"; exit 2; }
  fi
  local pattern="${MILA_REMOTE_ROOT}/logs/*_${jobid}.out ${MILA_REMOTE_ROOT}/logs/*_${jobid}.err"
  if [ -n "${tail_n}" ]; then
    remote "tail -n ${tail_n} ${pattern}"
  else
    remote "cat ${pattern}"
  fi
}

cmd_queue() { remote 'squeue --me'; }
cmd_sacct() {
  local jobid="${1:-}"
  [[ "${jobid}" =~ ^[0-9]+$ ]] || { log "usage: sacct <numeric jobid>"; exit 2; }
  remote "sacct -j ${jobid} --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode"
}
cmd_eff() {
  local jobid="${1:-}"
  [[ "${jobid}" =~ ^[0-9]+$ ]] || { log "usage: eff <numeric jobid>"; exit 2; }
  # sacct FIRST, for what it is reliable about: state, elapsed, the time limit and what was allocated.
  # Its TotalCPU column is NOT usable on this cluster -- it reads 00:00:00 even for COMPLETED jobs
  # (checked across nine finished jobs, 2026-10-01), so CPU efficiency comes from sstat instead.
  remote "sacct -j ${jobid} --format=JobID%14,JobName%12,State%11,Elapsed,Timelimit,MaxRSS,ReqMem,AllocTRES%42"
  # sstat reads the LIVE cgroup counters of a running step. AveCPU is the CPU time the step has burned;
  # divided by (cores x elapsed) it is the share of the reserved cores that did work.
  remote "sstat -j ${jobid}.batch -o JobID%16,AveCPU,AveRSS,MaxRSS 2>/dev/null || echo '(sstat: job not running; see the diagnostics block below)'"
  # The in-job report. job_run_lanes sends each lane's stdout to logs/lane<i>_<jobid>.out, NOT to the
  # SBATCH --output file, so this is where the block actually lands -- the single place it is worth
  # looking for GPU utilisation, which SLURM accounting does not record at all.
  remote "cd ${MILA_REMOTE_REPO} && n=\$(ls logs/lane*_${jobid}.out 2>/dev/null | wc -l); echo \"lanes with a log: \${n}\"; grep -A 45 'CLUSTER DIAGNOSTICS' logs/lane0_${jobid}.out 2>/dev/null || echo '(no diagnostics block: job still running, or CLUSTER_DIAG was off)'"
}

cmd_share() {
  # RawUsage / fairshare: the cluster's view of what you have consumed relative to your share, which is
  # what decides where new jobs land in the queue. sprio breaks a pending job's priority into its parts.
  remote 'sshare -U -o Account,User,RawShares,NormShares,RawUsage,EffectvUsage,FairShare 2>/dev/null || true'
  remote 'sprio -u $USER -o "%.12i %.10Y %.10A %.10F %.10J %.10P %.10Q" 2>/dev/null || true'
  remote 'squeue --me -o "%.12i %.9P %.28j %.2t %.10M %.6D %.20R" '
}

cmd_report() {
  # Everything the efficiency table needs in ONE read-only round trip: sacct rows (the .batch step carries MaxRSS) and the key
  # lines of the CLUSTER DIAGNOSTICS block of every job log since the date. Printed raw so scripts/cluster_report.py does the
  # joining and scoring locally; each cluster prints its own ##CLUSTER section, so two reports can be concatenated.
  local since="${1:-$(date -d '7 days ago' +%F)}"
  [[ "${since}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || { log "usage: report [YYYY-MM-DD]"; exit 2; }
  remote "echo '##CLUSTER ${MILA_HOST}'; sacct -S ${since} -P -n -o JobID,JobName,State,Elapsed,Timelimit,AllocCPUS,ReqMem,TotalCPU,CPUTime,MaxRSS,AllocTRES%80,ExitCode; echo '##DIAG'; cd ${MILA_REMOTE_REPO}/logs && find . -maxdepth 1 -name '*.out' -newermt '${since}' -exec grep -H -E 'EFFICIENCY GRADE|GPU Mem|GPU Util|Throughput' {} +"
}

#: Dashboard refresh (s): default and floor. Every poll hits slurmctld, which every user of the cluster shares.
WATCH_DEFAULT_S=60
WATCH_MIN_S=30
#: Columns of the dashboard's last-log-line field.
WATCH_LOG_CHARS=70

# One read-only round trip: one line per job, '|'-separated:
#   id|name|state|elapsed|limit|cpus|mem|reason|AveCPU|MaxRSS|lanes_done/lanes|last log line
# AveCPU / MaxRSS come from sstat: step .0 when the job launched its work with srun (run_single.sh), else the .batch
# step (lanes run inside it, so its cgroup counts them all); a pending job has none. "lanes done" counts lane logs that printed their final compute-only line.
watch_snapshot() {
  remote "cd ${MILA_REMOTE_REPO} && squeue --me -h -o '%i|%j|%T|%M|%l|%C|%m|%R' | while IFS='|' read -r id rest; do
    st=''; ld=''; last=''
    case \"\${rest}\" in *'|RUNNING|'*)
      st=\$(sstat -n -P -j \${id}.0 -o AveCPU,MaxRSS 2>/dev/null | head -n 1)
      [ -n \"\${st}\" ] || st=\$(sstat -n -P -j \${id}.batch -o AveCPU,MaxRSS 2>/dev/null | head -n 1)
      n=\$(ls logs/lane*_\${id}.out 2>/dev/null | wc -l)
      if [ \"\${n}\" -gt 0 ]; then ld=\"\$(grep -l 'compute-only (' logs/lane*_\${id}.out 2>/dev/null | wc -l)/\${n}\"; fi
      f=\$(ls -t logs/*_\${id}.out 2>/dev/null | head -n 1)
      [ -n \"\${f}\" ] && last=\$(grep -v -i -e 'warn' -e '^[[:space:]]*\$' \"\${f}\" | tail -n 1 | cut -c1-${WATCH_LOG_CHARS} | tr '|' '/')
    ;; esac
    echo \"\${id}|\${rest}|\${st:-|}|\${ld}|\${last}\"
  done"
}

# Format the snapshot: elapsed / limit, live CPU efficiency (AveCPU / (cores x elapsed): the share of reserved cores
# that worked), MaxRSS / requested memory, the pending reason in words. Pure awk on the local side.
watch_format() {
  awk -F'|' -v now="$(date '+%Y-%m-%d %H:%M:%S')" -v host="${MILA_HOST}" '
    function secs(t,   d, n, a, s) {           # [D-]HH:MM:SS, MM:SS or MM:SS.sss -> seconds; "" -> -1
      if (t == "" || t == "INVALID" || t == "UNLIMITED") return -1
      d = 0; if (index(t, "-")) { split(t, a, "-"); d = a[1]; t = a[2] }
      n = split(t, a, ":"); s = 0
      for (i = 1; i <= n; i++) s = s * 60 + a[i]
      return d * 86400 + s
    }
    function bytes(m,   u, v) {                # 5280044K / 32G / 12000M -> bytes
      if (m == "") return -1
      u = substr(m, length(m)); v = substr(m, 1, length(m) - 1) + 0
      if (u == "K") return v * 1024; if (u == "M") return v * 1048576
      if (u == "G") return v * 1073741824; if (u == "T") return v * 1099511627776
      return m + 0
    }
    function why(r) {
      if (r ~ /Priority/) return "waiting its turn (fairshare)"
      if (r ~ /Dependency/) return "waits for another job"
      if (r ~ /Resources/) return "next in line, no free node"
      if (r ~ /QOSMax|AssocGrp|AssocMax/) return "a per-user / group cap: " r
      if (r ~ /BeginTime/) return "requeued, starts later"
      return r
    }
    BEGIN { printf "%s  %s  (GPU utilisation is not in Slurm accounting: see W&B or the CLUSTER DIAGNOSTICS block)\n\n", host, now
            printf "%-9s %-16s %-3s %-17s %5s %5s %-12s %s\n", "JOBID", "NAME", "ST", "ELAPSED/LIMIT", "CPU%", "MEM%", "LANES", "LAST LOG LINE / REASON" }
    {
      id = $1; name = substr($2, 1, 16); state = $3; el = $4; lim = $5; cpus = $6; mem = $7; reason = $8
      avecpu = $9; maxrss = $10; lanes = $11; last = $12
      st = (state == "RUNNING") ? "R" : (state == "PENDING") ? "PD" : substr(state, 1, 3)
      cpu = "-"; m = "-"
      e = secs(el); a = secs(avecpu)
      if (state == "RUNNING" && e > 0 && a >= 0) cpu = sprintf("%d", 100 * a / (e * cpus))
      if (state == "RUNNING" && maxrss != "") m = sprintf("%d", 100 * bytes(maxrss) / bytes(mem))
      tail_txt = (state == "RUNNING") ? last : why(reason)
      printf "%-9s %-16s %-3s %-17s %5s %5s %-12s %s\n", id, name, st, el "/" lim, cpu, m, lanes, tail_txt
      n++
    }
    END { if (n == 0) print "(no jobs in the queue)" }'
}

cmd_watch() {
  # Terminal dashboard: `watch [seconds]` refreshes in place; `watch --once` prints one snapshot. Read-only.
  local interval="${1:-${WATCH_DEFAULT_S}}" out
  if [ "${interval}" = "--once" ]; then
    out=$(watch_snapshot) || { log "socket down or query failed; run 'status'."; exit 1; }
    printf '%s\n' "${out}" | watch_format
    return 0
  fi
  [[ "${interval}" =~ ^[0-9]+$ ]] || { log "usage: watch [seconds >= ${WATCH_MIN_S}] | watch --once"; exit 2; }
  if [ "${interval}" -lt "${WATCH_MIN_S}" ]; then
    log "refresh raised to ${WATCH_MIN_S} s: every poll hits the shared scheduler."; interval="${WATCH_MIN_S}"
  fi
  while true; do
    out=$(watch_snapshot) || { log "socket down or query failed; stopping (reopen it, then rerun watch)."; exit 1; }
    [ -t 1 ] && printf '\033[H\033[2J'
    printf '%s\n' "${out}" | watch_format
    printf '\nrefresh every %ss, Ctrl-C to quit\n' "${interval}"
    sleep "${interval}"
  done
}

cmd_avail() { remote 'sinfo -o "%P %a %l %D %G" | head -20; savail 2>/dev/null || true'; }
cmd_quota() { remote "${REMOTE_QUOTA_CMD}"; }

cmd_submit() {
  local script="${1:?usage: submit <script> <config> [extra args]}" config="${2:?missing config}"
  shift 2
  log "The agent never submits. Run this on the login node:"
  local kind=gpu
  case "${script}" in *cpu*|*assemble*) kind=cpu ;; esac
  printf 'cd %s && sbatch $(bash scripts/cluster.sh flags %s) %s %s %s\n' "${REMOTE_CODE_DIR}" "${kind}" "${script}" "${config}" "$*"
}

sub="${1:-}"; shift || true
case "${sub}" in
  open) cmd_open ;;
  status) cmd_status ;;
  close) cmd_close ;;
  run) cmd_run "$@" ;;
  logs) cmd_logs "$@" ;;
  queue) cmd_queue ;;
  sacct) cmd_sacct "$@" ;;
  eff) cmd_eff "$@" ;;
  share) cmd_share ;;
  report) cmd_report "$@" ;;
  watch) cmd_watch "$@" ;;
  avail) cmd_avail ;;
  quota) cmd_quota ;;
  submit) cmd_submit "$@" ;;
  *) sed -n 2,19p "$0"; exit 2 ;;
esac
