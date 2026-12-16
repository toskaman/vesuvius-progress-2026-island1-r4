#!/usr/bin/env bash
# Wait for R4.1 PIPELINE_DONE, then run the CPU-only R4.1 vs R4.0 comparison.
# Read-only on data/cycle4/r4_1 and data/cycle4/r4_0; writes only comparisons/.
# Never touches the R4.1 training process, GPU, PHerc0139 or PHercParis4.
set -u
set -o pipefail

cd "$(dirname "$0")"
export PYTHONPATH='G:/Papyrus/wt-island1/experiments/island1/vendor;C:\Users\TheBox\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages'
export PYTHONDONTWRITEBYTECODE=1
PY='C:/Users/TheBox/AppData/Local/Python/pythoncore-3.14-64/python.exe'
ROOT="${WAIT_COMPARE_R4_1_ROOT:-G:/Papyrus/data/cycle4/r4_1}"
R4_0_ROOT="${WAIT_COMPARE_R4_0_ROOT:-G:/Papyrus/data/cycle4/r4_0}"
STATUS="$ROOT/pipeline_status.txt"
COMP_DIR="${WAIT_COMPARE_OUT_DIR:-G:/Papyrus/data/cycle4/comparisons}"
OUT_JSON="${WAIT_COMPARE_JSON:-$COMP_DIR/r4_1_vs_r4_0_summary.json}"
OUT_MD="${WAIT_COMPARE_MD:-G:/Papyrus/wt-island1/experiments/island1/R4_1_VS_R4_0_COMPARISON.md}"
LOG="$COMP_DIR/wait_and_compare.log"
LOCK="$COMP_DIR/.wait_compare_r4_1.lock"
PAIRED_JSON="${WAIT_COMPARE_PAIRED_JSON:-$COMP_DIR/paired_bootstrap_r4_1_vs_r4_0.json}"
PAIRED_ARGS=()
INTERVAL=60
WAIT=0
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --wait) WAIT=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --interval=*) INTERVAL="${arg#--interval=}" ;;
    -h|--help)
      cat <<EOF
Usage: bash wait_and_compare_r4_1_vs_r4_0.sh [--wait] [--interval=60] [--dry-run]
Default: run once and fail closed unless pipeline_status is PIPELINE_DONE.
--wait: poll pipeline_status every INTERVAL seconds until PIPELINE_DONE or PIPELINE_FAILED.
Read-only on R4.1/R4.0 results; writes comparison JSON/Markdown and a watcher log.
EOF
      exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 64 ;;
  esac
done

case "$INTERVAL" in
  ''|*[!0-9]*|0)
    echo "Invalid --interval: '$INTERVAL' (expected positive integer seconds)" >&2
    exit 64
    ;;
esac

if [ "$DRY_RUN" -eq 1 ]; then
  "$PY" -S compare_r4_1_vs_r4_0.py \
    --r4-0-root "$R4_0_ROOT" --r4-1-root "$ROOT" \
    --out-json "$OUT_JSON" --out-md "$OUT_MD" --dry-run
  exit $?
fi

mkdir -p "$COMP_DIR"
if ! mkdir "$LOCK" 2>/dev/null; then
  if [ -f "$LOCK/pid" ]; then
    lock_pid="$(tr -d '\r\n' < "$LOCK/pid" 2>/dev/null || true)"
    if [ -n "$lock_pid" ] && kill -0 "$lock_pid" 2>/dev/null; then
      echo "WAIT_COMPARE_LOCKED: active waiter pid=$lock_pid ($LOCK)" >&2
      exit 3
    fi
    echo "WAIT_COMPARE_LOCKED: stale lock pid='${lock_pid:-unknown}' removed" >&2
    rm -f "$LOCK/pid"
    rmdir "$LOCK" 2>/dev/null || { echo "WAIT_COMPARE_LOCKED: cannot clear $LOCK" >&2; exit 3; }
    if ! mkdir "$LOCK" 2>/dev/null; then
      echo "WAIT_COMPARE_LOCKED: concurrent acquisition of $LOCK" >&2
      exit 3
    fi
  else
    echo "WAIT_COMPARE_LOCKED: lock exists without pid ($LOCK); inspect/remove manually" >&2
    exit 3
  fi
fi
printf '%s\n' "$$" > "$LOCK/pid"
cleanup_lock() {
  rm -f "$LOCK/pid"
  rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup_lock EXIT INT TERM HUP

log() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LOG"
}

read_status_line() {
  if [ -f "$STATUS" ]; then
    head -n 1 "$STATUS" 2>/dev/null | tr -d '\r'
  fi
}

if [ "$WAIT" -eq 1 ]; then
  log "WAITER_START interval=${INTERVAL}s root=$ROOT"
  while true; do
    status_line="$(read_status_line || true)"
    case "$status_line" in
      PIPELINE_DONE*)
        log "WAITER_SEEN_DONE: $status_line"
        break
        ;;
      PIPELINE_FAILED*)
        log "WAITER_ABORT: $status_line"
        echo "PIPELINE_FAILED detected: $status_line" >&2
        exit 1
        ;;
    esac
    sleep "$INTERVAL"
  done
else
  status_line="$(read_status_line || true)"
  case "$status_line" in
    PIPELINE_DONE*) ;;
    *)
      echo "R4.1_NOT_DONE: status='${status_line:-missing}'; use --wait or run when PIPELINE_DONE." >&2
      exit 2
      ;;
  esac
fi

if [ -f "$PAIRED_JSON" ]; then
  PAIRED_ARGS=(--paired-bootstrap-json "$PAIRED_JSON")
fi
log "COMPARE_START paired=${PAIRED_ARGS[*]:-none}"
"$PY" -S compare_r4_1_vs_r4_0.py \
  --r4-0-root "$R4_0_ROOT" --r4-1-root "$ROOT" \
  --out-json "$OUT_JSON" --out-md "$OUT_MD" "${PAIRED_ARGS[@]}" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
log "COMPARE_END rc=$rc"
if [ "$rc" -ne 0 ]; then
  echo "R4_COMPARISON_FAILED rc=$rc (see $LOG)" >&2
fi
exit "$rc"
