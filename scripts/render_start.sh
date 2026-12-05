#!/usr/bin/env bash
# Start command for the hosted demo (render.yaml): the dashboard, plus a pipeline
# that produces runs for it while people watch. Both live in one container
# because the dashboard reads runs/ from local disk.
#
# Each run is the real simulator writing its shared event log, with
# obs.from_teamlog --follow turning it into the run log the dashboard tails.
# Everything either process prints also goes to runs/<run id>.log, which is
# where the dashboard's debug view (?debug=1) reads a traceback from.
#
#   LIVE_POLICY       mock (default: no key, no cost) or openrouter (needs OPENROUTER_API_KEY)
#   LIVE_MAX_ACTIONS  actions per run (default 600 for mock, 150 for openrouter). A mock run of 150
#                     actions is about 30 payments with no fraud, no hold and no dispute in them,
#                     which leaves the risk and dispute pages empty; 600 reaches all three.
#   LIVE_MAX_RUNS     runs per container start (default 3). The cap is what bounds
#                     model spend on a public URL; a restart begins a new batch.
#   LIVE_PAUSE_S      seconds between runs (default 60)
#   LIVE_SEED         seed of the first run (default 7); each later run adds one
#   LIVE_SIM_ARGS     extra simulator flags, e.g. "--compromises-per-day 3"
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1  # a traceback reaches runs/<run id>.log when it happens, not when the process exits

POLICY="${LIVE_POLICY:-mock}"
if [ "$POLICY" = mock ]; then MAX_ACTIONS="${LIVE_MAX_ACTIONS:-600}"; else MAX_ACTIONS="${LIVE_MAX_ACTIONS:-150}"; fi
MAX_RUNS="${LIVE_MAX_RUNS:-3}"
PAUSE_S="${LIVE_PAUSE_S:-60}"
SEED="${LIVE_SEED:-7}"

if [ "$POLICY" = openrouter ] && [ -z "${OPENROUTER_API_KEY:-}${OPENAI_API_KEY:-}" ]; then
  echo "LIVE_POLICY=openrouter needs OPENROUTER_API_KEY in the service's environment" >&2
  exit 1
fi
mkdir -p runs

pipeline() {
  local i id follower status
  for i in $(seq 1 "$MAX_RUNS"); do
    id="town-$(date -u +%Y%m%d-%H%M%S)"
    {
      python -m obs.from_teamlog "runs/$id" --follow &
      follower=$!
      status=0
      # shellcheck disable=SC2086  # LIVE_SIM_ARGS is a list of flags
      python -m agentcircuit.simulator --policy "$POLICY" --max-actions "$MAX_ACTIONS" \
        --seed "$((SEED + i - 1))" --run-id "$id" --quiet ${LIVE_SIM_ARGS:-} || status=$?
      [ "$status" -eq 0 ] || echo "run $id stopped early: the simulator exited with status $status"
    } > >(tee -a "runs/$id.log") 2>&1
    # The follower exits by itself once it has read the run summary. A run that
    # died before writing one is closed with a snapshot export of what it logged.
    for _ in $(seq 1 20); do kill -0 "$follower" 2>/dev/null || break; sleep 1; done
    if kill -0 "$follower" 2>/dev/null; then
      kill "$follower"; wait "$follower" 2>/dev/null || true
      if [ -s "runs/$id/events.jsonl" ]; then python -m obs.from_teamlog "runs/$id"; else rm -f "runs/$id.obs.jsonl"; fi
    fi
    [ "$i" -lt "$MAX_RUNS" ] && sleep "$PAUSE_S"
  done
  echo "pipeline: $MAX_RUNS runs done; restart the service for another batch"
}
pipeline &

# Let the first run log appear, so the first visitor lands on a run rather than on "no run logs".
for _ in $(seq 1 30); do compgen -G "runs/*.jsonl" >/dev/null && break; sleep 1; done

exec streamlit run dashboard.py --server.address 0.0.0.0 --server.port "${PORT:-10000}"
