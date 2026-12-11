#!/usr/bin/env bash
# shellcheck disable=SC2016 # the single-quoted $ text is written into scratch scripts or matched literally
# CORE-1470: proves the machine gate slot block at the top of script/gate.sh. The block is cut out of
# the real gate and run in a scratch copy whose gate body only logs that it started:
#   - it opens the gate, before any other step;
#   - gofmt runs before the slot, and a red gofmt stops the gate there;
#   - the body waits while another process holds the slot (core's script/gate-slot.py, in a private
#     BEAMFALL_GATE_SLOT_DIR), the wait names the holder and its queue position, and the body runs
#     once the holder is gone;
#   - BEAMFALL_GATE_SLOT_NOWAIT=1 exits 69 with GATE_SLOT_BUSY;
#   - a gate started under a slot holder does not queue again;
#   - named steps and self-test runs do not queue;
#   - without a core checkout the gate says so and runs without the slot.
# The slot cases need core's script; without a core checkout they print SKIP.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GATE="$ROOT/script/gate.sh"
CORE="${CORE_REPO:-${BEAMFALL_SERVER_REPO:-$ROOT/../beamfall}}"
SLOT="$CORE/script/gate-slot.py"
TMP="$(mktemp -d)"
holder=""
cleanup() {
  if [ -n "$holder" ]; then kill "$holder" 2>/dev/null || true; fi
  rm -rf "$TMP"
}
trap cleanup EXIT

export BEAMFALL_GATE_SLOT_DIR="$TMP/slot"
unset BEAMFALL_GATE_SLOT_HELD BEAMFALL_GATE_SLOT_NOWAIT BEAMFALL_GATE_BODY BEAMFALL_GATE_SELF_TEST CORE_REPO BEAMFALL_SERVER_REPO

fail() {
  echo "gate_slot_test: FAIL $*" >&2
  exit 1
}

start="$(grep -n -m1 '^# >>> machine gate slot' "$GATE" | cut -d: -f1)" || fail "script/gate.sh has no machine gate slot block"
end="$(grep -n -m1 '^# <<< machine gate slot' "$GATE" | cut -d: -f1)" || fail "script/gate.sh has no end to its machine gate slot block"
# Only the shebang, shell options, the cd to the repository root, comments and blank lines may run
# before the block.
while IFS= read -r line; do
  case "$line" in
    '' | '#'* | 'set -euo pipefail' | 'cd "$(dirname "$0")/.."') ;;
    *) fail "script/gate.sh runs '$line' before the machine gate slot block" ;;
  esac
done < <(head -n "$((start - 1))" "$GATE")

# The scratch gate: the real head and block, then a body that logs and exits.
mkdir -p "$TMP/repo/script" "$TMP/bin"
{
  head -n "$end" "$GATE"
  printf '%s\n' 'echo "body ${BEAMFALL_GATE_BODY:-} $*" >>"$GATE_TEST_LOG"'
} >"$TMP/repo/script/gate.sh"
printf '%s\n' '#!/usr/bin/env bash' 'echo slot-test >>"$GATE_TEST_LOG"' >"$TMP/repo/script/gate_slot_test.sh"
printf '%s\n' '#!/usr/bin/env bash' 'echo gofmt >>"$GATE_TEST_LOG"' 'printf "%s" "${GATE_TEST_GOFMT_OUT:-}"' >"$TMP/bin/gofmt"
chmod +x "$TMP/repo/script/gate.sh" "$TMP/repo/script/gate_slot_test.sh" "$TMP/bin/gofmt"
export PATH="$TMP/bin:$PATH"

gate() { # gate LOG [ARG ...]: the scratch gate, logging to LOG
  local log="$1"
  shift
  : >"$log"
  GATE_TEST_LOG="$log" "$TMP/repo/script/gate.sh" "$@"
}
log_is() { [ "$(tr '\n' '|' <"$1")" = "$2" ]; }
full='slot-test|gofmt|body  |'

wait_for() { # wait_for SECONDS COMMAND...: poll until COMMAND succeeds
  local deadline=$((SECONDS + $1))
  shift
  until "$@"; do
    [ "$SECONDS" -lt "$deadline" ] || return 1
    sleep 0.2
  done
}

# Without a core checkout: says so and runs, cheap checks first.
log="$TMP/nocore.log"
CORE_REPO="$TMP/no-core" gate "$log" >/dev/null 2>"$TMP/nocore.err" || fail "gate without core failed: $(cat "$TMP/nocore.err")"
grep -q 'running without the machine gate slot' "$TMP/nocore.err" || fail "gate without core did not say it runs without the slot"
log_is "$log" "$full" || fail "gate without core logged $(tr '\n' '|' <"$log")"

# A red gofmt stops the gate before the slot and the body.
log="$TMP/red.log"
if GATE_TEST_GOFMT_OUT=bad.go CORE_REPO="$CORE" BEAMFALL_GATE_SLOT_NOWAIT=1 gate "$log" >/dev/null 2>&1; then
  fail "gate passed with a red gofmt"
fi
log_is "$log" 'slot-test|gofmt|' || fail "a red gofmt must stop the gate (logged $(tr '\n' '|' <"$log"))"

# Named steps and self-test runs go straight to the body.
log="$TMP/step.log"
CORE_REPO="$TMP/no-core" gate "$log" race 2>/dev/null || fail "named step failed"
log_is "$log" 'body  race|' || fail "a named step must not take the slot (logged $(tr '\n' '|' <"$log"))"
log="$TMP/self.log"
BEAMFALL_GATE_SELF_TEST=1 CORE_REPO="$TMP/no-core" gate "$log" 2>/dev/null || fail "self-test run failed"
log_is "$log" 'body  |' || fail "a self-test run must not take the slot (logged $(tr '\n' '|' <"$log"))"

if [ ! -f "$SLOT" ]; then
  echo "gate_slot_test: SKIP slot cases: no core checkout at $CORE (set CORE_REPO)"
  echo "gate_slot_test: PASS"
  exit 0
fi
export CORE_REPO="$CORE"

held_by() { grep -q "^gate-slot: held by .* pid $1," <<<"$(python3 "$SLOT" --status 2>/dev/null)"; }
body_started() { grep -q '^body' "$1"; }

# A fixture holder takes the slot.
python3 "$SLOT" -- sleep 120 &
holder=$!
wait_for 20 held_by "$holder" || fail "fixture holder never took the slot"

# No-wait: exits 69 with GATE_SLOT_BUSY, after the cheap checks only.
log="$TMP/nowait.log"
status=0
BEAMFALL_GATE_SLOT_NOWAIT=1 gate "$log" >/dev/null 2>"$TMP/nowait.err" || status=$?
[ "$status" -eq 69 ] || fail "no-wait gate exited $status, not 69, while the slot was held: $(cat "$TMP/nowait.err")"
grep -q "GATE_SLOT_BUSY held by .* pid $holder," "$TMP/nowait.err" || fail "no-wait refusal did not name the holder"
log_is "$log" 'slot-test|gofmt|' || fail "no-wait gate logged $(tr '\n' '|' <"$log")"

# Waiting: the body does not start while the holder lives, then runs once.
log="$TMP/wait.log"
gate "$log" >/dev/null 2>"$TMP/wait.err" &
waiter=$!
waiting() { grep -q "waiting for the machine gate slot, queue position 1 of 1; held by .* pid $holder," "$TMP/wait.err"; }
wait_for 60 waiting || fail "waiting gate did not report the holder and its position: $(cat "$TMP/wait.err")"
sleep 1
if body_started "$log"; then fail "gate body started while the slot was held"; fi
kill "$holder"
wait "$holder" 2>/dev/null || true
holder=""
gone() { ! kill -0 "$1" 2>/dev/null; }
wait_for 60 gone "$waiter" || { kill "$waiter"; fail "waiting gate never finished after the holder ended (does it loop through the slot?)"; }
status=0
wait "$waiter" || status=$?
[ "$status" -eq 0 ] || fail "waiting gate exited $status after the holder ended: $(cat "$TMP/wait.err")"
log_is "$log" "$full" || fail "waiting gate logged $(tr '\n' '|' <"$log")"

# Re-entry: a gate under a slot holder runs without queueing behind itself.
log="$TMP/nested.log"
: >"$log"
GATE_TEST_LOG="$log" python3 "$SLOT" -- "$TMP/repo/script/gate.sh" >/dev/null 2>"$TMP/nested.err" &
nested=$!
wait_for 60 gone "$nested" || { kill "$nested"; fail "a gate under the slot holder never finished (queued behind itself, or loops through the slot)"; }
wait "$nested" || fail "nested gate failed: $(cat "$TMP/nested.err")"
grep -q 'already under the slot held by' "$TMP/nested.err" || fail "nested gate did not report re-entry"
log_is "$log" "$full" || fail "nested gate logged $(tr '\n' '|' <"$log")"

echo "gate_slot_test: PASS"
