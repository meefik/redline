#!/bin/sh
# Runs the engine's C tests (make check): the host tests in $BUILD/host, then each model's in $BUILD/engine-<code> (tests.list, written
# by `make -C src tests`), one at a time: the GPU tests must not share the device. With MODELS_DIR, a test that needs a model finds its
# folder there and `redline score` checks every folder that has a ref.red. T=<pattern> runs only the tests whose name contains it; M=<code> runs only that
# model's tests (and the host tests), not `redline score`.
# A test exits 0 (pass), 77 (skipped: no GPU or no model) or anything else (fail); its output is shown only when it fails.
BUILD=${1:?usage: tests/run.sh BUILD}
pass=0 fail=0 skip=0 failed=
TEST_TMP=$(mktemp -d) || exit 1
REDLINE=$BUILD/redline   # the CLI and server tests run the built executable
REDLINE_ENGINES=$BUILD/cli/engines.list   # its engines: "<code> <model id>" a line (made with it)
export TEST_TMP MODELS_DIR REDLINE REDLINE_ENGINES
trap 'rm -r -- "$TEST_TMP"' EXIT
: > "$TEST_TMP/times"

run() {   # name, then the command
  name=$1; shift
  case $name in *"$T"*) ;; *) return ;; esac
  t0=$(date +%s.%N)
  out=$("$@" 2>&1); rc=$?
  dt=$(awk "BEGIN { print $(date +%s.%N) - $t0 }")
  echo "$dt $name" >> "$TEST_TMP/times"
  case $rc in
    0) pass=$((pass + 1)); printf 'ok    %-40s %6.1f s\n' "$name" "$dt" ;;
    77) skip=$((skip + 1)); printf 'skip  %-40s %s\n' "$name" "$(echo "$out" | grep -m1 'skipped:' | sed 's/^ *skipped: //')" ;;
    *) fail=$((fail + 1)); failed="$failed $name"; printf 'FAIL  %-40s %6.1f s (exit %d)\n%s\n' "$name" "$dt" "$rc" "$out" ;;
  esac
}

for t in $(cat "$BUILD/host/tests.list"); do run "host/$t" "$BUILD/host/$t"; done
for d in "$BUILD"/engine-*; do
  [ -f "$d/tests.list" ] || continue
  m=${d##*/engine-}
  [ -z "$M" ] || [ "$M" = "$m" ] || continue
  for t in $(cat "$d/tests.list"); do run "$m/$t" "$d/$t"; done
done
if [ -n "$MODELS_DIR" ] && [ -z "$M" ]; then
  for r in "$MODELS_DIR"/*/ref.red; do
    n=$(basename "$(dirname "$r")")
    [ -f "$r" ] && run "score/$n" "$BUILD/redline" score --models "$MODELS_DIR" "$n"
  done
fi
echo "slowest:"; sort -rn "$TEST_TMP/times" | head -5 | awk '{ printf "  %6.1f s  %s\n", $1, $2 }'
echo "$pass passed, $fail failed, $skip skipped${failed:+ (failed:$failed)}"
[ "$fail" -eq 0 ]
