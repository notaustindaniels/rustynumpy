#!/bin/bash
# check_integ.sh <crate>...: everything that has to pass before a merge in $S/integ is published: formatting, build of the whole
# workspace, clippy and tests of the named crates, and the Python tests. Independent parts run at the same time. Logs in $S/tmp/integ.
S=/tmp/claude-0/s/451962231063/scratchpad; L=$S/tmp/integ; cd $S/integ || exit 1
crates=(); for c in "$@"; do crates+=(-p "rustynumpy-$c"); done; [ $# = 0 ] && crates=(-p rustynumpy-core -p rustynumpy-testkit)
$S/bin/cargo fmt --all --check > $L/fmt.log 2>&1; echo "fmt $?" > $L/result
( $S/bin/cargo check --workspace --all-targets --message-format short > $L/check.log 2>&1; echo "check $?" >> $L/result
  $S/bin/cargo clippy "${crates[@]}" -p rustynumpy-python --all-targets --message-format short > $L/clippy.log 2>&1; echo "clippy $?" >> $L/result ) &
( $S/bin/cargo test --no-fail-fast "${crates[@]}" > $L/test.log 2>&1; echo "tests $?" >> $L/result ) &
( $S/bin/cargo build -p rustynumpy-python > $L/py-build.log 2>&1; echo "python build $?" >> $L/result
  $S/pyenv/bin/python tools/python/assemble.py --lib target/debug/lib_rustynumpy.so > /dev/null
  $S/pyenv/bin/python -m pytest -q -n 2 -p no:cacheprovider crates/python/tests > $L/py-test.log 2>&1; echo "python tests $?" >> $L/result ) &
wait
cat $L/result; grep -hE "warning|error" $L/check.log $L/clippy.log | head
grep -E "^test result" $L/test.log | awk '{p+=$4; f+=$6; i+=$8} END{print p" passed, "f" failed, "i" ignored"}'
grep -E "FAILED|panicked" $L/test.log | head -20; tail -n 12 $L/py-test.log | grep -E "^FAILED|^ERROR|passed|failed" | cut -c1-200
