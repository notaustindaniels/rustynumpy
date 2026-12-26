#!/bin/bash
# Checks the workspace in $S/skel with a new toolchain and leaves a new template of third-party crates in $S/tpl/new.
S=/tmp/claude-0/s/451962231063/scratchpad
export RUSTUP_TOOLCHAIN=$1 CARGO_INCREMENTAL=0
new=$S/tpl/new; rm -rf $new; mkdir -p $new $S/tmp/tc; cd $S/skel || exit 1
export CARGO_TARGET_DIR=$new
C=$S/bin/cargo; L=$S/tmp/tc
t0=$(date +%s)
(
  $C clippy --workspace --all-targets --message-format short > $L/clippy.log 2>&1; echo "clippy exit $?" >> $L/summary
  $C check --workspace --all-targets --message-format short > $L/check.log 2>&1; echo "check exit $?" >> $L/summary
  $C test --workspace --no-fail-fast > $L/test-debug.log 2>&1; echo "debug tests exit $?" >> $L/summary
) &
(
  $C test --workspace --no-fail-fast --profile fastrel > $L/test-fastrel.log 2>&1; echo "optimised tests exit $?" >> $L/summary
  $C test --workspace --no-run --release > $L/release.log 2>&1; echo "release build exit $?" >> $L/summary
) &
wait
echo "done after $(( $(date +%s) - t0 )) s" >> $L/summary
