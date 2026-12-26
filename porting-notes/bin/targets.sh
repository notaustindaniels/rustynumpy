#!/bin/bash
# targets.sh [dir]: does the workspace in dir (default: $S/integ) compile for ARM Linux, Windows and macOS? Prints warnings and errors.
S=/tmp/claude-0/s/451962231063/scratchpad; cd "${1:-$S/integ}" || exit 1
for t in aarch64-unknown-linux-gnu x86_64-pc-windows-msvc aarch64-apple-darwin; do
  $S/bin/cargo check --workspace --exclude rustynumpy-python --target $t --message-format short > $S/tmp/target-$t.log 2>&1; echo "$t: exit $?"
done
grep -hE "error|warning" $S/tmp/target-*.log | sort | uniq -c | sort -rn | head -40
