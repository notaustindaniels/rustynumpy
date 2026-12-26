#!/bin/bash
# Builds the third-party crates once for every profile, so that new worktrees can start with them (see setup.py).
S=/tmp/claude-0/s/451962231063/scratchpad
new=$S/tpl/new; rm -rf $new; mkdir -p $new
cd $S/skel || exit 1
export CARGO_TARGET_DIR=$new CARGO_INCREMENTAL=0
t0=$(date +%s)
C=$S/bin/cargo
$C check -q --workspace --all-targets 2>&1 | tail -3
$C test -q --workspace --no-run 2>&1 | tail -3
$C test -q --workspace --no-run --profile fastrel 2>&1 | tail -3
$C test -q --workspace --no-run --release 2>&1 | tail -3
# Keep third-party crates only.
find $new -depth \( -name '*rustynumpy*' -o -name incremental -o -name examples \) -exec rm -rf {} +
find $new -maxdepth 2 -type f ! -name .rustc_info.json ! -name CACHEDIR.TAG ! -name '.cargo*' -delete
# Tests and benches of the workspace have names without the crate's name.
find $new -path '*/deps/*' -type f -perm -u+x ! -name '*.so' -delete
rm -rf $S/tpl/old; [ -e $S/tpl/target ] && mv $S/tpl/target $S/tpl/old; mv $new $S/tpl/target; rm -rf $S/tpl/old
echo "template ready after $(( $(date +%s) - t0 )) s: $(du -sh $S/tpl/target | cut -f1)"
