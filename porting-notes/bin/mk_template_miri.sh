#!/bin/bash
# Adds the third-party crates compiled for Miri to the template (as `--target-dir target/miri` puts them).
S=/tmp/claude-0/s/451962231063/scratchpad
new=$S/tpl/newmiri; rm -rf $new; mkdir -p $new
cd $S/skel || exit 1
export CARGO_INCREMENTAL=0
$S/bin/cargo +nightly miri test --target-dir $new -p rustynumpy-core -p rustynumpy-math -p rustynumpy-fft -p rustynumpy-linalg -p rustynumpy-random -p rustynumpy-testkit --no-run 2>&1 | tail -3
find $new -depth \( -name '*rustynumpy*' -o -name incremental -o -name examples \) -exec rm -rf {} +
find $new -path '*/deps/*' -type f -perm -u+x ! -name '*.so' -delete
rm -rf $S/tpl/target/miri; mv $new $S/tpl/target/miri
echo "miri part ready: $(du -sh $S/tpl/target/miri | cut -f1)"; find $S/tpl/target/miri -maxdepth 5 | head -20
