#!/bin/bash
# regen.sh: run every generator of golden data in $S/regen with the official NumPy and compare the files with the committed ones.
S=/tmp/claude-0/s/451962231063/scratchpad; cd $S/regen || exit 1
echo 19 > /proc/self/autogroup; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=
unset NPY_DISABLE_CPU_FEATURES; export NUMPY_SOURCE=/tmp/claude-0/s/451962231063/scratchpad/ref/numpy-2.5.3/numpy
log=$S/tmp/regen.log; : > $log
for g in tools/golden/gen_*.py; do
  t=$SECONDS; nice -n 19 timeout 900 $S/pyenv/bin/python -W ignore $g > $S/tmp/regen.out 2>&1; e=$?
  changed=$(git diff --name-only -- crates | wc -l)
  bad=
  for f in $(git diff --name-only -- crates) $(git ls-files --others --exclude-standard crates); do
    if [ "${f%.gz}" != "$f" ] && git cat-file -e HEAD:$f 2>/dev/null && cmp -s <(git show HEAD:$f | zcat) <(zcat $f); then git checkout -q -- $f; continue; fi
    n=$(diff <(git show HEAD:$f 2>/dev/null | (zcat 2>/dev/null || cat)) <(zcat $f 2>/dev/null || cat $f) | grep -c '^[<>]')
    bad="$bad $f($n)"; mkdir -p $S/tmp/regen-diff; cp $f $S/tmp/regen-diff/$(basename $f); git checkout -q -- $f 2>/dev/null || rm -f $f
  done
  printf '%s exit %s, %s s, changed:%s\n' "$(basename $g)" $e $((SECONDS-t)) "${bad:- nothing}" >> $log
  [ $e = 0 ] || tail -n 3 $S/tmp/regen.out >> $log
done
echo finished >> $log
grep -v "exit 0.*changed: nothing" $log
