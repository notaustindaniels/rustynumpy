#!/bin/bash
# Publish my own small commits made in $S/skel: put them on top of the published branch first.
S=/tmp/claude-0/s/451962231063/scratchpad B=claude/affectionate-cannon-uylwrt
cd $S/skel || exit 1
for i in 1 2 3; do
  git rebase -q $B || { git rebase --abort; echo "conflict: rebase by hand"; exit 1; }
  $S/bin/publish.sh HEAD 2>&1 | grep -v "^hint" ; [ "${PIPESTATUS[0]}" = 0 ] && exit 0
done
exit 1
