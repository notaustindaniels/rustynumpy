#!/bin/bash
# publish.sh <commit>: move the integration branch forward to <commit> and push it.
# Exit codes: 0 done, 3 main tree busy, 4 not a descendant of the branch, 5 push failed.
S=/tmp/claude-0/s/451962231063/scratchpad R=/home/user/rustynumpy B=claude/affectionate-cannon-uylwrt
c=$(git rev-parse --verify "$1^{commit}") || exit 1
exec 8>"$S/publish.lock"; flock 8
for i in $(seq 100); do [ -z "$(git -C $R status --porcelain)" ] && break; [ $i = 1 ] && echo "waiting for another merge in $R"; sleep 5; done
[ -n "$(git -C $R status --porcelain)" ] && { echo "$R has uncommitted changes: another merge is going on. Try again later."; exit 3; }
[ "$(git -C $R branch --show-current)" = $B ] || { echo "$R is not on $B"; exit 3; }
git -C $R merge -q --ff-only "$c" || { echo "$c does not contain the current $B: merge that branch into it, check again, then publish"; exit 4; }
# Keep the integration branch in step unless an integrator is at work there.
if [ ! -e $S/integ.lock ] && [ -z "$(git -C $S/integ status --porcelain)" ] && [ "$(git -C $S/integ rev-parse HEAD)" = "$(git -C $S/integ rev-parse refs/integ/landed)" ]; then
  git -C $S/integ merge -q --no-edit $B && git -C $S/integ update-ref refs/integ/landed HEAD
fi
for w in 2 4 8 16 0; do git -C $R push -q -u origin $B 2>&1 && { echo "published $(git -C $R log --oneline -1)"; exit 0; }; sleep $w; done
echo "merged locally, but the push failed"; exit 5
