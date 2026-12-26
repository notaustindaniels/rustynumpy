#!/bin/bash
# janitor.sh SECONDS: keeps the disk from filling up while nobody is watching. When less than $MIN MB are free it deletes
# caches for incremental builds (target/<profile>/incremental), those that have not been used for the longest time first,
# until $ENOUGH MB are free. cargo makes them again. It takes cargo's own locks first, so it never disturbs a running
# build, and it touches nothing else. Log: $S/janitor.log
S=${JANITOR_HOME:-/tmp/claude-0/s/451962231063/scratchpad} R=/home/user/rustynumpy
MIN=${MIN:-6000} ENOUGH=${ENOUGH:-9000} EVERY=${EVERY:-30}
[ -n "$PLACES" ] && places=($PLACES) || places=($R/.claude/worktrees/*/target $S/integ/target $R/target)
free() { df --output=avail -m "$S" | tail -1 | tr -d ' '; }
last_use() { stat -c %Y "$1"/* "$1" 2>/dev/null | sort -n | tail -1; }
clean() { # one cache, if nobody is building there
  local p=${1%/incremental}
  (
    for n in 7:.cargo-lock 8:.cargo-build-lock 9:.cargo-artifact-lock; do
      f=$p/${n#*:}; [ -e "$f" ] || continue
      eval "exec ${n%%:*}<\"\$f\""; flock -n "${n%%:*}" || exit 1
    done
    rm -rf -- "$1"
  )
}
end=$((SECONDS + $1))
while [ $SECONDS -lt $end ]; do
  if [ "$(free)" -lt "$MIN" ]; then
    [ -n "$PLACES" ] || places=($R/.claude/worktrees/*/target $S/integ/target $R/target)
    while read -r _ d; do
      [ "$(free)" -ge "$ENOUGH" ] && break
      if clean "$d"; then echo "$(date -u +%H:%M:%S) deleted $d, free now: $(free) MB"; else echo "$(date -u +%H:%M:%S) in use: $d"; fi >> "$S/janitor.log"
    done < <(for p in "${places[@]}"; do for d in "$p"/*/incremental; do [ -d "$d" ] && echo "$(last_use "$d") $d"; done; done | sort -n)
  fi
  sleep "$EVERY"
done
