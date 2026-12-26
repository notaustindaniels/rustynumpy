#!/bin/bash
# integ_lock.sh take <id+id...> | drop <id+id...>: only one integrator at a time works in $S/integ. land.py drops the lock when it is done.
# A file $S/after/<id>.note is printed. A file $S/after/<id> names packages whose work <id> contains and that have to be merged before it.
S=/tmp/claude-0/s/451962231063/scratchpad
L=$S/integ.lock
notes() {
  echo "HINTS: cargo commands in $S/integ get the whole computer now (four jobs, priority), so merges are quick."
  echo "  * \`$S/bin/check_integ.sh <crate>...\` (names without rustynumpy-, e.g. core lib python) runs everything step 4 asks for at the same time, the Python tests included; logs in $S/tmp/integ."
  echo "  * Real NumPy is $S/pyenv/bin/python (the computer's own \`python\` has a modified NumPy and gives false failures)."
  echo "  * For packages of the Python extension that are needed for \`import numpy\`: try the import with build/python; if it works, run \`$S/bin/accept <NumPy test files of the package>\` and compare with the numbers the reviewer reports."
  echo "  * Keep it short: the packages were reviewed; you only check what the merge can break. Others wait for you."
  for id in ${1//+/ }; do
    [ -f "$S/after/$id.note" ] && echo "NOTE from the coordinator about $id: $(cat "$S/after/$id.note")"
    [ -f "$S/after/$id" ] || continue
    open=
    for x in $(cat "$S/after/$id"); do
      [ -e "$S/merged/$x" ] || [[ "+$1+" == *"+$x+"* ]] || open="$open $x"
    done
    if [ -n "$open" ]; then
      echo "NOTE from the coordinator: $id comes too early. Its branch contains older states of$open, which are still in review. Leave $id out this time and"
      echo "  report it under \"failed\" with the reason: \"too early: merge it after$open\". This needs no further investigation."
    else
      echo "NOTE from the coordinator: everything that has to come before $id is merged or in your list (merge $id last). Its branch may contain older states of other packages: for files"
      echo "  that $id does not own keep the version of \`full\`, except for the edits its report names. F-ufunc and F-resolve contain each other's work; that is fine."
    fi
  done
}
case $1 in
take) for i in $(seq 108); do
        mkdir $L 2>/dev/null && { echo "$2" > $L/who; echo "you have the integration worktree"; notes "$2"; exit 0; }
        [ "$(cat $L/who 2>/dev/null)" = "$2" ] && { echo "you have the integration worktree"; notes "$2"; exit 0; }
        [ $i = 1 ] && echo "waiting for: $(cat $L/who 2>/dev/null)"; sleep 5
      done; echo "still taken by $(cat $L/who): run the same command again"; exit 1;;
drop) [ "$(cat $L/who 2>/dev/null)" = "$2" ] && rm -rf $L; echo "dropped";;
*) echo "usage: take|drop <who>"; exit 2;;
esac
