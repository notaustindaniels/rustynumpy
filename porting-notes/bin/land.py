#!/usr/bin/env python3
"""land.py <package id>...

Publish what was merged and tested in $S/integ (branch `full`): the published branch gets one tidy
commit per merge, with the same message. Then remove the worktrees of these packages and drop the
integration lock.
Exit codes: 0 done, 2 integ not clean, 3 main tree busy, 4 the published branch has moved, 5 push failed.
"""
import fcntl, glob, json, os, re, shutil, subprocess, sys, time

S = "/tmp/claude-0/s/451962231063/scratchpad"
MAIN = "/home/user/rustynumpy"
PUBLISHED = "claude/affectionate-cannon-uylwrt"
INTEG = f"{S}/integ"


def run(*args, cwd=INTEG, stdin=None, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, input=stdin, text=True, capture_output=True)
    if check and r.returncode:
        stop(1, f"git {' '.join(args)} failed:\n{r.stdout}{r.stderr}")
    return r


def git(*args, **kw):
    return run(*args, **kw).stdout.strip()


def stop(code, text):
    print(text)
    sys.exit(code)


def is_ancestor(a, b):
    return run("merge-base", "--is-ancestor", a, b, check=False).returncode == 0


def save_leftovers(worktree, pid):
    """Uncommitted files of a worktree become a commit under refs/porting/leftover, so that removing it loses nothing."""
    if not os.path.isdir(worktree) or not run("status", "--porcelain", cwd=worktree, check=False).stdout.strip():
        return
    env = {**os.environ, "GIT_INDEX_FILE": f"{S}/tmp/leftover-{os.getpid()}.index"}
    def step(*args):
        r = subprocess.run(["git", *args], cwd=worktree, env=env, text=True, capture_output=True)
        return r.stdout.strip() if r.returncode == 0 else None
    step("read-tree", "HEAD")
    step("add", "-A")
    tree = step("write-tree")
    commit = tree and step("commit-tree", tree, "-p", "HEAD", "-m", f"Uncommitted files of {os.path.basename(worktree)} when {pid} landed")
    if commit:
        run("update-ref", f"refs/porting/leftover/{pid}-{os.path.basename(worktree)}", commit, cwd=MAIN, check=False)
        print(f"uncommitted files of {worktree} are kept in refs/porting/leftover/{pid}-{os.path.basename(worktree)}")
    else:
        print(f"could not save the uncommitted files of {worktree}")
    if os.path.exists(env["GIT_INDEX_FILE"]):
        os.remove(env["GIT_INDEX_FILE"])


def main(ids):
    if git("status", "--porcelain"):
        stop(2, f"{INTEG} has uncommitted changes")
    if git("branch", "--show-current") != "full":
        stop(2, f"{INTEG} is not on branch full")
    lock = open(f"{S}/publish.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    for i in range(100):
        if not git("status", "--porcelain", cwd=MAIN):
            break
        if i == 0:
            print(f"waiting for another merge in {MAIN}", flush=True)
        time.sleep(5)
    else:
        stop(3, f"{MAIN} has uncommitted changes: another merge is going on. Try again later.")
    if git("branch", "--show-current", cwd=MAIN) != PUBLISHED:
        stop(3, f"{MAIN} is not on {PUBLISHED}")
    tip = git("rev-parse", PUBLISHED)
    head = git("rev-parse", "HEAD")
    if not is_ancestor(tip, head):
        # Changes of documents and of tools that no crate uses need no new check.
        moved = git("diff", "--name-only", git("merge-base", tip, head), tip).splitlines()
        if all(re.match(r"(docs|tools/acceptance|tools/bench|tools/fuzz)/|^(tools/python/wheel|crates/python/tests/test_wheel)\.py$|[^/]+\.md$", path) for path in moved):
            if run("merge", "-q", "--no-edit", PUBLISHED, check=False).returncode:
                run("merge", "--abort", check=False)
            head = git("rev-parse", "HEAD")
    if not is_ancestor(tip, head):
        stop(4, f"The published branch has moved: `git merge --no-edit {PUBLISHED}` in {INTEG}, check that everything still builds, then run this again.")

    # What came from the published branch by a fast-forward is not new work.
    commits = git("rev-list", "--first-parent", "--reverse", "HEAD", "^refs/integ/landed", f"^{tip}").split()
    work = [c for c in commits if not git("log", "-1", "--format=%s", c).startswith(("Merge ", "Sync with "))]
    if not work and git("rev-parse", "HEAD^{tree}") != git("rev-parse", f"{tip}^{{tree}}"):
        stop(2, "The changes in this branch have no commit with a message of its own (subjects starting with 'Merge' do not count)")
    prev, pending = tip, []
    for c in work:
        pending.append(git("log", "-1", "--format=%B", c))
        if c == work[-1]:
            tree = git("rev-parse", "HEAD^{tree}")
        elif is_ancestor(tip, c):
            tree = git("rev-parse", f"{c}^{{tree}}")
        else:  # the published branch moved after this merge
            r = run("merge-tree", "--write-tree", tip, c, check=False)
            if r.returncode:
                continue  # conflicts were resolved later: becomes part of the next commit
            tree = r.stdout.split()[0]
        if tree == git("rev-parse", f"{prev}^{{tree}}"):
            pending = []  # changes nothing
            continue
        prev = git("commit-tree", tree, "-p", prev, stdin="\n\n".join(pending) + "\n")
        pending = []
    if prev != tip:
        r = run("merge", "-q", "--ff-only", prev, cwd=MAIN, check=False)
        if r.returncode:
            stop(3, f"cannot fast-forward {MAIN}:\n{r.stderr}")
        git("merge", "-q", "-s", "ours", "-m", "Sync with the published branch", prev)
    git("update-ref", "refs/integ/landed", "HEAD")

    for pid in ids:
        open(f"{S}/merged/{pid}", "w").close()
        for path in glob.glob(f"{S}/state/{pid}.*.json"):
            info = json.load(open(path))
            if info["worktree"].startswith(f"{MAIN}/.claude/worktrees/"):
                save_leftovers(info["worktree"], pid)
                run("worktree", "remove", "--force", info["worktree"], cwd=MAIN, check=False)
                if info["branch"] not in ("HEAD", "full", PUBLISHED):
                    run("branch", "-q", "-D", info["branch"], cwd=MAIN, check=False)
            os.remove(path)

    shutil.rmtree(f"{S}/integ.lock", ignore_errors=True)
    for wait in (2, 4, 8, 16, 0):
        r = run("push", "-q", "-u", "origin", PUBLISHED, cwd=MAIN, check=False)
        if r.returncode == 0:
            stop(0, f"published:\n{git('log', '--oneline', f'{tip}..{PUBLISHED}')}")
        time.sleep(wait)
    stop(5, f"landed locally, but the push failed: run `git -C {MAIN} push -u origin {PUBLISHED}` again later\n{r.stderr}")


main(sys.argv[1:])
