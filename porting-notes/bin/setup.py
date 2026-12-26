#!/usr/bin/env python3
"""setup.py <package id> <build|review|rework> [--at COMMIT] [--dep ID=COMMIT ...] [--ext ID ...]

Run inside your own new worktree. Puts it on the integrated state (or on COMMIT), adds the work
of the packages you build on, and says where their authors' notes are.
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

S = "/tmp/claude-0/s/451962231063/scratchpad"
MAIN = "/home/user/rustynumpy"
PUBLISHED = "claude/affectionate-cannon-uylwrt"
RUNS = "/root/.claude/projects/-home-user-rustynumpy/*/subagents/workflows/*/journal.jsonl"

ap = argparse.ArgumentParser()
ap.add_argument("id")
ap.add_argument("role", choices=["build", "review", "rework"])
ap.add_argument("--at")
ap.add_argument("--base")  # of a colleague whose unfinished work you take over
ap.add_argument("--dep", action="append", default=[])
ap.add_argument("--ext", nargs="*", default=[])
a = ap.parse_args()


def git(*args, check=True):
    r = subprocess.run(["git", *args], text=True, capture_output=True)
    if check and r.returncode:
        sys.exit(f"git {' '.join(args)} failed:\n{r.stdout}{r.stderr}")
    return r


top = os.path.realpath(git("rev-parse", "--show-toplevel").stdout.strip())
if top in (MAIN, f"{S}/integ", f"{S}/skel") or f"{MAIN}/.claude/worktrees/" not in top + "/":
    sys.exit(f"{top} is not a worktree of your own: cd into the one this session started in")


def results():
    """label -> last result of all workflow runs"""
    out = {}
    for path in sorted(glob.glob(RUNS), key=os.path.getmtime):
        labels = {}
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("type") == "started":
                labels[r["agentId"]] = r.get("label", "")
            elif r.get("type") == "result" and isinstance(r.get("result"), dict):
                out[labels.get(r["agentId"], "").removesuffix(" (2nd try)")] = r["result"]
    return out


def note(pid, res):
    parts = [res.get(f"{k}:{pid}") for k in ("build", "review", "rework", "review2")]
    text = [f"# {pid}: notes of its authors\n"]
    for p in parts:
        if p and p.get("api"):
            text.append(p["api"] + "\n")
        if p and p.get("api_changes"):
            text.append("Changed later:\n" + p["api_changes"] + "\n")
        for k in ("missing", "remaining"):
            if p and p.get(k):
                text.append(f"Known gaps ({k}):\n" + "\n".join("- " + x for x in p[k]) + "\n")
    path = f"{S}/notes/{pid}.md"
    with open(path, "w") as f:
        f.write("\n".join(text))
    return path


# A file $S/taken/<id> holds the prefix of the worktrees of a workflow that lists this package but no longer has to do it,
# because another workflow does it earlier: its engineers and reviewers only hand the results on.
taken = f"{S}/taken/{a.id}"
if os.path.exists(taken) and os.path.basename(top).startswith(open(taken).read().strip()):
    deadline = time.time() + 540
    while not os.path.exists(f"{S}/merged/{a.id}"):
        if time.time() > deadline:
            sys.exit(f"Another engineer is working on {a.id} and has not finished. Run the same command again (timeout 600000 ms).")
        time.sleep(10)
    res = results()
    last = [r for r in (res.get(f"{k}:{a.id}") for k in ("review2", "review")) if r]
    commit = last[0]["commit"]
    if a.role == "review":
        report = {"worktree": top, "commit": commit, "verdict": "ready", "fixed": last[0]["fixed"], "remaining": last[0]["remaining"],
                  "tests_run": last[0]["tests_run"], "api_changes": last[0].get("api_changes", "")}
    else:
        report = {**(res.get(f"rework:{a.id}") or res[f"build:{a.id}"]), "worktree": top, "commit": commit}
    print(f"Package {a.id} has been implemented, reviewed and merged by another team while this task was waiting. There is nothing left to do:\n"
          "read nothing, change nothing, start no build. Report exactly this:\n" + json.dumps(report, indent=1))
    sys.exit(0)

# Work of other workflows: an engineer can start as soon as it is written, a reviewer when it is merged.
deadline = time.time() + 540
while True:
    res = results()
    missing, unmerged = [], []
    if a.role == "rework" and os.path.exists(f"{S}/after/{a.id}"):  # packages whose older states this one contains
        missing += [x for x in open(f"{S}/after/{a.id}").read().split() if not os.path.exists(f"{S}/merged/{x}")]
    for e in a.ext:
        if res.get(f"merge:{e}", {}).get("merged") is True or os.path.exists(f"{S}/merged/{e}"):
            continue
        last = [r for r in (res.get(f"{k}:{e}") for k in ("build", "review", "rework", "review2", "repair")) if r and r.get("commit")]
        if a.role == "build" and last:
            unmerged.append((e, last[-1]["commit"]))
        else:
            missing.append(e)
    if os.path.exists(f"{S}/needs/{a.id}"):  # more packages that have to be merged first
        missing += [x for x in open(f"{S}/needs/{a.id}").read().split() if not os.path.exists(f"{S}/merged/{x}")]
    if not os.path.exists(f"{S}/packages/{a.id}.md"):
        missing.append(f"the text {S}/packages/{a.id}.md")
    if not missing:
        break
    if time.time() > deadline:
        sys.exit(f"Still waiting for: {', '.join(missing)}. Run the same command again (timeout 600000 ms).")
    time.sleep(10)

if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
    sys.exit("The worktree has uncommitted changes: commit them, then run this again.")
state = f"{S}/state/{a.id}.{a.role}.{os.path.basename(top)}.json"
fresh = not os.path.exists(state)
if fresh:
    # $S/start/<id>: a commit that already joins the unmerged work this package builds on
    start = f"{S}/start/{a.id}"
    joined = open(start).read().strip() if a.role == "build" and os.path.exists(start) else None
    git("reset", "--hard", a.at or joined or "full")
    json.dump({"worktree": top, "branch": git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()}, open(state, "w"))
for name, commit in [("the integrated state", "full"), ("the published branch", PUBLISHED)] + [
    tuple(d.split("=", 1)) for d in a.dep
] + unmerged:
    r = git("merge", "--no-edit", commit, check=False)
    if r.returncode:
        sys.exit(
            f"Merging {name} ({commit}) stopped:\n{r.stdout}{r.stderr}\n"
            "Resolve the conflicts keeping both sides, commit, then run this command again."
        )


def third_party(source, target):
    """Start with compiled third-party crates: big files as hard links (nobody changes them in place)."""
    for path, _, files in os.walk(source):
        there = target + path[len(source):]
        os.makedirs(there, exist_ok=True)
        for name in files:
            a, b = f"{path}/{name}", f"{there}/{name}"
            if name.endswith((".rlib", ".rmeta", ".so")):
                os.link(a, b)
            else:
                shutil.copy2(a, b)


if os.path.isdir(f"{S}/tpl/target") and not os.path.exists(f"{top}/target"):
    try:
        third_party(f"{S}/tpl/target", f"{top}/target")
    except OSError as e:  # the template is being replaced: build everything yourself
        shutil.rmtree(f"{top}/target", ignore_errors=True)
info = json.load(open(state))
info.setdefault("base", a.base or git("rev-parse", "HEAD").stdout.strip())
json.dump(info, open(state, "w"))
print(f"Ready: {top}\nBase commit: {info['base']} (your work is `git diff {info['base'][:12]}`)")
notes = [note(d.split("=", 1)[0], res) for d in a.dep] + [note(e, res) for e in a.ext]
if notes:
    print("Read the notes of the packages you build on:\n  " + "\n  ".join(notes))
