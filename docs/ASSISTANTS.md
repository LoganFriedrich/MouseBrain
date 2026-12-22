# For an AI assistant starting cold in this repository

You have none of the memory of whoever worked here before. This page is what
you need before touching anything. It is written for any assistant, whatever
its vendor, and for a person who wants the same briefing.

To begin: open the assistant in a
clone, signed in with the lab's own account (no API key is needed), and begin
with "Read docs/ASSISTANTS.md first, then ...".

## Read first, in this order

1. This page, to the end.
2. [MAINTAINING.md](MAINTAINING.md): what the tool is, where it runs, the
   rules (section 8), how to change it (section 9), what is unfinished
   (section 10), the settings (section 12).
3. [OPERATIONS.md](OPERATIONS.md): health check and fault-finding.
4. The document for the part you were asked about; [README.md](README.md)
   lists them all with one line each. For the 3D steps that is
   [pipeline/README.md](pipeline/README.md) (long: use its contents list).
5. Your lab's own notes, if you were given any: paths, machine names, who
   decides what, and where open work is tracked are deliberately NOT in this
   repository (MAINTAINING.md, section 12). If you were given none, ask for
   them before acting on a real installation; until then find the facts with
   `mousebrain --paths` and the commands in MAINTAINING.md, section 2.

Before you state how something works, read the code or the document for it.
Do not answer from what seems likely.

## Where you are

- A git clone has a `.git` folder. That is where changes are made.
- A runtime copy has none. It is what a processing machine runs. Never edit
  it, never copy it back over a clone, never `git init` it.
- The data folder (`<CONNECTOME_ROOT>/Tissue/MouseBrain_Pipeline`) is not
  code. Never put a script or a note there.

`python -c "import mousebrain; print(mousebrain.__file__)"` tells you which
copy the active environment runs. It is often NOT the clone you are standing
in.

## Rules you must keep

These hold whatever you are asked, unless the person responsible for the lab
says otherwise for that one case.

1. **Registration approval is a person's.** An assistant does not approve or
   reject, and does not write, copy, edit or remove the files
   `.registration_approved` and `.registration_rejected`. Prepare the pictures
   and hand over (OPERATIONS.md, "Preparing a registration for approval").
2. **Settling a method is a person's.** An assistant does not mark a run
   Paradigm Best and does not change the approved-method file.
3. **Raw data stays.** No deleting of `.ims`, `.nd2`, ROI files, `_archive`
   folders, set-aside manifests, the tracker or its backups. Atlas files are
   not modified.
4. **The tracker is not bypassed or removed.** `calibration_runs.csv`,
   `region_counts.csv` and the registry manifests are written only through the
   tool's own code.
5. **Your own tests, checks and trials do not touch the real data folder.**
   Point `CONNECTOME_ROOT` and `MOUSEBRAIN_REGISTRY_ROOT` at a scratch folder.
   The test suite's guard does this for the tests
   ([pipeline/TEST_GUARD.md](pipeline/TEST_GUARD.md)); a one-off script of
   yours has no guard.
6. **A data-changing command is not a step of an investigation.** Say what it
   would do; run it when asked. If a command you started was interrupted or
   refused, look at once for what it already did.
7. **The lab stays out of the repository.** No real paths, share names,
   machine names, people's names, animal strains, suppliers or collaborators
   in code, documents, tests or commit messages. Use placeholders (`<root>`,
   `PROJECT_A`). The tool holds the way for a lab to declare a fact, not the
   fact.
8. **Credentials are not written into any file.**
9. **Printed output is ASCII only.**
10. **Say "labelled nuclei" and "calibration run"** where those are what is
    meant (MAINTAINING.md, section 8, "What the results mean").

## What you may do without asking

- Read anything in the repository and in the data folder. (Reading large
  images over a network share is slow; read metadata and small files first.)
- Run `mousebrain --check`, `--paths`, `--version`; any script's `--help`,
  `--status`, `--inspect` or `--dry-run`; `mousebrain-registry ... --stale
  --summary`; `util_approve_registration.py --status` and `--view`.
- Run the test suite.
- Draw QC and comparison pictures into a scratch folder.
- Create a branch (or a worktree) in a clone, commit to it, push it.
- Correct a document that is wrong, on a branch.

## What needs the lab's say first

- Approving or rejecting a registration; settling a method; changing the
  approved-method file. (Always a person; you only prepare.)
- Starting anything that takes hours of a shared machine or registers,
  detects, classifies or counts a real brain. Running production steps is
  normal work, but someone must have asked for that brain.
- `--force`, `--reprocess`, `--all-brains`, or anything that archives an
  existing result.
- Deleting or moving anything in the data folder, including lock files and
  `.registration_running`.
- A hand repair of the tracker, a status file or a manifest.
- Merging to `master`, when the change alters what a step computes or
  records and nobody agreed to that change.
- Deploying to a machine other people use, and going back.
- Removing a file from the repository; changing dependencies or pins.
- Anything on another tool's scheduled jobs or database.

## How to run the tests

From the clone or worktree you are editing, in the activated environment:

```
set PYTHONPATH=<this clone>\src                              (PowerShell: $Env:PYTHONPATH = "<this clone>\src")
python -c "import mousebrain; print(mousebrain.__file__)"   # must name this clone
python -m pytest tests
```

Without the first line, an environment installed from a runtime copy tests
that copy and your change is never exercised. The suite needs no cache and
writes nothing into the real data folder; a test that tries fails with a
message naming the folder. Run the tests as their own command and read the
exit code; do not pipe the run into another command and then act on that
command's success.

Test files are named as the behaviour they prove. A change in behaviour
brings a test of that kind and the matching change to the document that
describes the behaviour, in the same commit.

## How changes are reviewed, merged and deployed

1. At the start, look at the state: `git status`, `git branch -vv`,
   `git log --oneline master..HEAD`, and
   `git branch -r --no-merged origin/master`. Say what unmerged work you
   found before adding to it. If someone else may be using the same clone,
   do not switch its branch: make a worktree
   (`git worktree add <folder> -b <branch> master`) and work there.
2. No commits straight to `master`. Branch as `fix/...`, `feature/...` or
   `docs/...` with a name that says what it is. One change per commit.
3. Commit messages say what changed, in plain words. No attribution or
   "generated with" lines. If the clone has hooks and one refuses the commit,
   fix what it names; do not pass `--no-verify`. No forced push.
4. Push the branch. There is no pull-request ceremony: review is the tests
   passing plus the person who asked for the work confirming it. Then merge to
   `master`, delete the branch, and only then start the next piece of work.
   Do not stack a new branch on unmerged work.
5. Deployment is separate and by hand (MAINTAINING.md, section 4). A merge
   changes nothing on a machine that runs a runtime copy until someone
   deploys, and nothing in an open window until it is reopened. Say so when
   you report a fix as done.

## Where open work is tracked

Not in this repository. The lab keeps its own list of open defects and
decisions; ask where it is. MAINTAINING.md, section 10, lists what was known
when it was written and how to list unmerged branches. When you find a defect
you are not fixing now, put it on the lab's list; do not leave it only in a
conversation.

## When you finish

Report what you changed, on which branch, what you verified and how, what you
could not verify, and what is merged but not yet deployed. If you learned how
some part works and no document says it, add it to the document for that
part.

## A note on this file's name

Assistants look for a file named `AGENTS.md` (or a vendor's equivalent) at
the top of a repository. A lab may keep its own private notes under those
names and refuse to commit them, so this guide lives here and the top-level
README points to it. If your lab allows it, a top-level `AGENTS.md` holding
one line that points to `docs/ASSISTANTS.md` makes assistants find this page
by themselves.
