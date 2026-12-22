# Operating MouseBrain: the runbook

What runs when, how to check that an installation is healthy, the usual
faults and their fixes in order, and how to go back after a bad deploy. The
"why" behind each rule is in [MAINTAINING.md](MAINTAINING.md); the full
behaviour of each step is in [pipeline/README.md](pipeline/README.md).

Every command is typed in a window where the MouseBrain conda environment is
activated. `python <script>.py` means: from that script's folder
(`scripts/pipeline` for the numbered steps and the runners, `scripts/utils`
for `util_*.py`).

## What runs when

Nothing runs by itself. There is no scheduled task, no service and no
watcher. Work happens when a person starts one of these:

| Started by a person | What it does | Where it reports |
|---|---|---|
| A numbered step, `RUN_PIPELINE.py`, or the dashboard's Run Next Step | One step for one brain | Its own window; a tracker row for steps 3-6 |
| `batch_process.py` | Takes brains through the steps one after another, stopping each at its first failed check | `2_Data_Summary/pipeline_status.csv`; `python batch_process.py --status` |
| `overnight_batch.py` | Every brain that is registered or has a crop, as far as it can go (registration, detection, classification, counting), each step tried up to 3 times | `overnight_batch.log` in the folder it was started from; `2_Data_Summary/reports/overnight_comparison_<date>.md` |
| The napari windows | Tuning runs, curation, approval, 2D analysis | The tracker; the analysis registry |

A long run started from a remote session or from an assistant's shell ends
when that session ends. Start one that must outlive the session in a way that
does not depend on it (a console that stays open on the machine, or the
operating system's task scheduler with a run-once trigger).

## Health check (five minutes)

1. `mousebrain --paths` - the root is the real data folder and every derived
   folder is found.
2. `mousebrain --check` - every part is found.
3. `python -c "import mousebrain; print(mousebrain.__file__)"` - the copy of
   the code is the one this machine is meant to run.
4. `python RUN_PIPELINE.py` (then `q`) - every brain is listed with its step;
   read the lines marked `[!]` (stale, did not finish, out of date).
5. `python util_experiments.py unfinished 24` - calibration runs still
   `started` after a day. Each is either still running on the machine named
   by `python util_experiments.py view <ID>`, or was killed.
6. `mousebrain-registry --name <analysis> --stale --summary` for each analysis
   under `Registry/exports` - stale entries, and any manifest that was set
   aside as damaged (it is reported by every reader until a person repairs
   it).
7. Look for lock files nobody holds: `calibration_runs.csv.lock`,
   `pipeline_status.csv.lock` in `2_Data_Summary`, `<analysis>.lock` in
   `Registry/logs`. A lock that is minutes old while nothing runs is a
   leftover (see "A run seems stuck").

## Is anything running?

Before a deploy, a repair or deleting a lock:

- On this machine: look for `python` and `napari` processes started from the
  MouseBrain environment, and ask whoever is logged on.
- On any machine: a `.registration_running` file in a brain's
  `3_Registered_Atlas` names the computer and process that is registering it;
  a lock file names who holds it; `util_experiments.py unfinished` lists runs
  that have not ended and the machine of each.
- Check a "is it running?" command against itself: a search of command lines
  for a word finds the search's own command line.

## The tool does not start

In order; stop at the first that fails.

1. **Is the environment activated?** `No module named 'mousebrain'` or
   `mousebrain is not recognized` means it is not, or this machine has no
   install. Activate; `python -c "import sys; print(sys.prefix)"`.
2. **Does it know where the data is?** `mousebrain --paths`. The message
   `mousebrain does not know where this lab keeps its data` or a root in the
   temp folder named `mousebrain_CONNECTOME_ROOT_NOT_CONFIGURED` means
   `CONNECTOME_ROOT` is not set in this window. The usual cause on Windows:
   the environment's activate folder has the `.bat` but not the `.ps1` (or the
   other way round) and the window is the other kind of prompt
   (MAINTAINING.md, section 3, step 6). For this window only:
   `set CONNECTOME_ROOT=<root>` (cmd) or `$Env:CONNECTOME_ROOT = "<root>"`
   (PowerShell).
3. **Is the data share reachable?** `CONNECTOME_ROOT is set to '...' but path
   doesn't exist`, `Path not found`, or `Could not read the brains folder`:
   the drive is not mapped for this user or the storage is down. Map it again
   and open a new window. Mapped drives are per user, and an elevated window
   does not see the user's mapping.
4. **Is the environment whole?** `mousebrain --check` names what is missing.
   Known cases, each with its fix in the README's "Troubleshooting":
   TensorFlow failing with a NumPy error (NumPy 2 got installed), an
   `OSError` naming `torch\lib\shm.dll` (wrong PyTorch build), "need at most
   63 handles" (a code path that bypassed the worker cap).
5. **Is it the right code?** `python -c "import mousebrain; print(mousebrain.__file__)"`.
   A window opened before a deploy keeps the old code; close it and open it
   again. A missing command after an update means `pyproject.toml` changed and
   the install step was skipped (MAINTAINING.md, section 4, step 4).
6. **napari opens but the Setup & Tuning panel shows a red line**
   `[!] Runs will NOT be logged to the calibration tracker: ...`. The tracker's
   folder was not reachable when the panel opened. Fix the cause (steps 2-3),
   close the panel and open it again. Nothing run while the line shows is
   recorded.
7. **`refusing to create a new calibration tracker: its folder ... does not
   exist`.** Steps 2-3 again; on a brand-new data folder create
   `3D_Cleared\2_Data_Summary` by hand, once.
8. **The first registration under a new login fails fetching the atlas.** The
   atlas is per user and is downloaded on first use; the machine needs internet
   access for that once.

## A brain does not move to the next step

`RUN_PIPELINE.py` and the Pipeline Dashboard show the step a brain is at and
why; the rules are in pipeline/README.md, "Which step is a brain at?". The
usual reasons, in the order to check:

1. **The brain is not listed at all.** Its folder is not where brains are
   looked for, or its name does not fit (pipeline/README.md, "Which folders
   are brains?"; a folder whose name starts with an underscore is never a
   brain).
2. **It waits for a crop.** Step 2 does not crop. A person crops in napari
   (`mousebrain --crop <brain>`), unless the brain arrived already cut.
3. **It waits for approval.** This is the normal stop after step 3 and no
   batch gets past it. `python util_approve_registration.py --brain <brain> --status`
   says which state it is in: unapproved, approved, rejected, out of date,
   incomplete, running, or approved for a different registration. Only a
   person approves (see "Preparing a registration for approval").
4. **Its registration is out of date or did not finish.** A re-crop after
   registering makes the registration out of date and its approval stops
   counting; step 3 with `--batch` registers again, and a new approval is
   needed. A registration missing one of its four files is registered again
   the same way.
5. **It was rejected.** No batch registers a rejected brain again, not even
   with `--force`. The rejection says what to change; change it, then register
   by hand (pipeline/README.md, "Rejecting is recorded").
6. **Step 4 says no run is marked Paradigm Best**, or step 5 says no
   classification run is. A person has to settle the method for this imaging
   setup first (pipeline/README.md, "The Settled Detection Method").
7. **Step 6 says "Not counted: ..."**. Each line gives its own reason; the
   commonest is a registration that is no longer approved.
8. **`batch_process.py --resume` passes over it.** `--resume` skips steps
   whose output is there and current and never picks up a brain whose row says
   complete. To run a step again on purpose, run that step's script for the
   brain by hand, then each later step.

## After an overnight batch

1. Read the end of `overnight_batch.log` (it is in the folder the batch was
   started from, normally `scripts/pipeline`; the file is appended to, so find
   the last start line and read from there).
2. `Could not read the brains folder ...` and `Nothing was processed.` - the
   share was not reachable; nothing was done.
3. Open the report, `2_Data_Summary/reports/overnight_comparison_<date>.md`:
   - **awaiting approval** - normal; a person looks at the QC pictures.
   - **Not Started** - rejected brains and brains being registered elsewhere,
     each with its reason.
   - a brain **failed** at a step - the step gave up after 3 tries or its time
     limit (registration 2 hours, detection 4, classification 3, counting 30
     minutes). Run that step's script by hand for the brain to see the whole
     message.
4. A registration that hit the 2-hour limit may still be running: brainreg is
   not stopped when the batch gives up. The brain shows "being registered
   right now" until it ends; wait, do not start a second one.
5. `python util_experiments.py unfinished` - runs left at `started` belong to
   a process that was killed outright.

## A run seems stuck

1. **`Waiting for the lock on ... (held by ...)`.** Normal for a second or two.
   The holder refreshes its lock every 30 seconds while it writes; a lock
   nobody refreshed for 2 minutes is taken over automatically
   (`Took over a lock left ...`). A writer that has waited 5 minutes stops and
   names the lock file and its holder: delete that `.lock` (and a `.lock.break`
   beside it) only after checking that nothing is running on any machine.
2. **"being registered right now" for hours.** On the same computer the check
   is exact (the process is alive or it is not). For a run on another computer
   the file counts for 24 hours. If you know that run has stopped, delete
   `.registration_running` in that brain's `3_Registered_Atlas`; the next
   registration then moves the leftovers into `_archive`.
3. **Classification shows nothing for hours.** Normal: step 5's results appear
   only when it finishes.
4. **A step crashed mid-way.** Steps 3-6 mark their tracker row `failed` with
   the reason in `notes`; run the same command again. A failed registration is
   moved to `3_Registered_Atlas/_archive/<time>_failed/`.
5. **The machine is slow for everyone.** Detection and registration take every
   core they are given. Leave cores free for the people at the machine
   (`n_free_cpus`), and never start two registrations at once on one machine.

## The registry reports something wrong

- **Stale entries after the approved method changed:** expected; run
  `mousebrain-registry --name <analysis> --refresh-approved` for each
  analysis, then re-run what is stale
  ([pipeline/ANALYSIS_REGISTRY.md](pipeline/ANALYSIS_REGISTRY.md), "After
  changing the approved method").
- **A manifest was set aside as damaged:** the set-aside file is in
  `Registry/logs/` and a new manifest was started. Nothing was deleted. A
  person repairs it following ANALYSIS_REGISTRY.md, "When the manifest cannot
  be read". Do not delete the set-aside file.
- **A registration was refused:** no result file was changed; the message says
  why (ANALYSIS_REGISTRY.md, "When a registration is refused").
- **The 2D window registers nothing:** `MOUSEBRAIN_2D_PROJECT` is not set in
  the window napari was started from.

## Preparing a registration for approval

Everything up to the decision can be done by a maintainer or an assistant; the
decision is a person's.

1. **Orientation.** Look at `3_Registered_Atlas/QC_orientation_check.png`
   (step 3 draws it before the long run; `mousebrain-orientation-check` draws
   it on demand). The brain must sit in the atlas's views the same way round.
   If it does not, the `orientation` in `1_Extracted_Full/metadata.json` is
   wrong: keep a copy of the file, correct it, redraw, register.
2. **Register** with step 3. One registration at a time per machine.
3. **Look at the fit** in `QC_registration_detailed.png` and, where an atlas
   edge leaves the tissue, in the images themselves: on the channel named in
   `registered_from.json`, with a wide contrast range (MAINTAINING.md,
   section 8).
4. **If the fit is doubtful, compare real registrations; do not predict.**
   Registration matches brightness patterns through the whole volume, so which
   channel fits best cannot be read off the outline. Run brainreg on each
   other channel with the same settings (copy them from the existing
   `brainreg.json`) into a trial folder outside the pipeline tree, and draw
   each fit's atlas outline over the same slices of the same image (at least
   six slices across the atlas-covered range). A mismatch that is the same in
   every fit is probably the tissue; one that a fit avoids was a fitting
   error.
5. **If another fit is as good or better everywhere,** it becomes the
   registration: let step 3's own archiving move the current one into
   `_archive/<time>/`, put the chosen run in, record which channel and why in
   `registered_from.json`, keep `downsampled.tiff` as the background channel
   (the classifier's pre-filter reads it as the autofluorescence image), and
   redraw the QC picture with `util_registration_qc.py`. Never delete a trial.
   If the fits trade off, show the comparison to the person who approves.
6. **Hand over** the pictures with what was tried, which fit was kept and why,
   and anything still off and where. The person approves or rejects with
   `python util_approve_registration.py --brain <brain>` or the Approve
   button. Until then the brain is not detected on and not counted.

Steps 4 and 5 are done by hand today; the tool does not yet register on every
channel by itself.

## Repairing shared files by hand

Rare, and never the first resort. When the tracker or a status file needs a
hand repair:

1. Make sure nothing is running on any machine.
2. Write the repair as a script that first only lists every change (a dry
   run); read the list.
3. Copy the file beside itself (`<name>.bak-<time>-<reason>`).
4. Apply through the tool's own code where it has a function for it
   (`mousebrain.tracker`), so locking and column order are kept.
5. Write down what was changed, the old and new values, and why, where the
   lab keeps such records.

## Going back after a bad deploy

The steps are in MAINTAINING.md, section 4, "Going back". In short: close
every MouseBrain window, rename the new runtime folder away, rename the kept
previous folder back, then run the health check above. If `pyproject.toml`
differed between the two, run `pip install -e . --no-deps` from the restored
folder. Then find out which results were written by the bad code (tracker rows
and registry entries carry their time and machine) before anyone uses them.

## Not verified

- The lock takeover and 5-minute limit are described from the documents and
  code, not exercised.
- "Preparing a registration for approval", steps 4-5, is a hand procedure
  that has been used; it is not covered by tests.
