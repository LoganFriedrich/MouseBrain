# Maintaining MouseBrain

For whoever looks after an installation of MouseBrain: a person, or an AI
assistant, who did not build it. It answers twelve questions in order and links
to the document that holds the detail. Nothing here is about one lab; where a
lab's own values belong is said in section 12.

Day-to-day checks and fault-finding are in [OPERATIONS.md](OPERATIONS.md). An
AI assistant starts with [ASSISTANTS.md](ASSISTANTS.md). Every document is
listed in [README.md](README.md) (the docs index).

---

## 1. What is this tool for, and what are its main parts?

MouseBrain turns microscope images of mouse brain tissue into counts of
labelled cells per brain region, and records how every count was made.

| Part | What it does | Where | Detail |
|---|---|---|---|
| 3D pipeline, steps 1-6 | One cleared whole brain (`.ims`): organize, extract, (crop by hand), register to the atlas, detect cell candidates, classify them, count per region | `scripts/pipeline/1_...py` to `6_...py`; shared rules in `src/mousebrain/` (`pipeline_status.py`, `registration_approval.py`, `detection_runs.py`, `classification_runs.py`, `prefilter.py`, `selective_classifier.py`, `region_counts_io.py`) | [pipeline/README.md](pipeline/README.md) |
| Runners | The same six steps, started three ways: the menu (`RUN_PIPELINE.py`), one brain after another (`batch_process.py`), everything that is ready (`overnight_batch.py`) | `scripts/pipeline/` | pipeline/README.md, "How to start the pipeline", "Batch processing", "The overnight batch" |
| napari windows (3D) | Pipeline Dashboard, Setup & Tuning, Manual Crop, Experiments, Curation, Cell Viewer | `src/mousebrain/plugin_3d/`, menu entries in `src/mousebrain/napari.yaml` | [pipeline/SYSTEM_ARCHITECTURE.md](pipeline/SYSTEM_ARCHITECTURE.md), [pipeline/OPTIMIZATION_WORKFLOW.md](pipeline/OPTIMIZATION_WORKFLOW.md) |
| 2D slice tools | BrainSlice window (detection, colocalization, ROI counting, annotation of ND2 slices) and its commands `brainslice`, `brainslice-coloc`, `brainslice-roi` | `src/mousebrain/plugin_2d/` (`sliceatlas`, `annotator`) | `src/mousebrain/plugin_2d/ALGORITHM_REFERENCE.md`, [pipeline/ROI_COUNTING.md](pipeline/ROI_COUNTING.md) |
| Calibration tracker | One row per calibration run (a detection, classification, training or registration attempt) with its parameters and result: `calibration_runs.csv`. It also holds which run is the settled method ("Paradigm Best") that production steps 4 and 5 use | `src/mousebrain/tracker.py` | pipeline/README.md, "Experiment Tracking", "The Settled Detection Method" |
| Analysis registry | A manifest per analysis of every result file with the parameters, sources and time that produced it, and whether it is still current. Other systems pull from it; MouseBrain pushes nowhere | `src/mousebrain/analysis_registry.py`, command `mousebrain-registry` | [pipeline/ANALYSIS_REGISTRY.md](pipeline/ANALYSIS_REGISTRY.md) |
| Registration approval | The record that a person looked at one registration and approved or rejected it | `src/mousebrain/registration_approval.py`, `scripts/utils/util_approve_registration.py` | pipeline/README.md, "Utility: Registration QC & Approval" |
| Configuration | Finds the data root, the brains, and reads a brain's name | `src/mousebrain/config.py` | section 12 below |
| Utilities | QC pictures, crop helpers, training, comparison with published counts | `scripts/utils/util_*.py` | pipeline/README.md, "Utility Scripts" |

Console commands (declared in `pyproject.toml`): `mousebrain` (`--check`,
`--paths`, `--version`, `--crop <brain>`, `coloc`), `brainslice`,
`brainslice-coloc`, `brainslice-roi`, `mousebrain-registry`,
`mousebrain-orientation-check`.

Two words that are easy to misuse: a **calibration run** is one attempt while
tuning (never call it an "experiment", which means the scientific study); the
**settled method** is the run a person marked Paradigm Best for an imaging
setup.

## 2. On which machines does it run, and what does each do?

MouseBrain has no server part, no background service and no database of its
own. Any machine that has the conda environment and can see the data folder can
run any part of it. The state is in files in the data folder (section 6), and
lock files beside the shared ones let two machines write at once.

The arrangement it was built around:

- **A processing machine** with many cores and much memory runs registration,
  detection, classification and counting, and the napari windows. Its
  environment is installed from a **runtime copy** of the code (a plain folder,
  not a git clone); section 4 says how that copy is refreshed.
- **A workstation** may have its own environment installed straight from a
  shared git clone, for looking at results or annotating slices. Such a machine
  runs whatever that clone has checked out at the moment.
- **The git clone people edit** sits on shared storage. It is not what the
  processing machine runs.

Which machines these are in your lab, and their paths, are your lab's facts:
see section 12. On any machine, these three commands say what it really runs:

```
mousebrain --paths                                         # data root and derived folders
python -c "import mousebrain; print(mousebrain.__file__)"  # which copy of the code
python -c "import sys; print(sys.prefix)"                  # which environment
```

## 3. How do I install it on a new machine from nothing?

The README's "Installation" section is the short version. The full order:

1. **Conda.** Any conda distribution. Create the environment with Python 3.10:
   `conda create --prefix <envs folder>\MouseBrain python=3.10` (or `-n MouseBrain`).
2. **The code.** Either `git clone` the repository, or (processing machine)
   make a runtime copy as in section 4. After a clone, before the first commit:
   set `git config user.email` for this clone, and reinstall your lab's git
   hooks if it uses any (hooks are never part of a clone).
3. **The package.** In the activated environment, from the code folder:
   `pip install -e ".[all]"` (`".[3d]"` or `".[2d]"` for one half).
4. **NumPy 1.** `pip install "numpy<2"`. `pyproject.toml` does not pin NumPy,
   and the TensorFlow it pins (below 2.16) cannot import with NumPy 2.
5. **PyTorch.** The pip command https://pytorch.org gives for this machine.
6. **The data root.** Set `CONNECTOME_ROOT` to the folder that CONTAINS
   `Tissue/MouseBrain_Pipeline`. Put it in the environment's activate scripts
   so every tool started from the environment agrees:
   - `<env>\etc\conda\activate.d\connectome.bat` holding `set CONNECTOME_ROOT=<root>`
   - `<env>\etc\conda\activate.d\connectome.ps1` holding `$Env:CONNECTOME_ROOT = "<root>"`

   Both are needed on Windows: conda runs the `.bat` only when the environment
   is activated from a cmd-type prompt (Anaconda Prompt) and the `.ps1` only
   from a PowerShell prompt (Anaconda PowerShell Prompt). With only one of
   them, the other kind of window starts with no root and the tools answer
   `mousebrain does not know where this lab keeps its data`.
7. **A brand-new data folder only:** create
   `<root>\Tissue\MouseBrain_Pipeline\3D_Cleared\2_Data_Summary` by hand. The
   tracker never creates that folder (pipeline/README.md, "Where the scripts
   live", says why). Also create the empty folder
   `...\3D_Cleared\util_Scripts` if you rely on auto-detection instead of
   `CONNECTOME_ROOT`: it is the marker `config.py` looks for. Nothing runs
   from it.
8. **Check.** `mousebrain --check` names anything missing; `mousebrain --paths`
   shows the root it found. Then `python -m pytest tests` (section 9).
9. **The atlas.** Registration uses the BrainGlobe atlas `allen_mouse_10um`.
   BrainGlobe keeps atlases in the `.brainglobe` folder of the user's profile,
   so each Windows login has its own copy and the first registration under a
   new login needs internet access to fetch it.

`scripts/install.py` is an older installer and must not be used: it builds a
different environment (named `brainglobe-env`) from a fixed package list
without the version pins, does not install this package, and its plugin step
can never run. It is kept only until it is removed (section 10).

Trained cellfinder models are data, not code: they live in
`<pipeline>/3D_Cleared/util_Brainglobe/Trained_Models` and are found through
the tracker's settled classification run. A new machine needs nothing copied.

## 4. How do I deploy a change, and how do I go back?

Changes are made in the git clone, on a branch, committed, pushed and merged
to `master` (section 9 and [ASSISTANTS.md](ASSISTANTS.md)). Deploying means
getting `master` to the machines that run it.

**A machine installed from its own git clone:** `git pull` there. Run
`pip install -e ".[all]"` again only when `pyproject.toml` changed.

**A machine that runs a runtime copy** (no `.git` folder). There is no deploy
script for MouseBrain; it is done by hand, from PowerShell:

1. Make sure nothing is running from the copy: no napari window, no batch, no
   step (OPERATIONS.md, "Is anything running?"). On a machine with scheduled
   jobs of other tools, check first that none of them is failing.
2. Rename the runtime folder aside, e.g. `MouseBrain` to
   `MouseBrain_pre-deploy_<date>`. Keep one such generation; it is the way back.
3. Create the empty runtime folder again and fill it from git, never by copying
   a working folder:
   `git -C <clone> archive --format=tar -o <scratch>\mousebrain.tar master`, then
   `tar -xf <scratch>\mousebrain.tar -C <runtime folder>`
   (write the file first: Windows PowerShell damages a binary pipe. Use the
   Windows `tar`, i.e. start it from PowerShell; the `tar` of Git Bash
   reads `C:\...` as a host name and fails after step 2 has already moved the
   old copy).
4. Only if `pyproject.toml` changed (dependencies, commands): in the activated
   environment, from the runtime folder, `pip install -e . --no-deps`. This
   fails if someone has a MouseBrain command window open (Windows locks the
   command's `.exe`); otherwise the editable install already points at the same
   path and needs nothing.
5. `mousebrain --version`, `mousebrain --check`, `mousebrain --paths`, and
   `python -c "import mousebrain; print(mousebrain.__file__)"` must name the
   runtime folder.

**Going back:** rename the new runtime folder away and the kept one back to
its name. Nothing else stores code. Data written meanwhile stays valid, with
one exception: a copy of the code older than the tracker's column-keeping
write must never write `calibration_runs.csv` (section 8), so do not go back
further than one generation without reading `tracker.py` in that copy.

**An open window keeps the code it started with.** A napari window opened
before a deploy runs the old code until it is closed and opened again.

Never copy a runtime copy back over the git clone, and never `git init` one.

## 5. What runs on a schedule?

**Nothing.** MouseBrain installs no scheduled task and has no watcher.
Everything is started by a person: a step, a batch, or
`overnight_batch.py`, which despite its name is typed by hand at the end of a
day and runs until it has taken every ready brain as far as it can.

How to tell that an overnight or batch run failed is in OPERATIONS.md, "After
an overnight batch".

A lab database may have its own scheduled jobs that PULL from the analysis
registry (README, "Where outputs go"). Those belong to the database, not to
this tool; whether they are switched on is that system's decision, and a
maintainer of MouseBrain does not enable or run them.

## 6. Where does the data live, what must never be deleted or edited, and what are the backups?

Code and data live apart. The repository holds code and documents only; the
pipeline folder `<CONNECTOME_ROOT>/Tissue/MouseBrain_Pipeline` holds data only
(no scripts, no notes). The layout is drawn in
[pipeline/SYSTEM_ARCHITECTURE.md](pipeline/SYSTEM_ARCHITECTURE.md), "Pipeline
Root Layout" and "Folder Structure (per brain)".

**Never delete, never edit by hand:**

| What | Where | Why |
|---|---|---|
| Raw images | each brain's `0_Raw_IMS/*.ims`; the 2D slices' `.nd2` files | The only copy of the imaging. Everything else can be made again from them |
| The calibration tracker | `3D_Cleared/2_Data_Summary/calibration_runs.csv` (and the 2D one, `2D_Slices/2_Data_Summary/calibration_runs.csv`) | The record of every run and of which method is settled. Changed only through `mousebrain.tracker` |
| Approval and rejection records | each brain's `3_Registered_Atlas/.registration_approved`, `.registration_rejected`, and the same inside `_archive/` | A person's decision. Written only by the approve/reject command or button, by that person |
| `_archive/<time>/` folders | inside `3_Registered_Atlas`, `4_Cell_Candidates`, and `Registry/exports/<analysis>/_archived/` | Earlier registrations, candidates and results with their records; the tool moves things there instead of deleting |
| ROI files | beside the 2D samples (see [pipeline/ROI_COUNTING.md](pipeline/ROI_COUNTING.md), "The ROI files, and what is never deleted") | Hand-drawn; cannot be regenerated |
| Registry manifests and logs | `Registry/exports/<analysis>/registry.json`, `Registry/logs/` (including a manifest that was set aside as damaged) | The provenance of every result; a set-aside manifest waits for a person |
| Atlas files | the `.brainglobe` folder of each user's profile | Reference data; a modified atlas silently changes every count |
| Production counts | `2_Data_Summary/region_counts.csv`, `elife_counts.csv` and their `_archive.csv` files | Written by step 6 only; the archive files keep what was replaced |

**May be deleted** (the tool rebuilds them): the Zarr fast-load caches
`ch0.zarr`/`ch1.zarr` (SYSTEM_ARCHITECTURE.md, "The Zarr fast-load caches"),
`__pycache__`, a `.lock` or `.lock.break` file when nothing is running
(OPERATIONS.md). Extracted and cropped TIFFs can be regenerated from the
`.ims`, but a hand crop is a person's work: re-cropping also makes the
registration out of date, so do not remove one to save space.

**Backups.** MouseBrain makes none. It writes shared files atomically
(temporary file, then swap) and keeps what it replaces in `_archive`, which
protects against a crash, not against a lost disk. Before a hand repair of the
tracker, copy it beside itself as `calibration_runs.csv.bak-<time>-<reason>`.
Whether the storage under the data folder is backed up is the lab's
infrastructure: find out and write it in your lab notes (section 12).

## 7. A user reports the tool does not start, or a brain does not move on. What do I check, in order?

The ordered checklists are in [OPERATIONS.md](OPERATIONS.md): "The tool does
not start", "A brain does not move to the next step", and "A run seems
stuck". The first three checks are always the same:

1. `mousebrain --paths`: is the root the real data folder, and reachable?
2. `mousebrain --check`: is anything missing from the environment?
3. `python -c "import mousebrain; print(mousebrain.__file__)"`: is this the copy of the code you think it is?

## 8. What are the standing rules a maintainer must not break?

**Data safety**

- Raw `.ims` and `.nd2` files are never deleted; atlas files are never modified.
- Nothing is deleted to make room or to tidy; the tool archives. Removing an
  `_archive` folder or a set-aside manifest needs the lab's say.
- Tests and one-off checks never write into the real data folder. The test
  guard enforces it for the suite ([pipeline/TEST_GUARD.md](pipeline/TEST_GUARD.md));
  for an ad hoc script, point `CONNECTOME_ROOT` and `MOUSEBRAIN_REGISTRY_ROOT`
  at a scratch folder first.
- No code, script or note goes into the pipeline data folder.

**Registration approval belongs to a person**

- Step 4 (detection on the registered crop) and step 6 run only on a
  registration a person approved. The approval is for that one registration:
  registering again needs a new one.
- No batch, script or assistant approves, and nobody writes
  `.registration_approved` by hand. An automated run stops at "waiting for
  approval" and says so.
- Ask the code whether a registration is approved
  (`python util_approve_registration.py --brain <brain> --status`, or
  `mousebrain.registration_approval.approval_state`); the mere presence of the
  marker file does not answer it.
- Judge a registration's fit on the channel it was computed on
  (`3_Registered_Atlas/registered_from.json` names it; `downsampled.tiff` may
  be another channel), with a wide contrast range over the whole plane (for
  example the 1st to 99.7th percentile). A narrow range blacks out dim tissue
  and makes the atlas look as if it overhangs. Never rest a claim of misfit on
  a thresholded tissue mask alone. How to bring a registration to the point of
  approval: OPERATIONS.md, "Preparing a registration for approval".

**The tracker is the core**

- Every calibration run is logged when it starts and updated when it ends.
  Tracker code is never removed or bypassed, and no step may be given a way to
  run without it.
- Only the current code writes the live `calibration_runs.csv`. An old copy of
  the code left on a machine is a risk for as long as it can be started.
- Production steps 4 and 5 use the settled method of the brain's imaging
  setup. Settling a method (Mark as Paradigm Best) is a person's decision.

**What the results mean** (wording in figures, reports and messages)

- When the tracer is nuclear, what is detected and counted is a labelled
  nucleus, not a neuron or a cell body; size reasoning uses nucleus size.
- A per-region count is a count of labelled cells in that region. It is not a
  measure of regional connectivity or network strength; describe it as what
  the tracer marks.
- Hand counts kept beside slice data are a rough reference, never ground truth,
  unless the lab says a particular set was made for that purpose.

**Receiving brains**

- A new file is staged outside the brains folder, identified as a production
  scan or an overview, and only then named and moved in
  ([pipeline/RECEIVING_A_NEW_BRAIN.md](pipeline/RECEIVING_A_NEW_BRAIN.md)). An
  overview scan is never named or processed as a production brain. Which
  animal a brain number belongs to comes from a person, never from a guess.

**The repository**

- It is written to be shared: it holds the mechanism for a lab to declare its
  facts (environment variables, the approved-method file), never the facts of
  one lab. No real paths, machine names, people's names, strains or suppliers
  in code, documents, tests or commit messages. Examples use placeholders.
- Never commit to `master` directly; one change per commit; a message says
  what changed and carries no tool-attribution lines. If the lab has commit
  hooks, a refusal is fixed, not skipped (`--no-verify` is not a habit); no
  forced push without the lab's explicit yes.
- Text printed to a terminal is ASCII only (a non-ASCII character in `print`
  or logging crashes on a Windows console).
- On Windows, any call to cellfinder detection or classification keeps the
  worker count below 63 (`4_detect_cells.py` shows how; README,
  "Troubleshooting").

**Priority.** Order work by what stands between the lab and analysing every
brain of whole cohorts without manual steps (throughput, reliability), not by
how often a feature is used today.

## 9. How do I add or change an algorithm step or a field safely, and how are versions handled?

**Before any change**

- Work on a branch in a clone (or a git worktree of it), never in a runtime
  copy. Run the tests against the code you are editing: when the environment's
  install points at a runtime copy, pytest would otherwise test that copy.

  ```
  set PYTHONPATH=<clone>\src
  python -c "import mousebrain; print(mousebrain.__file__)"   # must name the clone
  python -m pytest tests
  ```

- A change in behaviour comes with a test named as the behaviour it proves
  (the files in `tests/` are named that way), and with the document that
  describes the behaviour updated in the same commit.

**A tracker column** (`CSV_COLUMNS` in `src/mousebrain/tracker.py`)

- Add at the end of its group; never rename or remove a column that rows
  already use. Readers must accept rows where the new column is empty.
- The tracker keeps the file's own column order and any column it does not
  know, so a newer file survives a write by this code. Do not weaken that.
- Old rows are filled only by a backfill that writes empty cells and records
  why in `notes` (the pattern `mark_paradigm_best(..., fill_empty=...)` uses).

**A detection or classification method**

- The method a production step uses is whatever run is marked Paradigm Best
  for the imaging setup; the code holds no built-in parameters. Changing the
  method means making calibration runs, then a person marking one
  (pipeline/README.md, "The Settled Detection Method", "The settled
  classification method"; [pipeline/OPTIMIZATION_WORKFLOW.md](pipeline/OPTIMIZATION_WORKFLOW.md)).
- "Current" is judged from files. Candidates or classifications made with an
  earlier method still look current to `--resume`; after a method change the
  affected brains are run again on purpose (pipeline/README.md, "Only
  `--resume` skips anything").

**A pipeline step's inputs, outputs or "done" rule**

- The rule for which step a brain is at lives once, in
  `src/mousebrain/pipeline_status.py`, and the menu, the dashboard and the
  overnight batch use it. Change it there and nowhere else, and update "Which
  step is a brain at?" in pipeline/README.md.
- A step that replaces an output moves the old one into `_archive/<time>/`
  with its record; keep that.

**A registered analysis or its parameters**

- Results reach other systems only through the registry. A new output is
  registered with the parameters that really produced it; staleness is judged
  against the lab's approved-method file. Read
  [pipeline/ANALYSIS_REGISTRY.md](pipeline/ANALYSIS_REGISTRY.md) ("The approved
  method", "After changing the approved method", "Invalidating results")
  before changing what is recorded: an integrator reads the manifest header.

**Versions.** The package version is `0.2.0`, written twice (`pyproject.toml`
and `src/mousebrain/__init__.py`), and has not been raised with changes: it
does not identify what is installed. What identifies a deployment is the git
commit it was archived from; write that commit down when you deploy
(a runtime copy has no `.git` to ask). Method versions are not numbers either:
a result is tied to its method by the tracker run id and the parameters stored
in the registry entry. If you start raising the version, raise both places in
the same commit.

## 10. What is unfinished or known to be broken, and where is that tracked?

Open work is tracked outside this repository, in the lab's issue list (the
repository has no issue file and GitHub issues are not used). Ask the lab
where its list is; section 12 says what to record. Known at the time of
writing:

- `scripts/install.py` is obsolete and contradicts the README (section 3).
- NumPy is not pinned in `pyproject.toml` (section 3, step 4).
- Steps 4 and 5 register nothing in the analysis registry; only step 6 does.
- The cellfinder worker cap is written in three places instead of one helper;
  the classification call in the tuning window relies on a different limit.
- The tracker class is still named `ExperimentTracker` although it records
  calibration runs; production runs have no tracker of their own.
- Old calibration rows without `imaging_paradigm` cannot be marked Paradigm
  Best until they are backfilled.
- Step 2 prints `braintool --crop` in some messages; the command is
  `mousebrain --crop`.
- Some values that belong in configuration are typed into the code (a camera
  pixel size, the list of project-code names in `config.py`, the name of the
  sessions folder), and step 6 writes study-specific wording into its reports.
- `scripts/utils/util_directory_dump.py` and `util_monitor_training.py` are
  referred to by nothing.
- Several napari usability faults (dim QC pictures, the atlas-boundaries layer
  not loading in approval mode, a crash in the classification comparison).
- Registration is computed on one channel only; comparing fits across
  channels is done by hand (OPERATIONS.md, "Preparing a registration for
  approval").
- Unmerged branches on the remote are work in progress: list them with
  `git branch -r --no-merged origin/master` and read each one's commits before
  building on the same files.

## 11. I am an AI assistant starting cold. What do I read first, and what may I do without asking?

[ASSISTANTS.md](ASSISTANTS.md) is written for you: reading order, rules, what
needs the lab's say, how to test, how changes are merged and deployed.

## 12. Which settings are per machine or per user, where are they, and what are the right values?

MouseBrain has no settings file. Everything is an environment variable, read
when the program starts.

| Variable | What it sets | Right value | Scope |
|---|---|---|---|
| `CONNECTOME_ROOT` | The data root | The folder that CONTAINS `Tissue/MouseBrain_Pipeline` (not the pipeline folder itself). Must be the same real folder on every machine, though the drive letter may differ | Per machine: the environment's activate scripts (section 3, step 6) |
| `SCI_CONNECTOME_ROOT` | Older name of the same | Leave unset on new installs | - |
| `MOUSEBRAIN_REGISTRY_ROOT` | Where the analysis registry is | Leave unset: the default is `<pipeline>/Registry`. Set it only to move the registry, and then on every machine | Per machine |
| `MOUSEBRAIN_APPROVED_METHOD` | The lab's approved-method JSON file | Leave unset to use `<registry>/approved_method.json`. Every machine that registers must see the same file (ANALYSIS_REGISTRY.md, "Every machine that registers must see the same approved method") | Per machine |
| `MOUSEBRAIN_2D_PROJECT` | The project name the 2D tools register under (`<project>_Detection`, `<project>_ROI_Analysis`, ...) | The lab's name for the slice project being worked on. While unset, the 2D window registers nothing | Per user or per window: it changes with the project |
| `MOUSEBRAIN_TRACT_VULNERABILITY` | A JSON file of tract rows for the step-6 report | Optional; unset means that report section is skipped | Per machine |
| `BRAINSLICE_ROOT` | Data folder of a stand-alone BrainSlice install | Not used when the full package is installed | - |
| `TEST_GUARD_ROOTS_FILE` | Extra folders the test guard protects | Optional ([pipeline/TEST_GUARD.md](pipeline/TEST_GUARD.md)) | Per machine |

Per user, outside MouseBrain: the BrainGlobe atlas folder (`.brainglobe` in
the profile), napari's own settings, the mapping of the shared drive, and git
identity in a clone.

To read what a machine really uses: `mousebrain --paths`, then look in
`<env>\etc\conda\activate.d\`, then at the user and system variables.

**Your lab's values do not belong in this repository.** Keep one private note
(wherever your lab keeps facts about itself) with at least:

- the data root on each machine, and the share behind it;
- each machine that has an environment: its path, and whether it is installed
  from a clone or from a runtime copy, and the path of that copy;
- where the git clone people edit is, and the remote;
- the commit the runtime copy was last deployed from, and where the previous
  generation is kept;
- the current value of `MOUSEBRAIN_2D_PROJECT` and where the approved-method
  file is;
- who may approve registrations and settle methods;
- where brains come from and how they are fetched;
- where open work is tracked;
- what backs up the storage.

## Not verified

These statements were not tested while writing this guide:

- Installing from nothing on a clean machine, end to end (the steps were
  assembled from a working environment: Python 3.10, NumPy 1.26, TensorFlow
  2.11, zarr 2.18). Python 3.9 and 3.11 are allowed by `pyproject.toml` but
  were not tried; Python 3.12 or newer is expected to fail because no
  TensorFlow below 2.16 is published for it.
- That BrainGlobe downloads a missing atlas by itself on first use under a new
  login.
- The deploy and go-back steps were written from the method used for sister
  tools deployed the same way; no MouseBrain deploy was performed while
  writing this.
- Whether any backup of the data storage exists.
