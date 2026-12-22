# MouseBrain documents

Every document in this repository, one line each. Start with the first group
if you look after an installation; with the second if you process brains.

## Looking after the tool

| Document | What it answers |
|---|---|
| [MAINTAINING.md](MAINTAINING.md) | The maintainer's guide: parts, machines, install from nothing, deploy and go back, what is scheduled (nothing), data that must never be deleted, standing rules, changing a step or a field safely, versions, what is unfinished, settings |
| [OPERATIONS.md](OPERATIONS.md) | The runbook: what runs when, a five-minute health check, "does not start" and "does not move on" checklists, after an overnight batch, stuck runs, preparing a registration for approval, going back after a bad deploy |
| [ASSISTANTS.md](ASSISTANTS.md) | For an AI assistant (or a person) starting cold: reading order, rules, what may be done without asking, tests, how changes are merged and deployed |
| [pipeline/TEST_GUARD.md](pipeline/TEST_GUARD.md) | How the tests are kept from writing into real data, and how to add folders to protect |

## Using the tool

| Document | What it answers |
|---|---|
| [../README.md](../README.md) | Install, the commands, where outputs go, annotating ND2 slices, troubleshooting, running the tests |
| [pipeline/README.md](pipeline/README.md) | The 3D pipeline in full: steps 1-6 by hand, which step a brain is at, which folders are brains, batch and overnight runs, registration QC and approval, the settled detection and classification methods, the tracker, the folder layout |
| [pipeline/RECEIVING_A_NEW_BRAIN.md](pipeline/RECEIVING_A_NEW_BRAIN.md) | Putting a newly imaged brain into the pipeline: staging, production scan or overview, naming, the organizer |
| [pipeline/OPTIMIZATION_WORKFLOW.md](pipeline/OPTIMIZATION_WORKFLOW.md) | Tuning detection and classification: calibration runs, curating training data, training a model, comparing with published counts |
| [pipeline/ROI_COUNTING.md](pipeline/ROI_COUNTING.md) | Counting cells in hand-drawn regions of 2D slices (`brainslice-roi`), and how ROI files are kept |
| [pipeline/ANALYSIS_REGISTRY.md](pipeline/ANALYSIS_REGISTRY.md) | The analysis registry for an operator: where it is, the approved method, stale entries, two machines writing, invalidating results, a damaged manifest |

## How it works inside

| Document | What it answers |
|---|---|
| [pipeline/SYSTEM_ARCHITECTURE.md](pipeline/SYSTEM_ARCHITECTURE.md) | Terms, the data folder layout, the tracker, the napari window modes, the Zarr caches, design decisions |
| [../src/mousebrain/plugin_3d/ALGORITHM_REFERENCE.md](../src/mousebrain/plugin_3d/ALGORITHM_REFERENCE.md) | The 3D algorithms: what each step computes and with which parameters |
| [../src/mousebrain/plugin_2d/ALGORITHM_REFERENCE.md](../src/mousebrain/plugin_2d/ALGORITHM_REFERENCE.md) | The 2D algorithms, the approved method for slices, and what the 2D tools register |

A lab's own facts (paths, machines, people, where brains come from, the open
issue list) are not in any of these: see MAINTAINING.md, section 12.
