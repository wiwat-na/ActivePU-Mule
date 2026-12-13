# Learning from cleared investigations under budget constraints

Code, protocol and per-run results for the paper *"Learning from Cleared Investigations under Budget Constraints:
An Empirical Study of Positive–Unlabeled Learning with Delayed and Noisy Feedback"* (submitted to Expert Systems
with Applications).

The repository contains a simulator of a bank's investigation unit (fixed budget per round, delayed and noisy
case outcomes, external reports, an event ledger), the PU learners (bagging PU with LightGBM, the
cleared-as-negative learner and its controls, nnPU/nnPNU and noise-aware nnPNU), the acquisition rules, the
leakage, prefix, credit and state-transition tests, and the scripts that produce every table and figure.

## Layout

| Path | Content |
|---|---|
| repository root | **Study 2** (confirmatory, protocol v4): simulator `sim.py`, job files, analysis, tests, results |
| `protocol_v4.md`, `results/protocol_v4_manifest.json` | frozen protocol and SHA-256 manifest (with PaySim addendum) |
| `results/` | raw per-run JSON (with event ledgers) and the derived tables of Study 2 |
| `tests/` | leakage, raw-prefix, credit and transition tests; `verify_manifest.py` |
| `study1/` | **Study 1** (exploratory): the earlier code, job files and results, with their own README |

## Ground-truth rule

Ground truth (`mule_round`) is held only by the simulator's oracle, which answers investigations, generates
external reports and computes evaluation metrics. Learners and acquisition rules see features, the transaction
graph and the (possibly wrong) outcomes that have been returned. `tests/test_leak_v4.py` rewrites the labels of
every never-investigated account (and scrambles hold-out labels) and checks that all selections are unchanged
(`results/leak_test_v4.txt`). No setting was tuned on test-window labels.

## Setup

```
pip install -r requirements_lock.txt      # Python 3.13
```

The frozen simulator (`sim.py`) uses the absolute root `/home/user/p4`; it is kept byte-identical so that its
hash matches the manifest. Either clone the repository to that path or link it:
```
ln -s "$(pwd)" /home/user/p4
```

## Data

Raw data are not redistributed; download them from the original sources (see `data/README.md` for links) and run:
```
TIME_INDEX=1            python prep_tx.py paysimc /path/to/PS_20174392719_1491204439457_log.csv
FX_PAST=1 TIME_INDEX=1  python prep_tx.py hic     /path/to/HI-Small_Trans.csv
FX_PAST=1 TIME_INDEX=1  python prep_tx.py lic     /path/to/LI-Small_Trans.csv
python prep_elliptic.py /path/to/elliptic_bitcoin_dataset
```
`TIME_INDEX=1` orders accounts by first appearance in time (prefix-stable index); `FX_PAST=1` estimates AMLworld
exchange rates from the development window (days 1–4) only. Robustness variants: `FULL_RANGE=1` (all days),
`TRUNC_ROUND=<r>` (raw-prefix test).

## Running Study 2

Always one thread per run (`runjobs.py` sets `OMP_NUM_THREADS=1`); four runs in parallel:
```
python runjobs.py jobs_s4_all.txt 4      # all closed-loop arms, grid and scenarios (seeds 20–39)
python gen_replay_v4.py                  # writes jobs_rp4.txt (frozen-log replays)
python runjobs.py jobs_rp4.txt 4
python runjobs.py jobs_rp4b.txt 4        # bagging-learner replays on HI-Small, LI-Small, Elliptic
```
Development-window selection: `gen_jobs_v4.py`, `pick_dev4.py` (`results/dev4_*`, `results/devNN_winners.json`).
Each run writes `results/<tag>/<name>_s<seed>.json` (per-round log, event ledger, credited first discoveries,
hold-out checkpoints).

## Analysis and checks

```
python rev4_analysis.py          # all Study 2 tables and statistics -> results/rev4_*.csv|txt|json
python figs_s4.py                # figures
python ledger_v5.py              # run ledger (results/run_ledger_v5.csv)
python tests/test_leak_v4.py     # leakage audit
python tests/test_prefix_v4.py   # raw-prefix test
python tests/test_credit_v4.py   # credit re-derived from the ledger
python tests/test_transitions.py # state-transition checks
python tests/verify_manifest.py  # re-hash the frozen files
```
`tests/verify_manifest.py` also reports file modification times; after a `git clone` these are the clone time.
The output recorded before publication is `results/manifest_verification.txt`.

## Note on file comments

Comments in some frozen files (for example `protocol_v4.md`) refer to "revisions" and a "reviewer's report". These were internal pre-submission reviews of this study, not a journal's peer review. The frozen files are kept unchanged so that their hashes match the manifest.

## Licence

MIT (see `LICENSE`).
