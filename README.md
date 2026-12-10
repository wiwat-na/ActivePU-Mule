# Learning from cleared cases: active PU learning for money-mule detection

Code, configuration and per-run results for the paper *"Learning from cleared cases: Active positive-unlabeled
learning for money-mule detection under investigation budgets and delayed feedback"* (submitted to
Expert Systems with Applications).

The repository contains a simulator of a bank's investigation unit (per-round budget, delayed and noisy case
outcomes, external reports), the PU learners (bagging PU with LightGBM; cleared-as-negative variant; random-negative
control), eight acquisition policies, the leakage test, and the scripts that produce every table and figure.

## Leakage rule

Ground truth (`mule_round`) is held only by `sim.Oracle`, which answers investigations, generates external reports
and computes evaluation metrics. Learners and policies see features, the transaction graph and the (possibly wrong)
outcomes that have been returned. `tests/test_leak.py` re-runs every policy after rewriting the labels of all
accounts it never investigated and checks that every selection is unchanged (`results/leak_test_final.txt`).

## Setup

```
pip install -r requirements.txt
```
Then download the public datasets and prepare them as described in [`data/README.md`](data/README.md).

## Running

One simulation:
```
python sim.py --data hi --policy risk --seed 0 --tag main --cfg '{"use_cleared": true}' --name hi_riskC
```
Options: `--data {paysim,hi,li,elliptic}`, `--policy {risk,unc,randrisk,div,c2al,random,pax}`,
`--cfg` (JSON overrides of the simulator/learner, e.g. `D`, `beta`, `kappa`, `use_cleared`, `rand_neg`, `naive`),
`--prm` (JSON PAX hyperparameters `eps`, `lam`, `gamma`, `xpool`), `--t_start/--t_end` (rounds).
Each run writes `results/<tag>/<name>_s<seed>.json` (per-round log, detections, hold-out AP checkpoints).

All experiments are listed as job files; run them in parallel with
```
python runjobs.py jobs/<file>.txt 4
```

| Job file | Paper | Content |
|---|---|---|
| `jobs_dev*.txt`, `jobs_devC.txt` | Sec. 5.2 | development-window tuning of PAX (seeds 100-102); winners via `pick_dev.py`, `pick_devC.py` |
| `jobs_main.txt` | Tables 4, 7; Fig. 3 | all policies, standard PU learner, 10 seeds |
| `jobs_mainC.txt`, `jobs_mainC2.txt` | Tables 4, 7; Fig. 1 | risk-only and PAX with the cleared-as-negative learner, 10 seeds (tag `mainC`) |
| `jobs_mainCx.txt` | Table 7 | uncertainty and randomized risk with the cleared-as-negative learner, 5 seeds |
| `jobs_mech.txt` | Tables 5, 6; Figs. 1, 2 | random-negative control; delay/miss grid on HI-Small |
| `jobs_abl.txt` | Table 8 | one-factor ablations (HI-Small, Elliptic) |
| (in `jobs_mainC.txt`, `jobs_mainC2.txt`, tag `ablP`) | Table 6; Fig. 2 | delay, miss-rate and budget grid on PaySim, both learners |
| `jobs_pilot.txt` | - | PaySim pilot (not reported in the paper) |

## Analysis

```
python main_analysis.py main pax          # Table 7 (standard learner), Wilcoxon + Holm
python main_analysis.py mainC paxC        # cleared-as-negative runs
python main_analysis.py mainCx uncC
python cmpC.py                            # learner comparison (Table 4 p-values)
python abl_analysis.py                    # Table 8
python mech_analysis.py                   # Tables 5 and 6
python gen_tables.py; python tables_static.py
python figs.py; python figs2.py           # figures/
```
`results/` contains every per-run JSON used in the paper, so all analysis scripts run without re-simulating.

## License

MIT (see `LICENSE`). The datasets keep their original licenses and are not redistributed here.
