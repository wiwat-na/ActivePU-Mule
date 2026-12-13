# Protocol v4 (revision 3) — frozen before any v4 test-window run

Written 2026-12-12 before launching any Study 2 test-window run under v4. Development-window runs (seeds 100–102,
rounds before the evaluation start) were used only for the choices listed under "Development choices". The SHA-256
of this file, of sim.py and of the job files is recorded in results/protocol_v4_manifest.json at freeze time.

## Changes from v3
1. **Event ledger.** Every investigation is logged as (account, selection round, arrival round, outcome, active at
   selection, credited); every external report as (account, round). Pending investigations are a job registry J,
   separate from the label states U / N / P (an external report may move a pending account into P; its job stays in J
   until the outcome arrives and is then ignored for the label state).
2. **Detection credit (evaluation only).** Primary endpoint, *first discovery*: an own confirmation of an account
   that was an active mule at its selection round, arriving no later than any external report of the account
   (outcomes of round t are processed before reports of round t), credited once per account. Secondary endpoint,
   *operational yield*: the same without the report condition. Selections are unaffected (checked: identical to v3).
3. **PaySim preprocessing.** Account index in order of first appearance in time (as HI-/LI-Small in v3); dataset
   "paysimc". The v3 PaySim index enumerated all senders before all receivers of the full file.
4. **Clearance-aware selection rule (policy, observable only).** A cleared account re-enters the candidate pool only
   after at least k new transactions (in- or outgoing) since its clearance; k chosen on development windows with
   the standard PU learner (the policy-only arm), from {1, 3, 10, never}; ties → larger k.

## Learning × policy factorial (A04)
A = standard PU + original cool-down; B = standard PU + clearance-aware rule; C = cleared-as-negative + original
cool-down; D = cleared-as-negative + clearance-aware rule. Risk ranking, B = 100, four datasets, seeds 20–39.
- Primary contrast: D − B (learning effect given the clearance-aware rule), detections (first discovery), paired by
  seed, relative difference with 95% bootstrap CI, exact sign-flip test, Holm across the four datasets.
- Secondary (descriptive, reported with CI): B − A (policy effect), C − A, D − C, C − B (operational alternatives,
  not a pure learning effect), interaction (D − B) − (C − A).
- Equivalence (pre-specified margin): D vs B equivalent if the 90% CI of the difference lies within ±5% of the B mean.
- Additional outcomes: operational yield, yield per investigation, repeat-investigation share, unique accounts
  investigated, false confirmations, mean pending, precision of the selected set.
- Decision rule (from the reviewer's report): if D − B is practically and statistically positive, keep the learning
  contribution; if unclear, report the uncertainty; if B is equivalent to or better than D, reposition the paper.

## Risk-estimator learners (B01)
Development-only sensitivity: nnPU over width {32, 64, 128} × epochs {20, 50} × learning rate {1e-3, 3e-4}
(12 configurations); nnPNU and noise-aware nnPNU over 12 configurations drawn once (random seed 2026) from the
same grid × η {0.25, 0.5, 0.75}, always including the v3 default. Prior as tuned in v3 (re-tuned on paysimc).
Criterion: area under the cumulative-detection curve on development rounds, seeds 100–102. Winners are used on the
test window unchanged.

## Everything else
As protocol v3 (fixed B = 100, causal preprocessing, Holm families, seeds 20–39 for main runs, 20–24 for grid and
scenarios). The β × B grid, scenarios, FX/horizon checks and replay are rerun under v4 credit where they report
detections. Replay logs come from v4 standard-PU runs.
