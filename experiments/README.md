# Online Boosting Experiments

For the ICLR paper, start with the [reproduction instructions](../README.md).
The [ICLR experiments](#iclr-experiments) below describe individual
runners. Run them in a fresh workspace, not the published results archive.

## Earlier arXiv experiments

The first part of this document covers the original protocol and uses
the [preprint environment](../ARXIV.md).

This package compares eight main online binary-prediction procedures on shared datasets and includes the strongly adaptive extension studied in the appendix:

- `defensive`: the Defensive Booster in `boosting.tex`.
- `adaptive_defensive`: the strongly adaptive Defensive Booster, enabled with
  `--adaptive-defensive`.
- `unboosted`: a single online squared-loss regressor over the same weak class.
- `unboosted_cls`: a single binary classification learner of the kind used by the classification boosters.
- `ogb`: online gradient boosting for squared loss, specialized from Beygelzimer, Hazan, Kale, and Luo.
- `bbm`: Beygelzimer, Kale, and Luo Online BBM, the optimal-rate binary online boosting baseline.
- `adaboost_ol`: the importance-weighted AdaBoost.OL.W algorithm of
  Beygelzimer, Kale, and Luo.
- `osboost`: Chen, Lin, and Lu online SmoothBoost with the online convex programming combiner and importance-weighted weak-learner updates.
- `brier_aggregator`: an exponential-weights aggregator over OGB, Online BBM,
  AdaBoost.OL, and OSBoost under Brier loss. It combines their forecasts before observing
  the current label and updates its weights afterward. It runs all four
  ensembles.

The output also includes `bbm_vote`, an appendix diagnostic that interprets
Online BBM's normalized raw vote as a probability. The primary Online BBM
baseline remains the hard prediction specified by the algorithm.

Run a smoke test:

```bash
python3 -m experiments.run --quick
```

Run the default suite:

```bash
python3 -m experiments.run --T 3000 \
  --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19
```

Run an ensemble-size sweep:

```bash
python3 -m experiments.run --T 3000 \
  --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 \
  --stream-filter binary_aggregation \
  --learner-sweep 1 5 20 100 --out experiments/out/sweep
```

Run the one-at-a-time hyperparameter sensitivity check:

```bash
python3 scripts/run_sensitivity.py
```

Run the real-data suite used in the paper:

```bash
python3 -m experiments.run --suite real --real-dim 128 \
  --seeds 0 --out experiments/out/real_full
```

Run the appendix comparison between the basic and strongly adaptive variants:

```bash
python3 -m experiments.run --suite real --real-dim 128 \
  --seeds 0 --adaptive-defensive \
  --algorithm-filter defensive adaptive_defensive \
  --out experiments/out/adaptive_real
```

Run the controlled-drift appendix benchmark:

```bash
python3 -m experiments.run --suite drift --seeds 0 \
  --adaptive-defensive \
  --algorithm-filter defensive adaptive_defensive \
  --out experiments/out/adaptive_drift
```

Run the bounded-regression appendix benchmark:

```bash
python3 -m experiments.run_regression \
  --ogb-learners 100 --out experiments/out/regression
```

This comparison uses Appliances Energy Prediction, hourly Capital Bikeshare
demand, and Metro Interstate Traffic Volume. Each stream remains in timestamp
order. Fixed target intervals are declared before the run, the first 10% of
observations initialize every method, and losses are measured on the remaining
90%. The loaders add calendar and lagged-target features, standardize numeric
contexts using only earlier observations, and never redistribute the data.
The regression runner compares the Defensive Booster with 100-stage OGB over
the same Euclidean linear weak class; unboosted regression and the mean of
previously observed outcomes are included as controls.

The real-data loaders require `numpy`, `pandas`, `scipy`, and `requests`.
They download Bank Marketing, Electricity, Airlines, and Occupancy Detection,
then evaluate each stream in its released chronological order without
shuffling.  The three Occupancy Detection files are merged by timestamp.
Numeric features are standardized using only means and variances from earlier
contexts; the current value is added to those statistics after it is encoded.
The `drift` suite downloads the five balanced INSECTS optical-sensor streams
through the public URLs maintained by River.  It preserves each released
order and uses the same fixed binary target on every variant: identify
*Aedes albopictus* (either sex) versus *Aedes aegypti* or *Culex
quinquefasciatus*.  No drift markers or future labels are supplied to either
algorithm.

The runner reports loading and per-run progress by default, including elapsed
time. Pass `--no-progress` for quiet batch runs.

Raw and processed datasets are cached under `experiments/data/`, which is
ignored by git.

Outputs are written under `experiments/out/`.  The runner produces:

- `summary.csv`: one row per `(stream, algorithm, seed)`.
- `aggregate.json`: means and standard errors by dataset and algorithm.
- `run_config.json`: the complete command-line configuration.
- `environment.json`: git, Python, platform, and package-version provenance.
- `traces.npz`: per-round scores and losses.
- `plots/*.png`: cumulative error/loss curves with standard-error bands,
  defensive-certificate diagnostics, and compute-sweep plots when requested.
  Runs containing both defensive variants also produce the fixed-window
  `adaptive_real_brier.png` comparison.  The drift suite additionally produces
  `adaptive_insects_brier.png`, whose vertical lines mark the change points
  published with the INSECTS benchmark.
  The hard-label unboosted classifier is omitted from Brier plots for scale,
  but remains in classification/randomized-error plots and all tables.

The synthetic summary also reports the unrestricted offline least-squares
span score and a representation norm that places that score in the comparator
class of the paper's span theorem.  Finite coordinate classes use the
coefficient `l1` norm; Euclidean linear classes use the `l2` norm.  The score
is not clipped before its normalized squared loss is evaluated.

The algorithms encode labels as `{-1,1}` and represent prediction scores in
`[-1,1]`.  Reported loss is Brier loss for the associated probabilities
`p=(score+1)/2`, i.e. one quarter of signed squared loss.

No plotted experiment chooses parameters by optimizing observed performance
on an individual dataset. Each algorithm family uses a predeclared rule. The Defensive Booster uses the two parameter-free
scalar adaptive-OGD updates specified in `boosting.tex`.  Defensive Booster,
unboosted regression, and OGB share a second-order linear-loss oracle: adaptive
entropy-FTRL for finite classes and projected adaptive gradient ascent for
Euclidean linear classes.  OGB, Online BBM, AdaBoost.OL, and OSBoost all use 100 weak
learners in the main runs, or the requested values in a learner-count sweep;
OGB uses the theory-suggested stage step `(log N)/N` for `N > 1` and step `1`
for `N = 1`. Online BBM and OSBoost use a known guaranteed classification
advantage on a synthetic stream when one is available: `gamma=0.08` on binary
aggregation and `gamma=0.1` otherwise. Each paper defines gamma as the
improvement over error `1/2`; the corresponding signed correlation is
`2*gamma`. The finite classification learners used by unboosted
classification, Online BBM, AdaBoost.OL, and OSBoost share the horizon-aware Hedge rate
`min(0.5, sqrt(8 log(n_experts) / T))`; their linear counterparts share the
same weighted projected-perceptron update.

The synthetic datasets are designed to separate the guarantees:

- `binary_aggregation`: the displayed class contains 100 opposite pairs of
  binary weak rules. One hidden orientation from each pair is useful. Half the
  rounds make all 100 useful orientations correct; the rest cycle through
  balanced patterns in which 58 are correct. Random sign flips and a column
  permutation hide the useful orientations. Every reweighting has weak-class
  edge at least `0.16`, no individual rule is perfect, and averaging all 200
  displayed rules gives zero. Cyclic symmetry gives an exact `0.0860`
  Brier-loss floor for every fixed affine span score.
- `planted_decoy_margin`: a large finite class contains one sign-perfect heterogeneous-margin weak rule among many decoys, giving a weak-to-strong favorable regime for OSBoost.
- `heterogeneous_margin`: a one-rule sanity check where smooth weak learning holds, but the one-dimensional span still has constant squared loss.
- `linear_span_fallback`: the weak class is the infinite Euclidean linear ball; the smooth weak-learning condition fails on near-margin subsets, but a scaled linear span predictor is accurate.
- `mixed_linear_random_label_mixture`: labels are independently randomized on 35% of rounds. The weak class is the Euclidean unit ball of linear predictors; the randomized rounds give a smooth, low-edge weighting, while span prediction remains useful on the structured component.
- `random_labels`: neither condition helps; this is a negative control.

## Algorithm provenance

- `defensive` implements the Defensive Booster from `boosting.tex`.
- `adaptive_defensive` implements Section 5 using the canonical dyadic interval
  family.  At each scale it runs a fresh copy of the same second-order oracle,
  and it aggregates the active copies using Adapt-ML-Prod (Algorithm 2 of
  Gaillard, Stoltz, and van Erven) with their sleeping-expert confidence
  reduction.  Linear and finite-class states are vectorized across scales;
  this changes runtime but not the per-scale updates.
- `unboosted` runs one online squared-loss learner over the same weak class.
- `unboosted_cls` runs one copy of the same online binary classifier used as a weak learner by Online BBM, AdaBoost.OL, and OSBoost.
- `ogb` implements Algorithm 1 of Beygelzimer, Hazan, Kale, and Luo, "Online Gradient Boosting", specialized to one-dimensional squared loss with predictions projected to `[-1,1]`.
- `bbm` implements the Online BBM algorithm of Beygelzimer, Kale, and Luo, "Optimal and Adaptive Algorithms for Online Boosting", using the importance-weighted variant.  BBM outputs hard binary predictions; its reported Brier score is the Brier score of the induced `0/1` probability forecast.
- `adaboost_ol` implements the importance-weighted AdaBoost.OL.W variant from
  the same paper. Projected OGD learns the logistic coefficient of each weak
  learner, and exponential weights aggregate the partial ensembles. The
  reported probability is the algorithm's probability of predicting `1`;
  randomized error is the expected error of its randomized classifier.
- `osboost` implements Algorithm 1 of Chen, Lin, and Lu, "An Online Boosting Algorithm with Theoretical Justifications", using the SmoothBoost-style weights and the OCP simplex combiner.  As in their experiments, weak learners receive importance-weighted updates rather than sampled updates.
- `brier_aggregator` runs OGB, Online BBM, AdaBoost.OL, and OSBoost in parallel. Before the
  current label is revealed, it averages their probability forecasts using
  exponential weights computed from earlier Brier losses; after observing the
  label, it updates those weights. With four `N`-learner constituents it
  maintains `4N` weak learners.
- `bbm_vote` is a diagnostic, not a separate trained algorithm: it scores
  Online BBM's normalized raw ensemble vote as a probability. Online BBM's
  specified hard prediction remains the primary baseline.

The baselines are therefore intentionally theory-facing rather than tuned production implementations.

The tracked files in `experiments/reference/` contain the aggregate metrics
reported in the paper.  `scripts/check_results.py` compares a new
`aggregate.json` against one of these references while ignoring machine-specific
runtime fields.

## ICLR experiments

The ICLR experiments select parameters on a chronological validation prefix
and score on later rounds. The real-data runner is
`python3 -m experiments.run_revision`; it preserves all validation candidates,
freezes selections before evaluation, saves prediction traces, and supports
resuming runs with identical inputs and source code. A separate report command
collects completed runs without selecting methods by test performance:

```sh
python3 -m experiments.report_revision \
  experiments/out/revision/controls_v2 experiments/out/revision/linear_v1 \
  --out experiments/out/revision/report
```

These runs use a different scored segment from the preprint. Do not merge
their numerical results into the original tables without identifying the
changed evaluation protocol. The launcher includes the other four real-data
configurations in the same report, including the threshold comparisons.

## Exploratory Nonlinear Oracles

These experiments use weighted online classification trees as heuristic linear-loss oracles;
we do not claim worst-case regret for those tree learners.

Use an isolated Python 3.12 environment for this optional experiment suite:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/requirements-trees.txt
.venv/bin/python -m unittest experiments.test_trees experiments.test_revision

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_trees \
  --datasets electricity bank occupancy tree_single tree_majority tree_noisy \
    tree_drift tree_probabilities affine_probabilities logistic_probabilities \
  --rounds 15000 --workers 3 --out experiments/out/trees/ht_screen

MPLCONFIGDIR=.mplconfig .venv/bin/python -m experiments.report_trees
```

The first 10% of each stream initializes the models and input encodings. The
next 10% selects hyperparameters; the remaining 80% measures prediction-before-
update performance. All real streams retain their released temporal order.
`--seeds 0 1 2 3 4` repeats synthetic streams, not the fixed real datasets.
`--kind efdt` revisits splits, and `--kind hat` uses drift-adaptive trees with
bootstrap sampling disabled. `--depths`, `--graces`, `--counts`, and
`--families` control the search. Every changed protocol requires a new output
folder; invocations with identical configuration and source code resume completed
checkpoints. Use a fresh output folder when rerunning after code changes.

`defensive_adaptive` and `ogb_adaptive` denote an additional evidence-scaled
leaf-output heuristic for HT/EFDT. They do not denote the paper's strongly
adaptive interval algorithm.

The output stores every validation score, frozen selections, per-round forecasts,
source snapshots, package versions, and final node counts. The report verifies
metrics against the saved forecasts and checks that selection used validation
loss. Parallel-run timings are exploratory; use one worker and repeated isolated
finalist runs before making runtime claims. Synthetic standard errors describe
seed variability, not independent repetitions of a real data stream.

To time selected models after other experiment processes have finished:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=.mplconfig \
  .venv/bin/python -m experiments.benchmark_trees \
  --dataset-dir experiments/out/trees/bands_repeats/bands_drift_seed0 \
  --repeats 3 --out experiments/out/trees/report/isolated_timing.json
```

The benchmark replays the full stream and requires exact agreement with the
stored forecasts. Its timer covers the evaluation suffix only.

### Reduction and matched-readout diagnostics

Use the same isolated tree environment for the following budgeted runners:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_mechanisms \
  --out experiments/out/mechanisms/finite_v2 --minutes 60 --workers 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_matched_trees \
  --out experiments/out/mechanisms/matched_v1 --minutes 60 --workers 3
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.replay_tree_regret
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.report_mechanisms
MPLCONFIGDIR=.mplconfig .venv/bin/python -m experiments.plot_mechanisms
```

The budget is checked every 100 rounds. Completed fits and selected trajectories
are saved atomically. Repeating the same command resumes completed work; changes
to source or scientific settings require a new output directory. Both validation
protocols in the matched-tree experiment are retained. All readouts use the
same pre-update hard/soft signal convention, and each residual-trained variant uses its own
forecast residual. Only residual training with the defensive readout is the
original algorithm. The other crossed variants are heuristic ablations.

The remaining follow-ups use the same frozen contexts and prefix-selection
rules. The mixed stream cycles through deterministic majority, noisy affine
probabilities, and fair coins; the evaluation cycle changes relevant coordinates.
Models never receive the phase boundaries. Both direct squared and logistic
controls also receive the dyadic interval wrapper.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_mechanisms --counts 5 100 \
  --out experiments/out/mechanisms/finite_counts --minutes 60 --workers 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_followup --suite mixed \
  --out experiments/out/mechanisms/mixed_reproduction --minutes 60 --workers 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_followup --suite trees \
  --out experiments/out/mechanisms/tree_reproduction --minutes 60 --workers 2
```

The current mixed runner includes the later-added `dyadic_logistic` control.
Historical results retain the first seven families in `mixed_v1` and that
additional control in `mixed_logistic`, each with its own source snapshot.
Use a new output folder when reproducing with current code. After all
three synthetic suites have completed in a reproduction workspace, the
full traces there can be audited and plotted with:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.report_followup
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.run_ogb_sensitivity
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.report_followup
MPLCONFIGDIR=.mplconfig .venv/bin/python -m experiments.plot_followup
```

The audit deduplicates repeated one-copy controls across learner-count batches
instead of treating them as extra seeds. After all experiment processes finish,
`python -m experiments.benchmark_followup` times three exact replays per selected
model using the same full-history timer. Its memory figures estimate retained
Python/NumPy model state, not process RSS or external-library allocation peaks.

The interval aggregator follows Algorithm 2 and the confidence reduction in
[Gaillard, Stoltz, and van Erven (2014)](https://proceedings.mlr.press/v35/gaillard14.html).
Strong adaptivity is a general-purpose idea, not unique to DB; see
[Daniely, Gonen, and Shalev-Shwartz (2015)](https://proceedings.mlr.press/v37/daniely15.html).
The logistic specialists optimize logistic loss while the aggregation rule uses
the Brier-loss gradient. We use this as an adaptive empirical control, not as a
claim of a new Brier-regret theorem for logistic regression.

The OGB sensitivity diagnostic evaluates all already-declared stage rates and
reports the fixed `log(N)/N` choice separately, without choosing a test-best
rate. That choice is explicitly discussed after Theorem 1 of
[Online Gradient Boosting](https://proceedings.neurips.cc/paper_files/paper/2015/file/0a1bf96b7165e962e90cb14648c9462d-Paper.pdf).
The original prefix-selected table is preserved, including cases where a
near-perfect prefix score at stage size 1 does not transfer to the test suffix.

### Final schedule and adaptive-ensemble checks

The controls replay the
original selected adaptive models with specialist-state logging, shift every
adaptive method's dyadic calendar by the same fixed 1024 rounds, and retain
both original and reselected prefix parameters. A separate known-boundary
logistic restart is explicitly a diagnostic, not a deployable baseline.

The ensemble control puts independent complete OGB models inside the same
dyadic forecast aggregator used for the direct controls. It tests N=20/100,
retaining both prefix-selected and fixed-default stage rates. Vectorization
shares feature values and batches oracle states; tests compare predictions and
shrinkage states with independent copies of the original OGB implementation.

These commands require the archived mixed-run selections from `mixed_v1` and
`mixed_logistic`. Output source snapshots must match to resume an existing run;
use new output folders after changing the runner or its dependencies.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_turnover --suite controls --workers 2 \
  --out experiments/out/mechanisms/turnover_controls
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_turnover --suite ensembles --workers 2 \
  --out experiments/out/mechanisms/turnover_ensembles
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.report_turnover
MPLCONFIGDIR=.mplconfig .venv/bin/python -m experiments.plot_turnover
# Run only after all experiment workers have exited:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.benchmark_turnover
```

The report verifies data/source/trace hashes, validation selection, original
forecast replay, and losses recomputed from traces. Turnover summaries compare
500 rounds on either side of the large reset; figure curves instead use trailing
250-round windows. Bands and table errors are one standard error across five
seeds. Calendar offsets, validation protocols, and OGB reference choices are
reported separately, never selected using evaluation losses.

### Classification boosters on the changing stream

Run from the project root after generating the original mixed-stream manifests
in `experiments/out/mechanisms/mixed_v1`. The runner verifies the contexts,
labels, and phase boundaries against those manifests. It calls the same finite
classification learners as the stationary experiments. It fits OSBoost, Online
BBM, and AdaBoost.OL.W continuously from round one, with 100 stages and a
20-stage sensitivity check, at both original horizons on seeds 10 through 14.
For each ensemble size, OSBoost and BBM select their target advantage from
0.025, 0.1, and 0.2 by first-cycle Brier loss; AdaBoost.OL.W has no such
parameter. The models are neither restarted nor given phase boundaries.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.run_mixed_classifiers --workers 6
MPLCONFIGDIR=.mplconfig .venv/bin/python -m experiments.report_mixed_classifiers
```

The report also uses the selected OGB traces from `turnover_ensembles`.
Under `experiments/out/mechanisms/mixed_classifiers` it produces
`report.md`, seedwise metrics, means and standard errors, paired differences
against basic and adaptive DB, and a rolling Brier/classification-error plot.
The primary endpoint is mean Brier loss over the entire second cycle;
phase and first/last-500 results describe when differences arise. The three
new baselines are the published boosters, not interval-restarted variants.

The finite classification boosters batch their Hedge states by stage. Their
importance weights depend on prefix votes computed before the round's weak
learner updates. To compare each selected batched run with the original saved
forecasts, rerun `experiments.run_mixed_classifiers` with `--verify-cached`.

To reproduce the entire changing-stream timing table, wait for all training workers to exit, then run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m experiments.benchmark_mixed_classifiers
```

This uses the same timer as `benchmark_turnover`: three sequential, full-stream
replays per method on seed 10 at 30,000 rounds, timing all twelve methods in
one process. It verifies every replayed forecast against the selected trace
and writes all 36 durations,
their per-method medians, and final state sizes to `mixed_classifiers/timing.json`
under `experiments/out/mechanisms/`.
