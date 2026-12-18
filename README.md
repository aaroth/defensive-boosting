# Defensive Boosting for Online Probabilistic Forecasting

Georgy Noarov and Aaron Roth, ICLR 2027.
[Paper and reviews](https://openreview.net/forum?id=vBwRAh5nc2) |
[ICLR release with extended results](https://github.com/aaroth/defensive-boosting/releases/tag/iclr2027) |
[Earlier arXiv preprint](https://arxiv.org/abs/2608.13554)

The [Defensive Booster](experiments/algorithms.py) combines one online
learner for the weak class with two scalar learners. This repository includes
the strongly adaptive variant, comparison methods, synthetic generators,
and loaders for the real streams. The ICLR experiments use a different
evaluation protocol from the preprint. See [ARXIV.md](ARXIV.md) for the
original experiments and environment.

## Rebuild the eight tables and six figures

From a checkout of the `iclr2027` tag or the expanded release ZIP, run
these commands in its top-level directory. Use Python 3.12. No datasets,
training, or network access are required after installation.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/verify_revision_archive.py
python iclr2027/render_revision.py
python scripts/verify_revision_archive.py --tables
python -m unittest discover -s experiments -t .
```

The renderer writes to `iclr2027/figures/final/`. It records the input
hashes in `provenance.json`. The verifier checks the inputs, recomputes
losses from saved scores and outcomes, and, with `--tables`, compares all
eight generated LaTeX tables byte for byte with the paper. Plot rendering
can depend on installed fonts. The paper uses PDF plots except for
`recovery.png`. The numeric suffix in a method name, e.g. OGB-100, denotes
the number of learners per ensemble.

| Paper result | Generated files |
| --- | --- |
| Stationary streams and ensemble sizes | `finite_table.tex`, `finite_full_table.tex`, `counts.pdf` |
| Changing stream and timing | `mixed_classifier_table.tex`, `mixed_table.tex`, `mixed.pdf`, `recovery.png` |
| Local hard-core witnesses and interval resets | `local_witnesses.pdf`, `turnover.pdf` |
| Real classification streams | `threshold_table.tex`, `real_table.tex`, `real_blocks_table.tex`, `reliability.pdf` |
| Bounded regression | `regression_table.tex` |

The Git checkout includes the rendering inputs and six real-data configurations
under `iclr2027/reference/`. The verifier checks 40 compact traces and 80
scored intervals. The **[standalone ZIP](https://github.com/aaroth/defensive-boosting/releases/download/iclr2027/defensive-boosting-iclr2027.zip)**
contains the same code but replaces that subset with the full collection
of archived records under `experiments/out/`. Its `MANIFEST.sha256` covers
the packaged files. Its verifier checks 115 traces and 530 intervals.
`ARCHIVE_CONTENTS.json` lists retained arrays, scored intervals, and the
original and compact file hashes. Not every original trace is included.
The validation and evaluation summaries are retained, including sensitivity
checks. Source snapshots reflect the code at training time. Neither version
ships raw datasets or feature matrices.

## Train from scratch

First try a short synthetic run. Each launcher command below prints the jobs;
omit `--execute` for a dry run. Use a new directory **outside** this checkout.
The launcher copies the experiment modules there so it will not overwrite
the saved results. The smoke run checks the pipeline, not paper accuracy.

```sh
python scripts/reproduce_revision.py --suite smoke --workdir ../db-smoke --execute
```

For the paper runs, use the *same* work directory across suites. These
commands are much slower than rendering from saved results. The real suite
downloads public datasets and keeps them under the work directory. The
tree diagnostics are separate from the table and figure inputs. Run timings
last, with no other jobs running.

```sh
python scripts/reproduce_revision.py --suite stationary --workdir ../db-run --execute
python scripts/reproduce_revision.py --suite mixed --workdir ../db-run --execute
python scripts/reproduce_revision.py --suite real --workdir ../db-run --execute
python scripts/reproduce_revision.py --suite trees --workdir ../db-run --execute
python scripts/reproduce_revision.py --suite timings --workdir ../db-run --execute
python iclr2027/render_revision.py --workdir ../db-run
```

The last command redraws the paper using newly trained models, including
new machine-dependent timings. It replaces local renderings, not the saved
inputs. Rerun the renderer without `--workdir` to restore the paper tables.
The published timings are medians over three isolated replays of seed 10
on 30,000 rounds. They include predicting, updating, and recording the
forecast, not preprocessing. Retained model size is not peak memory.

The default is one worker. `--workers` sets parallelism for the synthetic
runners. For the budgeted fits, `--minutes` sets a time budget per training
stage, not for the entire suite. If interrupted, repeat with the same code,
parameters and directory. For a different code version use a new workspace.
See [experiments/README.md](experiments/README.md) for individual runners.

## Protocol and interpretation

Every method predicts before seeing the current label. On stationary
synthetic and real streams, the first 10% of rounds initialize the learners;
the next 10% select hyperparameters by average squared loss. We score the
last 80%, with continued online updates. For the changing stream, we select
during the first cycle after the first T/30 rounds and score the second.
We do not shuffle real data. Standard errors describe variation across
synthetic seeds, not independent repetitions of a real stream.

The experiments are exploratory. Direct predictors can be strong:
on Electricity and Occupancy, fitting logistic or squared-loss regression
to the threshold rules beats every booster in that comparison. The
shallow-tree experiments test a heuristic and do not assume that trees
satisfy the paper's regret guarantee.

## Citation

```bibtex
@inproceedings{noarovroth2027defensive,
  title     = {Defensive Boosting for Online Probabilistic Forecasting},
  author    = {Georgy Noarov and Aaron Roth},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=vBwRAh5nc2}
}
```

The code is released under the [MIT License](LICENSE).
