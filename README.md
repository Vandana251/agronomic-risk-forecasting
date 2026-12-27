# Calibo UC04 · Agricultural crop stress and yield risk

**Start with [the offline queue](review.html)** after extracting the entire ZIP. Open the page in a modern browser with JavaScript enabled. Search by plot or record, filter by farm and evidence state, and choose a row for its seven-day estimates, limitations and sensor sensitivities. The complete viewer works locally without a server.

[Executive summary](reports/executive_summary.md) · [Readiness assessment](reports/readiness_assessment.md) · [Verification table](reports/verification.csv) · [File inventory with SHA-256](reports/manifest.csv)

## Decision

Defer live use. The historical replay ranks 70,263 of 468,421 observations. It is a simulation. On later dates the policy captured 26.4% of known events. The nominal 90% loss interval covered only 0.88% of outcomes with loss at or above 20%. Confirm uncertain evidence and audit misses even in the lower-risk group. These results cannot support treatment or diagnosis.

## Reproduce the project

The included notebooks have saved outputs. To regenerate them, use a freshly extracted copy of this directory on macOS or Linux with Python 3.12. The runner writes generated files in place. Keep roughly 3 GB free memory and 2 GB free disk space. The reference environment is recorded in [environment.json](reports/environment.json). Dependency installation requires access to Python packages.

Run from the extracted Calibo_UC04 directory.

```bash
python3.12 check_integrity.py
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
```

The first command checks the extracted files before any outputs are regenerated. It uses the Python standard library. The runner uses the active Python interpreter and isolated Jupyter kernels over local IPC. It executes notebooks 01 through 05 in order, saves all results, records timing and checks the package. To recheck an existing run, use `python verify.py`. Run one pipeline at a time. For interactive use choose the same environment in a notebook editor and start at 01. The completed run log and automated verification are produced by the runner. Load only trusted joblib artifacts. The original JSON is one array with one object per line. The reader validates that framing and the expected 500,000 entries.

| Notebook | Work | Output to inspect |
|---|---|---|
| [01](notebooks/01_Data_Reconciliation_and_Audit.ipynb) | Raw deliveries, duplicates and admission | [Disposition](reports/disposition.csv), [conflict ledger](data/outputs/duplicate_conflicts.csv) |
| [02](notebooks/02_Feature_Engineering_and_Plot_Segmentation.ipynb) | Prior visits, screened text, patch statistics, grouping | [Field guide](data/outputs/feature_dictionary.csv), [groups](data/outputs/plot_segmentation_summary.csv) |
| [03](notebooks/03_Multimodal_Ablation_and_Modeling.ipynb) | Two targets, calibration, ablation and replay | [Comparison](reports/model_comparison.csv), [held-out scores](data/outputs/model_predictions.parquet) |
| [04](notebooks/04_Cost_Optimization_and_Review_Queue.ipynb) | Review capacity and costs | [Full queue](data/outputs/final_review_queue.csv), [forward test queue](data/outputs/forward_test_queue.csv), [strategies](data/outputs/strategy_cost_comparison.csv) |
| [05](notebooks/05_Failure_Analysis_and_Readiness_Tests.ipynb) | Stress testing and release decision | [Errors](data/outputs/subgroup_errors.csv), [injection tests](data/outputs/adversarial_tests.csv), [release gates](reports/release_decision.csv) |

## Which evidence to use

- **Forward performance** comes from the temporal test after the seven-day gap. The separate unseen test excludes 3,920 plots from fitting, calibration and selection. These tests use the fixed B benchmark. Validation blocks are internal to development. See [split counts](reports/split_summary.csv). The embargo row combines two disjoint date ranges.
- **The historical queue** covers every eligible record using independent plot folds. Its fitted models can use records from other plots later in the period. It cannot be interpreted as a deployable backtest. Its split column records original benchmark membership. Its fold and config columns identify the replay model. Use the forward queue to inspect time-separated decisions.
- **Cost** assumes that reviewing an event avoids a 60-unit miss charge, that every visit costs 1 and that a false alarm adds 4. The guarded score subtracts a calibration allowance from modeled savings. Straight probability ranking has slightly lower accounted costs on both tests. Missing labels do not influence ranking. Actual cost fields are intentionally blank for the full replay. Test cost bounds handle unknown labels. [Labelled-only sensitivity](data/outputs/labelled_strategy_costs.csv) recalculates capacity on the restricted cohort.
- **Prediction fields** use probabilities from 0 to 1 and loss percentages from 0 to 100. Lower and upper are nominal 90% marginal loss bounds. Evidence flags describe completeness and calibration. A high flag does not guarantee an event. The two sensor sensitivities in the queue use percentage-point differences against a training-median replacement. No causal effect is implied.
- **Provenance** is anchored by one-based source_row in the raw array. Original data, PDF and pasted specification are in data/original. Business_Context.json and separate dataset notes were unavailable. G01–G08 are an inferred reference set. Ambiguous dates and unverified farms stay outside scoring. Raw notes in audit files are untrusted text. No outside text service is used.
- **Storage** uses data/processed for reconciled data, separate targets, feature rows, ablation predictions and cross-fitted scores. All record joins use record_id. Predictions and decisions are in data/outputs. NA entries in subgroup rates mean an unavailable denominator. A header-only growth inconsistency file means zero mismatches in eligible adjacent pairs.
- **Models** use matching names in classification, regression and preprocessing. A through D and Linear are benchmark bundles. The group files produce the full replay. Inner files document selection without each scored fold. The preprocessing bundle contains feature order, fitted vocabulary if applicable, calibration map, loss radius, calibration margins and training ID hash. Tree models handle missing numeric values directly. Use src/modeling.py functions restore and score on ordered engineered rows.
- **Implementation** lives in src. Notebook cells orchestrate auditable functions. The supplied six routine note phrases and shape checks are simulation-specific. New wording is withheld. Every fit uses a fixed seed of 404. Small differences in numeric libraries, memory and elapsed time are possible.
- **Performance** is in [stage benchmarks](reports/benchmarks.csv), [model runtime](reports/model_runtime.csv), [notebook execution](reports/execution.json) and [end-to-end measurements](reports/end_to_end.json). Wall time covers all five notebook runs including exports and excludes verification and ZIP compression. Peak RSS samples include the runner and its children and can double-count shared memory. The manifest lists every deliverable except itself with its size and digest.
