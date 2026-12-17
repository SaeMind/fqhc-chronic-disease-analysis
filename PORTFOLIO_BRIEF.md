# Portfolio Project Brief: FQHC Chronic Disease Analysis

## Scope

Research demonstration of visit-level chronic disease classification and SHAP model explanations using the CDC NAMCS Health Center dataset. Not a prospective risk-prediction validation or deployed clinical tool.

## Evidence-backed results

The committed `outputs/model_performance_summary.csv` records the following internal evaluation metrics (rounded):

| Model | F1 | AUROC |
|---|---:|---:|
| Diabetes | 0.428 | 0.884 |
| Hypertension | 0.622 | 0.928 |
| Mental health | 0.520 | 0.853 |
| High complexity | 0.726 | 0.835 |
| Multimorbidity | 0.709 | 0.934 |

The diabetes-specific report (`outputs/diabetes_classification_report.json`) records 503,799 visits in the feature extract, a 25% held-out test split, recall 0.875 and precision 0.283. See the report for hashes, split details, and library versions. These are visit-level retrospective results and are not evidence of clinical effectiveness, generalization across health centers, or causal effects.

## Resume-ready scope

Built a research demonstration using CDC NAMCS Health Center visit data, comparing random forest, gradient boosting, and logistic regression classifiers and developing a local Streamlit dashboard for SHAP explanations.

## Limitations and next steps

- The internal split is not external, prospective, or site-held-out validation.
- SHAP subgroup attribution differences are not disease prevalence disparities; the historical unweighted exploratory subgroup plot is not a validated national disparity estimate.
- Economic estimates have been retired; no intervention savings or ROI is claimed.
- The repository contains a separate synthetic development pipeline; do not confuse its outputs with the NAMCS model artifacts.
- Confirm deployment and data provenance before making any live or production claim.
- Future evaluation should examine leakage, grouped validation, calibration, survey design, and clinically appropriate use.

## Evidence paths

- `outputs/model_performance_summary.csv`
- `outputs/diabetes_classification_report.json`
- `scripts/report_diabetes_classification.py`
- `src/dashboard.py`
- `CHANGELOG_REVIEW.md`
