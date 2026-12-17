# Federally Qualified Health Center (FQHC) Chronic Disease Management Analysis

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Local research dashboard:** Streamlit + SHAP. A hosted deployment is not verified here.

## Executive Summary

This project analyzes 503,799 health center visits from the CDC's 2024 National Ambulatory Medical Care Survey (NAMCS) Health Center Component to develop predictive models for chronic disease management and explore model discrimination and explainability at Federally Qualified Health Centers (FQHCs).

**Key Findings:**
- **Hypertension Prediction:** 0.928 AUC-ROC, 62.2% F1-score
- **Multimorbidity Prediction:** 0.934 AUC-ROC, 70.9% F1-score
- **High Complexity Visits:** 0.835 AUC-ROC, 72.6% F1-score

---

## Business Problem

Federally Qualified Health Centers serve 30 million patients annually, with 39.9% of visits involving chronic disease management. Key challenges include:

- **High Disease Burden:** 18.4% mental health disorders, 15.4% hypertension, 10.4% diabetes
- **Multimorbidity:** 18.6% of visits involve patients with 2+ chronic conditions
- **Resource Constraints:** Limited funding requires efficient allocation of care coordination
- **Health Equity:** Exploratory subgroup analysis requires appropriate survey-weighted methods and independent validation

This research prototype explores visit-level classification and model explanations; it does not establish prospective patient risk, clinical utility, resource savings, or intervention effectiveness.

---

## Data Source

**CDC National Ambulatory Medical Care Survey (NAMCS) Health Center Component 2024**

- **URL:** https://www.cdc.gov/nchs/namcs/
- **Survey Design:** Nationally representative sample of 107 FQHCs
- **Sample Size:** 503,799 visits (weighted to 123,817,677 national visits)
- **Data Collection:** Electronic health record (EHR) data submission
- **Variables:** Patient demographics, ICD-10-CM diagnoses (up to 30 per visit), visit context

---

## Technical Architecture

### Models Developed

| Model | Algorithm | F1 Score | AUC-ROC | Business Application |
|---|---|---|---|---|
| **Hypertension Classifier** | Random Forest | 0.622 | 0.928 | Blood pressure management programs |
| **Mental Health Classifier** | Random Forest | 0.520 | 0.853 | Integrated behavioral health screening |
| **Diabetes Classifier** | Random Forest | 0.428 | 0.884 | Early intervention targeting |
| **High Complexity Predictor** | Gradient Boosting | 0.726 | 0.835 | Resource allocation planning |
| **Multimorbidity Predictor** | Logistic Regression | 0.709 | 0.934 | Care coordination priority |

Current metrics match `outputs/model_performance_summary.csv` (rounded). The diabetes report in `outputs/diabetes_classification_report.json` records recall 0.875, precision 0.283, and F1 0.428 on the specified visit-level test split. These are retrospective internal results, not clinical validation.

### Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.9+ |
| **Data Processing** | pandas, numpy |
| **Machine Learning** | scikit-learn (Random Forest, Gradient Boosting, Logistic Regression) |
| **Visualization** | matplotlib, seaborn |
| **Survey Analysis** | Complex sampling weights (VISWT, STRATUM_S, HCID_S) |

---

## Project Structure

```
fqhc-chronic-disease-analysis/
├── data/
│   ├── raw/                       # Original NAMCS data (not in repo)
│   └── processed/                 # Cleaned datasets
├── notebooks/
│   ├── 00_data_inspection.ipynb
│   ├── 01_feature_engineering.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   └── 03_predictive_models.ipynb
├── models/                        # Trained model artifacts (.pkl)
├── figures/                       # Visualizations (PNG, 300 DPI)
├── outputs/                       # Summary tables, reports (CSV)
├── PORTFOLIO_BRIEF.md             # Executive case study summary
├── requirements.txt
└── README.md
```

---

## Key Results

### Chronic Disease Prevalence

The historical exploratory notebook describes diagnosis flags in the visit extract. National prevalence estimates require verified survey weighting and uncertainty calculations; this project does not claim them here.

### Health Equity Findings

The SHAP-based equity dashboard surfaces how feature attribution varies by
race/ethnicity across model predictions — useful for auditing whether the
model relies differently on certain features for different demographic
groups. A dedicated prevalence-based disparity analysis (raw diagnosis
rates by race/ethnicity) is a planned addition; current SHAP-based equity
gaps are not disease-rate disparities and should not be interpreted as such.

## Installation & Usage

```bash
# Clone repository
git clone https://github.com/SaeMind/fqhc-chronic-disease-analysis.git
cd fqhc-chronic-disease-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Mac/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook notebooks/
```

**Note:** Raw NAMCS data files are not included due to size. Download from the CDC website linked above.

---

## Visualizations

### Chronic Disease Prevalence
![Chronic Disease Prevalence](figures/01_chronic_disease_prevalence.png)

### Exploratory subgroup analysis
The legacy subgroup plot is an unweighted description of the historical extract, not a validated national disparity estimate. No disease-rate disparity ratios are claimed.

### Model Performance (ROC Curves)
![ROC Curves](figures/05_roc_curves.png)

### Economic analysis status
The earlier scenario-based economic analysis, its generated table, and its figure were retired. No savings, return-on-investment, or intervention-effect estimate is claimed. A future analysis requires validated causal and economic inputs.

---

## Future Enhancements

1. Temporal Analysis: Analyze trends across multiple survey years (2021–2024)
2. Geographic Variation: Link to census data for social determinants of health
3. Prescription Patterns: Integrate medication data for treatment adherence analysis
4. Cost-Effectiveness: Detailed cost-utility analysis (QALYs) for each intervention
5. Real-Time Deployment: API for risk prediction in EHR systems

---

## Contact

**Andrew Lee**
Clinical Data Science | Healthcare Analytics | Biomedical Informatics

- [LinkedIn](https://www.linkedin.com/in/agllee)
- [Portfolio](https://andrew-gihbeom-lee.figma.site/)
- [Email](mailto:gihbeom@gmail.com)

---

## Acknowledgments

- CDC National Center for Health Statistics for NAMCS data
- Health Resources and Services Administration (HRSA) for FQHC program context
- American Association of Community Health Centers for sector statistics

---

## License

MIT License — see LICENSE file for details

---

## Citation

```
Lee, A. (2026). Federally Qualified Health Center Chronic Disease Management Analysis.
GitHub repository: https://github.com/SaeMind/fqhc-chronic-disease-analysis
```

**Data Citation:**
```
National Center for Health Statistics. Division of Health Care Statistics. 2024 National
Ambulatory Medical Care Survey Health Center (NAMCS HC) Component public-use data file.
2026. Hyattsville, Maryland. DOI: https://dx.doi.org/10.15620/cdc/174646.
```

---

**Project Status:** Research demonstration; external and prospective validation pending.

---

## SHAP Explainability + Streamlit Dashboard

Added in Phase 1 upgrade. Provides global feature importance, per-patient
waterfall explanations, equity analysis by race/ethnicity, and population
risk stratification.

### Launch Dashboard

```bash
pip install -r requirements.txt
streamlit run src/dashboard.py
```

Dashboard pages:
- **Overview** — Model metrics, top features, risk distribution
- **Global SHAP** — Feature importance bar + beeswarm plots
- **Patient Explorer** — Per-patient SHAP waterfall, risk tier
- **Equity Analysis** — SHAP disparity by race/ethnicity heatmap
- **Population Risk** — Risk tier breakdown, subgroup analysis

### Run SHAP Analysis Only (synthetic development path)

The example below uses the separate synthetic development pipeline, not the committed NAMCS-trained models.

```python
from src.fqhc_model import load_or_train_model
from src.shap_analysis import SHAPAnalyzer

model, X_train, X_test, y_train, y_test, feature_cols, demo_test = \
    load_or_train_model(n_train=50000, target_condition="diabetes")

analyzer = SHAPAnalyzer(model, X_train, X_test, feature_cols)
summary = analyzer.run(output_dir="results/shap/", demographics_df=demo_test)
```

### Run Tests

```bash
python -m pytest tests/test_shap.py -v
```

## Verification outputs

- `scripts/report_diabetes_classification.py` loads `models/diabetes_classifier.pkl` and `data/processed/hc2024_model_features.parquet`, rebuilds the features the way `notebooks/03_predictive_models.ipynb` does, applies that notebook's split (`test_size=0.25`, `random_state=42`), and writes `outputs/diabetes_classification_report.json`.
- The JSON records recall, precision, F1, AUC-ROC, the confusion matrix, the split parameters, the sha256 of the model file and of the feature file, whether each is tracked in git, and the library versions used.
- Regenerate it from the repository root with `python scripts/report_diabetes_classification.py`. The model file is a pickle; only run this on a copy of the repository you trust.
