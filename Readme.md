@'
# Telecom Churn Analysis & Prediction (Data Visualization 34)

End-to-end data cleaning, exploratory data analysis, cohort retention modeling, cost-sensitive threshold optimization, fairness evaluation, and churn probability prediction on 1M+ telecom customer records.

## Project Structure
- `scripts/solve.py` — Data cleaning, Part A (Q01–Q40), Part B (feature importance), Part C (threshold optimization), Part D (2023 retention curve), Part E (test predictions)
- `starter_notebook.ipynb` — Exploratory analysis & visualization notebook
- `outputs/submission.csv` — Final competition submission file
- `charts/` — Saved Matplotlib/Seaborn/Plotly visualizations

## How to Run
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas numpy matplotlib seaborn plotly openpyxl scipy statsmodels scikit-learn
python scripts/solve.py
