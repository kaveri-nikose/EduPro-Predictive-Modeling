# Predictive Modeling for Course Demand and Revenue Forecasting on EduPro

## Project overview

This project will explore historical course data and build a Streamlit dashboard
for course-demand and revenue forecasting. The repository currently contains
project scaffolding only; model development has not started.

## Technology stack

- Python, Pandas, NumPy, and scikit-learn
- Matplotlib, Seaborn, and Plotly
- Streamlit
- Supabase
- Joblib

## Getting started

1. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. Install project dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your Supabase project credentials when
   Supabase integration is ready. Never commit `.env` or real credentials.

4. Start the dashboard:

   ```powershell
   streamlit run app\app.py
   ```

## Project structure

- `app/`: Streamlit dashboard and pages.
- `dataset/raw/`: Original input data; keep source files unchanged.
- `dataset/processed/`: Cleaned and prepared data.
- `models/`: Trained model artifacts saved with Joblib.
- `notebooks/`: Exploratory analysis and experiments.
- `reports/figures/`: Charts and report visuals.
- `src/data/`: Data loading and validation.
- `src/features/`: Reusable feature preparation.
- `src/training/`: Model training workflows.
- `src/evaluation/`: Evaluation metrics and analysis.
- `src/forecasting/`: Demand and revenue forecast logic.
- `tests/`: Automated tests.
- `.streamlit/`: Streamlit configuration.

## Project status

Scaffolding is in place. Data exploration, model development, evaluation, and
dashboard functionality are planned next.
