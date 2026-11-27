import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "dataset" / "processed" / "monthly_course_dataset.csv"
APP_PATH = ROOT / "app" / "streamlit_app.py"
REPORTS = ROOT / "reports"


def test_dataset_exists_and_has_required_columns():
    assert DATA_PATH.exists(), f"Dataset not found: {DATA_PATH}"
    df = pd.read_csv(DATA_PATH)
    required = {
        "CourseID", "CourseName", "CourseCategory",
        "Month", "EnrollmentCount", "TotalRevenue"
    }
    assert required.issubset(df.columns)
    assert not df.empty


def test_dataset_has_valid_values():
    df = pd.read_csv(DATA_PATH)
    assert df["CourseID"].notna().all()
    assert df["Month"].notna().all()
    assert pd.to_datetime(df["Month"], errors="coerce").notna().all()
    assert (df["EnrollmentCount"] >= 0).all()
    assert (df["TotalRevenue"] >= 0).all()


def test_expected_report_files_exist():
    expected = [
        "model_comparison.csv",
        "model_v2_results.csv",
        "monthly_forecast_baseline.csv",
        "enrollment_feature_importance.csv",
        "revenue_feature_importance.csv",
    ]
    missing = [name for name in expected if not (REPORTS / name).exists()]
    assert not missing, f"Missing report files: {missing}"


def test_report_csv_files_are_readable():
    for name in [
        "model_comparison.csv",
        "model_v2_results.csv",
        "monthly_forecast_baseline.csv",
        "enrollment_feature_importance.csv",
        "revenue_feature_importance.csv",
    ]:
        path = REPORTS / name
        assert path.exists(), f"Missing file: {path}"
        report = pd.read_csv(path)
        assert not report.empty, f"Report is empty: {name}"


def test_dashboard_contains_key_features():
    assert APP_PATH.exists(), "Streamlit dashboard file not found"
    code = APP_PATH.read_text(encoding="utf-8-sig")
    for feature in [
        "predict_course",
        "Dashboard Filters",
        "Individual Course Analytics",
        "Model Performance",
        "Monthly Forecast",
        "Course Prediction",
    ]:
        assert feature in code, f"Dashboard feature missing: {feature}"


def test_prediction_function_runs():
    from src.predict import predict_course

    df = pd.read_csv(DATA_PATH)
    course_id = df["CourseID"].dropna().iloc[0]

    result = predict_course(course_id, "2025-10-01")

    assert isinstance(result, dict), "Prediction should return a dictionary"
    assert "Predicted Enrollment" in result
    assert "Predicted Revenue" in result
    assert float(result["Predicted Enrollment"]) >= 0
    assert float(result["Predicted Revenue"]) >= 0
