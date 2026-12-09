from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKBOOK = ROOT / "dataset" / "raw" / "EduPro Online Platform.xlsx"

REQUIRED_COLUMNS = {
    "Users": {"UserID", "Age", "Gender"},
    "Courses": {"CourseID", "CourseCategory", "CourseType", "CourseLevel", "CourseRating"},
    "Transactions": {"UserID", "CourseID", "TransactionDate", "Amount"},
}


def load_workbook(path=DEFAULT_WORKBOOK):
    """Read required workbook sheets without modifying the source workbook."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset workbook not found: {path}. Place the workbook at "
            "dataset/raw/EduPro Online Platform.xlsx or provide its path."
        )

    book = pd.ExcelFile(path)
    missing_sheets = set(REQUIRED_COLUMNS) - set(book.sheet_names)
    if missing_sheets:
        raise ValueError(f"Workbook is missing sheets: {sorted(missing_sheets)}")

    data = {name: pd.read_excel(path, sheet_name=name) for name in REQUIRED_COLUMNS}
    for sheet, required in REQUIRED_COLUMNS.items():
        missing = required - set(data[sheet].columns)
        if missing:
            raise ValueError(f"{sheet} sheet is missing columns: {sorted(missing)}")

    return data["Users"], data["Courses"], data["Transactions"]


def build_learner_profiles(users, courses, transactions):
    """Create one behavioural feature row per UserID; exclude names/emails."""
    users = users.copy()
    courses = courses.copy()
    tx = transactions.copy()

    users["UserID"] = users["UserID"].astype(str)
    courses["CourseID"] = courses["CourseID"].astype(str)
    tx["UserID"] = tx["UserID"].astype(str)
    tx["CourseID"] = tx["CourseID"].astype(str)

    tx["TransactionDate"] = pd.to_datetime(tx["TransactionDate"], errors="coerce")
    tx["Amount"] = pd.to_numeric(tx["Amount"], errors="coerce").fillna(0.0)
    courses["CourseRating"] = pd.to_numeric(courses["CourseRating"], errors="coerce")

    # Keep only transactions whose user and course exist in their reference sheets.
    valid_users = set(users["UserID"])
    valid_courses = set(courses["CourseID"])
    tx = tx[tx["UserID"].isin(valid_users) & tx["CourseID"].isin(valid_courses)].copy()

    enriched = tx.merge(
        courses[["CourseID", "CourseCategory", "CourseType", "CourseLevel", "CourseRating"]],
        on="CourseID",
        how="left",
        validate="many_to_one",
    )

    if enriched.empty:
        raise ValueError("No valid transactions remain after matching UserID and CourseID.")

    total_days = (enriched["TransactionDate"].max() - enriched["TransactionDate"].min()).days
    observation_months = max(total_days / 30.4375, 1.0)

    rows = []
    for user_id, group in enriched.groupby("UserID"):
        category_counts = group["CourseCategory"].fillna("Unknown").value_counts()
        level_counts = group["CourseLevel"].fillna("Unknown").value_counts()
        levels = group["CourseLevel"].astype(str).str.lower()

        beginner_count = levels.str.contains("beginner|basic|foundation", regex=True).sum()
        advanced_count = levels.str.contains("advanced|expert|professional", regex=True).sum()
        depth_denominator = beginner_count + advanced_count

        dates = group["TransactionDate"].dropna()
        if len(dates) >= 2:
            learner_months = max((dates.max() - dates.min()).days / 30.4375, 1.0)
        else:
            learner_months = observation_months

        rows.append({
            "UserID": user_id,
            "TotalCoursesEnrolled": int(group["CourseID"].nunique()),
            "TotalEnrollments": int(len(group)),
            "AverageCoursesPerCategory": float(len(group) / max(group["CourseCategory"].nunique(), 1)),
            "EnrollmentFrequency": float(len(group) / learner_months),
            "PreferredCourseCategory": str(category_counts.index[0]) if not category_counts.empty else "Unknown",
            "PreferredCourseLevel": str(level_counts.index[0]) if not level_counts.empty else "Unknown",
            "AverageCourseRating": float(group["CourseRating"].mean()) if group["CourseRating"].notna().any() else 0.0,
            "AverageSpending": float(group["Amount"].mean()),
            "TotalSpending": float(group["Amount"].sum()),
            "CategoryDiversity": int(group["CourseCategory"].nunique()),
            "LearningDepthIndex": float(advanced_count / depth_denominator) if depth_denominator else 0.0,
            "Age": pd.to_numeric(
                users.loc[users["UserID"] == user_id, "Age"], errors="coerce"
            ).mean(),
            "Gender": str(users.loc[users["UserID"] == user_id, "Gender"].iloc[0])
            if not users.loc[users["UserID"] == user_id].empty else "Unknown",
        })

    profiles = pd.DataFrame(rows)
    # Include users with no recorded transactions as cold-start profiles.
    missing_users = users.loc[~users["UserID"].isin(profiles["UserID"]), ["UserID", "Age", "Gender"]]
    if not missing_users.empty:
        cold_start = pd.DataFrame({
            "UserID": missing_users["UserID"].astype(str),
            "TotalCoursesEnrolled": 0,
            "TotalEnrollments": 0,
            "AverageCoursesPerCategory": 0.0,
            "EnrollmentFrequency": 0.0,
            "PreferredCourseCategory": "No history",
            "PreferredCourseLevel": "No history",
            "AverageCourseRating": 0.0,
            "AverageSpending": 0.0,
            "TotalSpending": 0.0,
            "CategoryDiversity": 0,
            "LearningDepthIndex": 0.0,
            "Age": pd.to_numeric(missing_users["Age"], errors="coerce"),
            "Gender": missing_users["Gender"].fillna("Unknown").astype(str),
        })
        profiles = pd.concat([profiles, cold_start], ignore_index=True)

    profiles["Age"] = pd.to_numeric(profiles["Age"], errors="coerce").fillna(
        pd.to_numeric(users["Age"], errors="coerce").median()
    )
    profiles["Gender"] = profiles["Gender"].fillna("Unknown").astype(str)
    profiles = profiles.replace([np.inf, -np.inf], np.nan)
    return profiles, enriched, tx
