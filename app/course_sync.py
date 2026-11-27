import sqlite3
import pandas as pd


def initialize_course_database(db_path, dataset_df):
    """Create the shared course table and seed it from the project dataset."""
    conn = sqlite3.connect(db_path)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS managed_courses (
            course_id TEXT PRIMARY KEY,
            course_name TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT DEFAULT ''
        )
    """)

    count = conn.execute(
        "SELECT COUNT(*) FROM managed_courses"
    ).fetchone()[0]

    if count == 0:
        required = ["CourseID", "CourseName", "CourseCategory"]
        missing = [col for col in required if col not in dataset_df.columns]

        if missing:
            conn.close()
            raise ValueError(f"Dataset is missing columns: {missing}")

        courses = dataset_df.drop_duplicates("CourseID")

        records = [
            (
                str(row["CourseID"]),
                str(row["CourseName"]),
                str(row["CourseCategory"]),
                "Imported from project dataset"
            )
            for _, row in courses.iterrows()
        ]

        conn.executemany(
            """
            INSERT OR IGNORE INTO managed_courses
            (course_id, course_name, category, description)
            VALUES (?, ?, ?, ?)
            """,
            records
        )

    conn.commit()
    conn.close()


def load_course_catalogue(dataset_df, db_path):
    """Load Admin-managed courses and merge available dataset details."""
    initialize_course_database(db_path, dataset_df)

    conn = sqlite3.connect(db_path)

    managed = pd.read_sql_query(
        """
        SELECT course_id, course_name, category, description
        FROM managed_courses
        ORDER BY course_name
        """,
        conn
    )

    conn.close()

    managed = managed.rename(columns={
        "course_id": "CourseID",
        "course_name": "CourseName",
        "category": "CourseCategory",
        "description": "Description"
    })

    detail_columns = [
        "CourseID",
        "CourseType",
        "CourseLevel",
        "CoursePrice",
        "CourseDuration",
        "CourseRating"
    ]

    available_columns = [
        col for col in detail_columns if col in dataset_df.columns
    ]

    base = (
        dataset_df.sort_values("Month")
        .drop_duplicates("CourseID")[available_columns]
        .copy()
    )

    catalogue = managed.merge(base, on="CourseID", how="left")

    text_defaults = {
        "CourseType": "Not specified",
        "CourseLevel": "Not specified"
    }

    for column, default in text_defaults.items():
        if column not in catalogue.columns:
            catalogue[column] = default
        else:
            catalogue[column] = catalogue[column].fillna(default)

    numeric_defaults = {
        "CoursePrice": 0.0,
        "CourseDuration": 0,
        "CourseRating": 0.0
    }

    for column, default in numeric_defaults.items():
        if column not in catalogue.columns:
            catalogue[column] = default
        else:
            catalogue[column] = pd.to_numeric(
                catalogue[column], errors="coerce"
            ).fillna(default)

    catalogue["HasDatasetDetails"] = catalogue["CourseType"] != "Not specified"

    return catalogue[
        [
            "CourseID",
            "CourseName",
            "CourseCategory",
            "CourseType",
            "CourseLevel",
            "CoursePrice",
            "CourseDuration",
            "CourseRating",
            "Description",
            "HasDatasetDetails"
        ]
    ].reset_index(drop=True)
