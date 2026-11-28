import sys
import os
from pathlib import Path
from datetime import date
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
API_BASE_URL = os.getenv("EDUPRO_API_URL", "http://127.0.0.1:8000").rstrip("/")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
from auth import render_login, logout

from predict import predict_course

DATA_PATH = ROOT / "dataset/processed/monthly_course_dataset.csv"

st.set_page_config(
    page_title="EduPro Analytics",
    page_icon="\U0001F4CA",
    layout="wide"
)

# Load premium EduPro styling
with open(ROOT / "app" / "style.css", "r", encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)
# AUTHENTICATION GATE
if not st.session_state.get("authenticated", False):
    render_login()
    st.stop()

role = st.session_state.get("role", "")


if role == "student":
    from streamlit_autorefresh import st_autorefresh

    st_autorefresh(
        interval=5000,
        limit=None,
        key="student_live_course_refresh"
    )

    import sqlite3
    import requests

    username = st.session_state.get("username", "")
    api_token = st.session_state.get("api_access_token")

    if not api_token:
        st.error("Your API session is missing or expired.")
        st.info("Start the FastAPI server, then log out and sign in again.")
        st.stop()

    api_headers = {"Authorization": f"Bearer {api_token}"}

    try:
        api_response = requests.get(
            f"{API_BASE_URL}/api/courses",
            timeout=15
        )
        api_response.raise_for_status()
        api_data = api_response.json()

        if api_data.get("status") != "success":
            st.error("Unable to load courses from EduPro API.")
            st.stop()

        catalogue = pd.DataFrame(api_data["courses"])

        if catalogue.empty:
            st.warning("No courses are currently available.")
            st.stop()

        catalogue["CourseID"] = catalogue["CourseID"].astype(str)

    except requests.RequestException as error:
        st.error(f"Could not connect to EduPro Backend: {error}")
        st.info("Please make sure the FastAPI server is running.")
        st.stop()

    def enroll_via_api(course_id):
        try:
            response = requests.post(
                f"{API_BASE_URL}/api/enroll",
                json={"course_id": str(course_id)},
                headers=api_headers,
                timeout=15
            )
            if response.status_code == 409:
                st.info("You are already enrolled in this course.")
                return
            response.raise_for_status()
            st.success("You are enrolled successfully!")
        except requests.HTTPError:
            try:
                detail = response.json().get("detail", "Enrollment failed.")
            except ValueError:
                detail = "Enrollment failed."
            st.error(str(detail))
        except requests.RequestException as error:
            st.error(f"Could not reach EduPro API: {error}")

    with st.sidebar:
        st.markdown("""
        <div style="padding:15px 4px;">
            <div style="font-size:27px;font-weight:800;color:#FFFFFF;">
                EduPro<span style="color:#B98A9F;">.</span>
            </div>
            <div style="font-size:10px;letter-spacing:2px;color:#BCAAB5;">
                STUDENT LEARNING SPACE
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.caption("STUDENT ACCOUNT")
        st.write(f"**{username}**")
        student_page = st.radio(
            "STUDENT WORKSPACE",
            ["Home", "Explore Courses", "Course Details", "My Learning", "My Profile"],
            key="student_workspace_navigation"
        )
        st.divider()
        if st.button("Logout", use_container_width=True):
            logout()

    st.markdown("""
    <div style="background:linear-gradient(120deg,#0C0C14,#441420,#642444);
                padding:30px 34px;border-radius:18px;margin-bottom:25px;">
        <div style="color:#E4E4EC;font-size:11px;letter-spacing:3px;">
            YOUR LEARNING JOURNEY
        </div>
        <h1 style="color:white;margin:10px 0;">Welcome to EduPro.</h1>
        <p style="color:#E4E4EC;margin:0;">
            Explore skills, discover courses and keep learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    try:
        enrollment_response = requests.get(
            f"{API_BASE_URL}/api/enrollments/{username}",
            headers=api_headers,
            timeout=15
        )
        enrollment_response.raise_for_status()
        enrollment_data = enrollment_response.json()
        my_enrollments = pd.DataFrame(enrollment_data.get("enrollments", []))
        if my_enrollments.empty:
            my_enrollments = pd.DataFrame(
                columns=["course_id", "enrolled_at", "progress"]
            )
    except requests.RequestException as error:
        st.error(f"Could not load your learning data: {error}")
        st.stop()

    if student_page == "Home":
        st.header("Your Learning Overview")
        a, b, c = st.columns(3)
        a.metric("Available Courses", len(catalogue))
        b.metric("My Enrollments", len(my_enrollments))
        c.metric(
            "Average Progress",
            f"{my_enrollments['progress'].mean():.0f}%"
            if not my_enrollments.empty else "0%"
        )

        st.divider()
        st.subheader("Discover Learning Opportunities")
        st.write("Visit Explore Courses to find a course and enroll.")
        st.subheader("Recently Added to Your Learning")
        if my_enrollments.empty:
            st.info("You haven't enrolled in any courses yet.")
        else:
            recent = my_enrollments.merge(
                catalogue, left_on="course_id", right_on="CourseID", how="left"
            )
            st.dataframe(
                recent[["CourseName", "CourseCategory", "CourseLevel",
                        "enrolled_at", "progress"]],
                use_container_width=True, hide_index=True
            )

    elif student_page == "Explore Courses":
        st.header("Explore Courses")
        st.caption("Find a course that matches your interests.")

        search = st.text_input("Search courses", placeholder="Search by course name...")
        categories = ["All"] + sorted(catalogue["CourseCategory"].dropna().unique().tolist())
        levels = ["All"] + sorted(catalogue["CourseLevel"].dropna().unique().tolist())

        f1, f2 = st.columns(2)
        category_filter = f1.selectbox("Category", categories)
        level_filter = f2.selectbox("Course Level", levels)

        shown = catalogue.copy()
        if search.strip():
            shown = shown[shown["CourseName"].str.contains(search.strip(), case=False, na=False)]
        if category_filter != "All":
            shown = shown[shown["CourseCategory"] == category_filter]
        if level_filter != "All":
            shown = shown[shown["CourseLevel"] == level_filter]

        st.caption(f"{len(shown)} course(s) found")
        if shown.empty:
            st.info("No courses match your search.")
        else:
            for _, course in shown.iterrows():
                with st.container(border=True):
                    st.subheader(str(course["CourseName"]))
                    st.caption(
                        f'{course["CourseCategory"]} | {course["CourseLevel"]} | {course["CourseType"]}'
                    )
                    x1, x2, x3 = st.columns(3)
                    x1.metric("Price", f'\u20B9{course["CoursePrice"]:,.2f}')
                    x2.metric("Duration", f'{float(course["CourseDuration"]):g}')
                    x3.metric("Rating", f'{course["CourseRating"]}/5')

                    if st.button(
                        "Enroll Now",
                        key=f'enroll_{course["CourseID"]}',
                        type="primary"
                    ):
                        enroll_via_api(str(course["CourseID"]))
                        st.rerun()

    elif student_page == "Course Details":
        st.header("Course Details")
        selected_id = st.selectbox(
            "Select a course",
            catalogue["CourseID"].tolist(),
            format_func=lambda x: catalogue.loc[
                catalogue["CourseID"] == x, "CourseName"
            ].iloc[0]
        )
        course = catalogue[catalogue["CourseID"] == selected_id].iloc[0]

        st.subheader(str(course["CourseName"]))
        st.write(f'**Category:** {course["CourseCategory"]}')
        st.write(f'**Course Level:** {course["CourseLevel"]}')
        st.write(f'**Course Type:** {course["CourseType"]}')
        st.write(f'**Duration:** {float(course["CourseDuration"]):g}')
        st.write(f'**Rating:** {course["CourseRating"]}/5')
        st.write(f'**Price:** Rs. {course["CoursePrice"]:,.2f}')

        if st.button("Enroll in This Course", type="primary"):
            enroll_via_api(str(selected_id))

    elif student_page == "My Learning":
        st.header("My Learning")
        if my_enrollments.empty:
            st.info("No enrollments yet. Explore Courses to get started.")
        else:
            learning = my_enrollments.merge(
                catalogue, left_on="course_id", right_on="CourseID", how="left"
            )
            for _, course in learning.iterrows():
                with st.container(border=True):
                    st.subheader(str(course["CourseName"]))
                    st.caption(
                        f'{course["CourseCategory"]} | {course["CourseLevel"]}'
                    )
                    st.write(f'Enrolled on: {course["enrolled_at"]}')
                    st.progress(
                        max(0, min(100, int(course["progress"]))) / 100
                    )
                    st.caption(f'Learning progress: {course["progress"]}%')
            st.caption(
                "Progress starts at 0%. It will update when learning activity tracking is implemented."
            )

    elif student_page == "My Profile":
        st.header("My Profile")
        try:
            profile_response = requests.get(
                f"{API_BASE_URL}/api/me",
                headers=api_headers,
                timeout=15
            )
            profile_response.raise_for_status()
            profile = profile_response.json().get("profile", {})

            if profile:
                full_name = profile.get("full_name") or profile.get("username", "Student")
                st.markdown("### Profile Overview")
                st.subheader(full_name)
                st.caption("Your EduPro account information")

                with st.container(border=True):
                    col1, col2 = st.columns(2)
                    col1.metric(
                        "Account Type",
                        str(profile.get("role", "student")).title()
                    )
                    col2.metric(
                        "Username",
                        profile.get("username", "Not available")
                    )

                    st.divider()
                    st.markdown("**Email Address**")
                    st.write(profile.get("email", "Not available"))

                    st.markdown("**Registered On**")
                    st.write(profile.get("created_at", "Not available"))
            else:
                st.warning("Profile details could not be found.")

        except requests.RequestException as error:
            st.error(f"Could not load your profile: {error}")

    st.stop()

if role != "admin":
    st.error("Access denied. Please log in with an authorized account.")
    st.stop()

df = pd.read_csv(DATA_PATH)
df["Month"] = pd.to_datetime(df["Month"])

courses = df[["CourseID", "CourseName"]].drop_duplicates()
# INTERACTIVE DASHBOARD FILTERS
with st.sidebar:
    st.markdown("### Dashboard Filters")

    categories = sorted(df["CourseCategory"].dropna().unique().tolist())

    selected_categories = st.multiselect(
        "Select Course Categories",
        categories,
        default=categories
    )

    available_courses = sorted(
        df[df["CourseCategory"].isin(selected_categories)]["CourseName"].dropna().unique().tolist()
    )

    selected_courses = st.multiselect(
        "Select Courses",
        available_courses,
        default=available_courses
    )

filtered_df = df[
    (df["CourseCategory"].isin(selected_categories)) &
    (df["CourseName"].isin(selected_courses))
].copy()


st.markdown("""
<div style="background:linear-gradient(120deg,#0C0C14,#44142C,#642444);padding:35px 38px;border-radius:22px;margin-bottom:28px;box-shadow:0 12px 30px rgba(68,20,44,0.18);">
<div style="color:#E4E4EC;font-size:12px;letter-spacing:3px;">INTELLIGENT LEARNING ANALYTICS</div>
<h1 style="color:white !important;font-size:38px;margin:12px 0;">EduPro <span style="color:#D9A8BE;">Analytics.</span></h1>
<p style="color:#E4E4EC;font-size:16px;margin:0;">Course Demand & Revenue Forecasting Platform</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# FUNCTIONAL WORKSPACE NAVIGATION
with st.sidebar:
    st.markdown("### Admin Account")
    st.write(f"Logged in as: **{st.session_state.get('username', 'Admin')}**")
    if st.button("Logout", use_container_width=True):
        logout()
    st.divider()

    st.markdown("""
    <div style="padding:12px 4px 18px 4px;">
        <div style="font-size:27px;font-weight:800;">
            EduPro<span style="color:#A66A83;">.</span>
        </div>
        <div style="font-size:10px;letter-spacing:2px;color:#A9A4AB;">
            ANALYTICS PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    selected_page = st.radio(
        "WORKSPACE",
        [
            "Dashboard Overview",
            "Course Analytics",
            "Model Evaluation",
            "Course Prediction",
            "Course Management",
            "Student Management",
            "Revenue Analytics",
        ],
        key="workspace_navigation"
    )

    st.divider()
    st.caption("FINAL YEAR PROJECT")
    st.caption("Predictive Modeling for Course Demand & Revenue Forecasting")

if selected_page == "Dashboard Overview":
    # DASHBOARD OVERVIEW
    st.header("\U0001F4C8 Dashboard Overview")

    total_courses = filtered_df["CourseID"].nunique()
    total_transactions = int(filtered_df["EnrollmentCount"].sum())
    total_revenue = filtered_df["TotalRevenue"].sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Courses", f"{total_courses:,}")
    col2.metric("Total Transactions", f"{total_transactions:,}")
    col3.metric("Total Revenue", f"\u20B9{total_revenue:,.2f}")

    st.divider()

    # MONTHLY TRENDS
    st.header("Monthly Performance")

    monthly = (
        filtered_df.groupby("Month", as_index=False)
        .agg({
            "EnrollmentCount": "sum",
            "TotalRevenue": "sum"
        })
    )

    chart1, chart2 = st.columns(2)

    with chart1:
        fig_enrollment = px.line(
            monthly,
            x="Month",
            y="EnrollmentCount",
            markers=True,
            title="Monthly Enrollment Trend"
        )
        st.plotly_chart(fig_enrollment, width='stretch')

    with chart2:
        fig_revenue = px.bar(
            monthly,
            x="Month",
            y="TotalRevenue",
            title="Monthly Revenue Trend"
        )
        st.plotly_chart(fig_revenue, width='stretch')

    st.divider()

if selected_page == "Course Analytics":
    # CATEGORY ANALYSIS
    st.divider()
    st.header("\U0001F4DA Category Analysis")

    category_data = (
        filtered_df.groupby("CourseCategory", as_index=False)
        .agg({
            "EnrollmentCount": "sum",
            "TotalRevenue": "sum"
        })
        .sort_values("TotalRevenue", ascending=False)
    )

    cat1, cat2 = st.columns(2)

    with cat1:
        fig_category_enrollment = px.bar(
            category_data,
            x="CourseCategory",
            y="EnrollmentCount",
            title="Category-wise Enrollment",
            text_auto=True
        )
        st.plotly_chart(fig_category_enrollment, width="stretch", key="category_enrollment")

    with cat2:
        fig_category_revenue = px.pie(
            category_data,
            names="CourseCategory",
            values="TotalRevenue",
            title="Category-wise Revenue Distribution",
            hole=0.4
        )
        st.plotly_chart(fig_category_revenue, width="stretch", key="category_revenue")

    st.subheader("Category Performance Details")

    st.dataframe(
        category_data.style.format({
            "EnrollmentCount": "{:,.0f}",
            "TotalRevenue": "\u20B9{:,.2f}"
        }),
        width="stretch",
        hide_index=True
    )

    # COURSE-WISE ANALYTICS
    st.divider()
    st.header("\U0001F4DA Individual Course Analytics")

    if not filtered_df.empty:

        course_options = sorted(filtered_df["CourseName"].dropna().unique())

        selected_analytics_course = st.selectbox(
            "Choose a course for detailed analysis",
            course_options,
            key="analytics_course"
        )

        course_data = filtered_df[
            filtered_df["CourseName"] == selected_analytics_course
        ].sort_values("Month")

        course_enrollments = int(course_data["EnrollmentCount"].sum())
        course_revenue = float(course_data["TotalRevenue"].sum())
        average_enrollment = course_data["EnrollmentCount"].mean()

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric("Total Enrollments", f"{course_enrollments:,}")
        metric2.metric("Total Revenue", f"\u20B9{course_revenue:,.2f}")
        metric3.metric("Average Monthly Enrollments", f"{average_enrollment:.1f}")

        course_chart = px.line(
            course_data,
            x="Month",
            y="EnrollmentCount",
            markers=True,
            title=f"Monthly Enrollment Trend - {selected_analytics_course}"
        )

        st.plotly_chart(
            course_chart,
            width="stretch",
            key="individual_course_trend"
        )

    else:
        st.warning("No courses found for the selected filters.")

if selected_page == "Model Evaluation":
    # MODEL PERFORMANCE
    st.divider()
    st.header("\U0001F916 Model Performance & Evaluation")

    model_v1 = pd.read_csv(ROOT / "reports/model_comparison.csv")
    model_v1["Version"] = "V1"

    model_v2 = pd.read_csv(ROOT / "reports/model_v2_results.csv")
    model_v2["Version"] = "V2"

    model_results = pd.concat([model_v1, model_v2], ignore_index=True)

    st.write(
        "Comparison of machine learning algorithms using "
        "MAE, RMSE and RÂ² evaluation metrics."
    )

    enrollment_results = model_results[
        model_results["Target"] == "EnrollmentCount"
    ].copy()

    revenue_results = model_results[
        model_results["Target"] == "TotalRevenue"
    ].copy()

    # INTERACTIVE MODEL COMPARISON
    st.subheader("Explore Model Performance")

    target_choice = st.selectbox(
        "Select Prediction Target",
        ["EnrollmentCount", "TotalRevenue"],
        format_func=lambda x: "Enrollment Prediction" if x == "EnrollmentCount" else "Revenue Prediction"
    )

    metric_choice = st.selectbox(
        "Select Evaluation Metric",
        ["MAE", "RMSE", "R2"],
        format_func=lambda x: {
            "MAE": "Mean Absolute Error (MAE)",
            "RMSE": "Root Mean Squared Error (RMSE)",
            "R2": "R-Squared (RÂ²)"
        }[x]
    )

    comparison_data = model_results[
        model_results["Target"] == target_choice
    ].copy()

    if not comparison_data.empty:
        comparison_chart = px.bar(
            comparison_data,
            x="Model",
            y=metric_choice,
            color="Version",
            barmode="group",
            title=f"{metric_choice} Comparison - {target_choice}"
        )

        st.plotly_chart(
            comparison_chart,
            width="stretch",
            key="interactive_model_comparison"
        )

        st.dataframe(
            comparison_data[["Model", "Version", "MAE", "RMSE", "R2"]],
            width="stretch",
            hide_index=True
        )
    else:
        st.warning("No model results available for this target.")
    st.subheader("Enrollment Prediction Models")

    fig_enrollment_mae = px.bar(
        enrollment_results,
        x="Model",
        y="MAE",
        color="Version",
        barmode="group",
        title="Enrollment Models - MAE Comparison"
    )
    st.plotly_chart(
        fig_enrollment_mae,
        width="stretch",
        key="enrollment_model_mae"
    )

    st.subheader("Revenue Prediction Models")

    fig_revenue_mae = px.bar(
        revenue_results,
        x="Model",
        y="MAE",
        color="Version",
        barmode="group",
        title="Revenue Models - MAE Comparison"
    )
    st.plotly_chart(
        fig_revenue_mae,
        width="stretch",
        key="revenue_model_mae"
    )

    st.subheader("Complete Model Evaluation Results")

    st.dataframe(
        model_results.style.format({
            "MAE": "{:.2f}",
            "RMSE": "{:.2f}",
            "R2": "{:.4f}"
        }),
        width="stretch",
        hide_index=True
    )

    st.info(
        "Interpretation: Lower MAE and RMSE indicate smaller prediction errors. "
        "Higher RÂ² indicates better explanatory performance. "
        "Negative RÂ² means the model performs worse than a mean-value baseline."
    )


    st.subheader("Final Validation Summary")

    validation_col1, validation_col2 = st.columns(2)

    with validation_col1:
        st.metric("Enrollment Baseline MAE", "2.7935")
        st.metric("Enrollment Ridge MAE", "2.8919")
        st.warning(
            "The baseline performs better than Ridge Regression "
            "for enrollment prediction. Enrollment predictions are experimental."
        )

    with validation_col2:
        st.metric("Revenue Ridge V2 MAE", "\u20B9286.81")
        st.metric("Revenue Ridge V2 R\u00B2", "0.923")
        st.success(
            "Ridge V2 is the current best revenue model based on "
            "the evaluated test dataset."
        )

    st.caption(
        "Validation uses October?December 2025 as the test period. "
        "Results should not be interpreted as guaranteed future accuracy."
    )


    # FEATURE IMPORTANCE ANALYSIS

    st.header("?? Feature Importance Analysis")

    st.write(
        "Explore which features contribute most to the Random Forest "
        "enrollment and revenue prediction models."
    )

    enrollment_importance = pd.read_csv(
        "reports/enrollment_feature_importance.csv"
    ).head(10)

    revenue_importance = pd.read_csv(
        "reports/revenue_feature_importance.csv"
    ).head(10)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Enrollment Prediction")
        fig_enrollment_importance = px.bar(
            enrollment_importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 10 Enrollment Features"
        )
        st.plotly_chart(
            fig_enrollment_importance,
            width="stretch",
            key="enrollment_feature_importance"
        )

    with col2:
        st.subheader("Revenue Prediction")
        fig_revenue_importance = px.bar(
            revenue_importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 10 Revenue Features"
        )
        st.plotly_chart(
            fig_revenue_importance,
            width="stretch",
            key="revenue_feature_importance"
        )

    st.caption(
        "Feature importance represents relative model importance, "
        "not causal influence. Enrollment model performance should be "
        "interpreted cautiously because its test R\u00B2 is negative."
    )


    # MONTHLY FORECAST

    st.header("Monthly Forecast")

    forecast_df = pd.read_csv(ROOT / "reports/monthly_forecast_baseline.csv")

    forecast_months = forecast_df["ForecastMonth"].astype(str).tolist()

    selected_forecast_month = st.selectbox(
        "Select Forecast Month",
        forecast_months,
        key="forecast_month_selector"
    )

    forecast = forecast_df[
        forecast_df["ForecastMonth"].astype(str) == selected_forecast_month
    ].iloc[0]

    st.subheader("Available Forecast Results")
    st.dataframe(forecast_df, width="stretch", hide_index=True)

    st.subheader(f"Forecast for {forecast['ForecastMonth']}")

    forecast_col1, forecast_col2 = st.columns(2)

    with forecast_col1:
        st.metric(
            "Predicted Enrollment",
            f"{int(forecast['PredictedEnrollment']):,}"
        )

    with forecast_col2:
        st.metric(
            "Predicted Revenue",
            f"\u20B9{forecast['PredictedRevenue']:,.2f}"
        )

    st.info(
        "Forecast method: Average of the previous three months. "
        "This is an experimental baseline estimate based on 2025 data, "
        "not a validated long-term forecast."
    )

if selected_page == "Course Prediction":
    # COURSE PREDICTION
    st.header("\U0001F3AF Course Prediction")

    prediction_col1, prediction_col2 = st.columns(2)

    with prediction_col1:
        prediction_categories = sorted(df["CourseCategory"].dropna().unique())

        prediction_category = st.selectbox(
            "Select Course Category",
            prediction_categories,
            key="prediction_category"
        )

        prediction_courses = (
            courses[
                courses["CourseID"].isin(
                    df.loc[
                        df["CourseCategory"] == prediction_category,
                        "CourseID"
                    ]
                )
            ].drop_duplicates()
        )

        selected_course = st.selectbox(
            "Select Course",
            prediction_courses["CourseName"].tolist(),
            key="prediction_course"
        )

    with prediction_col2:
        selected_month = st.date_input(
            "Select Prediction Month",
            value=date(2025, 10, 1),
            key="prediction_month"
        )

    if st.button("Predict Enrollment & Revenue", type="primary"):
        course_id = courses.loc[
            courses["CourseName"] == selected_course,
            "CourseID"
        ].iloc[0]

        try:
            import requests

            api_response = requests.post(
                f"{API_BASE_URL}/api/predict",
                json={
                    "course_id": course_id,
                    "prediction_month": selected_month.replace(day=1).strftime("%Y-%m-%d")
                },
                headers={
                    "Authorization": f"Bearer {st.session_state.get('api_access_token', '')}"
                },
                timeout=30
            )
            api_response.raise_for_status()
            api_data = api_response.json()

            if api_data.get("status") != "success":
                raise RuntimeError(api_data.get("message", "Prediction API failed."))

            result = api_data["prediction"]

            st.success("Prediction generated successfully!")

            st.subheader("Prediction Results")

            st.markdown("""
            <div style="padding:20px;border-radius:16px;
            background:linear-gradient(120deg,#44142C,#642444);
            color:white;margin-bottom:18px;">
                <div style="font-size:12px;letter-spacing:2px;color:#E4E4EC;">
                    AI-POWERED FORECAST
                </div>
                <div style="font-size:23px;font-weight:700;margin-top:8px;">
                    Your prediction is ready!
                </div>
            </div>
            """, unsafe_allow_html=True)

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric(
                    "Predicted Enrollment",
                    f'{result["Predicted Enrollment"]} Students'
                )

            with result_col2:
                st.metric(
                    "Predicted Revenue",
                    f'\u20B9{result["Predicted Revenue"]:,.2f}'
                )

            st.subheader("Course Information")

            info1, info2, info3 = st.columns(3)

            info1.write("**Course Name**")
            info1.write(result["Course Name"])

            info2.write("**Course ID**")
            info2.write(result["Course ID"])

            info3.write("**Prediction Month**")
            info3.write(result["Prediction Month"])
            with st.expander("View raw model predictions"):
                st.write("Raw enrollment:", result["Raw Enrollment Prediction"])
                st.write("Raw revenue:", result["Raw Revenue Prediction"])

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    st.divider()

    st.caption("EduPro Predictive Modeling | B.Tech Final Year Project")

    st.warning(
        "The model uses 2025 data. Predictions beyond the available training "
        "period are experimental and should not be treated as reliable forecasts."
    )


# ADMIN MANAGEMENT MODULES
import sqlite3

USER_DB = ROOT / "edupro_users.db"
COURSE_DB = ROOT / "edupro_courses.db"


def init_course_database():
    conn = sqlite3.connect(COURSE_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS managed_courses (
            course_id TEXT PRIMARY KEY,
            course_name TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT DEFAULT ''
        )
    """)
    existing = conn.execute("SELECT COUNT(*) FROM managed_courses").fetchone()[0]
    if existing == 0:
        for _, r in courses.iterrows():
            conn.execute(
                "INSERT OR IGNORE INTO managed_courses VALUES (?, ?, ?, ?)",
                (str(r["CourseID"]), str(r["CourseName"]),
                 str(df[df["CourseID"] == r["CourseID"]]["CourseCategory"].iloc[0]),
                 "Imported from project dataset")
            )
    conn.commit()
    return conn


if selected_page == "Course Management":
    st.title("Course Management")
    st.caption("Manage the EduPro course catalogue.")

    conn = init_course_database()
    current_courses = pd.read_sql_query(
        "SELECT * FROM managed_courses ORDER BY course_name", conn
    )

    st.subheader("Add a New Course")
    with st.form("add_course_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        new_id = c1.text_input("Course ID")
        new_name = c2.text_input("Course Name")
        new_category = st.text_input("Course Category")
        new_description = st.text_area("Course Description")
        add_clicked = st.form_submit_button("Add Course", type="primary")

    if add_clicked:
        if not all([new_id.strip(), new_name.strip(), new_category.strip()]):
            st.error("Course ID, name and category are required.")
        else:
            try:
                conn.execute(
                    "INSERT INTO managed_courses VALUES (?, ?, ?, ?)",
                    (new_id.strip(), new_name.strip(), new_category.strip(),
                     new_description.strip())
                )
                conn.commit()
                st.success("Course added successfully.")
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("This Course ID already exists.")

    st.divider()
    st.subheader("Edit Course Catalogue")
    edited = st.data_editor(
        current_courses,
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        disabled=["course_id"],
        key="course_editor"
    )
    if st.button("Save Course Changes", type="primary"):
        for _, r in edited.iterrows():
            conn.execute(
                """UPDATE managed_courses
                   SET course_name=?, category=?, description=?
                   WHERE course_id=?""",
                (r["course_name"], r["category"], r["description"], r["course_id"])
            )
        conn.commit()
        st.success("Course changes saved.")
        st.rerun()

    st.divider()
    st.subheader("Delete a Course")
    if not current_courses.empty:
        delete_id = st.selectbox(
            "Choose Course ID to delete",
            current_courses["course_id"].tolist()
        )
        if st.button("Delete Selected Course"):
            conn.execute("DELETE FROM managed_courses WHERE course_id=?", (delete_id,))
            conn.commit()
            st.success("Course deleted from managed catalogue.")
            st.rerun()
    conn.close()


if selected_page == "Student Management":
    st.title("Student Management")
    st.caption("View accounts registered on the EduPro platform.")

    if USER_DB.exists():
        conn = sqlite3.connect(USER_DB)
        try:
            students = pd.read_sql_query(
                """SELECT full_name AS Name, email AS Email,
                          username AS Username, role AS Role,
                          created_at AS 'Registered On'
                   FROM users ORDER BY created_at DESC""",
                conn
            )
        except Exception:
            students = pd.DataFrame()
        conn.close()

        if not students.empty:
            student_accounts = students[students["Role"].str.lower() == "student"]
            admin_accounts = students[students["Role"].str.lower() == "admin"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Registered Accounts", len(students))
            m2.metric("Students", len(student_accounts))
            m3.metric("Admins", len(admin_accounts))

            st.subheader("Registered Students")
            st.dataframe(student_accounts, use_container_width=True, hide_index=True)

            st.download_button(
                "Download Student List CSV",
                student_accounts.to_csv(index=False).encode("utf-8"),
                file_name="edupro_students.csv",
                mime="text/csv"
            )

            with st.expander("View Admin Accounts"):
                st.dataframe(admin_accounts, use_container_width=True, hide_index=True)
        else:
            st.info("No registered accounts found yet.")
    else:
        st.info("No user database found. Register accounts first.")


if selected_page == "Revenue Analytics":
    st.title("Revenue Analytics")
    st.caption("Revenue performance and course-wise financial insights.")

    revenue = (
        filtered_df.groupby("Month", as_index=False)["TotalRevenue"]
        .sum().sort_values("Month")
    )
    total_revenue = filtered_df["TotalRevenue"].sum()
    avg_revenue = revenue["TotalRevenue"].mean() if not revenue.empty else 0
    best_month = revenue.loc[revenue["TotalRevenue"].idxmax()] if not revenue.empty else None

    a, b, c = st.columns(3)
    a.metric("Total Revenue", f"\u20B9{total_revenue:,.2f}")
    b.metric("Average Monthly Revenue", f"\u20B9{avg_revenue:,.2f}")
    c.metric(
        "Highest Revenue Month",
        best_month["Month"].strftime("%b %Y") if best_month is not None else "N/A"
    )

    st.divider()
    st.subheader("Monthly Revenue Trend")
    import plotly.express as px
    fig = px.area(
        revenue, x="Month", y="TotalRevenue",
        title="Monthly Revenue",
        color_discrete_sequence=["#8A4968"]
    )
    fig.update_layout(
        paper_bgcolor="#0C0C14",
        plot_bgcolor="#0C0C14",
        font_color="#E4E4EC"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Revenue by Course")
    by_course = (
        filtered_df.groupby("CourseName", as_index=False)["TotalRevenue"]
        .sum().sort_values("TotalRevenue", ascending=False)
    )
    st.dataframe(by_course, use_container_width=True, hide_index=True)

    st.download_button(
        "Export Revenue Report",
        by_course.to_csv(index=False).encode("utf-8"),
        file_name="edupro_revenue_report.csv",
        mime="text/csv"
    )

