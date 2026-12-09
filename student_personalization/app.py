from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from data_pipeline import DEFAULT_WORKBOOK, build_learner_profiles, load_workbook
from clustering import fit_segmentation
from recommender import recommend_courses

st.set_page_config(page_title="EduPro Student Intelligence", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.stApp { background: #0b1220; color: #e8eef8; }
.block-container { max-width: 1280px; padding-top: 2rem; }
[data-testid="stMetric"] { background: #142238; border: 1px solid #263c58; padding: 16px; border-radius: 12px; }
[data-testid="stSidebar"] { background: #101b2b; }
</style>
""", unsafe_allow_html=True)

st.title("🎓 EduPro Student Intelligence")
st.caption("Student segmentation and personalized course discovery")

with st.sidebar:
    st.header("Dataset")
    workbook_path = st.text_input("Workbook path", str(DEFAULT_WORKBOOK))
    st.caption("The workbook stays local and is not uploaded by this dashboard.")

try:
    users, courses, transactions = load_workbook(workbook_path)
    profiles, enriched, valid_transactions = build_learner_profiles(users, courses, transactions)
    clustered, cluster_scores, metrics, model, transformer = fit_segmentation(profiles)
except Exception as exc:
    st.error(str(exc))
    st.info(
        "Keep the original EduPro workbook at dataset/raw/EduPro Online Platform.xlsx. "
        "Required sheets: Users, Courses and Transactions."
    )
    st.stop()

a, b, c, d = st.columns(4)
a.metric("Learners", f"{len(profiles):,}")
b.metric("Courses", f"{courses['CourseID'].nunique():,}")
c.metric("Valid transactions", f"{len(valid_transactions):,}")
d.metric("Learner segments", metrics["selected_k"])

overview, explorer, segments, recommendations, evaluation = st.tabs([
    "Overview", "Learner Explorer", "Segments", "Recommendations", "Model Evaluation"
])

with overview:
    st.subheader("Learning activity overview")
    left, right = st.columns(2)
    with left:
        counts = clustered["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Learners")
        fig = px.bar(counts, x="Cluster", y="Learners", title="Learners by segment", text_auto=True)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        category_counts = enriched["CourseCategory"].fillna("Unknown").value_counts().rename_axis("Category").reset_index(name="Enrollments")
        fig = px.pie(category_counts, names="Category", values="Enrollments", hole=0.45, title="Enrollment mix by category")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Segments are discovered from observed behaviour; names should be assigned after reviewing each cluster's profile.")

with explorer:
    st.subheader("Explore a learner")
    learner_ids = sorted(profiles["UserID"].astype(str).unique())
    selected_user = st.selectbox("Select User ID", learner_ids, key="explorer_user")
    row = clustered[clustered["UserID"].astype(str) == selected_user].iloc[0]
    st.write(f"**Assigned segment:** {int(row['Cluster'])}")
    metrics_cols = st.columns(4)
    metrics_cols[0].metric("Courses enrolled", int(row["TotalCoursesEnrolled"]))
    metrics_cols[1].metric("Category diversity", int(row["CategoryDiversity"]))
    metrics_cols[2].metric("Average rating", f"{row['AverageCourseRating']:.2f}/5")
    metrics_cols[3].metric("Total spending", f"₹{row['TotalSpending']:,.2f}")
    st.dataframe(row.to_frame("Learner profile"), use_container_width=True)

with segments:
    st.subheader("Segment comparison")
    summary = clustered.groupby("Cluster").agg(
        Learners=("UserID", "count"),
        AvgCourses=("TotalCoursesEnrolled", "mean"),
        AvgSpending=("AverageSpending", "mean"),
        AvgRating=("AverageCourseRating", "mean"),
        AvgDiversity=("CategoryDiversity", "mean"),
        AvgLearningDepth=("LearningDepthIndex", "mean"),
    ).reset_index()
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)
    selected_cluster = st.selectbox("Inspect segment", sorted(clustered["Cluster"].unique()))
    st.dataframe(
        clustered[clustered["Cluster"] == selected_cluster].head(100),
        use_container_width=True, hide_index=True
    )

with recommendations:
    st.subheader("Personalized course recommendations")
    selected_user = st.selectbox("Choose learner", sorted(profiles["UserID"].astype(str).unique()), key="recommend_user")
    top_n = st.slider("Number of recommendations", 3, 15, 5)
    category_options = ["All"] + sorted(courses["CourseCategory"].dropna().astype(str).unique())
    category_filter = st.selectbox("Filter category", category_options)
    level_options = ["All"] + sorted(courses["CourseLevel"].dropna().astype(str).unique())
    level_filter = st.selectbox("Filter course level", level_options)

    ranked = recommend_courses(selected_user, profiles, clustered, courses, enriched, top_n=top_n * 3)
    if category_filter != "All":
        ranked = ranked[ranked["CourseCategory"].astype(str) == category_filter]
    if level_filter != "All":
        ranked = ranked[ranked["CourseLevel"].astype(str) == level_filter]
    if ranked.empty:
        st.info("No unseen courses match these filters.")
    else:
        display_cols = [c for c in ["CourseName", "CourseCategory", "CourseType", "CourseLevel", "CourseRating", "CoursePrice", "RelevanceScore"] if c in ranked.columns]
        st.dataframe(ranked[display_cols].head(top_n), use_container_width=True, hide_index=True)

with evaluation:
    st.subheader("Clustering evaluation")
    st.metric("K-Means silhouette score", f"{metrics['kmeans_silhouette']:.3f}")
    st.metric("Hierarchical silhouette score", f"{metrics['hierarchical_silhouette']:.3f}")
    st.caption("Higher silhouette scores indicate better-defined clusters; compare scores alongside cluster sizes and interpretability.")
    st.dataframe(cluster_scores.round(4), use_container_width=True, hide_index=True)
    fig = px.line(cluster_scores, x="k", y="inertia", markers=True, title="Elbow method")
    st.plotly_chart(fig, use_container_width=True)
    fig = px.line(cluster_scores, x="k", y="silhouette", markers=True, title="Silhouette by cluster count")
    st.plotly_chart(fig, use_container_width=True)

st.caption("EduPro Student Personalization • Separate add-on module • Original forecasting workspace remains unchanged")
