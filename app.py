"""Streamlit web application for Student Performance Analysis and Prediction."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_processing import (
    AVERAGE_THRESHOLD,
    FEATURE_COLUMNS,
    HIGH_THRESHOLD,
    get_dataset_summary,
    load_and_clean_data,
    search_students_by_id,
)
from src.model import predict_student_score, train_linear_regression
from src.visualizations import (
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_feature_relationships,
    plot_performance_categories,
    plot_residuals,
    plot_score_distribution,
    plot_study_hours_vs_exam_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "student_data.csv"
FALLBACK_DATASET_PATH = PROJECT_ROOT / "data" / "student_performance.csv"

st.set_page_config(
    page_title="Student Performance Analysis & Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean, responsive styling to cards and performance badges."""
    st.markdown(
        """
        <style>
        .hero-box {
            background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
            color: #ffffff;
            padding: 1.5rem 1.75rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
        }
        .hero-box h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.9rem;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0;
            font-size: 1rem;
            opacity: 0.95;
        }
        .info-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            height: 100%;
            color: #0f172a;
        }
        .badge-high {
            display: inline-block;
            background-color: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
        }
        .badge-average {
            display: inline-block;
            background-color: #fef3c7;
            color: #92400e;
            border: 1px solid #fcd34d;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
        }
        .badge-low {
            display: inline-block;
            background-color: #fee2e2;
            color: #991b1b;
            border: 1px solid #fca5a5;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_dataset_into_state(source, label: str) -> None:
    """Load, clean, summarize, and train Linear Regression on a dataset."""
    df, cleaning_report = load_and_clean_data(source)
    summary = get_dataset_summary(df)
    model_results = train_linear_regression(df)

    st.session_state["df"] = df
    st.session_state["cleaning_report"] = cleaning_report
    st.session_state["summary"] = summary
    st.session_state["model_results"] = model_results
    st.session_state["dataset_label"] = label
    st.session_state["load_error"] = None


def init_session_state() -> None:
    """Initialize default dataset (student_data.csv) safely without crashing on errors."""
    if "df" not in st.session_state and "load_error" not in st.session_state:
        try:
            load_dataset_into_state(DEFAULT_DATASET_PATH, "student_data.csv")
        except Exception as exc:
            st.session_state["df"] = None
            st.session_state["cleaning_report"] = None
            st.session_state["summary"] = None
            st.session_state["model_results"] = None
            st.session_state["dataset_label"] = "Unavailable"
            st.session_state["load_error"] = str(exc)


def render_badge(level: str) -> str:
    """Return HTML badge markup for High, Average, or Low performance."""
    css_class = {
        "High": "badge-high",
        "Average": "badge-average",
        "Low": "badge-low",
    }.get(level, "badge-average")
    return f'<span class="{css_class}">{level} Performance</span>'


def render_dataset_recovery_panel() -> None:
    """Display friendly error recovery options when dataset loading fails."""
    error_msg = st.session_state.get("load_error") or "No valid dataset is currently loaded."
    st.error(f"Dataset could not be loaded: {error_msg}")
    st.info(
        "To recover without restarting, place a valid `student_data.csv` in the project folder "
        "and click **Retry student_data.csv**, or go to **Upload Dataset** in the sidebar to upload a CSV."
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Retry student_data.csv", type="primary", width="stretch"):
            try:
                load_dataset_into_state(DEFAULT_DATASET_PATH, "student_data.csv")
                st.rerun()
            except Exception as exc:
                st.session_state["load_error"] = str(exc)
                st.rerun()

    with col2:
        if FALLBACK_DATASET_PATH.exists():
            if st.button("Load Backup Sample Dataset", type="secondary", width="stretch"):
                try:
                    load_dataset_into_state(
                        FALLBACK_DATASET_PATH, "data/student_performance.csv"
                    )
                    st.rerun()
                except Exception as exc:
                    st.session_state["load_error"] = str(exc)
                    st.rerun()


def render_attendance_stats_section(summary: dict) -> None:
    """Display attendance statistics metrics cleanly."""
    st.subheader("Attendance Statistics")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Average Attendance", f"{summary['avg_attendance']:.1f}%")
    a2.metric("Median Attendance", f"{summary['median_attendance']:.1f}%")
    a3.metric("Minimum Attendance", f"{summary['min_attendance']:.1f}%")
    a4.metric("Maximum Attendance", f"{summary['max_attendance']:.1f}%")
    a5.metric(
        "Students >= 75% Attendance",
        f"{summary['attendance_ge_75_count']} ({summary['attendance_ge_75_pct']:.1f}%)",
        delta=f"{summary['attendance_lt_75_count']} below 75%",
        delta_color="inverse",
    )


def render_student_id_search(df: pd.DataFrame, model, key_prefix: str) -> None:
    """Render Student ID search bar and show matched record + ML prediction."""
    st.subheader("Search Student by ID")
    if "student_id" not in df.columns:
        st.info("The active dataset does not include a `student_id` column for ID search.")
        return

    search_query = st.text_input(
        "Enter Student ID (e.g., STU001, STU025)",
        placeholder="Type full or partial Student ID...",
        key=f"{key_prefix}_student_id_search",
    )

    if not search_query.strip():
        st.caption("Tip: Enter an ID like `STU001` to view that student's marks, attendance, and model prediction.")
        return

    matches = search_students_by_id(df, search_query)
    if matches.empty:
        st.warning(f"No student record found matching `{search_query.strip()}`.")
        return

    st.success(f"Found **{len(matches)}** matching student record(s).")
    st.dataframe(matches, width="stretch", hide_index=True)

    # Show detailed summary for the first matched student
    student = matches.iloc[0]
    predicted = predict_student_score(
        model=model,
        study_hours=float(student["study_hours"]),
        attendance=float(student["attendance"]),
        previous_marks=float(student["previous_marks"]),
    )

    with st.container(border=True):
        st.markdown(f"**Selected Match: `{student['student_id']}`**")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Study Hours", f"{student['study_hours']:.1f} hrs/day")
        c2.metric("Attendance", f"{student['attendance']:.1f}%")
        c3.metric("Previous Marks", f"{student['previous_marks']:.1f}")
        c4.metric("Actual Exam Score", f"{student['final_exam_marks']:.1f} / 100")
        c5.metric(
            "Model Predicted Score",
            f"{predicted['predicted_marks']:.2f} / 100",
            delta=f"{predicted['predicted_marks'] - float(student['final_exam_marks']):+.2f} vs actual",
        )
        st.markdown(
            f"Actual Category: {render_badge(str(student['performance_level']))}",
            unsafe_allow_html=True,
        )


def render_home_page() -> None:
    """Render project introduction, KPIs, attendance stats, search, full table, and key charts."""
    if st.session_state.get("df") is None:
        render_dataset_recovery_panel()
        return

    summary = st.session_state["summary"]
    model_results = st.session_state["model_results"]
    metrics = model_results["metrics"]
    df = st.session_state["df"]

    st.markdown(
        """
        <div class="hero-box">
            <h1>Student Performance Analysis and Prediction</h1>
            <p>
                A Machine Learning mini project built with Python, Pandas, NumPy,
                Matplotlib, Seaborn, Scikit-learn (Linear Regression), and Streamlit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Number of Students", f"{summary['total_students']}")
    col2.metric("Average Exam Score", f"{summary['avg_final_marks']:.2f} / 100")
    col3.metric("Model R² Accuracy", f"{metrics['accuracy_pct']:.1f}%")
    col4.metric("High Performers", f"{summary['high_count']} ({summary['high_pct']:.1f}%)")

    render_attendance_stats_section(summary)

    st.divider()
    render_student_id_search(df, model_results["model"], key_prefix="home")

    st.divider()
    st.subheader(f"All Student Records ({len(df)} Rows)")
    st.caption(
        f"Loaded from `{st.session_state['dataset_label']}` using Pandas. "
        f"Scroll to inspect all {len(df)} student records."
    )
    st.dataframe(df, width="stretch", height=420)

    st.divider()
    st.subheader("Key Visual Insights")
    vis1, vis2 = st.columns(2)
    with vis1:
        fig_study = plot_study_hours_vs_exam_score(df)
        st.pyplot(fig_study, width="stretch")
        plt.close(fig_study)
    with vis2:
        fig_dist = plot_score_distribution(df)
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)

    fig_cat = plot_performance_categories(df)
    st.pyplot(fig_cat, width="stretch")
    plt.close(fig_cat)

    st.subheader("Project Overview & How It Works")
    step1, step2, step3 = st.columns(3)
    with step1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. Data Processing</h4>
                <p><strong>Pandas &amp; NumPy</strong> load CSV records, clean missing or duplicate entries,
                validate numeric bounds, and compute attendance &amp; score statistics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with step2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. Machine Learning</h4>
                <p><strong>Scikit-learn Linear Regression</strong> splits the data (80% train / 20% test),
                learns feature weights, and evaluates accuracy using R², MAE, MSE, and RMSE.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with step3:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. Interactive Web App</h4>
                <p><strong>Streamlit, Matplotlib &amp; Seaborn</strong> power live score predictions,
                Student ID search, visual dashboards, and custom CSV dataset uploads.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Performance Classification Thresholds")
    t1, t2, t3 = st.columns(3)
    with t1:
        st.success(f"**High Performance (`>= {HIGH_THRESHOLD:.0f}` marks)**\n\nStrong academic mastery and consistent preparation.")
    with t2:
        st.warning(
            f"**Average Performance (`{AVERAGE_THRESHOLD:.0f} - {HIGH_THRESHOLD - 0.01:.2f}` marks)**\n\nSatisfactory standing with clear room to reach High."
        )
    with t3:
        st.error(f"**Low Performance (`< {AVERAGE_THRESHOLD:.0f}` marks)**\n\nNeeds focused revision, better attendance, and guided practice.")


def render_prediction_page() -> None:
    """Render student information form, inputs, Predict Marks button, and output."""
    st.title("Predict Student Exam Marks")
    if st.session_state.get("df") is None:
        render_dataset_recovery_panel()
        return

    st.write(
        "Enter the student's academic profile below and click **Predict Marks** to estimate "
        "their final exam score using our trained Linear Regression model."
    )

    model_results = st.session_state["model_results"]
    model = model_results["model"]
    coefficients = model_results["coefficients"]
    intercept = model_results["intercept"]

    with st.form("student_prediction_form"):
        st.subheader("Student Information")
        info_col1, info_col2 = st.columns(2)
        with info_col1:
            student_name = st.text_input("Student Full Name", value="Aarav Sharma")
            department = st.selectbox(
                "Department / Branch",
                [
                    "Computer Science & Engineering",
                    "Information Technology",
                    "Electronics & Communication",
                    "Mechanical Engineering",
                    "Civil Engineering",
                    "Other / General",
                ],
            )
        with info_col2:
            roll_number = st.text_input("Roll Number / Student ID", value="STU001")
            semester = st.selectbox(
                "Academic Year",
                ["1st Year", "2nd Year", "3rd Year", "4th Year"],
            )

        st.subheader("Academic Performance Inputs")
        in_col1, in_col2, in_col3 = st.columns(3)
        with in_col1:
            study_hours = st.number_input(
                "Daily Study Hours (0 - 16)",
                min_value=0.0,
                max_value=16.0,
                value=5.5,
                step=0.5,
                help="Average self-study hours per day.",
            )
        with in_col2:
            attendance = st.number_input(
                "Attendance Percentage (0 - 100%)",
                min_value=0.0,
                max_value=100.0,
                value=82.0,
                step=1.0,
                help="Percentage of classes attended during the semester.",
            )
        with in_col3:
            previous_marks = st.number_input(
                "Previous Exam Marks (0 - 100)",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=1.0,
                help="Marks scored in the previous internal or term exam.",
            )

        submitted = st.form_submit_button(
            "Predict Marks",
            type="primary",
            width="stretch",
        )

    if submitted:
        clean_name = student_name.strip() or "Student"
        clean_roll = roll_number.strip() or "N/A"
        prediction = predict_student_score(
            model=model,
            study_hours=study_hours,
            attendance=attendance,
            previous_marks=previous_marks,
        )
        st.session_state["last_prediction"] = {
            "student_name": clean_name,
            "roll_number": clean_roll,
            "department": department,
            "semester": semester,
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            **prediction,
        }

    result = st.session_state.get("last_prediction")
    if result:
        st.divider()
        st.subheader("Prediction Result")
        st.caption(
            f"Student: **{result['student_name']}** | Roll No: **{result['roll_number']}** | "
            f"Department: **{result['department']}** ({result['semester']})"
        )

        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric(
            "Predicted Final Exam Marks",
            f"{result['predicted_marks']:.2f} / 100",
            delta=f"{result['delta_from_previous']:+.2f} vs previous marks",
        )
        with res_col2:
            st.markdown("**Performance Category**")
            st.markdown(render_badge(result["performance_level"]), unsafe_allow_html=True)
            st.caption(
                f"Thresholds: High >= {HIGH_THRESHOLD:.0f}, "
                f"Average {AVERAGE_THRESHOLD:.0f}-{HIGH_THRESHOLD - 0.01:.2f}, "
                f"Low < {AVERAGE_THRESHOLD:.0f}"
            )
        res_col3.metric(
            "Model Confidence (Test R²)",
            f"{model_results['metrics']['accuracy_pct']:.1f}%",
        )

        st.progress(int(min(100, max(0, round(result["predicted_marks"])))))

        if result["was_clipped"]:
            st.info(
                f"Note: The raw linear formula produced {result['raw_prediction']:.2f}, "
                "which was bounded to the valid exam score range [0, 100]."
            )

        with st.expander("See How the Linear Regression Formula Calculated This Score"):
            st.code(
                f"Predicted = {intercept:.2f} "
                f"+ ({coefficients['study_hours']:.2f} x {result['study_hours']:.1f}) "
                f"+ ({coefficients['attendance']:.2f} x {result['attendance']:.1f}) "
                f"+ ({coefficients['previous_marks']:.2f} x {result['previous_marks']:.1f}) "
                f"= {result['raw_prediction']:.2f}",
                language="text",
            )

        st.subheader("Actionable Recommendations")
        for tip in result["recommendations"]:
            st.write(f"- {tip}")


def render_dashboard_page() -> None:
    """Render interactive analytics dashboard with Matplotlib and Seaborn charts."""
    st.title("Student Performance Analytics Dashboard")
    if st.session_state.get("df") is None:
        render_dataset_recovery_panel()
        return

    df = st.session_state["df"]
    summary = st.session_state["summary"]
    model = st.session_state["model_results"]["model"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Students", summary["total_students"])
    m2.metric("Average Exam Score", f"{summary['avg_final_marks']:.2f} / 100")
    m3.metric("Average Study Hours", f"{summary['avg_study_hours']:.2f} hrs/day")
    m4.metric("Average Attendance", f"{summary['avg_attendance']:.1f}%")

    render_attendance_stats_section(summary)

    st.divider()
    render_student_id_search(df, model, key_prefix="dashboard")

    st.divider()
    selected_levels = st.multiselect(
        "Filter Charts & Records by Performance Category",
        options=["High", "Average", "Low"],
        default=["High", "Average", "Low"],
    )

    filtered_df = df[df["performance_level"].isin(selected_levels)]
    if filtered_df.empty:
        st.warning("Select at least one performance category to display charts.")
        return

    st.subheader("Study Hours vs Exam Score & Performance Distribution")
    top_c1, top_c2 = st.columns(2)
    with top_c1:
        fig_study = plot_study_hours_vs_exam_score(filtered_df)
        st.pyplot(fig_study, width="stretch")
        plt.close(fig_study)

    with top_c2:
        fig_cat = plot_performance_categories(filtered_df)
        st.pyplot(fig_cat, width="stretch")
        plt.close(fig_cat)

    fig_dist = plot_score_distribution(filtered_df)
    st.pyplot(fig_dist, width="stretch")
    plt.close(fig_dist)

    st.subheader("Impact of Study Hours, Attendance & Previous Marks")
    if len(filtered_df) >= 3:
        fig_rel = plot_feature_relationships(filtered_df)
        st.pyplot(fig_rel, width="stretch")
        plt.close(fig_rel)
    else:
        st.info("At least 3 records are needed to draw regression trendlines.")

    heat_col, stats_col = st.columns([1.2, 1])
    with heat_col:
        st.subheader("Correlation Heatmap")
        if len(filtered_df) >= 2:
            fig_heat = plot_correlation_heatmap(filtered_df)
            st.pyplot(fig_heat, width="stretch")
            plt.close(fig_heat)
        else:
            st.info("Need at least 2 records to compute correlations.")

    with stats_col:
        st.subheader("Descriptive Statistics")
        stats_table = filtered_df[FEATURE_COLUMNS + ["final_exam_marks"]].describe().round(2)
        st.dataframe(stats_table, width="stretch")

    st.subheader(f"Student Records Table ({len(filtered_df)} Shown)")
    st.dataframe(filtered_df, width="stretch", height=420)
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Dataset as CSV",
        data=csv_bytes,
        file_name="filtered_student_performance.csv",
        mime="text/csv",
    )


def render_model_evaluation_page() -> None:
    """Render Linear Regression accuracy metrics, equation, and diagnostic plots."""
    st.title("Model Accuracy & Evaluation Metrics")
    if st.session_state.get("df") is None:
        render_dataset_recovery_panel()
        return

    model_results = st.session_state["model_results"]
    metrics = model_results["metrics"]
    coefficients = model_results["coefficients"]
    intercept = model_results["intercept"]

    st.write(
        "The **Linear Regression** model is evaluated on an unseen **20% test split** "
        f"({metrics['test_size']} test students, trained on {metrics['train_size']} students)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("R² Score", f"{metrics['r2']:.4f}", help="Closer to 1.0 means better fit.")
    k2.metric("MAE", f"{metrics['mae']:.2f} marks", help="Average absolute prediction error.")
    k3.metric("RMSE", f"{metrics['rmse']:.2f} marks", help="Root Mean Squared Error.")
    k4.metric("MSE", f"{metrics['mse']:.2f}", help="Mean Squared Error.")

    extra1, extra2 = st.columns(2)
    extra1.metric("Training Set R²", f"{metrics['train_r2']:.4f}")
    if metrics["cv_r2_mean"] is not None:
        extra2.metric(
            "5-Fold Cross-Validation R²",
            f"{metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}",
        )
    else:
        extra2.info("5-Fold CV is shown when the dataset has at least 25 rows.")

    st.subheader("Learned Linear Regression Equation")
    st.code(model_results["equation"], language="text")

    coef_df = pd.DataFrame(
        [
            {
                "Feature": "Study Hours (per day)",
                "Weight (Coefficient)": round(coefficients["study_hours"], 4),
                "Interpretation": f"Each +1 study hour changes predicted marks by {coefficients['study_hours']:+.2f}",
            },
            {
                "Feature": "Attendance (%)",
                "Weight (Coefficient)": round(coefficients["attendance"], 4),
                "Interpretation": f"Each +1% attendance changes predicted marks by {coefficients['attendance']:+.2f}",
            },
            {
                "Feature": "Previous Exam Marks",
                "Weight (Coefficient)": round(coefficients["previous_marks"], 4),
                "Interpretation": f"Each +1 previous mark changes predicted marks by {coefficients['previous_marks']:+.2f}",
            },
            {
                "Feature": "Intercept (Baseline)",
                "Weight (Coefficient)": round(intercept, 4),
                "Interpretation": "Baseline constant added to the weighted sum",
            },
        ]
    )
    st.dataframe(coef_df, width="stretch", hide_index=True)

    plot_col1, plot_col2 = st.columns(2)
    with plot_col1:
        fig_avp = plot_actual_vs_predicted(
            model_results["y_test"], model_results["y_pred"]
        )
        st.pyplot(fig_avp, width="stretch")
        plt.close(fig_avp)

    with plot_col2:
        fig_res = plot_residuals(model_results["y_test"], model_results["y_pred"])
        st.pyplot(fig_res, width="stretch")
        plt.close(fig_res)

    with st.expander("Beginner Guide: What Do These Metrics Mean?"):
        st.markdown(
            """
            - **R² Score (Coefficient of Determination):** Measures how much of the variation in final exam marks
              is explained by Study Hours, Attendance, and Previous Marks. An R² of `0.90` means `90%` variance explained.
            - **MAE (Mean Absolute Error):** The average difference (in marks) between actual and predicted scores.
              Lower is better.
            - **MSE (Mean Squared Error):** Average of squared prediction errors, penalizing larger mistakes more heavily.
            - **RMSE (Root Mean Squared Error):** Square root of MSE, expressed back in the same unit as exam marks (0–100).
            """
        )


def render_upload_page() -> None:
    """Allow uploading a custom CSV dataset and dynamically retraining the model."""
    st.title("Upload Custom Student Dataset")
    st.write(
        "Upload your own `.csv` file to analyze a new batch of students and automatically "
        "retrain the Linear Regression model."
    )

    st.info(
        "**Required CSV Columns:** `Hours_Studied` (or `study_hours`), `Attendance` (or `attendance`), "
        "`Previous_Scores` (or `previous_marks`), and `Exam_Score` (or `final_exam_marks`). "
        "Include `Student_ID` (optional) to enable Student ID search, and at least 10 valid rows."
    )

    sample_template = pd.DataFrame(
        [
            {
                "Student_ID": "STU001",
                "Hours_Studied": 6.5,
                "Attendance": 88.0,
                "Previous_Scores": 76.0,
                "Exam_Score": 82.5,
            },
            {
                "Student_ID": "STU002",
                "Hours_Studied": 3.0,
                "Attendance": 68.0,
                "Previous_Scores": 52.0,
                "Exam_Score": 55.0,
            },
        ]
    )
    st.download_button(
        label="Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="student_data_template.csv",
        mime="text/csv",
    )

    uploader_key = st.session_state.setdefault("uploader_key", 0)
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key=f"csv_uploader_{uploader_key}",
        help="Upload a CSV file with at least 10 rows.",
    )

    if uploaded_file is not None:
        file_sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("last_uploaded_file_sig") != file_sig:
            try:
                load_dataset_into_state(uploaded_file, f"Uploaded: {uploaded_file.name}")
                st.session_state["last_uploaded_file_sig"] = file_sig
                st.session_state.pop("last_prediction", None)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not process the uploaded file: {exc}")

        if st.session_state.get("last_uploaded_file_sig") == file_sig:
            cleaning = st.session_state["cleaning_report"]
            metrics = st.session_state["model_results"]["metrics"]
            st.success(
                f"Successfully loaded **{uploaded_file.name}** and retrained Linear Regression! "
                f"Test R² Score: **{metrics['r2']:.4f}** ({metrics['accuracy_pct']:.1f}%), "
                f"MAE: **{metrics['mae']:.2f}** marks."
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Initial Rows", cleaning["initial_rows"])
            c2.metric("Valid Rows Used", cleaning["final_rows"])
            c3.metric("Duplicates Removed", cleaning["duplicates_removed"])
            c4.metric("Missing Values Handled", cleaning["missing_values_handled"])

    st.divider()
    st.subheader("Current Active Dataset")
    if st.session_state.get("df") is not None:
        st.write(f"**Source:** {st.session_state['dataset_label']}")
        st.dataframe(st.session_state["df"], width="stretch", height=320)
    else:
        render_dataset_recovery_panel()

    if st.session_state.get("dataset_label") != "student_data.csv":
        if st.button("Reset to Default Dataset (student_data.csv)", type="secondary"):
            try:
                load_dataset_into_state(DEFAULT_DATASET_PATH, "student_data.csv")
            except Exception as exc:
                st.session_state["df"] = None
                st.session_state["load_error"] = str(exc)
            st.session_state.pop("last_prediction", None)
            st.session_state.pop("last_uploaded_file_sig", None)
            st.session_state["uploader_key"] = uploader_key + 1
            st.rerun()


def main() -> None:
    inject_custom_css()
    init_session_state()

    with st.sidebar:
        st.header("🎓 Navigation")
        page = st.radio(
            "Go to",
            [
                "Home",
                "Predict Score",
                "Analytics Dashboard",
                "Model Evaluation",
                "Upload Dataset",
            ],
        )

        st.divider()
        st.subheader("Active Model Status")
        if st.session_state.get("df") is not None:
            metrics = st.session_state["model_results"]["metrics"]
            summary = st.session_state["summary"]
            st.caption(f"**Dataset:** {st.session_state['dataset_label']}")
            st.caption(f"**Records:** {summary['total_students']} students")
            st.caption(f"**Linear Regression R²:** {metrics['r2']:.4f}")
            st.caption(f"**RMSE:** {metrics['rmse']:.2f} marks")
        else:
            st.warning("No dataset loaded.")

    if page == "Home":
        render_home_page()
    elif page == "Predict Score":
        render_prediction_page()
    elif page == "Analytics Dashboard":
        render_dashboard_page()
    elif page == "Model Evaluation":
        render_model_evaluation_page()
    elif page == "Upload Dataset":
        render_upload_page()


if __name__ == "__main__":
    main()
