"""Standalone script to train and evaluate the Linear Regression model from the terminal."""

from __future__ import annotations

from pathlib import Path

from src.data_processing import get_dataset_summary, load_and_clean_data
from src.model import predict_student_score, save_model, train_linear_regression


def main() -> None:
    project_root = Path(__file__).resolve().parent
    primary_dataset = project_root / "student_data.csv"
    fallback_dataset = project_root / "data" / "student_performance.csv"
    dataset_path = primary_dataset if primary_dataset.exists() else fallback_dataset
    model_output_path = project_root / "models" / "linear_regression_model.pkl"

    print("=" * 60)
    print("Student Performance Analysis and Prediction - Model Training")
    print("=" * 60)

    df, cleaning_report = load_and_clean_data(dataset_path)
    summary = get_dataset_summary(df)

    print(f"Dataset loaded: {dataset_path.name}")
    print(f"Total valid student records: {summary['total_students']}")
    print(
        f"Cleaning summary -> Duplicates removed: {cleaning_report['duplicates_removed']}, "
        f"Missing values handled: {cleaning_report['missing_values_handled']}"
    )
    print(
        f"Performance split -> High: {summary['high_count']} ({summary['high_pct']}%), "
        f"Average: {summary['average_count']} ({summary['average_pct']}%), "
        f"Low: {summary['low_count']} ({summary['low_pct']}%)"
    )

    results = train_linear_regression(df)
    metrics = results["metrics"]

    print("\n--- Model Evaluation Metrics (Test Set) ---")
    print(f"Train / Test Split : {metrics['train_size']} / {metrics['test_size']} rows")
    print(f"R2 Score           : {metrics['r2']:.4f} ({metrics['accuracy_pct']:.2f}% variance explained)")
    print(f"MAE                : {metrics['mae']:.2f} marks")
    print(f"MSE                : {metrics['mse']:.2f}")
    print(f"RMSE               : {metrics['rmse']:.2f} marks")
    if metrics["cv_r2_mean"] is not None:
        print(
            f"5-Fold CV R2       : {metrics['cv_r2_mean']:.4f} +/- {metrics['cv_r2_std']:.4f}"
        )

    print("\n--- Learned Linear Regression Equation ---")
    print(results["equation"])

    saved_path = save_model(results["model"], model_output_path)
    print(f"\nSaved trained model to: {saved_path}")

    sample_pred = predict_student_score(
        model=results["model"],
        study_hours=6.5,
        attendance=88.0,
        previous_marks=74.0,
    )
    print("\n--- Sample Prediction Check ---")
    print("Input  -> Study Hours: 6.5, Attendance: 88%, Previous Marks: 74")
    print(
        f"Output -> Predicted Marks: {sample_pred['predicted_marks']}/100 "
        f"({sample_pred['performance_level']} Performance)"
    )


if __name__ == "__main__":
    main()
