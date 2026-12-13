"""
Project data checker for Student Performance Analysis and Prediction.

Run from the project folder:
    python check_project.py
Or check a specific CSV:
    python check_project.py path/to/student_data.csv
"""

import sys
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Exam_Score",
]

def main():
    csv_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("student_data.csv")

    if not csv_file.exists():
        print(f"ERROR: Could not find dataset: {csv_file}")
        print("Put student_data.csv beside this script, or pass its path.")
        raise SystemExit(1)

    try:
        data = pd.read_csv(csv_file)
    except Exception as exc:
        print(f"ERROR: Could not read CSV: {exc}")
        raise SystemExit(1)

    print(f"\nChecking: {csv_file}")
    print(f"Rows: {len(data)} | Columns: {len(data.columns)}")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing_columns:
        print("ERROR: Missing required columns:", ", ".join(missing_columns))
        print("Required columns:", ", ".join(REQUIRED_COLUMNS))
        raise SystemExit(1)

    print("\nRequired columns: OK")

    numeric = data[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad_numeric = numeric.isna().sum()
    if bad_numeric.any():
        print("\nWARNING: Blank or non-numeric values:")
        print(bad_numeric[bad_numeric > 0].to_string())
    else:
        print("Numeric values: OK")

    print(f"\nDuplicate rows: {data.duplicated().sum()}")
    print(f"Missing values in required columns: {numeric.isna().sum().sum()}")

    ranges = {
        "Hours_Studied": (0, 24),
        "Attendance": (0, 100),
        "Previous_Scores": (0, 100),
        "Exam_Score": (0, 100),
    }
    print("\nRange checks:")
    for col, (low, high) in ranges.items():
        values = numeric[col].dropna()
        invalid = ((values < low) | (values > high)).sum()
        status = "OK" if invalid == 0 else f"{invalid} value(s) outside {low}–{high}"
        print(f"- {col}: {status}")

    print("\nPreview:")
    print(data.head().to_string(index=False))

    if len(data) == 0:
        print("\nERROR: Dataset is empty.")
        raise SystemExit(1)

    print("\nCheck complete. Review any warnings before training your model.")

if __name__ == "__main__":
    main()
