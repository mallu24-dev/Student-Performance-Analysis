# Student Performance Analysis and Prediction

A beginner-friendly Machine Learning college mini project built with **Python**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Scikit-learn (Linear Regression)**, and **Streamlit**.

This web application predicts a student's **Final Exam Marks (0–100)** based on their **Daily Study Hours**, **Attendance Percentage (%)**, and **Previous Exam Marks**, classifies performance into **High**, **Average**, or **Low**, and provides an interactive analytics dashboard.

---

## Features

- **Home Page:** Project introduction, workflow explanation, performance classification thresholds, and active dataset preview.
- **Student Score Predictor:** Student information form (Name, Roll Number, Department, Academic Year) + inputs for Study Hours, Attendance %, and Previous Exam Marks, with a **Predict Marks** button, predicted score, performance badge, formula breakdown, and actionable recommendations.
- **Performance Thresholds:**
  - **High Performance:** `>= 75.0` marks
  - **Average Performance:** `50.0 – 74.99` marks
  - **Low Performance:** `< 50.0` marks
- **Analytics Dashboard:** Interactive Matplotlib & Seaborn charts (score distribution, performance category counts, feature regression trendlines, correlation heatmap, descriptive statistics, and CSV export).
- **Model Accuracy & Evaluation:** Displays **R² Score**, **MAE**, **MSE**, **RMSE**, 5-fold Cross-Validation R², learned Linear Regression equation, **Actual vs Predicted** scatter plot, and **Residual Plot**.
- **Custom Dataset Upload:** Upload your own `.csv` file (or download the sample template) to automatically clean data, retrain Linear Regression, and update all charts and predictions.

---

## Project Structure

```text
Student_performance_project/
├── app.py                        # Main Streamlit web application
├── train_model.py                # Optional terminal script to train & test the model
├── requirements.txt              # Python package dependencies
├── README.md                     # Setup and usage guide
├── data/
│   └── student_performance.csv   # Sample dataset (200 student records)
└── src/
    ├── __init__.py
    ├── data_processing.py        # Pandas & NumPy loading, cleaning, and categorization
    ├── model.py                  # Scikit-learn Linear Regression & evaluation metrics
    └── visualizations.py         # Matplotlib & Seaborn chart functions
```

---

## Step-by-Step Setup & Run Guide (For Beginners)

### Step 1: Install Python (Skip if already installed)
1. Download **Python 3.10, 3.11, or 3.12** from [python.org/downloads](https://www.python.org/downloads/).
2. Run the installer.
3. **Important:** On the first screen, check the box **"Add python.exe to PATH"**, then click **Install Now**.
4. Verify installation by opening **Command Prompt** or **PowerShell** and running:
   ```powershell
   python --version
   ```

### Step 2: Open the Project Folder in Terminal
Open **PowerShell** (or VS Code's integrated terminal) and navigate to the project directory:
```powershell
cd C:\Users\DELL\Downloads\Student_performance_project
```

### Step 3: Create and Activate a Virtual Environment (Recommended)
Create an isolated environment named `.venv`:
```powershell
python -m venv .venv
```
Activate it on Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell shows an execution policy error, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt and run `.venv\Scripts\activate.bat`.)*

On macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4: Install Required Libraries
With the virtual environment active, install all dependencies from `requirements.txt`:
```powershell
pip install -r requirements.txt
```

### Step 5: Test Model Training in Terminal (Optional)
Run the standalone training script to verify dataset loading, Linear Regression metrics, and sample prediction:
```powershell
python train_model.py
```

### Step 6: Launch the Streamlit Website
Start the web application:
```powershell
streamlit run app.py
```
Your default browser will open automatically at **`http://localhost:8501`**.

---

## Dataset Format (For Custom Uploads)

The built-in dataset is located at `data/student_performance.csv` with 200 records.  
If you upload your own `.csv` file on the **Upload Dataset** page, include at least **10 valid rows** with these columns:

| Column Name | Description | Valid Range |
| :--- | :--- | :--- |
| `study_hours` | Daily self-study hours | `0 - 24` |
| `attendance` | Class attendance percentage | `0 - 100` |
| `previous_marks` | Previous exam score | `0 - 100` |
| `final_exam_marks` | Target final exam score | `0 - 100` |

Optional columns such as `student_id` and `student_name` are also preserved for display.

---

## Model & Evaluation Metrics Explained

- **Algorithm:** `LinearRegression` from `sklearn.linear_model` with an **80% training / 20% testing** split (`random_state=42`).
- **R² Score:** Fraction of variance in final exam marks explained by the input features (closer to `1.0` is better).
- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual marks.
- **MSE (Mean Squared Error):** Average squared error (penalizes larger mistakes).
- **RMSE (Root Mean Squared Error):** Square root of MSE, in the same `0–100` marks unit.
