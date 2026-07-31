"""
Main Pipeline Runner Script.

Executes the complete end-to-end data science pipeline for Student Marks Prediction:
1. Ingests and cleans dataset.
2. Performs Exploratory Data Analysis & Pearson correlation logging.
3. Splits data into Train and Test sets (80/20).
4. Trains Ordinary Least Squares Linear Regression model.
5. Evaluates model performance (MAE, MSE, RMSE, R²).
6. Displays actual vs predicted scores table and unseen prediction for 9.25 study hours.
7. Renders and saves high-resolution plots to the `outputs/` directory.
"""

import sys
import os

# Ensure src module can be resolved relative to project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_dataset, inspect_and_clean_data
from src.train import split_data, train_linear_regression
from src.evaluate import (
    evaluate_model,
    compare_actual_vs_predicted,
    predict_unseen_hours,
    generate_visualizations,
)


def run_pipeline() -> None:
    """Run the entire Student Marks Prediction end-to-end workflow."""
    print("=========================================================")
    print("   STUDENT MARKS PREDICTION - END-TO-END ML PIPELINE")
    print("=========================================================")

    # 1. Load Data
    data_path = os.path.join(PROJECT_ROOT, "data", "student_scores.csv")
    df_raw = load_dataset(data_path)

    # 2. Inspect & Clean Data
    df_clean, metadata = inspect_and_clean_data(df_raw)

    # 3. Train / Test Split
    X_train, X_test, y_train, y_test = split_data(
        df_clean, feature_col="Hours", target_col="Scores", test_size=0.2, random_state=42
    )

    # 4. Train Linear Regression Model
    model, model_params = train_linear_regression(X_train, y_train)

    # 5. Evaluate Model Metrics
    metrics = evaluate_model(model, X_test, y_test)

    # 6. Actual vs Predicted Comparison Table
    df_comp = compare_actual_vs_predicted(model, X_test, y_test)

    # 7. Unseen Predictions (e.g. 9.25 study hours)
    unseen_sample_hours = [9.25, 4.0, 7.5]
    df_unseen = predict_unseen_hours(model, unseen_sample_hours)

    # 8. Generate & Save Visualizations
    output_directory = os.path.join(PROJECT_ROOT, "outputs")
    saved_plot_paths = generate_visualizations(df_clean, model, output_dir=output_directory)

    print("\n=========================================================")
    print(" Pipeline execution completed successfully!")
    print(f" All outputs and figures saved inside: {output_directory}")
    print("=========================================================")


if __name__ == "__main__":
    run_pipeline()
