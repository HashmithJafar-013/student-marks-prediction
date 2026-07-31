# Student Marks Prediction Project

![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)

> **Predicting student exam performance from study hours using Ordinary Least Squares (OLS) Linear Regression.**

---

## 📌 Project Overview
In educational analytics, understanding the quantitative impact of study duration on academic outcome is vital for curriculum planning and personal time management. This project builds a production-ready, modular machine learning pipeline to model the relationship between daily study hours and exam scores percentage. Utilizing Scikit-Learn's Ordinary Least Squares (OLS) Linear Regression, the model predicts student marks with high statistical precision ($R^2 = 0.9678$).

---

## 📊 Dataset Description
The model is trained on the classic **Student Scores** dataset (25 observations, 2 features):
- **`Hours`**: Number of hours studied per day (continuous quantitative feature, range: 1.1 to 9.2 hours).
- **`Scores`**: Percentage mark obtained in the examination (continuous target variable, range: 17% to 95%).

*Note: The dataset maintains zero missing values, zero duplicates, and a strong positive linear relationship.*

---

## 🛠️ Tech Stack & Dependencies
- **Programming Language:** Python 3.9+
- **Data Manipulation & Analysis:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Interactive Development:** `jupyter`

---

## 📁 Project Structure

```
student-marks-prediction/
├── data/
│   └── student_scores.csv       # Clean raw dataset
├── notebooks/
│   └── analysis.ipynb           # Interactive Jupyter analysis notebook
├── src/
│   ├── __init__.py              # Package initializer
│   ├── data_loader.py           # Data ingestion, cleaning, and inspection
│   ├── train.py                 # Train/test split and OLS model fitting
│   └── evaluate.py              # Performance metrics, prediction, and visual plotting
├── outputs/
│   ├── scatter_hours_vs_scores.png # Exploratory scatter plot
│   ├── correlation_heatmap.png     # Pearson correlation heatmap
│   └── regression_line.png         # Fitted regression line overlay
├── main.py                      # Master pipeline entry point script
├── requirements.txt             # Pinned project dependencies
├── README.md                    # Project documentation & presentation
└── LICENSE                      # MIT Open Source License
```

---

## 🚀 Setup & Execution Instructions

### 1. Clone & Navigate to Project Directory
```bash
cd student-marks-prediction
```

### 2. Create and Activate Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Full ML Pipeline
```bash
python main.py
```

### 5. Open Interactive Notebook (Optional)
```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## 📈 Model Results & Performance Evaluation

### Fitted Linear Equation
$$\text{Predicted Score (\%)} = 2.8269 + 9.6821 \times \text{Hours}$$

- **y-Intercept ($\beta_0 = 2.8269$):** Baseline expected score for 0 study hours.
- **Slope Coefficient ($\beta_1 = 9.6821$):** For every additional 1 hour studied per day, the expected score increases by **~9.68 percentage points**.

---

### Key Visualizations

#### 1. Exploratory Scatter Analysis
![Scatter Plot](scatter_hours_vs_scores.png)

#### 2. Pearson Correlation Heatmap (r = 0.9762)
![Correlation Heatmap](correlation_heatmap.png)

#### 3. Fitted OLS Regression Line
![Regression Line](regression_line.png)

---

### Quantitative Evaluation Metrics (Test Set - 20% Split)

| Evaluation Metric | Value | Description |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | `3.9208` | Average absolute deviation between actual and predicted scores. |
| **Mean Squared Error (MSE)** | `18.9432` | Average squared error magnitude. |
| **Root Mean Squared Error (RMSE)** | `4.3524` | Standard error of regression predictions in percentage points. |
| **R-squared ($R^2$) Score** | `0.9678` | **96.78%** of total score variance is explained by study hours. |

---

### Test Set: Actual vs. Predicted Scores

| Hours Studied | Actual Score (%) | Predicted Score (%) | Absolute Error (%) |
| :---: | :---: | :---: | :---: |
| 8.3 | 81 | 83.19 | 2.19 |
| 2.5 | 30 | 27.03 | 2.97 |
| 2.5 | 21 | 27.03 | 6.03 |
| 6.9 | 76 | 69.63 | 6.37 |
| 5.9 | 62 | 59.95 | 2.05 |

---

### Sample Unseen Predictions

- **9.25 Hours Studied/Day:** Predicted Score = **92.39%**
- **4.00 Hours Studied/Day:** Predicted Score = **41.56%**
- **7.50 Hours Studied/Day:** Predicted Score = **75.44%**

---

## 🎯 Conclusions & Model Limitations

1. **Strong Linear Relationship:** The empirical data demonstrates an exceptionally high positive Pearson correlation ($r = 0.9762$). The fitted Ordinary Least Squares model captures $96.78\%$ of score variation, proving study duration to be a primary determinant of exam outcomes.
2. **Predictive Accuracy:** With an RMSE of $4.35$ percentage points and an MAE of $3.92$ percentage points on unseen test data, the model yields tight prediction bounds within realistic academic grading scales.
3. **Extrapolation Caution:** The model is parameterized on study durations between $1.1$ and $9.2$ hours per day. Extrapolating beyond $10$ hours per day could yield unrealistic predictions ($>100\%$) due to diminishing marginal returns and physical fatigue, which simple linear models cannot capture.
4. **Sample Size & Omitted Variables:** While linear assumptions hold strongly, the sample size ($N=25$) is small. Additionally, omitted confounding features—such as prior subject proficiency, sleep quality, and study methodology efficiency—are captured within residual noise rather than explicit features.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
