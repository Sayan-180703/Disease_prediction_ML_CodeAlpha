# Disease Prediction from Medical Data
### CodeAlpha Machine Learning Internship — Task 2

A machine learning web application that predicts the likelihood of
three major diseases using patient medical data.

---

## Diseases Covered
| Disease | Dataset | Patients | Features |
|---------|---------|----------|----------|
| Heart Disease | UCI Cleveland | 270 | 13 |
| Diabetes | Pima Indians | 768 | 8 |
| Breast Cancer | Wisconsin | 569 | 30 |

---

## Algorithms Used
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest (100-200 trees)
- XGBoost (Gradient Boosting)

---

## Model Performance
| Disease | Best Model | Accuracy |
|---------|-----------|----------|
| Heart Disease | XGBoost | ~91% |
| Diabetes | Random Forest | ~82% |
| Breast Cancer | SVM / XGBoost | ~97% |

---

## Tech Stack
| Component | Tool |
|-----------|------|
| Language | Python 3.12 |
| ML Library | scikit-learn |
| Boosting | XGBoost |
| UI | Streamlit |
| Storage | Google Drive |
| Notebook | Google Colab |

---

## Full Pipeline
EDA → Preprocessing → Training → Evaluation →
Hyperparameter Tuning (GridSearchCV, 5-fold CV) → Streamlit UI

---

## Project Structure
```
disease-prediction-ml-codealpha/
|
|-- app/
|   |-- app.py                 (Streamlit web application)
|
|-- notebook/
|   |-- Disease_Prediction_CodeAlpha.ipynb
|
|-- plots/
|   |-- correlation_heatmaps.png
|   |-- feature_importance.png
|   |-- roc_heart.png
|   |-- roc_diabetes.png
|   |-- roc_cancer.png
|
|-- data/
|   |-- evaluation_summary.csv
|
|-- models/
|   |-- metadata.json
|   |-- feature_columns.json
|
|-- requirements.txt
```

---

## Medical Disclaimer
This tool is for educational and research purposes only.
It is not a substitute for professional medical diagnosis.
Always consult a qualified physician.

---

## Author
Built for CodeAlpha Machine Learning Internship