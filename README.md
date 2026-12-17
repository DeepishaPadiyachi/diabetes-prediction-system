# Diabetes Prediction System

A machine learning-based diabetes prediction system that compares multiple classification algorithms and provides predictions through a Python desktop application built using Tkinter.

## Project Overview

This project focuses on developing a machine learning model to predict diabetes status using health, lifestyle, and medical-related attributes.

Four classification algorithms are implemented and evaluated to compare their predictive performance. A Tkinter-based desktop application allows users to enter relevant information and obtain a model-generated prediction.

**Key Highlights**
- Data preprocessing and feature selection.
- Comparison of four machine learning algorithms.
- Evaluation using multiple classification metrics.
- Trained model saved using Joblib.
- Interactive desktop application using Tkinter.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas
- **Data Visualization:** Matplotlib
- **Model Persistence:** Joblib
- **GUI Development:** Tkinter

## Project Workflow

1. **Data Preparation:** Load the dataset, inspect its structure, identify feature types, examine missing values, and remove selected unnecessary features.
2. **Data Preprocessing:** Handle missing values using imputation and encode categorical variables using One-Hot Encoding.
3. **Model Training:** Train classification algorithms using an 80:20 training and testing split.
4. **Model Comparison:** Evaluate and compare the performance of four algorithms.
5. **Prediction:** Use the trained model to generate predictions for new inputs.
6. **Application:** Provide a graphical interface for entering information and viewing predictions.

## Machine Learning Algorithms

The following classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Gradient Boosting Classifier

## Model Performance

The algorithms were evaluated using Accuracy, Precision, Recall, F1 Score, and ROC-AUC.

| Algorithm | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 83.97% | 85.35% | 88.46% | 86.88% | 91.69% |
| Decision Tree | 86.29% | 88.06% | 89.26% | 88.66% | 85.55% |
| Random Forest | 92.02% | 99.97% | 86.73% | 92.88% | 94.13% |
| Gradient Boosting | 92.03% | 99.98% | 86.73% | 92.89% | 94.73% |

**Best Recorded Model:** Gradient Boosting achieved the highest recorded accuracy and F1 Score among the four evaluated algorithms.

*Note: These are the recorded experimental results and have not been independently clinically validated.*

## Visualizations

The project includes visual comparisons of the classification algorithms and their confusion matrices.

### Algorithm Performance Comparison

![Algorithm Comparison](algorithm_comparison.png)

### Confusion Matrix Comparison

![Confusion Matrix Comparison](confusion_matrix_comparison.png)

## Project Structure

```text
diabetes-prediction-system/
│
├── 01_data_preparation.py
├── 02_train_model.py
├── 03_algorithm_comparison.py
├── 04_predict.py
├── 05_app.py
│
├── Diabetes.csv
├── diabetes_gradient_boosting_model.pkl
│
├── algorithm_comparison.png
├── algorithm_comparison_results.csv
├── confusion_matrix_comparison.png
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/DeepishaPadiyachi/diabetes-prediction-system.git
```

### 2. Navigate to the project directory

```bash
cd diabetes-prediction-system
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

Run the scripts in the following order:

```bash
python 01_data_preparation.py
```

```bash
python 02_train_model.py
```

```bash
python 03_algorithm_comparison.py
```

To run the prediction application, ensure the trained model is available and execute:

```bash
python 05_app.py
```

## Application

The project includes a Tkinter-based desktop interface where users can enter health and lifestyle information.

The application validates user inputs and displays the model-generated prediction along with its estimated probability.

## Future Improvements

- Explore additional classification algorithms.
- Improve model validation and hyperparameter tuning.
- Perform more detailed feature importance analysis.
- Enhance the desktop application's interface and usability.
- Evaluate the model on independently sourced and validated datasets.

## Disclaimer

This project is developed for educational and academic purposes. Its predictions are not intended for medical diagnosis, treatment decisions, or replacement of professional medical advice.

## Author

**Deepisha Padiyachi**

B.Sc. Information Technology

[GitHub Profile](https://github.com/DeepishaPadiyachi)
