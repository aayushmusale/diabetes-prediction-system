# Diabetes Prediction System

A comprehensive machine learning project that predicts diabetes risk using medical parameters and patient demographics. Features an interactive Streamlit web application for easy access to predictions and analytics.

## 📋 Overview

This project implements an intelligent diabetes prediction system using an ensemble voting classifier that combines Decision Tree, K-Nearest Neighbors, and Logistic Regression algorithms. The system processes medical data and provides detailed risk assessments with interactive visualizations.

## 🔧 Dependencies

Install all required packages using the provided requirements file:

```bash
pip install -r requirements.txt
```

**Required Libraries:**

### Core ML & Data Processing
- `pandas==2.1.4` - Data manipulation and analysis
- `numpy==1.24.3` - Numerical computing
- `scikit-learn==1.3.2` - Machine learning algorithms
- `joblib==1.3.2` - Model serialization

### Visualization
- `matplotlib==3.8.2` - Static plotting
- `seaborn==0.13.0` - Statistical visualizations
- `plotly==5.18.0` - Interactive charts

### Web Application
- `streamlit==1.29.0` - Web interface framework
- `pillow==10.1.0` - Image processing

### Optional
- `pyarrow==14.0.1` - Performance optimization

## 📊 Dataset Information

**Dataset:** Pima Indians Diabetes Database (`diabetes.csv`)

**Source:** National Institute of Diabetes and Digestive and Kidney Diseases

**Features (8 total):**

| Feature | Description | Unit | Range |
|---------|-------------|------|-------|
| Pregnancies | Number of pregnancies | count | 0-17 |
| Glucose | Plasma glucose concentration | mg/dL | 0-199 |
| BloodPressure | Diastolic blood pressure | mm Hg | 0-122 |
| SkinThickness | Triceps skin fold thickness | mm | 0-99 |
| Insulin | 2-Hour serum insulin | μU/mL | 0-846 |
| BMI | Body mass index | kg/m² | 0-67 |
| DiabetesPedigreeFunction | Genetic diabetes risk | score | 0.078-2.42 |
| Age | Patient age | years | 21-81 |

**Target Variable:** Outcome
- `0` = Non-Diabetic
- `1` = Diabetic

**Dataset Size:**
- Total samples: 768
- Diabetic cases: 268 (34.9%)
- Non-Diabetic: 500 (65.1%)

## 🔄 Workflow

### 1. Data Loading & Preprocessing

- Loads the diabetes dataset
- Displays comprehensive dataset statistics
- Handles zero values (replaces with NaN for biological impossibility)
- Features: Glucose, BloodPressure, SkinThickness, Insulin, BMI

### 2. Exploratory Data Analysis

- Target variable distribution visualization
- Feature relationship analysis with pairplots
- Statistical summaries

### 3. Data Pipeline

**Pipeline Steps:**
1. **SimpleImputer** - Handles missing values using mean strategy
2. **MinMaxScaler** - Normalizes features to [0, 1] range
3. **VotingClassifier** - Ensemble prediction with soft voting

### 4. Model Architecture

**Ensemble Voting Classifier with 3 base models:**

1. **Decision Tree Classifier**
   - Max depth: 5
   - Min samples split: 20
   - Min samples leaf: 10

2. **K-Nearest Neighbors**
   - Neighbors: 13
   - Weights: distance
   - Metric: euclidean

3. **Logistic Regression**
   - Max iterations: 1000
   - Solver: lbfgs

**Voting Strategy:** Soft voting (averages predicted probabilities)

### 5. Data Splitting

- Training set: 80% (614 samples)
- Testing set: 20% (154 samples)
- Stratified split to maintain class distribution
- Random state: 42 (reproducibility)

### 6. Model Evaluation

- Training and testing accuracy scores
- Individual model performance analysis
- Detailed classification report
- Confusion matrix with heatmap
- Feature importance visualization

### 7. Model Persistence

- Saves complete pipeline using joblib
- Demonstrates model loading and prediction
- Sample predictions with probability scores

## 🚀 Running the Project

### Method 1: Command Line Training

Run the main training script:

```bash
python DiabetesPredictionModel.py
```

### Method 2: Web Application

Launch the interactive Streamlit app:

```bash
streamlit run app.py
```

The web application will open in your browser at `http://localhost:8501`

## 📱 Web Application Features

### 🏠 Home Page
- Project overview and objectives
- Model architecture information
- Feature descriptions
- Quick access navigation

### 📊 Single Prediction
- Interactive form for patient data input
- Real-time diabetes risk prediction
- Probability gauge visualization
- Detailed confidence scores
- Personalized health recommendations

### 📤 Batch Prediction
- CSV file upload for multiple patients
- Sample data download
- Bulk prediction processing
- Summary statistics and visualizations
- Downloadable results

### 📈 Model Analytics
- Model architecture details
- Performance metrics dashboard
- Confusion matrix visualization
- Feature importance analysis
- Individual model comparison

### ℹ️ About
- Complete project documentation
- Technical implementation details
- Technology stack overview
- Academic information

## 📊 Model Performance

### Ensemble Model (Voting Classifier)
```
Training Accuracy   : 81.00%
Testing Accuracy    : 78.50%

Classification Report (Test Set):
              precision    recall  f1-score   support

 No Diabetes       0.80      0.85      0.82       100
    Diabetes       0.71      0.63      0.67        54

    accuracy                           0.78       154
   macro avg       0.76      0.74      0.75       154
weighted avg       0.78      0.78      0.78       154

Confusion Matrix:
[[85 15]
 [22 32]]
```

### Individual Model Performance

| Model | Training Accuracy | Testing Accuracy |
|-------|-------------------|------------------|
| Decision Tree | 82% | 74% |
| K-Nearest Neighbors | 78% | 76% |
| Logistic Regression | 77% | 75% |
| **Voting Ensemble** | **81%** | **78.5%** |

## 🎯 Feature Importance

Top contributing features (from Decision Tree):

1. **Glucose** - 28%
2. **BMI** - 19%
3. **Insulin** - 12%
4. **BloodPressure** - 9%
5. **DiabetesPedigreeFunction** - 9%
6. **Age** - 8%
7. **Pregnancies** - 8%
8. **SkinThickness** - 7%

## 📁 Project Structure

```
diabetes-prediction/
├── DiabetesPredictionModel.py    # Main training script
├── app.py                         # Streamlit web application
├── diabetes.csv                   # Dataset
├── requirements.txt               # Python dependencies
├── diabetes_model_pipeline.joblib # Saved trained model
└── README.md                      # Project documentation
```

## 🔍 Usage Examples

### Training the Model

```python
# Run the complete pipeline
python DiabetesPredictionModel.py
```

### Making Predictions (Python)

```python
import joblib
import pandas as pd

# Load the model
model = joblib.load('diabetes_model_pipeline.joblib')

# Prepare input data
patient_data = pd.DataFrame({
    'Pregnancies': [6],
    'Glucose': [148],
    'BloodPressure': [72],
    'SkinThickness': [35],
    'Insulin': [0],
    'BMI': [33.6],
    'DiabetesPedigreeFunction': [0.627],
    'Age': [50]
})

# Make prediction
prediction = model.predict(patient_data)
probability = model.predict_proba(patient_data)

print(f"Prediction: {'Diabetic' if prediction[0] == 1 else 'Non-Diabetic'}")
print(f"Probability: {probability[0]}")
```

### Using the Web App

1. Navigate to **Single Prediction** page
2. Enter patient medical parameters
3. Click "Predict Diabetes Risk"
4. View results with visualizations and recommendations

## ⚠️ Important Notes

### Data Quality
- Zero values in biological features (Glucose, BloodPressure, etc.) are treated as missing
- Mean imputation is used for missing values
- All features are normalized before prediction

### Model Limitations
- Designed for females aged 21+ (Pima Indians demographic)
- Should not replace professional medical diagnosis
- Educational and research purposes only

### Best Practices
- Always provide complete patient data when possible
- Review model confidence scores before making decisions
- Consult healthcare professionals for medical advice

## 🎓 Academic Information

**Project:** Diabetes Prediction System  
**Course:** Project Development Lab (PDL)  
**Year:** 3rd Year Engineering  
**Author:** Aayush Musale  
**Version:** 1.0.0  
**Date:** October 29, 2025  

## 📄 License

This project is created for educational purposes as part of academic coursework.

## 🙏 Acknowledgments

- **Dataset:** UCI Machine Learning Repository - Pima Indians Diabetes Database
- **ML Framework:** scikit-learn development team
- **Web Framework:** Streamlit team
- **Visualization:** Plotly, Matplotlib, and Seaborn contributors

## 📧 Contact

For questions or feedback about this project, please reach out through appropriate academic channels.

---

**Built with ❤️ using Python, Scikit-learn, and Streamlit**
