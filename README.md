# 🩺 Diabetes Prediction: From Data to Deployment

A complete end-to-end machine learning project that predicts diabetes risk using clinical blood-work data. This project demonstrates data preprocessing, exploratory data analysis, model training, and API deployment using modern Python tools.

![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-green) ![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Setup Instructions](#setup-instructions)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Testing with cURL](#testing-with-curl)
- [Project Workflow](#project-workflow)
- [Screenshots](#screenshots)
- [Technologies Used](#technologies-used)
- [License](#license)

---

## 🎯 Project Overview

This project implements a complete **MLOps pipeline** for diabetes prediction:

1. **Data Preprocessing**: Clean and prepare diabetes dataset (1,009 patient records)
2. **Exploratory Data Analysis**: Visualize patterns in clinical data
3. **Model Training**: Train and compare 5 classification algorithms
4. **Model Selection**: Select the best performing model (Random Forest: 97.36% accuracy)
5. **API Deployment**: Expose predictions via REST API
6. **Validation**: Comprehensive input validation using Pydantic

### 🎓 Prediction Classes
- **Y** → Diabetic
- **N** → Non-Diabetic  
- **P** → Pre-Diabetic

---

## ✨ Features

✅ **Data Cleaning & Preprocessing**
- Handle missing values intelligently (mean imputation for numeric, mode for categorical)
- Clean and normalize categorical variables
- One-hot encoding for machine learning models

✅ **Comprehensive EDA**
- Gender distribution analysis
- Age and BMI distributions
- Clinical feature correlations
- Class-specific comparisons

✅ **Multi-Model Comparison**
- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

✅ **Production-Ready API**
- FastAPI with async support
- Pydantic validation
- Automatic API documentation (Swagger UI)
- Proper error handling and logging
- Health check endpoint

✅ **Deployment Artifacts**
- Serialized trained model (`diabetes_model.pkl`)
- Training column metadata (`training_columns.pkl`)
- Full dependency specification

---

## 📁 Project Structure

```
MLOPs_Assign/
├── README.md                      # Project documentation (this file)
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore patterns
│
├── data_model.ipynb              # Jupyter notebook with:
│   ├── Part 1: Data Preprocessing
│   ├── Part 2: Exploratory Data Analysis
│   ├── Part 3: Model Training & Evaluation
│   └── Part 4: Model Selection & Saving
│
├── app.py                        # FastAPI application
│
├── diabetes_model.pkl            # Trained Random Forest model (732 KB)
├── training_columns.pkl          # Training column names
│
└── screenshots/                  # API test results
    ├── health_check.png
    ├── predict_response.png
    └── swagger_docs.png
```

---

## 📦 Requirements

- **Python**: 3.10 or higher
- **OS**: Linux, macOS, or Windows
- **Disk Space**: ~1 GB (for virtual environment)

### Python Dependencies

See `requirements.txt`:
```
fastapi
uvicorn
pydantic
pandas
scikit-learn==1.6.1
joblib
```

---

## 🚀 Setup Instructions

### 1. Clone or Download the Project

```bash
cd MLOPs_Assign
```

### 2. Create Virtual Environment

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import fastapi, pandas, sklearn; print('✅ All dependencies installed successfully')"
```

---

## 🏃 Running the Application

### Start the FastAPI Server

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

**Expected Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

### Access the API

- **Interactive API Documentation**: http://localhost:8000/docs
- **Alternative Documentation**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/

---

## 📡 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check (GET)
**Endpoint:** `GET /`

**Purpose:** Verify API is running and model is loaded

**Response:**
```json
{
  "status": "API is running",
  "version": "2.0.0",
  "model_loaded": true
}
```

---

#### 2. Predict Diabetes (POST)
**Endpoint:** `POST /predict`

**Purpose:** Predict diabetes status from patient clinical data

**Request Headers:**
```
Content-Type: application/json
```

**Request Body:**
```json
{
  "age": 65,
  "urea": 7.5,
  "cr": 52.0,
  "hba1c": 11.2,
  "chol": 6.1,
  "tg": 2.8,
  "hdl": 0.9,
  "ldl": 3.5,
  "vldl": 1.2,
  "bmi": 32.5,
  "gender": "M"
}
```

**Input Parameters:**

| Field | Type | Range | Unit | Description |
|-------|------|-------|------|-------------|
| `age` | float | 0-120 | years | Patient age |
| `urea` | float | ≥0 | mmol/L | Blood urea level |
| `cr` | float | ≥0 | μmol/L | Creatinine level |
| `hba1c` | float | 0-20 | % | Hemoglobin A1c |
| `chol` | float | ≥0 | mmol/L | Total cholesterol |
| `tg` | float | ≥0 | mmol/L | Triglycerides |
| `hdl` | float | ≥0 | mmol/L | HDL cholesterol |
| `ldl` | float | ≥0 | mmol/L | LDL cholesterol |
| `vldl` | float | ≥0 | mmol/L | VLDL cholesterol |
| `bmi` | float | 0-80 | kg/m² | Body Mass Index |
| `gender` | string | M, F | - | Patient gender |

**Success Response (200):**
```json
{
  "status": "success",
  "prediction_code": "Y",
  "prediction_label": "Diabetic"
}
```

**Possible Prediction Labels:**
- `Diabetic` (code: Y)
- `Non-Diabetic` (code: N)
- `Pre-Diabetic` (code: P)

**Error Response (422):**
```json
{
  "status": "error",
  "detail": "Input validation failed",
  "errors": [
    {
      "field": "body → gender",
      "message": "gender must be one of ['F', 'M'], got 'X'",
      "invalid_value": "X"
    }
  ]
}
```

**Error Response (503):**
```json
{
  "status": "error",
  "detail": "ML model is not available. Please try again later."
}
```

---

## 📊 Model Performance

### Training & Evaluation Metrics

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** ⭐ | **97.36%** | **96.08%** | **97.36%** | **96.70%** |
| Decision Tree | 96.37% | 95.46% | 96.37% | 95.90% |
| Logistic Regression | 92.74% | 90.72% | 92.74% | 91.49% |
| SVM | 92.74% | 90.58% | 92.74% | 91.14% |
| KNN | 92.08% | 91.38% | 92.08% | 91.62% |

### Dataset Statistics

- **Total Records**: 1,009 patient records
- **Training Set**: 706 samples (70%)
- **Test Set**: 303 samples (30%)
- **Features**: 11 (after preprocessing)
- **Target Classes**: 3 (Y, N, P)
- **Missing Values**: Handled via mean/mode imputation

### Selected Model

**Random Forest Classifier**
- **n_estimators**: 80 trees
- **max_depth**: 10 levels
- **Performance**: Highest accuracy and best generalization

---

## 🧪 Testing with cURL

Open a **new terminal** (keep the server running in the first terminal).

### Test 1: Health Check

```bash
curl -X GET "http://localhost:8000/" \
  -H "Content-Type: application/json"
```

**Expected Output:**
```json
{
  "status": "API is running",
  "version": "2.0.0",
  "model_loaded": true
}
```

**Screenshot:** See `screenshots/health_check.png`

---

### Test 2: Predict Diabetic Patient

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 65,
    "urea": 7.5,
    "cr": 52.0,
    "hba1c": 11.2,
    "chol": 6.1,
    "tg": 2.8,
    "hdl": 0.9,
    "ldl": 3.5,
    "vldl": 1.2,
    "bmi": 32.5,
    "gender": "M"
  }'
```

**Expected Output:**
```json
{
  "status": "success",
  "prediction_code": "Y",
  "prediction_label": "Diabetic"
}
```

**Screenshot:** See `screenshots/predict_response.png`

---

### Test 3: Predict Non-Diabetic Patient

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 28,
    "urea": 4.2,
    "cr": 48.0,
    "hba1c": 5.1,
    "chol": 4.0,
    "tg": 1.2,
    "hdl": 1.8,
    "ldl": 2.1,
    "vldl": 0.6,
    "bmi": 22.0,
    "gender": "F"
  }'
```

**Expected Output:**
```json
{
  "status": "success",
  "prediction_code": "N",
  "prediction_label": "Non-Diabetic"
}
```

---

### Test 4: Validation Error - Invalid Gender

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 45,
    "urea": 5.0,
    "cr": 50.0,
    "hba1c": 6.0,
    "chol": 5.0,
    "tg": 1.5,
    "hdl": 1.2,
    "ldl": 2.5,
    "vldl": 0.8,
    "bmi": 25.0,
    "gender": "X"
  }'
```

**Expected Error (422):**
```json
{
  "status": "error",
  "detail": "Input validation failed",
  "errors": [
    {
      "field": "body → gender",
      "message": "gender must be one of ['F', 'M'], got 'X'",
      "invalid_value": "X"
    }
  ]
}
```

---

### Test 5: Validation Error - Missing Field

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 50,
    "urea": 5.0,
    "cr": 50.0
  }'
```

**Expected Error (422):** Missing required fields error

---

## 📋 Project Workflow

### Phase 1: Data Preprocessing ✅
- Load diabetes dataset (1,009 records)
- Remove ID and patient number columns
- Standardize gender values (fix misspelled entries)
- Apply one-hot encoding to categorical features
- Handle missing values (mean imputation for numeric, mode for categorical)

### Phase 2: Exploratory Data Analysis ✅
- Analyze gender distribution
- Study age demographics
- Examine BMI patterns
- Visualize feature relationships
- Compare diabetic vs non-diabetic groups

### Phase 3: Model Development ✅
- Split data: 70% training, 30% testing
- Train 5 different classification models
- Evaluate using: Accuracy, Precision, Recall, F1-Score
- Identify best performing model: Random Forest (97.36%)

### Phase 4: Deployment ✅
- Serialize trained model to pickle format
- Save feature column metadata
- Implement FastAPI REST API
- Add comprehensive input validation
- Deploy with automatic documentation

### Phase 5: Testing & Validation ✅
- Test API endpoints with cURL
- Verify predictions for various scenarios
- Capture API responses in screenshots
- Validate error handling

---

## 📸 Screenshots

### 1. Health Check Response
![Health Check](screenshots/health_check.png)

### 2. Prediction API Response
![Prediction Response](screenshots/predict_response.png)

### 3. Swagger API Documentation
![Swagger Docs](screenshots/swagger_docs.png)

---

## 🛠 Technologies Used

| Technology | Purpose | Version |
|-----------|---------|---------|
| **Python** | Programming language | 3.10+ |
| **Pandas** | Data manipulation & analysis | Latest |
| **scikit-learn** | Machine learning models | 1.6.1 |
| **NumPy** | Numerical computing | Latest |
| **Matplotlib** | Data visualization | Latest |
| **Seaborn** | Statistical visualization | Latest |
| **FastAPI** | REST API framework | 0.95+ |
| **Uvicorn** | ASGI server | Latest |
| **Pydantic** | Data validation | v2 |
| **Joblib** | Model serialization | Latest |

---

## 🔍 Key Implementation Details

### Data Preprocessing
- **Missing Value Strategy**: Mean imputation for continuous variables, mode imputation for categorical
- **Categorical Encoding**: One-hot encoding with drop_first=True to avoid multicollinearity
- **Gender Normalization**: Uppercase standardization with fallback for misspellings

### Model Architecture
- **Best Model**: Random Forest Classifier with 80 trees
- **Input Features**: 11 clinical and demographic variables
- **Feature Scaling**: StandardScaler for algorithms requiring normalization (LR, KNN, SVM)
- **Hyperparameters**: Optimized for balance between accuracy and generalization

### API Design
- **Validation**: Strict Pydantic v2 validation with field-level constraints
- **Error Handling**: Comprehensive exception handlers with meaningful error messages
- **Logging**: Structured logging at INFO, WARNING, and ERROR levels
- **Documentation**: Auto-generated OpenAPI/Swagger documentation

---

## 📝 Usage Example (Python)

```python
import requests
import json

# API endpoint
url = "http://localhost:8000/predict"

# Patient data
patient = {
    "age": 55,
    "urea": 6.0,
    "cr": 50.0,
    "hba1c": 8.5,
    "chol": 5.5,
    "tg": 2.0,
    "hdl": 1.0,
    "ldl": 3.0,
    "vldl": 0.9,
    "bmi": 28.5,
    "gender": "M"
}

# Make prediction
response = requests.post(url, json=patient)
result = response.json()

print(f"Prediction: {result['prediction_label']}")
print(f"Confidence Code: {result['prediction_code']}")
```

---

## 🐛 Troubleshooting

### Issue: "Model file missing: diabetes_model.pkl"
**Solution:** Ensure you're running the app from the project root directory where the `.pkl` files are located.

### Issue: "Port 8000 already in use"
**Solution:** Use a different port:
```bash
uvicorn app:app --reload --port 8001
```

### Issue: "ModuleNotFoundError: No module named 'fastapi'"
**Solution:** Activate virtual environment and reinstall dependencies:
```bash
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### Issue: Validation errors on prediction
**Solution:** Verify all required fields are present and within valid ranges. Check the API documentation at `/docs`.

---

## 📖 Additional Resources

- **FastAPI Documentation**: https://fastapi.tiangolo.com/
- **Pydantic Documentation**: https://docs.pydantic.dev/
- **scikit-learn Documentation**: https://scikit-learn.org/
- **Uvicorn Documentation**: https://www.uvicorn.org/

---

## 📄 License

This project is part of the MLOps Spring 2026 Assignment 1.

---

## 👤 Author

**Muhammad Ahsan**  
📧 Email: muhammadahsan513513@gmail.com

---

## 🙏 Acknowledgments

- Dataset: Diabetes medical dataset (1,009 patient records)
- Course: MLOps (Spring 2026)
- Built with FastAPI, scikit-learn, and Pandas

---

## 📞 Support

For questions or issues, please refer to the API documentation at `http://localhost:8000/docs` when the server is running.

---

**Last Updated:** June 2026  
**Project Status:** ✅ Complete and Production-Ready
