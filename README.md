# Student Failure Risk API

This project rebuilds the assignment as a **Risk Modeling API** using the uploaded `student_data.csv` dataset. The service predicts whether a student is **at risk of failing** and returns a **probability** using `predict_proba`, which matches the assignment requirement.

## 1) Prediction Task
- **Task type:** Risk Modeling
- **Target:** `failure_risk`
- **Definition:** `failure_risk = 1` when `G3 < 10`, otherwise `0`
- **Why this works:** It is a binary risk problem and the API returns a calibrated probability-like score for the positive class.

## 2) Dataset
- Source file: `student_data.csv`
- Rows: 395
- Original columns: 33
- Modeling note: `G3` is used only to create the target, then removed from the feature set to avoid target leakage.

## 3) API Users
### Target users
- Academic advisors
- Student success teams
- School administrators

### Expected request volume
- ~200 requests per day
- Mostly real-time single-student predictions
- Small enough for a lightweight containerized REST API

### User requirements
- Prediction response in under 1 second for a single request
- Easy browser testing through `/docs`
- JSON request/response contract
- Basic health and service metrics endpoints

## 4) Model Choice
The final model is **GradientBoostingClassifier**.

### Why this model was chosen
- Works well on mixed educational and behavioral features after preprocessing
- Supports `predict_proba()` for risk scoring
- Performs better than a basic baseline logistic regression on this dataset
- Easy to explain in a classroom presentation compared with heavier models

### Preprocessing
- Numeric features: median imputation + standardization
- Categorical features: most-frequent imputation + one-hot encoding
- Train/test split: 80/20 with stratification

## 5) Evaluation Metrics
Accuracy is not the main metric because the assignment explicitly warns against it.

Primary metrics used:
- **F1-score**: balances precision and recall
- **Log Loss**: evaluates probability quality
- **ROC-AUC**: checks ranking quality of risk probabilities

Example metrics from `model_metrics.json` after training:
- F1 Score: **0.8846**
- Log Loss: **0.1939**
- ROC-AUC: **0.9746**
- Precision: **0.8846**
- Recall: **0.8846**

## 6) User Interaction
### Input format
- JSON request body to `/predict`
- Validated with Pydantic

### Output format
- JSON response
- Includes both the binary prediction and failure probability

### Example request
```json
{
  "school": "GP",
  "sex": "F",
  "age": 17,
  "address": "U",
  "famsize": "GT3",
  "Pstatus": "T",
  "Medu": 4,
  "Fedu": 4,
  "Mjob": "teacher",
  "Fjob": "services",
  "reason": "course",
  "guardian": "mother",
  "traveltime": 1,
  "studytime": 2,
  "failures": 0,
  "schoolsup": "no",
  "famsup": "yes",
  "paid": "no",
  "activities": "yes",
  "nursery": "yes",
  "higher": "yes",
  "internet": "yes",
  "romantic": "no",
  "famrel": 4,
  "freetime": 3,
  "goout": 3,
  "Dalc": 1,
  "Walc": 1,
  "health": 4,
  "absences": 2,
  "G1": 12,
  "G2": 11
}
```

### Example response
```json
{
  "at_risk_prediction": 0,
  "at_risk_label": "Not At Risk",
  "failure_probability": 0.1432,
  "model_name": "GradientBoostingClassifier"
}
```

## 7) Data Contract
The data contract is implemented in `schemas.py` using Pydantic.

Validation includes:
- Required fields
- Allowed categorical values using `Literal`
- Numeric bounds using `Field(..., ge=..., le=...)`
- Structured response models for prediction, health, and metrics

## 8) API Endpoints
- `GET /` → basic service info
- `GET /health` → service health
- `GET /model-info` → saved training metrics and metadata
- `GET /metrics` → request count, response time, memory usage
- `POST /predict` → risk prediction
- `GET /docs` → auto-generated Swagger UI

## 9) Monitoring and Service Performance
The API includes lightweight monitoring middleware.

Tracked values:
- Response time per request
- Minimum response time seen
- Maximum response time seen
- Average response time
- Current memory usage
- Maximum memory usage seen

This is enough for the assignment demonstration, and you can mention that a production version would export these to Cloud Monitoring or CloudWatch.

## 10) Architecture Diagram
```text
User / Advisor
      |
      v
 FastAPI Service  --->  /docs
      |
      +--> Pydantic validation
      |
      +--> Scikit-learn pipeline
      |       |
      |       +--> preprocessing
      |       +--> GradientBoostingClassifier
      |
      +--> JSON prediction response
      |
      +--> /health and /metrics
```

## 11) Project Structure
```text
student_risk_api_redo/
│
├── app.py
├── schemas.py
├── train.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── student_data.csv
├── student_risk_pipeline.joblib
├── model_metrics.json
└── README.md
```

## 12) Local Setup
```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```

Then open:
- `http://127.0.0.1:8000/docs`

## 13) Docker Run
```bash
docker build -t student-risk-api .
docker run -p 8000:8000 student-risk-api
```

Then open:
- `http://localhost:8000/docs`

## 14) Cloud Run Deployment (GCP)
```bash
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/student-risk-api
gcloud run deploy student-risk-api \
  --image gcr.io/YOUR_PROJECT_ID/student-risk-api \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```
## 15) Assignment Checklist
- [x] Prediction task selected
- [x] Dataset selected
- [x] Users defined
- [x] Model built and evaluated
- [x] API contract defined with Pydantic
- [x] API served with FastAPI
- [x] Monitoring endpoint added
- [x] Docker container included
- [x] README with setup and interaction diagram included
- [x] `/docs` endpoint available

## 16) Optional Future Improvements
- Add SHAP plots for model explainability
- Add PSI calculation for drift monitoring
- Add batch prediction endpoint for CSV upload
- Deploy CI/CD with GitHub Actions
