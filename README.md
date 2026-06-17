# Fraudulent Insurance Claim Detection System using Machine Learning

This project is a complete full-stack demo that predicts whether an insurance claim is fraudulent or genuine. It is designed for beginner-friendly use with a clean UI, role-based access, and explainable results.

## Quick start

1. Create a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Flask app:

```bash
python backend/app.py
```

4. Open the browser at `http://127.0.0.1:5000`.

### Demo credentials

- Admin: `admin / admin123`
- Analyst: `analyst / analyst123`
- User: `user / user123`

## Features

- Machine learning pipeline with preprocessing, training, and evaluation.
- Random Forest model (preferred) with Logistic Regression comparison.
- Clear explanations and probability scores for predictions.
- CSV upload for bulk predictions with downloadable results.
- Analytics dashboard with charts and feature importance.
- Role-based access: User, Analyst, Admin.
- Admin tools for user management, dataset uploads, and model retraining.

## Project structure

```
FraudTrack/
├── backend/
│   ├── app.py
│   ├── db.py
│   └── ml.py
├── model/
│   ├── train.py
│   └── fraud_model.joblib (created after training)
├── dataset/
│   └── sample_claims.csv
├── static/
│   ├── css/style.css
│   └── js/app.js
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── predict.html
│   ├── dashboard.html
│   ├── about.html
│   ├── login.html
│   └── admin.html
└── requirements.txt
```

## API endpoints

- `POST /predict` — Predict a single claim (JSON).
- `POST /upload` — Upload a CSV file and download predictions.
- `GET /dashboard-data` — Data for charts (analyst/admin only).

## Dataset format

CSV columns (case-insensitive):

- Claim Amount
- Policy Type
- Incident Type
- Customer History
- Claim Date
- Fraud Label (0 or 1)

## How the model works (simple explanation)

1. The CSV is cleaned and missing values are handled.
2. Categorical fields are one-hot encoded.
3. A Random Forest model learns patterns from past labeled claims.
4. The model outputs a probability, which is turned into “Genuine” or “Fraudulent”.

## Notes

- If the trained model file doesn’t exist, it is automatically trained from the sample dataset.
- Use the Admin page to upload a new dataset and retrain the model.
