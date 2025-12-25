# AI-Based Tax Filling Error Detection System

This project is an AI-powered web application that analyzes income tax filing data to detect fraudulent, suspicious, or valid tax returns.  
It integrates machine learning ensemble models, rule-based validation, and human-readable explanations, along with downloadable PDF fraud analysis reports.

---

## Features

- Tax fraud detection using ML ensemble (QDA + SVM + Naive Bayes)
- Confidence score using soft-voting probabilities
- Explainable AI with clear, human-readable summaries
- Detection of:
  - Income inconsistencies  
  - Excessive deductions  
  - Possible tax underpayment  
  - Invalid refund claims  
- Professional PDF report generation
- PAN card format validation
- Web-based interface using Flask

---

## Tech Stack

| Layer | Technology |
|-----|-----------|
| Backend | Flask |
| Machine Learning | QDA, SVM, Gaussian Naive Bayes |
| Ensemble Model | Soft Voting Classifier |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| Reporting | ReportLab (PDF generation) |
| Frontend | HTML, CSS (Flask Templates) |

---

## Machine Learning Architecture

### Models Used
- Quadratic Discriminant Analysis (QDA)
- Support Vector Machine (RBF Kernel)
- Gaussian Naive Bayes

These models are combined using a Soft Voting Ensemble, enabling:
- Improved prediction accuracy
- Confidence-based fraud risk assessment
- Robust handling of varied filing patterns
