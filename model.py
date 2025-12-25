import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import VotingClassifier
import joblib
import os


class TaxFraudDetector:
    def __init__(self, model, encoders):
        self.model = model
        self.encoders = encoders   # Filing_Status, State, Record_Validity

    def preprocess(self, df):
        """Safely preprocess input so prediction NEVER crashes."""

        expected_features = [
            'Total_Income', 'Income_from_Salary', 'Income_from_House_Property',
            'Income_from_Other_Sources', 'Deductions_80C', 'Deductions_80D',
            'Tax_Paid', 'Refund_Claimed', 'Days_Since_Filing',
            'Deduction_Ratio', 'Tax_Ratio',
            'Filing_Status', 'State'
        ]

        for col in expected_features:
            if col not in df.columns:
                df[col] = 0

        df = df[expected_features].copy()

        # Encode categorical features safely
        for col in ['Filing_Status', 'State']:
            encoder = self.encoders[col]
            df[col] = df[col].apply(
                lambda x: encoder.transform([x])[0]
                if x in encoder.classes_
                else -1
            )

        return df

    def predict(self, df):
        """Return decoded label + confidence (soft voting)."""

        X = self.preprocess(df)

        # Predict
        pred_encoded = int(self.model.predict(X)[0])

        # Soft voting confidence
        proba = self.model.predict_proba(X)[0]
        confidence = float(max(proba))

        # Decode label
        target_encoder = self.encoders["Record_Validity"]
        decoded_pred = target_encoder.inverse_transform([pred_encoded])[0]

        return decoded_pred, confidence

    @staticmethod
    def load_model(path):
        return joblib.load(path)


def train_model(data_path, model_path):
    """Train Voting Ensemble model and save."""

    df = pd.read_csv(data_path)

    # Date processing
    df['Filing_Date'] = pd.to_datetime(df['Filing_Date'])
    df['Days_Since_Filing'] = (pd.Timestamp.now() - df['Filing_Date']).dt.days
    df['Days_Since_Filing'] = df['Days_Since_Filing'].clip(lower=0)

    # Feature engineering
    df['Deduction_Ratio'] = (df['Deductions_80C'] + df['Deductions_80D']) / (df['Total_Income'] + 1e-6)
    df['Tax_Ratio'] = df['Tax_Paid'] / (df['Total_Income'] + 1e-6)

    # Encode categorical columns
    encoders = {}
    for col in ['Filing_Status', 'State', 'Record_Validity']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = [
        'Total_Income', 'Income_from_Salary', 'Income_from_House_Property',
        'Income_from_Other_Sources', 'Deductions_80C', 'Deductions_80D',
        'Tax_Paid', 'Refund_Claimed', 'Days_Since_Filing',
        'Deduction_Ratio', 'Tax_Ratio',
        'Filing_Status', 'State'
    ]

    X = df[feature_cols]
    y = df['Record_Validity']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Base learners
    qda = QuadraticDiscriminantAnalysis()
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    gnb = GaussianNB()

    # Voting Ensemble (Soft Voting)
    voting_model = VotingClassifier(
        estimators=[
            ('QDA', qda),
            ('SVM', svm),
            ('GNB', gnb)
        ],
        voting='soft'
    )

    voting_model.fit(X_train, y_train)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(TaxFraudDetector(voting_model, encoders), model_path)
