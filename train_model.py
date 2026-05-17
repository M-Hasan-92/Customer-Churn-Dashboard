"""Train and save the customer churn model outside of Streamlit."""

import pickle
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
MODEL_PATH = BASE_DIR / 'model.pkl'


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates(subset='customerID')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    df = df.replace({'No internet service': 'No', 'No phone service': 'No'})

    binary_columns = [
        'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn',
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies', 'MultipleLines'
    ]
    for col in binary_columns:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})

    df['SeniorCitizen'] = df['SeniorCitizen'].astype(int)
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    return df


def build_pipeline():
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaperlessBilling', 'PaymentMethod'
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
        ],
        remainder='drop'
    )

    classifier = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', classifier)])
    return pipeline


def train():
    df = load_data()
    X = df.drop(columns=['Churn'])
    y = df['Churn'].astype(int)

    pipeline = build_pipeline()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=False)

    with open(MODEL_PATH, 'wb') as file:
        pickle.dump(pipeline, file)

    print('Model saved to', MODEL_PATH)
    print('Test accuracy:', f'{acc:.4f}')
    print('Confusion matrix:')
    print(cm)
    print('\nClassification report:')
    print(report)


if __name__ == '__main__':
    train()
