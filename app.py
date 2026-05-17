"""Premium Churn Prediction Dashboard.

This Streamlit dashboard is designed as a professional analytics application for
customer churn insights and prediction. It includes:
- modern dark theme styling
- clean KPI overview cards
- interactive Plotly charts
- Random Forest training and evaluation
- a polished prediction experience for single customers
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
MODEL_PATH = BASE_DIR / 'model.pkl'


@st.cache_data(show_spinner=False)
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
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
    binary_map = {'Yes': 1, 'No': 0}
    for column in binary_columns:
        if column in df.columns:
            df[column] = df[column].map(binary_map)

    df['SeniorCitizen'] = df['SeniorCitizen'].astype(int)
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    return df


def build_pipeline() -> Pipeline:
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaperlessBilling', 'PaymentMethod'
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('numeric', StandardScaler(), numeric_features),
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
        ],
        remainder='drop'
    )

    classifier = RandomForestClassifier(n_estimators=220, random_state=42, class_weight='balanced')
    pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', classifier)])
    return pipeline


def train_model(df: pd.DataFrame):
    X = df.drop(columns=['Churn'])
    y = df['Churn'].astype(int)

    pipeline = build_pipeline()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }

    with open(MODEL_PATH, 'wb') as model_file:
        pickle.dump(pipeline, model_file)

    return pipeline, metrics


def load_model(path: Path = MODEL_PATH):
    if path.exists():
        with open(path, 'rb') as model_file:
            return pickle.load(model_file)
    return None


def compute_high_risk(df: pd.DataFrame, model):
    if model is None or df.empty:
        return int(df['Churn'].sum())

    feature_df = df.drop(columns=['Churn'])
    probabilities = model.predict_proba(feature_df)[:, 1]
    return int((probabilities >= 0.65).sum())


def inject_style():
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            font-family: Inter, system-ui, sans-serif;
        }
        .reportview-container, .sidebar .sidebar-content {
            background: #0E1117;
            color: #e7e7e7;
        }
        header, .css-1d391kg, .css-18e3th9 {
            background: #0E1117;
        }
        .block-container {
            padding: 1.25rem 1.5rem 1.5rem;
            background: #0E1117;
        }
        .card {
            background: #1C1F26;
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 22px;
            padding: 22px;
            box-shadow: 0 24px 60px rgba(0,0,0,0.18);
        }
        .metric-card {
            background: #1C1F26;
            border-radius: 18px;
            border: 1px solid rgba(255,255,255,0.08);
            padding: 22px;
        }
        .stButton>button {
            background-color: #e50914;
            color: white;
            border-radius: 12px;
        }
        .stSelectbox>div>div, .stTextInput>div>input, .stNumberInput>div>input {
            background: #11151f;
            color: #e7e7e7;
        }
        .streamlit-expanderHeader {
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_charts(df: pd.DataFrame):
    churn_labels = df['Churn'].map({0: 'Stay', 1: 'Churn'})
    churn_distribution = churn_labels.value_counts().reset_index()
    churn_distribution.columns = ['Churn', 'count']

    fig_churn = px.pie(
        churn_distribution,
        names='Churn',
        values='count',
        title='Churn vs Non-Churn',
        color_discrete_sequence=['#e50914', '#3b82f6']
    )
    fig_churn.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(bgcolor='rgba(0,0,0,0)')
    )

    contract_churn = df.groupby(['Contract', 'Churn']).size().reset_index(name='count')
    contract_churn['Churn'] = contract_churn['Churn'].map({0: 'Stay', 1: 'Churn'})
    fig_contract = px.bar(
        contract_churn,
        x='Contract',
        y='count',
        color='Churn',
        barmode='group',
        title='Contract Type vs Churn',
        color_discrete_map={'Stay': '#3b82f6', 'Churn': '#e50914'}
    )
    fig_contract.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )

    monthly_box = px.box(
        df,
        x='Churn',
        y='MonthlyCharges',
        points='outliers',
        title='Monthly Charges by Churn',
        color='Churn',
        color_discrete_map={0: '#3b82f6', 1: '#e50914'}
    )
    monthly_box.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    monthly_box.update_xaxes(ticktext=['Stay', 'Churn'], tickvals=[0, 1])

    tenure_labels = pd.cut(df['tenure'], bins=[0, 6, 12, 24, 48, 72], labels=['0-6', '6-12', '12-24', '24-48', '48+'])
    tenure_rate = df.groupby(tenure_labels)['Churn'].mean().reset_index()
    fig_tenure = px.line(
        tenure_rate,
        x='tenure',
        y='Churn',
        title='Tenure Segment Churn Rate',
        markers=True,
        line_shape='spline'
    )
    fig_tenure.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis_tickformat='.0%',
        xaxis_title='Tenure segment (months)'
    )

    internet_churn = df.groupby(['InternetService', 'Churn']).size().reset_index(name='count')
    internet_churn['Churn'] = internet_churn['Churn'].map({0: 'Stay', 1: 'Churn'})
    fig_internet = px.bar(
        internet_churn,
        x='InternetService',
        y='count',
        color='Churn',
        barmode='group',
        title='Internet Service Impact',
        color_discrete_map={'Stay': '#3b82f6', 'Churn': '#e50914'}
    )
    fig_internet.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )

    gender_churn = df.groupby(['gender', 'Churn']).size().reset_index(name='count')
    gender_churn['Churn'] = gender_churn['Churn'].map({0: 'Stay', 1: 'Churn'})
    fig_gender = px.bar(
        gender_churn,
        x='gender',
        y='count',
        color='Churn',
        barmode='group',
        title='Gender vs Churn',
        color_discrete_map={'Stay': '#3b82f6', 'Churn': '#e50914'}
    )
    fig_gender.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )

    senior_churn = df.groupby('SeniorCitizen')['Churn'].mean().reset_index()
    senior_churn['SeniorCitizen'] = senior_churn['SeniorCitizen'].map({0: 'Non-senior', 1: 'Senior'})
    fig_senior = px.bar(
        senior_churn,
        x='SeniorCitizen',
        y='Churn',
        title='Senior Citizen Churn Rate',
        color_discrete_sequence=['#e50914']
    )
    fig_senior.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis_tickformat='.0%'
    )

    payment_churn = df.groupby(['PaymentMethod', 'Churn']).size().reset_index(name='count')
    payment_churn['Churn'] = payment_churn['Churn'].map({0: 'Stay', 1: 'Churn'})
    fig_payment = px.bar(
        payment_churn,
        x='PaymentMethod',
        y='count',
        color='Churn',
        barmode='group',
        title='Payment Method Analysis',
        color_discrete_map={'Stay': '#3b82f6', 'Churn': '#e50914'}
    )
    fig_payment.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )

    return {
        'churn_distribution': fig_churn,
        'contract_churn': fig_contract,
        'monthly_charges': monthly_box,
        'tenure_churn': fig_tenure,
        'internet_churn': fig_internet,
        'gender_churn': fig_gender,
        'senior_churn': fig_senior,
        'payment_churn': fig_payment,
    }


def create_prediction_form():
    st.markdown('<div class="card"><h3>AI Risk Prediction</h3></div>', unsafe_allow_html=True)
    with st.form(key='customer_prediction'):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox('Gender', ['Female', 'Male'])
            senior = st.selectbox('Senior Citizen', [0, 1])
            contract = st.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
            internet = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
        with col2:
            tenure = st.number_input('Tenure (months)', min_value=0, max_value=72, value=12)
            monthly = st.number_input('Monthly Charges', min_value=0.0, value=70.0)
            total_charges = st.number_input('Total Charges', min_value=0.0, value=max(0.0, float(tenure * monthly)))
        with col3:
            partner = st.selectbox('Partner', [0, 1])
            dependents = st.selectbox('Dependents', [0, 1])
            paperless = st.selectbox('Paperless Billing', [0, 1])
            payment = st.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])

        submitted = st.form_submit_button('Predict churn')

    if submitted:
        return {
            'gender': gender,
            'SeniorCitizen': senior,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': 1,
            'MultipleLines': 0,
            'InternetService': internet,
            'OnlineSecurity': 0,
            'OnlineBackup': 0,
            'DeviceProtection': 0,
            'TechSupport': 0,
            'StreamingTV': 0,
            'StreamingMovies': 0,
            'Contract': contract,
            'PaperlessBilling': paperless,
            'PaymentMethod': payment,
            'MonthlyCharges': monthly,
            'TotalCharges': total_charges,
        }
    return None


def render_prediction_result(model, sample):
    sample_df = pd.DataFrame([sample])
    proba = model.predict_proba(sample_df)[0][1]
    churn_prediction = 'Churn' if proba >= 0.5 else 'Stay'
    score_text = f'{proba:.1%} confidence'

    if churn_prediction == 'Churn':
        st.warning(f'⚠️ Customer is likely to churn — {score_text}')
    else:
        st.success(f'✅ Customer is likely to stay — {score_text}')
    st.write('---')
    st.write('### Predictive outcome details')
    st.write(f'- **Likelihood**: {proba:.2%}')
    st.write(f'- **Decision**: {churn_prediction}')


def render_confusion_matrix(cm):
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=['Predicted Stay', 'Predicted Churn'],
            y=['Actual Stay', 'Actual Churn'],
            colorscale='blues'
        )
    )
    fig.update_layout(
        title='Confusion Matrix',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig, use_container_width=True)


def main():
    st.set_page_config(page_title='Churn Prediction Dashboard', layout='wide', initial_sidebar_state='expanded')
    inject_style()
    if 'training_metrics' not in st.session_state:
        st.session_state['training_metrics'] = None
    df = load_data()
    model = load_model()
    charts = build_charts(df)

    with st.sidebar:
        st.markdown('## Churn Edge')
        st.markdown('Professional customer churn analytics with modern dark mode styling.')
        st.markdown('---')
        page = st.radio('Navigation', [
            'Business Overview',
            'Churn Analysis',
            'Customer Insights',
            'Prediction',
            'Model Performance'
        ])
        st.markdown('---')
        st.markdown('### Filters')
        gender_filter = st.multiselect('Gender', sorted(df['gender'].unique()), default=sorted(df['gender'].unique()))
        contract_filter = st.multiselect('Contract Type', sorted(df['Contract'].unique()), default=sorted(df['Contract'].unique()))
        internet_filter = st.multiselect('Internet Service', sorted(df['InternetService'].unique()), default=sorted(df['InternetService'].unique()))
        payment_filter = st.multiselect('Payment Method', sorted(df['PaymentMethod'].unique()), default=sorted(df['PaymentMethod'].unique()))
        st.markdown('---')
        if st.button('Train & Save Model'):
            with st.spinner('Training model...'):
                model, metrics = train_model(df)
            st.session_state['training_metrics'] = metrics
            st.success('Model trained and saved to model.pkl')
            st.write(f"**Accuracy:** {metrics['accuracy']:.4f}")

    filtered_df = df[
        df['gender'].isin(gender_filter) &
        df['Contract'].isin(contract_filter) &
        df['InternetService'].isin(internet_filter) &
        df['PaymentMethod'].isin(payment_filter)
    ]

    total_customers = len(filtered_df)
    churn_rate = filtered_df['Churn'].mean() if total_customers else 0.0
    avg_monthly = filtered_df['MonthlyCharges'].mean() if total_customers else 0.0
    high_risk = compute_high_risk(filtered_df, model)

    st.markdown('<div class="card"><h2>Executive Summary</h2></div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total Customers', f'{total_customers:,}')
    c2.metric('Churn Rate', f'{churn_rate:.2%}')
    c3.metric('Average Monthly Charges', f'${avg_monthly:,.2f}')
    c4.metric('High Risk Customers', f'{high_risk:,}')

    if page == 'Business Overview':
        st.markdown('<div class="card"><h3>Business Overview</h3></div>', unsafe_allow_html=True)
        st.markdown('High-level churn distribution and contract behavior across the customer base.')
        left, right = st.columns([1.2, 1])
        with left:
            st.plotly_chart(charts['churn_distribution'], use_container_width=True)
            st.plotly_chart(charts['tenure_churn'], use_container_width=True)
        with right:
            st.plotly_chart(charts['contract_churn'], use_container_width=True)
            st.plotly_chart(charts['internet_churn'], use_container_width=True)

    elif page == 'Churn Analysis':
        st.markdown('<div class="card"><h3>Churn Analysis</h3></div>', unsafe_allow_html=True)
        st.markdown('Detailed churn segmentation and financial impact insights.')
        st.plotly_chart(charts['monthly_charges'], use_container_width=True)
        st.plotly_chart(charts['payment_churn'], use_container_width=True)

    elif page == 'Customer Insights':
        st.markdown('<div class="card"><h3>Customer Insights</h3></div>', unsafe_allow_html=True)
        st.markdown('Explore gender, seniority, and service-level churn patterns.')
        left, right = st.columns(2)
        with left:
            st.plotly_chart(charts['gender_churn'], use_container_width=True)
            st.plotly_chart(charts['senior_churn'], use_container_width=True)
        with right:
            st.plotly_chart(charts['internet_churn'], use_container_width=True)
            st.plotly_chart(charts['payment_churn'], use_container_width=True)

    elif page == 'Prediction':
        st.markdown('<div class="card"><h3>Customer Churn Prediction</h3></div>', unsafe_allow_html=True)
        if model is None:
            st.warning('No model found. Train the model in the sidebar or run `train_model.py` first.')
        prediction_sample = create_prediction_form()
        if prediction_sample is not None and model is not None:
            render_prediction_result(model, prediction_sample)

    else:
        st.markdown('<div class="card"><h3>Model Performance</h3></div>', unsafe_allow_html=True)
        if model is None:
            st.warning('Train the model to view performance metrics.')
        else:
            metrics = st.session_state['training_metrics']
            if metrics is None:
                sample_df = df.drop(columns=['Churn'])
                sample_y = df['Churn'].astype(int)
                sample_pred = model.predict(sample_df)
                metrics = {
                    'accuracy': accuracy_score(sample_y, sample_pred),
                    'confusion_matrix': confusion_matrix(sample_y, sample_pred),
                    'classification_report': classification_report(sample_y, sample_pred, output_dict=True)
                }
            st.metric('Model accuracy', f"{metrics['accuracy']:.4f}")
            render_confusion_matrix(metrics['confusion_matrix'])
            st.markdown('### Classification report')
            report_df = pd.DataFrame(metrics['classification_report']).transpose()
            st.write(report_df.round(2))

    st.markdown('---')
    st.caption('Powered by a trained Random Forest pipeline and modern business dashboard design.')


if __name__ == '__main__':
    main()
