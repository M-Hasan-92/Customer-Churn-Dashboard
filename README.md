# Customer Churn Prediction Dashboard

A premium analytics dashboard built with Streamlit, Pandas, Plotly, and scikit-learn.
This project is designed with a professional dark UI, polished KPI cards, multiple interactive visualizations, and a business-ready churn prediction flow.

## Files
- `app.py` — main Streamlit dashboard with data preprocessing, EDA, model training, and prediction UI.
- `train_model.py` — standalone training script for building and saving the churn model.
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — dataset.
- `requirements.txt` — Python dependencies.
- `PROJECT_DESCRIPTION.md` — project overview and design summary.

## Quick Start

1. Create and activate a Python virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the dashboard:

```bash
streamlit run app.py
```

4. Train the model from the sidebar, then use the **Prediction** page to evaluate customer churn risk.

5. Optional: run the standalone training script:

```bash
python train_model.py
```

## Highlights
- Professional dark SaaS-style UI
- Clean layout with rounded cards and subtle accent styling
- Business overview, churn analysis, and customer insights sections
- Random Forest model with train/test split and saved pipeline
- Interactive Plotly charts and responsive dashboard layout

## Model Persistence
- The model is saved as `model.pkl` and includes preprocessing steps for direct inference.
- Use `train_model.py` if you prefer a command-line training workflow.

## Notes
- The app is built to look portfolio-quality, with minimal, modern color styling and polished analytics sections.
- For production deployment, consider containerization or a managed Streamlit hosting solution.
