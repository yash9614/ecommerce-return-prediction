# Product Return Prediction - E-commerce Capstone Project

End-to-end Machine Learning project that predicts whether a product will be returned by the customer **before it is shipped**.

## Business Problem
Product returns are expensive for e-commerce companies (reverse logistics, refunds, inspection).  
This model helps identify high-risk orders early so the business can take preventive actions.

## Tech Stack
- **Python**
- **scikit-learn**, **XGBoost**
- **Streamlit** (Frontend)
- **joblib** (Model persistence)
- **UV** (Package management)

## Model Performance
| Model                  | Accuracy | Precision | Recall | F1 Score |
|------------------------|----------|-----------|--------|----------|
| Logistic Regression    | 0.8569   | 0.7221    | 0.8601 | **0.7851** |
| XGBoost                | 0.8472   | 0.7397    | 0.7673 | 0.7532   |
| Random Forest          | 0.8422   | 0.7489    | 0.7230 | 0.7357   |
| Decision Tree          | 0.7542   | 0.5997    | 0.5748 | 0.5870   |

**Final Model chosen:** Logistic Regression (best F1 + interpretability)

## Project Structure

ecommerce-return-prediction/
├── app/
│   └── app.py
├── artifacts/
│   └── model_data.joblib
├── data/
│   ├── returns_dataset.csv
│   └── cleaned_returns.csv
├── notebooks/
│   └── 01_product_return_prediction.ipynb
├── requirements.txt
└── README.md




## How to Run

1. Clone the repository
2. Create virtual environment:
   ```bash
   uv venv
   .venv\Scripts\activate          # Windows



   uv pip install -r requirements.txt



   streamlit run app/app.py

# Author
Yash Paprikar