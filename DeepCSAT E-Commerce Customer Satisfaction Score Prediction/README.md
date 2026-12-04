# Shopzilla CSAT Prediction using a Deep Learning ANN

Predicts whether an e-commerce customer-support interaction will end with an **unhappy customer (CSAT 1-3)** so the support team can act in real time.

## Files
| File | What it is |
|---|---|
| `CSAT_ANN_Project.ipynb` | Full project notebook (EDA, 15 charts, hypothesis tests, 3 models, ANN, explainability) |
| `app.py` | Streamlit app for local deployment |
| `requirements.txt` | Python packages |
| `eCommerce_Customer_support_data.csv` | Dataset (85,907 interactions, Aug 2023) |

## How to run
1. Open the notebook in Google Colab, upload the CSV, and click **Runtime > Run all**.
2. Download the three files the notebook saves: `csat_ann_model.keras`, `csat_preprocessor.joblib`, `model_config.json`.
3. Put them in the same folder as `app.py`, then:
```
pip install -r requirements.txt
streamlit run app.py
```

## Approach
- Target: at-risk customer = CSAT <= 3 (17.5% of rows).
- Features: channel, category, sub-category, product, team, tenure, shift, **response time**, hour/day, price, and TF-IDF of customer remarks.
- Models: Logistic Regression, Random Forest, **Keras ANN** (Dense + BatchNorm + ReLU + Dropout, Adam, class weights, early stopping).
- Result: test ROC-AUC about 0.78, accuracy about 79%.

## Key insights
- Reply within 5 min: about 11% unhappy. Wait over 12 hours: about 36% unhappy.
- Email is the worst channel (26.5% unhappy); trainee agents and the morning shift are worse than average.
- Customer remarks are the strongest signal for the model.
