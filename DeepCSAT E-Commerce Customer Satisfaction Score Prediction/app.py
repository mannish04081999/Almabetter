# Shopzilla CSAT Risk Predictor - local deployment with Streamlit
# Run:  pip install -r requirements.txt   then   streamlit run app.py
# Needs: csat_ann_model.keras, csat_preprocessor.joblib, model_config.json (saved by the notebook)

import json, re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP = set(ENGLISH_STOP_WORDS) - {'not', 'no', 'never', 'nor'}


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model('csat_ann_model.keras')
    prep = joblib.load('csat_preprocessor.joblib')
    with open('model_config.json') as f:
        cfg = json.load(f)
    return model, prep, cfg


def clean_text(text):
    # same cleaning steps as the notebook
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\w*\d\w*', ' ', text)
    return ' '.join(w for w in text.split() if w not in STOP)


def response_bucket(m):
    if m <= 5: return '<5 min'
    if m <= 30: return '5-30 min'
    if m <= 120: return '30 min-2 hr'
    if m <= 720: return '2-12 hr'
    return '>12 hr'


st.title('Shopzilla - Customer Satisfaction Risk Predictor')
st.write('Enter the interaction details to predict if the customer is likely to be unhappy (CSAT 1-3).')

try:
    model, prep, cfg = load_artifacts()
except Exception as e:
    st.error(f'Could not load model files: {e}')
    st.stop()

# Read the category options from the fitted encoder so the dropdowns always match the model
ohe = prep.named_transformers_['cat']
options = {col: list(cats) for col, cats in zip(cfg['cat_cols'], ohe.categories_)}

col1, col2 = st.columns(2)
with col1:
    channel = st.selectbox('Channel', options['channel_name'])
    category = st.selectbox('Issue category', options['category'])
    sub_category = st.selectbox('Sub-category', options['sub_category'])
    product = st.selectbox('Product category', options['product_category'])
    price = st.number_input('Item price (0 if unknown)', min_value=0.0, value=0.0)
with col2:
    supervisor = st.selectbox('Supervisor', options['supervisor'])
    manager = st.selectbox('Manager', options['manager'])
    tenure = st.selectbox('Agent tenure', options['tenure_bucket'])
    shift = st.selectbox('Agent shift', options['agent_shift'])
    response_min = st.number_input('Response time (minutes)', min_value=0.0, value=5.0)
    hour = st.slider('Hour issue reported', 0, 23, 12)
    day = st.slider('Day of week (0 = Monday)', 0, 6, 0)
remarks = st.text_area('Customer remarks (optional)')

if st.button('Predict'):
    clean = clean_text(remarks)
    row = pd.DataFrame([{
        'channel_name': channel, 'category': category, 'sub_category': sub_category,
        'product_category': product, 'supervisor': supervisor, 'manager': manager,
        'tenure_bucket': tenure, 'agent_shift': shift, 'response_bucket': response_bucket(response_min),
        'response_log': np.log1p(response_min), 'report_hour': hour, 'report_dayofweek': day,
        'price_log': np.log1p(price), 'price_missing': int(price == 0),
        'has_remarks': int(clean != '' or remarks.strip() != ''), 'remark_words': len(remarks.split()),
        'clean_remarks': clean}])
    risk = float(model.predict(prep.transform(row).toarray().astype('float32'), verbose=0).ravel()[0])
    st.metric('Risk of unhappy customer', f'{risk:.0%}')
    if risk >= cfg['threshold']:
        st.error('AT-RISK: escalate to a senior agent or schedule a follow-up call.')
    else:
        st.success('Likely SATISFIED.')
