# Machine Failure Predictor

A Streamlit app that predicts whether a milling machine is likely to fail, using five sensor readings.

## Data
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI Machine Learning Repository (CC BY 4.0). It is synthetic data: 10,000 rows, about 3.4% failures.

## Model
Random forest with balanced class weights, trained on 80% of the data.

| Metric (failure class, 2,000 test rows) | Score |
|---|---|
| Recall | 0.84 |
| Precision | 0.51 |
| F1 | 0.63 |

## How to run
    pip install pandas scikit-learn streamlit joblib
    python train.py
    streamlit run app.py

## Limitations
This is a learning project on synthetic data. It is not meant for use on real machines.
