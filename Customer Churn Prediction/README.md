# Customer Churn Prediction

This project predicts whether a bank customer is likely to leave the bank. It includes a command-line training script and a Streamlit web app for entering customer details and checking churn probability.

## Project Files

- `customer_churn_prediction.py` - Loads the dataset, preprocesses data, trains models, evaluates performance, and compares algorithms.
- `churn_app.py` - Streamlit app for predicting customer churn from user-entered values.
- `requirements.txt` - Python packages required to run the project.
- `dataset/Churn_Modelling.csv` - Dataset file required by the project.

## Dataset

Place the dataset file here:

```text
Customer Churn Prediction/
  dataset/
    Churn_Modelling.csv
```

The script renames common Kaggle churn dataset columns into simpler names before training.

## Features Used

- `credit_score`
- `country`
- `gender`
- `age`
- `tenure`
- `balance`
- `products_number`
- `credit_card`
- `active_member`
- `estimated_salary`

The target column is:

- `churn`

## Models Used

The project compares:

- Logistic Regression
- Random Forest
- Gradient Boosting

The default command-line model is Random Forest.

## Installation

From this project folder, install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Training Script

```bash
python customer_churn_prediction.py
```

The script prints:

- Total rows used
- Model accuracy
- Confusion matrix
- Classification report
- Algorithm comparison table

## Run the Streamlit App

```bash
streamlit run churn_app.py
```

The app lets you:

- Choose a machine learning algorithm
- View model accuracy
- Compare algorithms
- Enter customer details
- Predict whether the customer may churn or stay

## Output

The app returns:

- Customer may churn or customer may stay
- Churn probability
