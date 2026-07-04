# Credit Card Fraud Detection

This project detects whether a credit card transaction is fraudulent using a Random Forest classifier. It includes a command-line training script and a Streamlit web app for checking custom transaction details.

## Project Files

- `credit_card_fraud_detection.py` - Loads the dataset, balances fraud and normal transactions, trains the model, and evaluates performance.
- `fraud_app.py` - Streamlit app for entering transaction details and checking fraud probability.
- `requirements.txt` - Python packages required to run the project.
- `dataset/fraudTrain.csv` - Dataset file required by the project.

## Dataset

Place the dataset file here:

```text
Credit Card Fraud Detection/
  dataset/
    fraudTrain.csv
```

The project expects the dataset to contain these columns:

- `amt`
- `category`
- `gender`
- `city_pop`
- `is_fraud`

## Features Used

- `amt`
- `category`
- `gender`
- `city_pop`

The target column is:

- `is_fraud`

## Model Used

The project uses:

- Random Forest Classifier

To help the model learn both classes, the training script creates a balanced sample with 3000 fraud transactions and 3000 normal transactions.

## Installation

From this project folder, install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Training Script

```bash
python credit_card_fraud_detection.py
```

The script prints:

- Total rows used
- Model accuracy
- Confusion matrix
- Classification report

## Run the Streamlit App

```bash
streamlit run fraud_app.py
```

The app lets you:

- Enter transaction amount
- Select transaction category
- Select customer gender
- Enter city population
- Predict whether the transaction is fraud or normal

## Output

The app returns:

- Fraud transaction or normal transaction
- Fraud probability
