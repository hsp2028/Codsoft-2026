# Spam SMS Detection

This project classifies SMS messages as either spam or legitimate using machine learning. It includes a command-line training script and a Streamlit web app for testing custom messages.

## Project Files

- `spam_sms_detection.py` - Loads the dataset, trains models, evaluates performance, and compares algorithms.
- `spam_app.py` - Streamlit app for selecting a model and predicting whether a message is spam.
- `requirements.txt` - Python packages required to run the project.
- `dataset/spam.csv` - Dataset file required by the project.

## Dataset

Place the dataset file here:

```text
Spam SMS Detection/
  dataset/
    spam.csv
```

The script supports datasets with either these columns:

- `label`
- `message`

Or the common SMS spam dataset format:

- `v1` - label
- `v2` - message

## Features Used

- `message`

The target column is:

- `label`

## Models Used

The project compares:

- Naive Bayes
- Logistic Regression
- Support Vector Machine

The default command-line model is Naive Bayes.

## Installation

From this project folder, install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Training Script

```bash
python spam_sms_detection.py
```

The script prints:

- Total rows used
- Model accuracy
- Confusion matrix
- Classification report
- Algorithm comparison table

## Run the Streamlit App

```bash
streamlit run spam_app.py
```

The app lets you:

- Choose a machine learning algorithm
- View model accuracy
- Compare algorithms
- Enter a custom SMS message
- Predict whether the message is spam or legitimate

## Example Input

```text
Congratulations! You won a free prize. Call now to claim.
```

## Output

The app returns:

- Spam message or legitimate message
- Spam score
