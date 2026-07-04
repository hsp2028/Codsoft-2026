import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


folder_path = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(folder_path, "dataset", "Churn_Modelling.csv")

target = "churn"
features = [
    "credit_score",
    "country",
    "gender",
    "age",
    "tenure",
    "balance",
    "products_number",
    "credit_card",
    "active_member",
    "estimated_salary",
]
number_features = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "credit_card",
    "active_member",
    "estimated_salary",
]
text_features = ["country", "gender"]

column_rename = {
    "CreditScore": "credit_score",
    "Geography": "country",
    "Gender": "gender",
    "Age": "age",
    "Tenure": "tenure",
    "Balance": "balance",
    "NumOfProducts": "products_number",
    "HasCrCard": "credit_card",
    "IsActiveMember": "active_member",
    "EstimatedSalary": "estimated_salary",
    "Exited": "churn",
}


def load_dataset():
    if not os.path.exists(csv_file):
        print("Churn_Modelling.csv file not found in dataset folder")
        return None

    data = pd.read_csv(csv_file)
    data = data.rename(columns=column_rename)

    needed_columns = features + [target]
    missing_columns = [column for column in needed_columns if column not in data.columns]

    if missing_columns:
        print("Missing columns in dataset:", missing_columns)
        return None

    data = data[needed_columns]
    return data


def create_model(algorithm="random_forest"):
    column_changes = ColumnTransformer(
        [
            ("scale_numbers", StandardScaler(), number_features),
            ("convert_text", OneHotEncoder(handle_unknown="ignore"), text_features),
        ]
    )

    if algorithm == "logistic_regression":
        classifier = LogisticRegression(max_iter=1000, random_state=42)
    elif algorithm == "gradient_boosting":
        classifier = GradientBoostingClassifier(random_state=42)
    else:
        classifier = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            random_state=42,
        )

    model = Pipeline(
        [
            ("preprocessing", column_changes),
            ("classification", classifier),
        ]
    )

    return model


def train_model(algorithm="random_forest"):
    data = load_dataset()

    if data is None:
        return None, None, None, None

    x = data[features]
    y = data[target]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = create_model(algorithm)
    model.fit(x_train, y_train)

    return model, x_test, y_test, data


def compare_models():
    algorithms = {
        "Logistic Regression": "logistic_regression",
        "Random Forest": "random_forest",
        "Gradient Boosting": "gradient_boosting",
    }

    results = []

    for name, algorithm in algorithms.items():
        model, x_test, y_test, data = train_model(algorithm)

        if model is None:
            return None

        predicted_values = model.predict(x_test)
        accuracy = accuracy_score(y_test, predicted_values)

        results.append(
            {
                "Algorithm": name,
                "Accuracy": round(accuracy, 3),
                "Rows Used": len(data),
            }
        )

    return pd.DataFrame(results)


def main():
    print("Customer Churn Prediction")
    print("-------------------------")

    model, x_test, y_test, data = train_model("random_forest")

    if model is None:
        return

    predicted_values = model.predict(x_test)

    print("Total rows used:", len(data))
    print("Columns used:", features)
    print()

    acc = accuracy_score(y_test, predicted_values)
    print("Accuracy:", round(acc, 3))
    print()

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predicted_values))
    print()

    print("Classification Report:")
    print(classification_report(y_test, predicted_values))
    print()

    print("Model Comparison:")
    print(compare_models())


if __name__ == "__main__":
    main()
