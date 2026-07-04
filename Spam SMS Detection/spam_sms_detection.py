import os

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


folder_path = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(folder_path, "dataset", "spam.csv")

target = "label"
features = ["message"]


def load_dataset():
    if not os.path.exists(csv_file):
        print("spam.csv file not found in dataset folder")
        return None

    data = pd.read_csv(csv_file, encoding="latin-1")

    if "v1" in data.columns and "v2" in data.columns:
        data = data.rename(columns={"v1": "label", "v2": "message"})

    needed_columns = features + [target]
    missing_columns = [column for column in needed_columns if column not in data.columns]

    if missing_columns:
        print("Missing columns in dataset:", missing_columns)
        return None

    data = data[needed_columns]
    data = data.dropna()
    data["label"] = data["label"].str.lower().str.strip()
    data["message"] = data["message"].astype(str)

    return data


def create_model(algorithm="naive_bayes"):
    text_converter = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=5000,
    )

    if algorithm == "logistic_regression":
        classifier = LogisticRegression(max_iter=1000, random_state=42)
    elif algorithm == "svm":
        classifier = LinearSVC(random_state=42)
    else:
        classifier = MultinomialNB()

    model = Pipeline(
        [
            ("tfidf", text_converter),
            ("classification", classifier),
        ]
    )

    return model


def train_model(algorithm="naive_bayes"):
    data = load_dataset()

    if data is None:
        return None, None, None, None

    x = data["message"]
    y = data["label"]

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
        "Naive Bayes": "naive_bayes",
        "Logistic Regression": "logistic_regression",
        "Support Vector Machine": "svm",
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


def get_spam_score(model, message):
    if hasattr(model.named_steps["classification"], "predict_proba"):
        return model.predict_proba([message])[0][list(model.classes_).index("spam")]

    decision_value = model.decision_function([message])[0]
    if list(model.classes_)[1] != "spam":
        decision_value = -decision_value

    return 1 / (1 + pow(2.71828, -decision_value))


def main():
    print("Spam SMS Detection")
    print("------------------")

    model, x_test, y_test, data = train_model("naive_bayes")

    if model is None:
        return

    predicted_values = model.predict(x_test)

    print("Total rows used:", len(data))
    print("Column used:", features)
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
