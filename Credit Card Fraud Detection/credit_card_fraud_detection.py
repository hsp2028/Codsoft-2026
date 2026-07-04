import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


folder_path = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(folder_path, "dataset", "fraudTrain.csv")

target = "is_fraud"
features = ["amt", "category", "gender", "city_pop"]
number_features = ["amt", "city_pop"]
text_features = ["category", "gender"]


def load_dataset():
    if not os.path.exists(csv_file):
        print("fraudTrain.csv file not found in dataset folder")
        return None

    needed_columns = features + [target]
    data = pd.read_csv(csv_file, usecols=needed_columns)
    return data


def take_small_data(data):
    # I am taking same number of fraud and normal transactions
    # so the model can learn both classes properly.
    fraud_data = data[data[target] == 1]
    normal_data = data[data[target] == 0]

    fraud_data = fraud_data.sample(n=3000, random_state=42)
    normal_data = normal_data.sample(n=3000, random_state=42)

    final_data = pd.concat([fraud_data, normal_data])
    final_data = final_data.sample(frac=1, random_state=42)

    return final_data


def create_model():
    column_changes = ColumnTransformer(
        [
            ("number_columns", "passthrough", number_features),
            ("convert_text", OneHotEncoder(handle_unknown="ignore"), text_features),
        ]
    )

    forest_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
    )

    model = Pipeline(
        [
            ("preprocessing", column_changes),
            ("classification", forest_model),
        ]
    )

    return model


def train_model():
    data = load_dataset()

    if data is None:
        return None, None, None, None

    data = take_small_data(data)

    x = data[features]
    y = data[target]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = create_model()
    model.fit(x_train, y_train)

    return model, x_test, y_test, data


def main():
    print("Credit Card Fraud Detection")
    print("----------------------------")

    model, x_test, y_test, data = train_model()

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


if __name__ == "__main__":
    main()
