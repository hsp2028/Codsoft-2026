import pandas as pd
import streamlit as st

from customer_churn_prediction import compare_models, features, target, train_model


st.set_page_config(page_title="Customer Churn Prediction")


@st.cache_resource
def app_model(algorithm):
    model, x_test, y_test, data = train_model(algorithm)

    if model is None:
        return None, None, None

    accuracy = model.score(x_test, y_test)
    return model, accuracy, data


@st.cache_data
def app_comparison():
    return compare_models()


st.title("Customer Churn Prediction")
st.write("This is my ML project to predict if a bank customer will leave or stay.")

algorithm_names = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
}

selected_algorithm = st.selectbox("Algorithm", list(algorithm_names.keys()), index=1)
model, accuracy, data = app_model(algorithm_names[selected_algorithm])

if model is None:
    st.error("Dataset not found. Add Churn_Modelling.csv inside the dataset folder.")
    st.stop()

st.write("Columns used in model:")
st.write(features)

st.write("Selected model accuracy:", round(accuracy, 3))

st.subheader("Algorithm Comparison")
comparison = app_comparison()
if comparison is not None:
    st.dataframe(comparison)

st.subheader("Check a Customer")

credit_score = st.number_input("Credit score", min_value=300, max_value=900, value=650)
country = st.selectbox("Country", sorted(data["country"].unique()))
gender = st.selectbox("Gender", sorted(data["gender"].unique()))
age = st.number_input("Age", min_value=18, max_value=100, value=35)
tenure = st.number_input("Tenure", min_value=0, max_value=20, value=5)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
products_number = st.number_input("Number of products", min_value=1, max_value=4, value=1)
credit_card = st.selectbox("Has credit card", [0, 1], format_func=lambda value: "Yes" if value == 1 else "No")
active_member = st.selectbox("Active member", [0, 1], format_func=lambda value: "Yes" if value == 1 else "No")
estimated_salary = st.number_input("Estimated salary", min_value=0.0, value=60000.0)

if st.button("Predict"):
    my_data = pd.DataFrame(
        {
            "credit_score": [credit_score],
            "country": [country],
            "gender": [gender],
            "age": [age],
            "tenure": [tenure],
            "balance": [balance],
            "products_number": [products_number],
            "credit_card": [credit_card],
            "active_member": [active_member],
            "estimated_salary": [estimated_salary],
        }
    )

    result = model.predict(my_data)[0]
    chance = model.predict_proba(my_data)[0][1]

    if result == 1:
        st.error("Customer may churn")
    else:
        st.success("Customer may stay")

    st.write("Churn probability:", round(chance, 3))

st.subheader("Some Data Rows")
st.dataframe(data[features + [target]].head(10))
