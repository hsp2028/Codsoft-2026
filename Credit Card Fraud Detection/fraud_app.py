import pandas as pd
import streamlit as st

from credit_card_fraud_detection import features, target, load_dataset, take_small_data, train_model


st.set_page_config(page_title="Credit Card Fraud Detection")


@st.cache_data
def app_data():
    data = load_dataset()
    return take_small_data(data)


@st.cache_resource
def app_model():
    model, x_test, y_test, data = train_model()
    accuracy = model.score(x_test, y_test)
    return model, accuracy, data


model, accuracy, data = app_model()

st.title("Credit Card Fraud Detection")
st.write("This is my ML project using Random Forest Classifier.")

st.write("Columns used in model:")
st.write(features)

st.write("Model accuracy:", round(accuracy, 3))

st.subheader("Check a Transaction")

amount = st.number_input("Amount", min_value=0.0, value=100.0)
category = st.selectbox("Category", sorted(data["category"].unique()))
gender = st.selectbox("Gender", sorted(data["gender"].unique()))
city_population = st.number_input("City population", min_value=0, value=50000)

if st.button("Predict"):
    my_data = pd.DataFrame(
        {
            "amt": [amount],
            "category": [category],
            "gender": [gender],
            "city_pop": [city_population],
        }
    )

    result = model.predict(my_data)[0]
    chance = model.predict_proba(my_data)[0][1]

    if result == 1:
        st.error("Fraud transaction")
    else:
        st.success("Normal transaction")

    st.write("Fraud probability:", round(chance, 3))

st.subheader("Some Data Rows")
st.dataframe(data[features + [target]].head(10))
