import pandas as pd
import streamlit as st

from spam_sms_detection import compare_models, features, get_spam_score, target, train_model


st.set_page_config(page_title="Spam SMS Detection")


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


st.title("Spam SMS Detection")
st.write("This is my ML project to classify SMS messages as spam or legitimate.")

algorithm_names = {
    "Naive Bayes": "naive_bayes",
    "Logistic Regression": "logistic_regression",
    "Support Vector Machine": "svm",
}

selected_algorithm = st.selectbox("Algorithm", list(algorithm_names.keys()))
model, accuracy, data = app_model(algorithm_names[selected_algorithm])

if model is None:
    st.error("Dataset not found. Add spam.csv inside the dataset folder.")
    st.stop()

st.write("Column used in model:")
st.write(features)

st.write("Selected model accuracy:", round(accuracy, 3))

st.subheader("Algorithm Comparison")
comparison = app_comparison()
if comparison is not None:
    st.dataframe(comparison)

st.subheader("Check a Message")

message = st.text_area(
    "SMS message",
    value="Congratulations! You won a free prize. Call now to claim.",
    height=120,
)

if st.button("Predict"):
    result = model.predict([message])[0]
    spam_score = get_spam_score(model, message)

    if result == "spam":
        st.error("Spam message")
    else:
        st.success("Legitimate message")

    st.write("Spam score:", round(spam_score, 3))

st.subheader("Some Data Rows")
sample_rows = data[features + [target]].head(10)
st.dataframe(pd.DataFrame(sample_rows))
