# app.py
import streamlit as st
import pandas as pd
import joblib

# ===== Load trained SVM pipeline =====
model = joblib.load("svm_sentiment_model.pkl")

# ===== App title =====
st.title("Customer Review Sentiment Analysis")
st.write("Enter a review title and text to predict whether it is Positive or Negative.")

# ===== Input fields =====
review_title = st.text_input("Review Title")
review_text = st.text_area("Review Text")

# ===== Predict button =====
if st.button("Predict Sentiment"):
    if review_title.strip() == "" or review_text.strip() == "":
        st.warning("Please enter both Review Title and Review Text.")
    else:
        # Prepare input for the model
        input_df = pd.DataFrame({
            'Review Title': [review_title],
            'Review text': [review_text]
        })

        # Make prediction
        prediction = model.predict(input_df)
        sentiment = "Positive" if prediction[0] == 1 else "Negative"

        # Display result
        st.success(f"Predicted Sentiment: {sentiment}")
