import streamlit as st
import joblib
from pathlib import Path

# Configure the application page
st.set_page_config(
    page_title="Product Review Sentiment Analysis",
    page_icon="🛒",
    layout="centered"
)

# Load the trained classification model
@st.cache_resource
def load_model():
    model_path = Path(__file__).with_name("pipeline.joblib")
    return joblib.load(model_path)


model = load_model()

# Display application title
st.title("Product Review Sentiment Analysis")

# Display selected Sustainable Development Goal
st.subheader("SDG 12: Responsible Consumption and Production")

# Display application description
st.write(
    "This application uses machine learning to classify customer "
    "product reviews into positive or negative sentiments. "
    "The results can help businesses identify customer complaints "
    "and potential product quality issues."
)

st.divider()

# Display user instructions
st.subheader("Customer Review")

st.write(
    "Enter an English product review below and click the "
    "Predict Sentiment button to analyse the review."
)

# Accept customer review input
review = st.text_area(
    "Enter your product review",
    placeholder="Example: The product is excellent and works perfectly.",
    height=150
)

# Create prediction button
if st.button("Predict Sentiment", type="primary"):

    # Check for empty input
    if review.strip() == "":
        st.warning("Please enter a product review.")

    else:

        # Extract the trained TF-IDF vectoriser
        vectoriser = model.named_steps["tfidf"]

        # Transform the customer review
        review_tfidf = vectoriser.transform([review])

        # Check whether the review contains recognised words
        if review_tfidf.nnz == 0:
            st.warning("Please enter a valid English product review.")

        else:

            # Predict customer review sentiment
            prediction = model.predict([review])[0]

            # Display prediction result
            st.subheader("Prediction Result")

            if prediction == 1:
                st.success("Positive Sentiment")

            else:
                st.error("Negative Sentiment")

st.divider()

# Display model information
st.caption("Classification Model: Multinomial Naive Bayes")
st.caption("Text Representation: TF-IDF")