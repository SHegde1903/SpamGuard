import streamlit as st
import pandas as pd
import pickle
import io
import re

# 🌐 Streamlit Page Config
st.set_page_config(page_title="📩 SpamGuard: Spam Detection Web App", page_icon="📩", layout="centered")

# 🚀 Load Model, Vectorizer, Accuracy, Confusion Matrix
@st.cache_resource
def load_model():
    with open("spam_model.pkl", "rb") as f:
        tfidf, model, accuracy, conf_matrix = pickle.load(f)
    return tfidf, model, accuracy, conf_matrix

tfidf, model, accuracy, conf_matrix = load_model()

# 📌 Basic Preprocessing
def basic_preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text.strip()

# UI - Title and Sidebar
st.title("📩 SpamGuard: Spam Detection Web App")
st.write("Predict whether a single SMS or a bulk file of SMS messages is **Spam** or **Not Spam**.")

st.sidebar.header("📌 Options")
selected_option = st.sidebar.radio("Choose Mode:", ["Single SMS Prediction", "Bulk Prediction (CSV)"])

st.sidebar.markdown("---")
st.sidebar.write(f"**Model Accuracy:** `{accuracy*100:.2f}%`")
st.sidebar.markdown("Confusion Matrix:")
st.sidebar.dataframe(conf_matrix)

# ✉ Single SMS Prediction
def predict_single_sms(message):
    processed_message = basic_preprocess(message)
    input_vector = tfidf.transform([processed_message])
    probability = model.predict_proba(input_vector)[0]
    spam_prob = probability[1]  # probability that it's spam
    result = "Spam" if spam_prob > 0.4 else "Not Spam"  # 0.4 threshold
    confidence = spam_prob if result == "Spam" else 1 - spam_prob
    return result, confidence


if selected_option == "Single SMS Prediction":
    st.subheader("📨 Single SMS Prediction")
    sms_input = st.text_area("Enter the SMS Text:", placeholder="e.g., Congratulations! You've won a prize...")

    if st.button("Predict"):
        if sms_input.strip() == "":
            st.warning("⚠️ Please enter an SMS message.")
        else:
            result, confidence = predict_single_sms(sms_input)
            st.success(f"**Prediction:** {result}")
            st.info(f"🔎 **Confidence:** `{confidence*100:.2f}%`")

# 📂 Bulk Prediction (CSV)
elif selected_option == "Bulk Prediction (CSV)":
    st.subheader("Bulk SMS Prediction (CSV Upload)")
    st.markdown("**Expected CSV format:** Must have a column named `message`")

    uploaded_file = st.file_uploader("Upload CSV file here", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if 'message' not in df.columns:
                st.error("❗ CSV must contain a 'message' column.")
            else:
                sms_messages = df['message'].fillna("")
                processed_messages = sms_messages.apply(basic_preprocess)
                vectors = tfidf.transform(processed_messages)
                predictions = model.predict(vectors)

                df['Prediction'] = ["Spam" if pred == 1 else "Not Spam" for pred in predictions]
                st.success("✅ Prediction completed!")

                st.dataframe(df.head(10))

                output = io.StringIO()
                df.to_csv(output, index=False)
                st.download_button("⬇️ Download Result CSV", data=output.getvalue(),
                                   file_name="predicted_sms.csv", mime="text/csv")

        except Exception as e:
            st.error(f"❗ Error: {e}")

# Footer
st.markdown("---")
st.caption("Developed by VIDYA | Built using Streamlit")
