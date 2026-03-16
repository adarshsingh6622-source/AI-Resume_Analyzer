import streamlit as st
import tensorflow as tf
import pickle
import pdfplumber
from tensorflow.keras.preprocessing.sequence import pad_sequences
# AI role keyword dictionary
role_keywords = {
    "Machine Learning Engineer": ["machine learning","tensorflow","pytorch","deep learning"],
    "Data Scientist": ["pandas","numpy","statistics","data analysis"],
    "Data Analyst": ["excel","sql","tableau","power bi"],
    "DevOps Engineer": ["docker","kubernetes","aws"],
    "Software Engineer": ["java","c++","python"]
}

def predict_role_by_keywords(text):
    text = text.lower()
    scores = {}

    for role, keywords in role_keywords.items():
        score = 0
        for word in keywords:
            if word in text:
                score += 1
        scores[role] = score

    predicted_role = max(scores, key=scores.get)
    return predicted_role
# load model
model = tf.keras.models.load_model("model/resume_model.h5")

# load tokenizer
tokenizer = pickle.load(open("model/tokenizer.pkl","rb"))

# load label encoder
label_encoder = pickle.load(open("model/label_encoder.pkl","rb"))

st.title("AI Resume Analyzer")

resume_text = st.text_area("Paste Resume Text")

uploaded_file = st.file_uploader("Upload Resume PDF",type="pdf")

# PDF read
if uploaded_file is not None:
    with pdfplumber.open(uploaded_file) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text()
        resume_text = text
if st.button("Analyze"):

    if resume_text != "":

        seq = tokenizer.texts_to_sequences([resume_text])
        padded = pad_sequences(seq, maxlen=200)

        prediction = model.predict(padded)

        category_index = prediction.argmax(axis=1)

        role = label_encoder.inverse_transform(category_index)

        st.subheader("Predicted Role")

        st.write(role[0]) 
        # AI keyword prediction
        ai_role = predict_role_by_keywords(resume_text)

        st.subheader("AI Suggested Role")
        st.write(ai_role)
    