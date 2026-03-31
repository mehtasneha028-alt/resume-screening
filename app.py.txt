import streamlit as st
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

st.title("AI Resume Screening Tool")

# Function to extract text from PDF
def extract_text_from_pdf(file):
    text = ""
    pdf_reader = PyPDF2.PdfReader(file)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

# Upload job description
st.header("Upload Job Description")
jd_file = st.file_uploader("Upload JD (PDF)", type=["pdf"])

# Upload resumes
st.header("Upload Resumes")
resume_files = st.file_uploader("Upload multiple resumes", type=["pdf"], accept_multiple_files=True)

if jd_file and resume_files:
    jd_text = extract_text_from_pdf(jd_file)

    resume_texts = []
    resume_names = []

    for file in resume_files:
        text = extract_text_from_pdf(file)
        resume_texts.append(text)
        resume_names.append(file.name)

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([jd_text] + resume_texts)

    # Cosine similarity
    scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

    # Create DataFrame
    results = pd.DataFrame({
        "Resume": resume_names,
        "Score": scores
    })

    results = results.sort_values(by="Score", ascending=False)

    st.subheader("Ranking Results")
    st.dataframe(results)

    # Download button
    csv = results.to_csv(index=False).encode('utf-8')
    st.download_button("Download Results", csv, "ranking.csv", "text/csv")

else:
    st.info("Please upload Job Description and Resumes")