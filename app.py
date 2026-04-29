import streamlit as st
from backend.pipeline import run_pipeline

st.set_page_config(page_title="AI Interview Generator")

st.title("AI Interview Question Generator")

# st.info("Using GROQ API from .env")

# Input selection
source_type = st.radio("Choose Input", ["Topic", "PDF"])

topic = None
uploaded_file = None

if source_type == "Topic":
    topic = st.text_input("Enter Topic")
else:
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

# Button
if st.button("Generate Questions"):
    try:
        with st.spinner("Generating..."):
            result = run_pipeline(
                source_type=source_type,
                topic=topic,
                uploaded_file=uploaded_file
            )

        st.success("Done ✅")
        st.text_area("Output", result, height=500)

    except Exception as e:
        st.error(f"Error: {str(e)}")