import os
import re
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import WikipediaLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()

# 🔹 CLEAN TEXT
def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'={2,}', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    return text.strip()


# 🔹 LOAD WIKIPEDIA
def load_topic(topic: str) -> str:
    loader = WikipediaLoader(query=topic, load_max_docs=2)
    docs = loader.load()
    combined = " ".join([doc.page_content for doc in docs])
    return clean_text(combined)


# 🔹 LOAD PDF
def load_pdf(uploaded_file) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    os.unlink(tmp_path)

    combined = " ".join([page.page_content for page in pages])
    return clean_text(combined)


# 🔹 SPLIT TEXT
def chunk_text(text: str) -> str:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )
    chunks = splitter.split_text(text)
    return " ".join(chunks[:2])


# 🔹 PROMPT
INTERVIEW_PROMPT = PromptTemplate(
    input_variables=["context", "topic"],
    template="""
You are an expert technical interviewer.

Generate EXACTLY 9 interview questions about {topic}

Context:
{context}

STRICT FORMAT:

BEGINNER:
1.
Question:
Answer:
Explanation:

2.
Question:
Answer:
Explanation:

3.
Question:
Answer:
Explanation:

INTERMEDIATE:
1.
Question:
Answer:
Explanation:

2.
Question:
Answer:
Explanation:

3.
Question:
Answer:
Explanation:

ADVANCED:
1.
Question:
Answer:
Explanation:

2.
Question:
Answer:
Explanation:

3.
Question:
Answer:
Explanation:

Only return structured output.
"""
)


# 🔹 GROQ MODEL
def generate_questions(text: str, topic: str) -> str:
    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant"
    )

    context = chunk_text(text)

    chain = INTERVIEW_PROMPT | llm | StrOutputParser()

    result = chain.invoke({
        "context": context,
        "topic": topic
    })

    return result.strip()


# 🔹 MAIN PIPELINE
def run_pipeline(source_type: str, topic: str = None, uploaded_file=None):
    if source_type == "Topic":
        if not topic:
            raise ValueError("Please enter a topic")
        raw_text = load_topic(topic)
        label = topic
    else:
        if uploaded_file is None:
            raise ValueError("Upload PDF")
        raw_text = load_pdf(uploaded_file)
        label = uploaded_file.name

    return generate_questions(raw_text, label)