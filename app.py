import streamlit as st
import pdfplumber
import docx
import pytesseract
from PIL import Image
import re
from transformers import pipeline

# --- Set Tesseract path (update if your installation is different) ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- Summarization Pipeline ---
@st.cache_resource
def get_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = get_summarizer()

# --- Helper functions ---
def clean_text(text):
    """Clean text extracted from OCR"""
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(' +', ' ', text)
    text = re.sub(r'[^\w\s.,!?]', '', text)
    return text

def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + " "
    return clean_text(text)

def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = " ".join([para.text for para in doc.paragraphs])
    return clean_text(text)

def extract_text_from_image(file):
    image = Image.open(file)
    gray = image.convert('L')  # Convert to grayscale
    text = pytesseract.image_to_string(gray, lang="eng")
    return clean_text(text)

def summarize_text(text):
    # Split into chunks if text is long (>1000 tokens)
    max_chunk = 1000
    sentences = text.split('. ')
    chunks = []
    chunk = ""
    for sentence in sentences:
        if len(chunk.split()) + len(sentence.split()) <= max_chunk:
            chunk += sentence + ". "
        else:
            chunks.append(chunk.strip())
            chunk = sentence + ". "
    if chunk:
        chunks.append(chunk.strip())

    summaries = []
    for chunk in chunks:
        summary = summarizer(chunk, max_length=150, min_length=50, do_sample=False)
        summaries.append(summary[0]['summary_text'])
    return " ".join(summaries)

# --- Streamlit UI ---
st.title("📑 AI Document Summarizer")
st.write("Upload a PDF, DOCX, PNG/JPG image, or paste text to get an automatic summary.")

uploaded_file = st.file_uploader("Upload file (PDF, DOCX, PNG, JPG)", type=["pdf", "docx", "png", "jpg", "jpeg"])
input_text = st.text_area("Or paste text here:")

if uploaded_file or input_text:
    if uploaded_file:
        file_type = uploaded_file.type
        if file_type == "application/pdf":
            text = extract_text_from_pdf(uploaded_file)
        elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            text = extract_text_from_docx(uploaded_file)
        elif file_type in ["image/png", "image/jpeg", "image/jpg"]:
            text = extract_text_from_image(uploaded_file)
        else:
            st.error("Unsupported file type")
            text = ""
    else:
        text = clean_text(input_text)

    if text.strip() == "":
        st.warning("No text found in the file or input.")
    else:
        st.info("⏳ Generating summary...")
        summary = summarize_text(text)
        st.success("📌 Summary Generated:")
        st.write(summary)