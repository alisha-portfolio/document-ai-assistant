# Streamlit AI Document Assistant

A beginner-friendly document question-answering app. It supports local PDF, DOCX, TXT and Markdown files, plus public Google Drive file/folder links.

## Features

- Extracts text from PDF, DOCX, TXT and MD files.
- Keeps the filename and PDF page number (when available).
- Splits text into overlapping chunks.
- Creates Sentence Transformers embeddings for new chunks.
- Stores chunk metadata and vectors in Streamlit session state.
- Uses FAISS semantic search plus simple keyword matching.
- Sends the retrieved chunks to Groq as context.
- Shows the retrieved source filename, page number and text after each answer.
- Loads supported files from public Google Drive links.

## 1. Requirements

Use Python 3.10 or 3.11 if possible. Create and activate a virtual environment.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install packages:

```powershell
pip install -r requirements.txt
```

The first run downloads the Sentence Transformers model, so it needs an internet connection.

## 2. Add the Groq API key

Create a folder named `.streamlit` in the project folder. Inside it, create `secrets.toml`:

```toml
GROQ_API_KEY = "paste_your_groq_api_key_here"
```

Get an API key from the Groq Console. Do not upload `secrets.toml` to GitHub.

You can also set the `GROQ_API_KEY` environment variable, but Streamlit secrets are the recommended local setup.

## 3. Run the app

```powershell
streamlit run app.py
```

## 4. Use local documents

1. Select PDF, DOCX, TXT or MD files in the sidebar.
2. Click **Process uploaded files**.
3. Check the extracted document information and total chunk count.
4. Ask a question in the chat box.

## 5. Use Google Drive

1. Set the Drive file or folder sharing to **Anyone with the link** (Viewer).
2. Paste the share link into the Google Drive field.
3. Click **Load from Google Drive**.

The app downloads supported PDF, DOCX, TXT and MD files and sends them through the same processing pipeline. Private Drive links and links requiring sign-in will not work with this simple public-link method.

## How the app works

1. **Extraction:** Each file type has its own extraction function. PDF extraction stores a page number for each page. DOCX, TXT and MD extraction stores `None` for page because these formats do not provide reliable page information through this simple text extraction.
2. **Chunking:** Text is split into 900-character chunks with 150 characters of overlap. Overlap helps avoid losing context at chunk boundaries.
3. **Embeddings:** Sentence Transformers converts each new chunk into a vector. The model is cached, and vectors are created only when a new file is added—not for every question.
4. **FAISS:** FAISS stores the vectors and finds semantically similar chunks for a question.
5. **Keyword search:** The app also checks important words from the question against each chunk.
6. **Hybrid search:** Semantic and keyword scores are combined (65% semantic, 35% keyword) to rank candidate chunks.
7. **Groq:** The question and retrieved chunks are sent to Groq. The system prompt tells the model to answer only from the supplied context and to say when the information is unavailable.
8. **Sources:** The app displays the retrieved chunks below the answer.

## Important notes

- The FAISS index, chunks, and processed-file list are stored in Streamlit session state. They remain available during the current app session, but are not a permanent database. Restarting the app or clearing the session requires processing the files again.
- New files are embedded once and appended to the existing FAISS index. Duplicate files are skipped within the current session.
- PDF text extraction does not perform OCR. Scanned/image-only PDFs may return no text unless OCR is added.
- DOCX page numbers are not reliably available because page layout depends on the word processor and document settings.
- This is a simple learning project, not a secure multi-user document platform. Avoid uploading confidential documents to services unless you have permission and understand their data policies.
