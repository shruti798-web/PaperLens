# 📄 PaperLens – AI Document Assistant

PaperLens is an AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents and ask questions about their content using natural language.

Instead of manually searching through lengthy documents, users can interact with their PDFs and receive context-aware answers generated using Google's Gemini AI.

## ✨ Features

- PDF Upload: Upload PDF documents for analysis.
- AI-Powered Q&A: Ask questions about uploaded documents in natural language.
- Retrieval-Augmented Generation (RAG): Retrieves relevant document sections to generate context-based responses.
- Semantic Search: Uses Hugging Face sentence-transformer embeddings to understand document content.
- Vector Database: Uses FAISS for efficient similarity search.
- Interactive Interface: Clean and user-friendly interface built with Streamlit.
- Context-Aware Responses: Generates answers based on the uploaded document content.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| LangChain | RAG pipeline and document processing |
| Google Gemini | AI-powered answer generation |
| Hugging Face | Text embeddings |
| FAISS | Vector similarity search |
| PyPDF | PDF text extraction |

## ⚙️ How It Works

PaperLens follows a Retrieval-Augmented Generation workflow:

1. Document Upload: The user uploads a PDF document.
2. Text Extraction: Text is extracted from the PDF.
3. Text Chunking: The extracted content is divided into smaller chunks.
4. Embedding Generation: Hugging Face converts text chunks into vector embeddings.
5. Vector Storage: FAISS stores the embeddings for similarity-based retrieval.
6. Question Processing: The user's question is converted into an embedding and relevant document chunks are retrieved.
7. Answer Generation: Google Gemini uses the retrieved context to generate a relevant response.

## 📁 Project Structure

```text
PaperLens/
│
├── assets/
│   └── paperlens-icon.png
│
├── app.py
├── style.css
├── requirements.txt
├── .gitignore
├── README.md
└── .env
```

Note: The `.env` file is used locally to store API credentials and is excluded from GitHub.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/paperlens.git
```

### 2. Navigate to the project directory

```bash
cd paperlens
```

### 3. Create a virtual environment

```bash
python -m venv env312
```

### 4. Activate the environment

**Windows:**

```powershell
.\env312\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure your API key

Create a `.env` file in the root project directory and add:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔐 Environment Variables

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | API key used to access Google Gemini |

Important: Never upload your `.env` file or expose your API key publicly.

## 🎯 Project Objective

The main objective of PaperLens is to make document research and information retrieval easier through conversational AI. It demonstrates how Large Language Models, vector databases, semantic search, and retrieval-based techniques can work together to create an interactive document assistant.

## 👩‍💻 Developer

Developed as an AI-powered document research and question-answering project using Python and Retrieval-Augmented Generation (RAG).

---

PaperLens – Making document research simpler, smarter, and more interactive.
