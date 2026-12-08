
# ✳️ Scribe — AI Research Workspace

Scribe is an AI-powered research and note-taking application built with Streamlit. It helps you organize documents, ask questions about your sources, generate summaries, discover key insights, and save important notes in one workspace.

## ✨ Features

### 📚 Source Management
- Upload PDF documents.
- Upload Microsoft Word (DOCX) files.
- Upload TXT and Markdown files.
- Preview extracted document text.
- Search and manage uploaded sources.
- Store documents in a local SQLite database.

### 🤖 AI Chat
- Ask questions about your uploaded documents.
- Get answers based on relevant document passages.
- View source citations in AI responses.
- Explore supporting passages behind answers.
- Powered by OpenAI models.

### 📝 Notebook
- Save research notes and important ideas.
- Store useful quotations.
- Link notes to uploaded sources.
- Delete saved notes.
- Export your notebook as a Markdown file.

### 💡 Insights & Summaries
- Generate document summaries.
- Extract important insights.
- Generate study questions and answers.
- Download generated content.
- Save generated results to your notebook.

### ⚙️ Settings
- Choose an OpenAI model.
- Configure your API key.
- View workspace information.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| OpenAI API | AI chat and content generation |
| SQLite | Local database |
| PyPDF | PDF text extraction |
| python-docx | Word document extraction |
| Scikit-learn | TF-IDF document search |

---

## 📁 Project Structure

```text
scribe/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── .streamlit/
    └── config.toml
```

The `data/` folder and SQLite database are created automatically when the application runs.

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Bushra/ThinkoraAI.git
```

### 2. Open the project folder

```bash
cd YOUR-REPOSITORY
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Configure OpenAI API Key

Scribe uses the OpenAI API for AI chat, summaries, and insights.

Create a folder named `.streamlit` if it does not already exist.

Inside it, create:

```text
secrets.toml
```

Add:

```toml
OPENAI_API_KEY = "your-openai-api-key"
```

Replace the example value with your own API key.

**Important:** Never upload `secrets.toml` or your API key to GitHub.

You can also configure the key using an environment variable named `OPENAI_API_KEY`.

---

## ▶️ Run the Application

Run this command from your project directory:

```bash
streamlit run app.py
```

Streamlit will start the application and provide a local URL, usually:

```text
http://localhost:8501
```

Open that address in your browser.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Upload your project files to a GitHub repository.
2. Visit https://share.streamlit.io/
3. Sign in with GitHub.
4. Select your repository.
5. Choose `app.py` as the main file.
6. Open Advanced Settings.
7. Add your API key under Secrets:

```toml
OPENAI_API_KEY = "your-openai-api-key"
```

8. Click Deploy.

---

## ⚠️ Current Limitations

- Document search uses TF-IDF keyword matching rather than semantic vector search.
- Citations identify source passages, not verified PDF page numbers.
- Scanned PDFs may require OCR before their text can be extracted.
- Retrieved document passages are sent to OpenAI when using AI features.
- The starter application uses local SQLite storage and does not include user accounts or multi-user access controls.
- For persistent cloud storage, configure a suitable database or storage service.

---

## 🔒 Privacy

Uploaded documents and notes are stored in the application's local SQLite database.

When AI features are used, retrieved passages are sent to OpenAI for processing. Do not upload confidential or sensitive documents unless you are comfortable with this processing.

Keep API keys private and never commit secrets to GitHub.

---

## 🔮 Future Improvements

- Semantic search using vector embeddings.
- Support for additional document formats.
- Source-based audio summaries.
- Improved citation and page references.
- User authentication.
- Cloud database integration.
- Export notes and reports as PDF.
- More advanced research tools.

---

## 📄 License

This project is provided as a starter application for learning and personal research.

You can customize and extend it for your own needs.

---

**Built with Python, Streamlit, and OpenAI.**
