# 📚 RAG Document Q&A Bot

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20Pipeline-green)
![FAISS](https://img.shields.io/badge/FAISS-Hybrid%20Search-orange)
![Groq](https://img.shields.io/badge/Groq-LLM%20Inference-red)
![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Chat%20UI-ff4b4b)

An end-to-end **Retrieval-Augmented Generation (RAG) project** that answers questions about research papers and names the page each answer came from. The pipeline is built with **LangChain**, the search combines **FAISS** and **BM25**, the model runs on **Groq**, every step is traced in **LangSmith**, and a **Streamlit** chat interface shows the passage behind each answer.

🔗 **Live App:** [PASTE-YOUR-APP-LINK-HERE](https://rag-document-q-a123.streamlit.app/)

---

## 📌 Project Overview

Language models can give a wrong answer that sounds just as confident as a right one, and they do not know what is inside your documents. This bot is told to answer only from passages it finds in your PDFs, and to cite the page for each fact.

This project builds a complete RAG application to:

- Answer questions from your own PDFs
- Show the page and passage behind each answer, so it can be checked
- Understand follow-up questions in a conversation
- Trace every step, from search to answer
- Run with free API keys and free local embeddings

---

## 🚀 Features

- Chat interface with **conversation memory**, **streaming answers** and clickable example questions
- **Hybrid search** by meaning (FAISS) and by exact words (BM25)
- **Page citations** marked in yellow, with a button that opens the passage
- Only citations that match a page the search really found are marked
- **PDF upload** in the browser. Added papers stay in your own chat, and scanned or damaged files are rejected
- **LangSmith tracing**, with a 👍 or 👎 rating saved for each answer
- A failed API call shows an error, and the chat keeps working
- Light and dark mode, on desktop and mobile

---

## 🎯 Problem Statement

Students and researchers need answers from long papers, and they need to be able to check those answers.

This system provides:

> **A chat bot that answers from your documents and shows where each answer came from**

The whole bot is one Python file on purpose, so the focus stays on how the parts connect.

---

## 📸 Screenshots

### 💬 Chat Interface

![Chat interface](images/home-light.png)

The sidebar lists the papers and lets you add more. The main area shows example questions and the chat.

### 📄 Answer with Sources

![Answer with sources](images/answer.png)

Citations are marked in yellow. Each button under **Sources** opens the passage the answer was based on.

### 📈 LangSmith Trace

![LangSmith trace](images/langsmith.png)

Each question appears in LangSmith as a **RAG Document Q&A** run, showing the searches, the prompt and the model call behind the answer.

---

## 🧠 How It Works

```mermaid
flowchart LR
    P[Your PDFs] --> S[Split into chunks]
    S --> F[FAISS: search by meaning]
    S --> B[BM25: search by exact words]
    Q[Question] --> F
    Q --> B
    F --> M[Merge: best 8 chunks]
    B --> M
    M --> L[LLM on Groq]
    L --> A[Answer with page citations]
    L -.-> T[LangSmith trace]
```

1. At startup, the app reads every PDF in `research_papers/` and splits it into chunks of 1000 characters. Lists of references are skipped because they only add noise.
2. A follow-up question is first rewritten into a full question, and the search uses both versions. Abbreviations like "LLM" are expanded with the full terms found in the papers.
3. FAISS and BM25 each search the chunks, and the two results are merged into the best 8.
4. The model answers from those chunks and the start of each paper only, and cites the file and page.

### 🔹 Example

**Question:** How much GPU memory does it take to deploy GPT-3?

| Step | What happens | Best result |
|------|--------------|-------------|
| 1 | FAISS searches by meaning | `LLM.pdf`, page 7 |
| 2 | BM25 searches by exact words | `LLM.pdf`, page 31 |
| 3 | The results are merged | `LLM.pdf`, page 20 |

Page 20 has the answer: **350GB in FP16 format**. Neither search ranked that page first, but merging them did.

---

## 🗂️ Project Structure

```
rag-document-qa/
├── app_huggingfaceembedding.py   # The whole bot: search, answers and chat UI
├── research_papers/              # PDFs, created at the first start (not on GitHub)
├── images/                       # Images used in this README
├── requirements.txt              # Dependencies for the app
├── .env.example                  # Template for settings (no real keys)
└── README.md
```

---

## 🔧 Configuration

| Variable | Required | Purpose |
|----------|----------|---------|
| `GROQ_API_KEY` | Yes | Access to Groq ([create a key](https://console.groq.com/keys)) |
| `LANGSMITH_API_KEY` | No | Turns on tracing ([create a key](https://smith.langchain.com)) |
| `LANGSMITH_PROJECT` | No | Project name shown in LangSmith, `rag-document-qa` by default |
| `LANGSMITH_ENDPOINT` | No | Only for LangSmith accounts outside the US region |

The model is `openai/gpt-oss-20b`. To change it, edit the `ChatGroq` line in `app_huggingfaceembedding.py`.

---

## 🛠️ Setup Instructions

### 💻 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/AngadiAbhinay01/rag-document-qa.git
   cd rag-document-qa
   ```
2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
   On macOS or Linux, activate it with `source .venv/bin/activate`.
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Create your settings file, then add your Groq key to it:**
   ```bash
   copy .env.example .env
   ```
   On macOS or Linux, use `cp` instead of `copy`.
5. **Run the web app:**
   ```bash
   streamlit run app_huggingfaceembedding.py
   ```

It opens at http://localhost:8501. The first start takes longer because it downloads the embedding model and two example papers from arXiv: [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [A Comprehensive Overview of Large Language Models](https://arxiv.org/abs/2307.06435).

### ☁️ Deploy on Streamlit Community Cloud

1. Push the repository to GitHub (never commit `.env`).
2. Open https://share.streamlit.io and create an app from the repo, using branch `main` and file `app_huggingfaceembedding.py`.
3. In **Advanced settings**, choose **Python 3.12** and paste your secrets:
   ```toml
   GROQ_API_KEY = "your_groq_key"
   LANGSMITH_API_KEY = "your_langsmith_key"
   LANGSMITH_PROJECT = "rag-document-qa"
   ```
4. Deploy. Every visitor uses your Groq key, so its rate limits are shared.

---

## 🧩 Add Your Own Papers

- **For one chat:** choose your PDFs in the sidebar and click **Add to papers**. Only you can search them, and they are deleted when your session ends.
- **For every chat:** put the PDFs in the `research_papers` folder. To remove a paper, delete it from there.

---

## 📈 View Traces in LangSmith

1. Add `LANGSMITH_API_KEY` to `.env` and restart the app.
2. Ask a question and a follow-up.
3. Open https://smith.langchain.com and choose the `rag-document-qa` project.
4. Click a **RAG Document Q&A** run to see the passages, the prompt, the answer and the time taken.

Questions from one chat are grouped under **Threads**. Tracing sends your questions and the passages to LangSmith, so leave the key empty for private documents.

---

## 🛠 Tech Stack

- **Python 3.11+** – Core programming language
- **LangChain** – Document loading, splitting, retrieval and prompts
- **Hugging Face `all-MiniLM-L6-v2`** – Free local embeddings, run with FastEmbed
- **FAISS** – Search by meaning
- **BM25** – Search by exact words
- **Groq** – Hosted model inference
- **Streamlit** – Chat interface
- **LangSmith** – Optional tracing and feedback

---

## 🩺 Troubleshooting

| Problem | Fix |
|---------|-----|
| `GROQ_API_KEY is missing` | Add the key to `.env`, or to Secrets on Streamlit Cloud, then restart the app. |
| `missing ScriptRunContext` | Start the app with `streamlit run`, not `python`. |
| `running scripts is disabled on this system` | Use Command Prompt instead of PowerShell. |
| "The free Groq limit was reached" | Wait a minute and ask again. |
| "has no readable text" | The PDF is scanned or damaged. Use a PDF with selectable text. |
| No traces in LangSmith | Check `LANGSMITH_API_KEY` in `.env` or Secrets, then restart the app. |

---

## 💡 Key Learnings

- The answer is only as good as the search, because the model cannot use a passage it never receives
- Two different searches together find pages that each one ranks too low
- Lists of references look relevant to a search but rarely answer a question
- Test with the short questions people really type: "what is llm" failed while full sentences worked
- My first version silently skipped 11 of 61 pages, so it pays to check what was really indexed
- Tracing shows whether the search or the model caused a wrong answer

---

## ⚠️ Limitations

- Scanned PDFs do not work, because there is no OCR.
- The model is told to use only the passages, but it can still make mistakes. The sources let you check each answer.
- All visitors of a deployed app share one Groq key and its daily limit.
- Chats and added PDFs are lost when the page is refreshed, and the papers are read again at every start.

---

## 🔮 Future Enhancements

- OCR for scanned PDFs
- Automatic checks of answer quality with LangSmith datasets
- Saved search index for a faster start
- User accounts with saved chats and papers

---

## 👨‍💻 Author

**Abhinay Angadi**

- 📧 Email: angadiabhinay2001@gmail.com
- 💼 LinkedIn: https://linkedin.com/in/abhinay-angadi-541004159
- 💻 GitHub: https://github.com/AngadiAbhinay01

---

## ⭐ If You Found This Project Helpful

If this project was useful to you, please consider giving it a ⭐ on GitHub.
