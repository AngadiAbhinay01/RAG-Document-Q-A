# 📚 RAG Document Q&A Bot
![Python](https://img.shields.io/badge/Python-3.11+-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20Pipeline-green)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)
![Groq](https://img.shields.io/badge/Groq-LLM-purple)
![LangSmith](https://img.shields.io/badge/LangSmith-Monitoring-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Chat%20UI-success)

An end-to-end **Retrieval-Augmented Generation (RAG) project** that answers questions about research papers and names the page each answer came from. It searches your PDFs with **FAISS** and **BM25**, answers with an LLM on **Groq**, is orchestrated with **LangChain**, monitored with **LangSmith**, and served through a **Streamlit** chat interface.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/home-dark.png">
  <img src="images/home-light.png" alt="Start page with the list of papers, example questions and the chat box">
</picture>

---

# 📌 Project Overview

A language model on its own can give a confident answer that is wrong, and it does not know what is inside your documents. Reading long papers to check every answer takes time.

This project builds a complete RAG application to:

- Answer questions from your own PDFs  
- Show the exact page and passage behind an answer  
- Understand follow-up questions in a conversation  
- Trace every step in LangSmith  
- Run with free API keys and free local embeddings  

---

## 🚀 Features

- Chat interface with **conversation memory** and **streaming responses**  
- **Hybrid search**: by meaning (FAISS) and by exact words (BM25)  
- **Page citations** marked in yellow, with a button that opens the passage  
- Only citations that match a page the search really found are marked  
- **Add PDFs in the browser**, with a check for unreadable or scanned files  
- **LangSmith tracing** with a 👍 or 👎 rating for each answer  
- Clear messages for missing keys and rate limits  
- Works in light and dark mode, on desktop and mobile  

---

## 🎯 Problem Statement

Students and researchers need answers from long papers, and they need to be able to check those answers.

This system provides:

> **A chat bot that answers from your documents and shows where each answer came from**

Built using:
- Streamlit (user interface)  
- LangChain (loading, splitting, retrieval and prompts)  
- Hugging Face `all-MiniLM-L6-v2` (free local embeddings)  
- FAISS and BM25 (hybrid search)  
- Groq with `openai/gpt-oss-20b` (answers)  
- LangSmith (monitoring)  

This is a **Retrieval-Augmented Generation (RAG) Project**.

---

## 📸 Screenshots

### 💬 Answer with Sources

![Answer with sources](images/answer.png)

Citations are marked in yellow. Each button under **Sources** opens the passage the answer was based on.

### 📈 LangSmith Trace

![LangSmith Trace](images/langsmith.png)

Every question appears in LangSmith as a **RAG Document Q&A** run, showing the passages found, the exact prompt, the answer and the time taken.

---

## 🧠 How It Works

![PDFs and the question go to FAISS and BM25, the results are merged, the LLM answers, and LangSmith traces each step](images/how-it-works.png)

### 🔹 RAG Pipeline

| Step | What happens |
|------|--------------|
| 1. Load | Reads every PDF in `research_papers/` |
| 2. Split | Cuts the text into chunks of 1000 characters and skips lists of references |
| 3. Search | Finds chunks by meaning (FAISS) and by exact words (BM25) |
| 4. Merge | Combines both results and keeps the best 5 chunks |
| 5. Answer | The LLM answers from those 5 chunks and cites the pages |

### 🔹 Follow-up Questions

A question like "how does the quantized one work?" is first rewritten into a full question, so the search knows what it is about.

### 🔹 Monitoring

- Run name: `RAG Document Q&A`  
- Thread: all questions from one chat are grouped together  
- Feedback: 👍 or 👎 is saved as `user_rating`  

---

## 🗂️ Project Structure

```
rag-document-qa/
├── app_huggingfaceembedding.py   # The whole bot: search, answers and chat page
├── research_papers/              # Your PDFs (not uploaded to GitHub)
├── images/                       # Images used in this README
├── requirements.txt              # Dependencies
├── .env.example                  # Template for settings (no real keys)
└── README.md
```

---

## 🔧 Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | – | Required. Runs the LLM |
| `LANGSMITH_API_KEY` | – | Optional. Turns tracing on |
| `LANGSMITH_PROJECT` | `rag-document-qa` | Project name in LangSmith |
| `LANGSMITH_ENDPOINT` | US region | Only for accounts in another region, such as the EU |

---

## Setup Instructions

### 💻 Run Locally

1. **Get a free Groq key** from https://console.groq.com/keys and, for tracing, a free LangSmith key from https://smith.langchain.com.
2. **Clone the repository**:
   ```bash
   git clone https://github.com/AngadiAbhinay01/rag-document-qa.git
   cd rag-document-qa
   ```
3. **Create a virtual environment:**
   ```commandline
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. **Install dependencies:**
   ```commandline
   pip install -r requirements.txt
   ```
5. **Add your keys:** copy the template, then paste your keys into `.env`.
   ```commandline
   copy .env.example .env
   ```
6. **Add your papers:** create a folder named `research_papers` and put PDFs in it. To try the example questions, save [Attention Is All You Need](https://arxiv.org/pdf/1706.03762v7) as `Attention.pdf` and [A Comprehensive Overview of Large Language Models](https://arxiv.org/pdf/2307.06435v9) as `LLM.pdf`.
7. **Run the Streamlit app:**
   ```commandline
   streamlit run app_huggingfaceembedding.py
   ```

Open http://localhost:8501. The first start takes longer because it downloads the embedding model.

---

## 📈 Viewing Traces in LangSmith

1. Set `LANGSMITH_API_KEY` in `.env` and restart the app.  
2. Ask a question.  
3. Open https://smith.langchain.com → **Tracing** → `rag-document-qa`.  
4. Click a **RAG Document Q&A** run to see the passages, prompt, answer and latency.  

Tracing sends your questions and the passages to LangSmith. Leave the key empty for private documents.

---

## 🛠 Tech Stack

- **Python 3.11+** – Core programming language  
- **Streamlit** – Chat interface  
- **LangChain** – Document loading, splitting, retrieval and prompts  
- **Hugging Face Sentence Transformers** – Local embeddings  
- **FAISS** – Search by meaning  
- **BM25** – Search by exact words  
- **Groq** – Fast hosted LLM  
- **LangSmith** – Tracing, monitoring and feedback  
- **pypdf** – PDF text extraction  
- **python-dotenv** – Environment variable management  

---

## 🩺 Troubleshooting

| Problem | Fix |
|---------|-----|
| `missing ScriptRunContext` | Start the app with `streamlit run`, not `python`. |
| "GROQ_API_KEY is missing" | Check that the file is named `.env` and is in the project folder, then restart. |
| "The free Groq limit was reached" | Wait a minute and ask again. |
| "running scripts is disabled on this system" | Use Command Prompt instead of PowerShell. |
| "has no readable text" | The PDF is scanned or damaged. Scanned PDFs need OCR, which is not included. |
| "LangSmith tracing is off" | Add `LANGSMITH_API_KEY` to `.env` and restart. |

---

## 💡 Key Learnings

- The answer is only as good as the search: the LLM cannot use a passage it never receives  
- Search by meaning can miss exact names like "QLoRA", and word search misses rephrased questions, so they work better together  
- Lists of references look relevant to the search but rarely answer a question  
- My first version silently skipped 11 of 61 pages, so check what was really indexed  
- Tracing shows whether the search or the LLM caused a wrong answer  
- API keys belong in environment variables, never in committed files  

---

## 🔮 Future Enhancements

- OCR for scanned PDFs  
- Automatic evaluation of answer quality with LangSmith datasets  
- Saved search index, so papers are not read again at every start  
- Separate papers and chats for each user  
- Model selector in the sidebar  
- Deployment as a public web app  

---

## 👨‍💻 Author

**Abhinay Angadi**  

📧 Email: angadiabhinay2001@gmail.com  
💼 LinkedIn: https://linkedin.com/in/abhinay-angadi-541004159  
💻 GitHub: https://github.com/AngadiAbhinay01

---

## ⭐ If You Found This Project Helpful

If you found this project useful or insightful, please consider giving it a ⭐ on GitHub.  
Your support helps increase visibility and encourages further improvements!
