# RAG Document Q&A Bot

A chat bot that answers questions about research papers and names the page each answer came from.

Built with Streamlit, LangChain, FAISS, Groq and LangSmith.

## What it does

- Answers from your PDFs only, and says so when the answer is not there
- Marks each citation in yellow, and opens the passage behind it with one click
- Understands follow-up questions like "how does the quantized one work?"
- Lets you add PDFs in the browser
- Traces every question in LangSmith, with a thumbs up or down for each answer

## How it works

```mermaid
flowchart LR
  A[PDFs] --> B[Split into chunks]
  B --> C[FAISS: search by meaning]
  B --> D[BM25: search by exact words]
  Q[Question] --> C
  Q --> D
  C --> E[Best 5 chunks]
  D --> E
  E --> F[LLM on Groq]
  F --> G[Answer with pages]
  F -.-> H[LangSmith trace]
```

1. **Load** the PDFs from the `research_papers` folder.
2. **Split** them into chunks of 1000 characters. Lists of references are skipped because they only add noise.
3. **Search** in two ways: by meaning (FAISS) and by exact words (BM25).
4. **Merge** both results and keep the best 5 chunks.
5. **Answer** with the LLM, using only those 5 chunks.

## Files

| File | What it is |
|---|---|
| `app_huggingfaceembedding.py` | The bot with free Hugging Face embeddings, which run on your computer |
| `main.py` | The same bot with OpenAI embeddings, which need a paid key |
| `research_papers/` | Your PDFs |

## Run it

You need Python 3.11 or newer and a free [Groq API key](https://console.groq.com/keys). For tracing, you also need a free [LangSmith](https://smith.langchain.com) key.

1. Install the libraries:

   ```bash
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Copy `.env.example`, name the copy `.env`, and paste your keys into it.
3. Create a folder named `research_papers` and put PDFs in it, for example [Attention Is All You Need](https://arxiv.org/pdf/1706.03762v7) and [A Comprehensive Overview of Large Language Models](https://arxiv.org/pdf/2307.06435v9).
4. Start the bot:

   ```bash
   .venv\Scripts\python -m streamlit run app_huggingfaceembedding.py
   ```

On Mac or Linux, write `.venv/bin/python` instead of `.venv\Scripts\python`.

## Tracing with LangSmith

Put `LANGSMITH_API_KEY` in `.env` and restart. Each question then appears in the `rag-document-qa` project as one trace, which shows:

- the rewritten question, if it was a follow-up
- the chunks each search found
- the exact prompt, the answer, the time and the tokens used
- your thumbs up or down, as `user_rating`

Questions from one chat are grouped under Threads. Tracing sends your questions and the passages to LangSmith, so leave the key empty for private documents.

## Limits

- Scanned PDFs do not work, because there is no OCR.
- Everyone who opens the same running app shares the same papers.
- The papers are read again at every start, which suits a few papers, not thousands.
