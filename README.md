# GenAI support assistant — end-to-end RAG + agent project

## Structure

```
genai-support-assistant/
├── data/
│   ├── raw/            <- downloaded datasets land here (gitignored, not committed)
│   └── processed/      <- cleaned/chunked data ready for embedding
├── src/
│   ├── ingestion/       <- scripts that pull and clean data
│   ├── rag/             <- embedding + vector DB + retrieval logic
│   ├── agent/           <- tool use, routing, multi-step reasoning
│   ├── eval/            <- evaluation harness (faithfulness, relevance, etc.)
│   └── api/             <- FastAPI app for serving the assistant
├── tests/
├── .github/workflows/   <- CI pipeline (lint + test + eval on every push)
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Step 1: get the data

```bash
python src/ingestion/download_data.py
```

This saves the dataset to `data/raw/bitext_support.parquet`. Raw data is
gitignored on purpose — anyone cloning this repo regenerates it with one
command instead of pulling a multi-MB file from git history.

## Next steps

- `src/ingestion/` — chunk and clean the data into `data/processed/`
- `src/rag/` — embed chunks into a vector DB, build the retriever
- `src/agent/` — add tool calls and routing logic on top of retrieval
- `src/eval/` — build the evaluation set and metrics
- `src/api/` — wrap it all in a FastAPI app for deployment
