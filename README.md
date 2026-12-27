# GAHAR RAG — Streamlit

A small hybrid-RAG assistant over Arabic legal documents (.docx): dense embeddings + BM25 candidates, reranked with a multilingual cross-encoder, then answered by a local HuggingFace LLM. No external API keys needed — models are downloaded from HuggingFace on first run.

- Embeddings: `intfloat/multilingual-e5-base`
- Reranker: `BAAI/bge-reranker-v2-m3`
- LLM: `Qwen/Qwen2.5-1.5B-Instruct` (configurable via `.env`, see `.env.example`)

## Layout
```
streamlit_app.py   UI entry point (cached resource loading)
build_index.py     builds the vector/BM25 indexes from Data/raw
app/               config · loaders · indexer · retrieval (hybrid) · reranker · rag_chain
requirements.txt
.env.example       copy to .env and adjust model names / retrieval knobs
```

## Run
```bash
pip install -r requirements.txt
cp .env.example .env        # optional — defaults are built in
mkdir -p Data/raw           # drop your .docx documents here
python build_index.py       # builds db/ (Chroma + BM25)
streamlit run streamlit_app.py
```

## Notes
- Generated indexes (`db/`: Chroma sqlite + `bm25.pkl`) and the raw documents (`Data/raw/`) are **not** in this repo — they are reproducible via `build_index.py`.
- Code is ~270 lines across 8 small modules; there are no automated tests.
- Requires a machine able to run `torch` + a 1.5B local LLM; first run downloads the models.
