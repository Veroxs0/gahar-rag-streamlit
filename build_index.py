from app.config import Config
from app.loaders import load_docx_folder
from app.indexer import split_docs, build_vectorstore, build_bm25, save_bm25

def main():
    Config.DB_DIR.mkdir(parents=True, exist_ok=True)
    Config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    docs = load_docx_folder(Config.DATA_DIR)
    if not docs:
        raise RuntimeError(f"No .docx files found in {Config.DATA_DIR}")

    chunks = split_docs(docs, Config.CHUNK_SIZE, Config.CHUNK_OVERLAP)

    # Vector store
    _ = build_vectorstore(chunks, str(Config.CHROMA_DIR), Config.EMBEDDING_MODEL)

    # BM25
    bm25s = build_bm25(chunks)
    save_bm25(bm25s, str(Config.BM25_PATH))

    print("✅ Index built successfully")
    print(f"- Chroma: {Config.CHROMA_DIR}")
    print(f"- BM25:   {Config.BM25_PATH}")
    print(f"- Chunks: {len(chunks)}")

if __name__ == "__main__":
    main()
