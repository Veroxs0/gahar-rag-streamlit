import re
import pickle
from dataclasses import dataclass
from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

AR_SPLIT = re.compile(r"\s+")

def _tokenize_ar(text: str):
    text = text.replace("\u0640", "")  # tatweel
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)  # keep arabic range
    return [t for t in AR_SPLIT.split(text.lower().strip()) if t]

@dataclass
class BM25Store:
    bm25: Any
    docs: List[Document]
    tokens: List[List[str]]

def split_docs(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", "؟", "!", "؛", ":", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # add chunk_id
    for i, d in enumerate(chunks):
        d.metadata["chunk_id"] = i
    return chunks

def build_vectorstore(chunks: List[Document], persist_dir: str, embedding_model: str) -> Chroma:
    emb = HuggingFaceEmbeddings(model_name=embedding_model)
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=emb,
        persist_directory=persist_dir,
        collection_name="gahar_v2",
    )
    return vs

def build_bm25(chunks: List[Document]) -> BM25Store:
    tokens = [_tokenize_ar(d.page_content) for d in chunks]
    bm25 = BM25Okapi(tokens)
    return BM25Store(bm25=bm25, docs=chunks, tokens=tokens)

def save_bm25(store: BM25Store, path: str):
    with open(path, "wb") as f:
        pickle.dump(store, f)

def load_bm25(path: str) -> BM25Store:
    with open(path, "rb") as f:
        return pickle.load(f)
