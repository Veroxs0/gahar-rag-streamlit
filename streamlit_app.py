import streamlit as st
from app.config import Config
from app.indexer import load_bm25
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.retrieval import hybrid_candidates
from app.reranker import Reranker
from app.rag_chain import build_llm, build_prompt

st.set_page_config(page_title="GAHAR RAG v2", layout="wide")

@st.cache_resource
def load_resources():
    emb = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)
    vs = Chroma(
        persist_directory=str(Config.CHROMA_DIR),
        embedding_function=emb,
        collection_name="gahar_v2",
    )
    bm25s = load_bm25(str(Config.BM25_PATH))
    rr = Reranker(Config.RERANKER_MODEL)
    llm = build_llm(Config.LLM_MODEL)
    return vs, bm25s, rr, llm

st.title("GAHAR RAG v2 — Hybrid Retrieval + Reranking")

vs, bm25s, rr, llm = load_resources()

q = st.text_input("اكتب سؤالك بالعربي:", "")

if st.button("إسأل") and q.strip():
    cands = hybrid_candidates(
        vs, bm25s, q,
        dense_topk=Config.DENSE_TOPK,
        bm25_topk=Config.BM25_TOPK
    )

    reranked = rr.rerank(
        q, cands,
        topk=Config.FINAL_TOPK,
        threshold=Config.RERANK_THRESHOLD
    )

    docs = [d for d, _, _ in reranked]
    prompt = build_prompt(q, docs)

    with st.spinner("جاري توليد الإجابة..."):
        ans = llm.invoke(prompt)

    st.subheader("الإجابة")
    st.write(ans)

    st.subheader("المصادر (بعد الـ Rerank)")
    for i, (d, score, meta) in enumerate(reranked, 1):
        st.markdown(f"**#{i} — rerank={score:.3f} | hybrid={meta.get('hybrid_score',0):.3f} | dense={meta.get('dense',0):.3f} | bm25={meta.get('bm25',0):.3f}**")
        st.caption(f"المصدر: {d.metadata.get('source','unknown')} | chunk_id: {d.metadata.get('chunk_id')}")
        st.write(d.page_content[:800] + ("..." if len(d.page_content) > 800 else ""))
        st.divider()
