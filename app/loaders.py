from pathlib import Path
from langchain_community.document_loaders import Docx2txtLoader

def load_docx_folder(folder: Path):
    docs = []
    for p in sorted(folder.glob("*.docx")):
        loader = Docx2txtLoader(str(p))
        file_docs = loader.load()
        for d in file_docs:
            d.metadata["source"] = p.name
        docs.extend(file_docs)
    return docs
