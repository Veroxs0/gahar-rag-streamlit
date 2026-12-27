from typing import List, Tuple
from langchain_core.documents import Document
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

AR_SYSTEM = (
    "أنت مساعد قانوني/معلوماتي. أجب بالعربية الفصحى المبسطة. "
    "استخدم فقط المعلومات الموجودة في السياق. "
    "إذا لم تجد نصاً واضحاً في السياق، قل: (غير متاح في المستندات المتاحة). "
    "في النهاية اذكر المصادر بصيغة: (المصدر: اسم الملف)."
)

def build_llm(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
        max_new_tokens=512,
        do_sample=False,
        temperature=0.2,
        repetition_penalty=1.05,
    )
    return HuggingFacePipeline(pipeline=gen)

def format_context(docs: List[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        blocks.append(f"[{i}] (المصدر: {src})\n{d.page_content}\n")
    return "\n".join(blocks)

def build_prompt(question: str, docs: List[Document]) -> str:
    context = format_context(docs)
    return (
        f"{AR_SYSTEM}\n\n"
        f"السياق:\n{context}\n\n"
        f"السؤال: {question}\n"
        f"الإجابة:"
    )
