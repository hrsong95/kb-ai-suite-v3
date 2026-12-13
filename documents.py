"""Document upload and summary (staff module).

Supported: .txt, .md, .csv, .pdf, .docx. Korean text files saved on Windows (CP949) are handled.
Without an LLM, an extractive summary (sentence ranking by word frequency) is produced and labelled.
"""
from __future__ import annotations

import io
import re
from collections import Counter

from core import database
from services.llm.base import LLMProvider, LLMResponse
from services.llm.factory import generate_with_fallback

MAX_CHARS_FOR_LLM = 60_000


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        import docx

        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 8]


def extractive_summary(text: str, n: int = 5) -> str:
    sents = split_sentences(text)
    if not sents:
        return "(요약할 문장을 찾지 못했습니다.)"
    words = re.findall(r"[가-힣A-Za-z0-9]{2,}", text)
    freq = Counter(words)
    scored = []
    for i, s in enumerate(sents):
        toks = re.findall(r"[가-힣A-Za-z0-9]{2,}", s)
        score = sum(freq[t] for t in toks) / (len(toks) + 1) ** 0.5
        scored.append((score, i, s))
    top = sorted(sorted(scored, reverse=True)[:n], key=lambda x: x[1])
    return "\n".join(f"- {s}" for _, _, s in top)


SUMMARY_SYSTEM = ("은행 직원을 돕는 문서 요약 도우미입니다. 문서에 있는 내용만 사용해 한국어로 요약하세요. "
                  "형식: 1) 핵심 요약 3~5줄 2) 주요 수치·조건 3) 업무상 확인 필요 사항.")


def summarize(filename: str, text: str, provider: LLMProvider) -> tuple[str, LLMResponse]:
    fallback = "**추출식 요약 (규칙 기반, LLM 미사용)**\n\n" + extractive_summary(text)
    body = text[:MAX_CHARS_FOR_LLM]
    note = "" if len(text) <= MAX_CHARS_FOR_LLM else f"\n\n(문서가 길어 앞부분 {MAX_CHARS_FOR_LLM:,}자만 전달됨)"
    resp = generate_with_fallback(provider, [{"role": "user", "content": f"문서명: {filename}\n\n{body}"}], SUMMARY_SYSTEM, fallback, 1500)
    summary = resp.text + (note if not resp.is_demo else "")
    database.execute(
        "INSERT INTO documents (filename, uploaded_at, char_count, text, summary, summary_method) VALUES (?,?,?,?,?,?)",
        (filename, database.now_str(), len(text), text[:200_000], summary, resp.source_label),
    )
    return summary, resp


def list_documents() -> list[dict]:
    return database.query_all("SELECT doc_id, filename, uploaded_at, char_count, summary, summary_method FROM documents ORDER BY doc_id DESC")
