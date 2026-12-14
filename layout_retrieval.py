"""Лексический поиск по OCR страницы, таблиц и размеченных блоков."""

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from bm25 import create_index, rank_pages, score_pages
from challenge import read_jsonl
from hybrid_rankfusion import reciprocal_rank_fusion

FORMAT_SUFFIX = re.compile(
    r"(?<=[?.!])\s+(?:format\b|give me\b|enumerate\b|answer\s+(?:as|in|with)\b"
    r"|respond\s+(?:as|in|with)\b|return\s+(?:an?|only)\b).*$",
    re.IGNORECASE | re.DOTALL,
)
NUMBER_WORDS = (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
)
WORD_NUMBERS = {word: value for value, word in enumerate(NUMBER_WORDS, 1)}
PAGE_SCOPE = re.compile(
    rf"\b(first|last)(?:\s+(\d+|{'|'.join(NUMBER_WORDS)}))?\s+(page|pages)\b", re.IGNORECASE
)


def clean_query(text):
    return FORMAT_SUFFIX.sub("", text).strip()


def prefer_page_scope(ranking, question):
    if not ranking:
        return ranking
    by_page = sorted(ranking)
    eligible = set()
    for side, amount, unit in PAGE_SCOPE.findall(question.casefold()):
        if not amount and unit == "pages":
            continue
        count = int(amount) if amount.isdecimal() else WORD_NUMBERS.get(amount, 1)
        if count:
            eligible.update(by_page[:count] if side == "first" else by_page[-count:])
    return [page_id for page_id in ranking if page_id in eligible] + [
        page_id for page_id in ranking if page_id not in eligible
    ]


def windows(text, size=120, overlap=32):
    words = text.split()
    for start in range(0, len(words), size - overlap):
        end = start + size
        yield " ".join(words[start:end])
        if end >= len(words):
            break


def page_passages(page):
    passages = dict.fromkeys(windows(page["ocr_text"]))
    for block in page["blocks"]:
        if block["text"].strip():
            passages.update(dict.fromkeys(windows(block["text"])))
    return list(passages) or [""]


def expanded_text(page):
    ocr = " ".join(page["ocr_text"].split())
    normalized = ocr.casefold()
    extra = dict.fromkeys(
        " ".join(block["text"].split())
        for block in page["blocks"]
        if block["type"] in {"image", "table", "equation"} and block["text"].strip()
    )
    return "\n".join([ocr, *(text for text in extra if text.casefold() not in normalized)])


def build_index(pages_path, index_path):
    start = time.perf_counter()
    expanded_rows, passage_rows = [], []
    parents = defaultdict(list)
    for page in read_jsonl(pages_path):
        doc_id, page_id = page["doc_id"], page["page_id"]
        expanded_rows.append({"doc_id": doc_id, "page_id": page_id, "ocr_text": expanded_text(page)})
        for passage in page_passages(page):
            passage_rows.append({"doc_id": doc_id, "page_id": len(parents[doc_id]), "ocr_text": passage})
            parents[doc_id].append(page_id)
    index = {
        "expanded": create_index(expanded_rows),
        "passages": create_index(passage_rows),
        "parents": dict(parents),
    }
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_path.parent, prefix=".layout-") as temporary_dir:
        temporary = Path(temporary_dir) / index_path.name
        temporary.write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(index_path)
    return {
        "device": "cpu",
        "pages": len(expanded_rows),
        "passages": len(passage_rows),
        "index_bytes": index_path.stat().st_size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": None,
    }


def passage_scores(index, doc_id, question):
    scores = score_pages(index["passages"], doc_id, question)
    parents = index["parents"][doc_id]
    best = defaultdict(float)
    for passage_id, score in scores.items():
        page_id = parents[passage_id]
        best[page_id] = max(best[page_id], score)
    return dict(best)


def rank_document(index, doc_id, question):
    query = clean_query(question)
    expanded = rank_pages(index["expanded"], doc_id, query)
    scores = passage_scores(index, doc_id, query)
    ranked_passages = sorted(scores, key=lambda page_id: (-scores[page_id], page_id))
    ranked = reciprocal_rank_fusion((expanded, ranked_passages), k=20, weights=(2, 1))
    return prefer_page_scope(ranked, query)
