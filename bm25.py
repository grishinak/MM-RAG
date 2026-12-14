"""Поиск страниц по полному OCR с помощью BM25."""

import argparse
import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from challenge import read_jsonl, write_jsonl

K1 = 1.2
B = 0.75
TOKEN_PATTERN = re.compile(r"[^\W_]+")
RUN_DIR = Path("runs/bm25")


def tokenize(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return TOKEN_PATTERN.findall(normalized)


def create_index(rows):
    documents = {}
    page_frequencies = Counter()
    page_count = 0
    token_count = 0
    for row in rows:
        doc_id = row["doc_id"]
        page_id = str(row["page_id"])
        document = documents.setdefault(doc_id, {})
        if page_id in document:
            raise ValueError(f"Дубликат страницы {doc_id}/{page_id}")
        tokens = tokenize(row["ocr_text"])
        frequencies = Counter(tokens)
        document[page_id] = {"length": len(tokens), "frequencies": frequencies}
        page_frequencies.update(frequencies.keys())
        page_count += 1
        token_count += len(tokens)
    if not page_count:
        raise ValueError("В корпусе нет страниц")

    return {
        "k1": K1,
        "b": B,
        "average_length": token_count / page_count,
        "idf": {
            term: math.log1p((page_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in page_frequencies.items()
        },
        "documents": documents,
    }


def build_index(pages_path, index_path):
    start = time.perf_counter()
    index = create_index(read_jsonl(pages_path))
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_path.parent, prefix=".bm25-") as temporary_dir:
        temporary = Path(temporary_dir) / index_path.name
        temporary.write_text(
            json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        temporary.replace(index_path)

    return {
        "device": "cpu",
        "pages": sum(map(len, index["documents"].values())),
        "index_bytes": index_path.stat().st_size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": None,
        "k1": K1,
        "b": B,
        "average_length": index["average_length"],
    }


def score_pages(index, doc_id, question):
    document = index["documents"].get(doc_id)
    if document is None:
        raise ValueError(f"Документ отсутствует в индексе: {doc_id}")

    idf = index["idf"]
    query_weights = {term: idf[term] for term in dict.fromkeys(tokenize(question)) if term in idf}
    k1, b = index["k1"], index["b"]
    average_length = index["average_length"] or 1.0
    scores = {}
    for page_id, page in document.items():
        length_factor = k1 * (1 - b + b * page["length"] / average_length)
        frequencies = page["frequencies"]
        score = 0.0
        for term, weight in query_weights.items():
            frequency = frequencies.get(term, 0)
            score += weight * frequency * (k1 + 1) / (frequency + length_factor)
        scores[int(page_id)] = score
    return scores


def rank_pages(index, doc_id, question, limit=None):
    scores = score_pages(index, doc_id, question)
    return sorted(scores, key=lambda page_id: (-scores[page_id], page_id))[:limit]


def predict(index_path, questions_path, output_path):
    with Path(index_path).open(encoding="utf-8") as file:
        index = json.load(file)

    predictions, latencies = [], []
    for question in read_jsonl(questions_path):
        start = time.perf_counter()
        page_ids = rank_pages(index, question["doc_id"], question["question"], limit=5)
        predictions.append({"question_id": question["question_id"], "page_ids": page_ids})
        latencies.append(1000 * (time.perf_counter() - start))
    if not predictions:
        raise ValueError("В выборке нет вопросов")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent, prefix=".bm25-") as temporary_dir:
        temporary = Path(temporary_dir) / output_path.name
        write_jsonl(temporary, predictions)
        temporary.replace(output_path)

    return {
        "device": "cpu",
        "questions": len(predictions),
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--index", type=Path, default=RUN_DIR / "index.json")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "index":
            stats = build_index("data/pages.jsonl", args.index)
        else:
            questions_path = Path("data") / f"{args.split}.jsonl"
            output_path = args.output or RUN_DIR / f"{args.split}.jsonl"
            stats = predict(args.index, questions_path, output_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
