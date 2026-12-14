"""Гибридный поиск BGE + BM25 с Reciprocal Rank Fusion."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baseline import PREFIX, Encoder
from baseline import rank_pages as rank_bge
from bm25 import rank_pages as rank_bm25
from challenge import read_jsonl, write_jsonl

RRF_K = 60
RUN_DIR = Path("runs/hybrid_rankfusion")


def reciprocal_rank_fusion(rankings, k=RRF_K, weights=None):
    rankings = tuple(rankings)
    if weights is None:
        weights = [1.0] * len(rankings)
    if k < 0:
        raise ValueError("Константа RRF должна быть неотрицательной")
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, page_id in enumerate(ranking, 1):
            scores[page_id] += weight / (k + rank)
    return sorted(scores, key=lambda page_id: (-scores[page_id], page_id))


def predict(encoder, bge_index, bm25_index, questions_path, output_path):
    with np.load(bge_index) as index:
        docs, pages, vectors = index["docs"], index["pages"], index["vectors"]
    with Path(bm25_index).open(encoding="utf-8") as file:
        lexical = json.load(file)

    dense_pages = set(zip(docs.tolist(), pages.tolist(), strict=True))
    lexical_pages = {
        (doc_id, int(page_id))
        for doc_id, document in lexical["documents"].items()
        for page_id in document
    }
    if len(dense_pages) != len(pages) or len(vectors) != len(pages) or dense_pages != lexical_pages:
        raise ValueError("Индексы BGE и BM25 должны содержать один и тот же набор уникальных страниц")

    predictions, latencies = [], []
    for question in read_jsonl(questions_path):
        start = time.perf_counter()
        doc_id, text = question["doc_id"], question["question"]
        query = encoder.encode([PREFIX + text])[0]
        bge_ranking = rank_bge(docs, pages, vectors, doc_id, query)
        bm25_ranking = rank_bm25(lexical, doc_id, text)
        page_ids = reciprocal_rank_fusion((bge_ranking, bm25_ranking))[:5]
        predictions.append({"question_id": question["question_id"], "page_ids": page_ids})
        latencies.append(1000 * (time.perf_counter() - start))
    if not predictions:
        raise ValueError("В выборке нет вопросов")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent, prefix=".rrf-") as temporary_dir:
        temporary = Path(temporary_dir) / output_path.name
        write_jsonl(temporary, predictions)
        temporary.replace(output_path)

    return {
        "device": encoder.device,
        "questions": len(predictions),
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": encoder.peak_mib(),
        "rrf_k": RRF_K,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--bge-index", type=Path, default=Path("runs/baseline/index.npz"))
    parser.add_argument("--bm25-index", type=Path, default=Path("runs/bm25/index.json"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        stats = predict(
            Encoder(args.model_dir),
            args.bge_index,
            args.bm25_index,
            Path("data") / f"{args.split}.jsonl",
            args.output or RUN_DIR / f"{args.split}.jsonl",
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
