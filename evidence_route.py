"""Гибридный поиск по OCR и JPEG с добором связанных страниц."""

import argparse
import json
import math
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from challenge import read_jsonl, write_jsonl
from evidence_routing import add_support, build_evidence_index
from hybrid_rankfusion import reciprocal_rank_fusion
from layout_retrieval import build_index as build_layout_index
from layout_retrieval import clean_query, prefer_page_scope
from rerank_retrieval import PassageReranker, load_passage_texts, rank_candidates
from visual_retrieval import VisualEncoder
from visual_retrieval import build_index as build_visual_index
from visual_retrieval import rank_document as rank_visual

PAGES = Path("data/pages.jsonl")
RUN_DIR = Path("runs/evidence_route")
VISUAL_CUE = re.compile(r"\b(charts?|graphs?|maps?|figures?|diagrams?|logos?|colors?|colours?|highlighted)\b", re.I)


def build_indexes(visual_encoder, pages_path, index_dir):
    layout = build_layout_index(pages_path, index_dir / "layout.json")
    visual = build_visual_index(visual_encoder, pages_path, index_dir / "visual.npz")
    return {
        "device": visual_encoder.device,
        "pages": layout["pages"],
        "index_bytes": layout["index_bytes"] + visual["index_bytes"],
        "seconds": layout["seconds"] + visual["seconds"],
        "peak_vram_mib": visual_encoder.peak_mib(),
        "components": {"layout": layout, "visual": visual},
    }


def load_indexes(index_dir):
    with (index_dir / "layout.json").open(encoding="utf-8") as file:
        layout = json.load(file)
    with np.load(index_dir / "visual.npz") as file:
        visual = {name: file[name] for name in ("docs", "pages", "multi", "offsets")}
    visual_pages = set(zip(visual["docs"].tolist(), visual["pages"].tolist(), strict=True))
    layout_pages = {
        (doc_id, int(page_id))
        for doc_id, pages in layout["expanded"]["documents"].items()
        for page_id in pages
    }
    offsets = visual["offsets"]
    if visual_pages != layout_pages or len(visual_pages) != len(visual["pages"]):
        raise ValueError("Лексический и визуальный индексы должны содержать одни и те же уникальные страницы")
    if len(offsets) != len(visual_pages) + 1 or offsets[0] != 0 or offsets[-1] != len(visual["multi"]):
        raise ValueError("Некорректные смещения в визуальном индексе")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Визуальный индекс содержит страницу без эмбеддингов")
    return layout, visual


def predict(reranker, visual_encoder, index_dir, pages_path, questions_path, output_path):
    layout, visual = load_indexes(Path(index_dir))
    passages = load_passage_texts(pages_path, layout)
    evidence = build_evidence_index(pages_path)
    predictions, latencies = [], []
    scored_pairs = 0
    for question in read_jsonl(questions_path):
        start = time.perf_counter()
        doc_id, query = question["doc_id"], clean_query(question["question"])
        text_rank, pairs = rank_candidates(reranker, layout, passages, doc_id, query)
        visual_rank = rank_visual(visual_encoder, visual, doc_id, query)
        weights = (2, 3) if VISUAL_CUE.search(query) else (2, 1)
        ranked = reciprocal_rank_fusion((text_rank, visual_rank), k=20, weights=weights)
        ranked = add_support(prefer_page_scope(ranked, query), query, doc_id, evidence)
        predictions.append({"question_id": question["question_id"], "page_ids": ranked[:5]})
        scored_pairs += pairs
        latencies.append(1000 * (time.perf_counter() - start))
    if not latencies:
        raise ValueError("В выборке нет вопросов")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent, prefix=".evidence-") as temporary_dir:
        temporary = Path(temporary_dir) / output_path.name
        write_jsonl(temporary, predictions)
        temporary.replace(output_path)
    return {
        "device": visual_encoder.device,
        "questions": len(predictions),
        "scored_pairs": scored_pairs,
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": visual_encoder.peak_mib(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--index-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--reranker-model-dir", type=Path)
    parser.add_argument("--visual-model-dir", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        visual_encoder = VisualEncoder(args.visual_model_dir)
        if args.action == "index":
            stats = build_indexes(visual_encoder, PAGES, args.index_dir)
        else:
            reranker = PassageReranker(args.reranker_model_dir)
            questions_path = Path("data") / f"{args.split}.jsonl"
            output_path = args.output or args.index_dir / f"{args.split}.jsonl"
            stats = predict(reranker, visual_encoder, args.index_dir, PAGES, questions_path, output_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
