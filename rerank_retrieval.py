"""Лексический отбор страниц и переранжирование их OCR-пассажей моделью MiniLM."""

import math
from collections import defaultdict

from bm25 import score_pages
from challenge import read_jsonl
from hybrid_rankfusion import reciprocal_rank_fusion
from layout_retrieval import clean_query, page_passages, prefer_page_scope, rank_document

MODEL = "cross-encoder/ms-marco-MiniLM-L12-v2"
REVISION = "7b0235231ca2674cb8ca8f022859a6eba2b1c968"
CANDIDATES = 16
PASSAGES_PER_PAGE = 3


class PassageReranker:
    def __init__(self, model_dir=None, batch_size=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if batch_size <= 0:
            raise ValueError("Нужен положительный batch_size")
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir or MODEL, revision=REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir or MODEL, revision=REVISION)
        self.model.eval().to(self.device)

    def score(self, query, passages):
        import torch

        scores = []
        with torch.inference_mode():
            for start in range(0, len(passages), self.batch_size):
                batch = passages[start : start + self.batch_size]
                tokens = self.tokenizer(
                    [query] * len(batch), batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
                ).to(self.device)
                scores.extend(self.model(**tokens).logits.reshape(-1).cpu().tolist())
        return scores

    def peak_mib(self):
        import torch

        return torch.cuda.max_memory_allocated() / 2**20 if self.device == "cuda" else None


def load_passage_texts(pages_path, index):
    texts, parents = defaultdict(list), defaultdict(list)
    for page in read_jsonl(pages_path):
        doc_id = page["doc_id"]
        passages = page_passages(page)
        texts[doc_id].extend(passages)
        parents[doc_id].extend([page["page_id"]] * len(passages))
    if dict(parents) != index["parents"]:
        raise ValueError("Индекс блоков должен быть построен по тому же корпусу")
    return texts


def rank_candidates(reranker, index, texts, doc_id, question):
    query = clean_query(question)
    first = rank_document(index, doc_id, query)
    candidates = first[:CANDIDATES]
    selected = defaultdict(list)
    scores = score_pages(index["passages"], doc_id, query)
    for passage_id in sorted(scores, key=lambda identifier: (-scores[identifier], identifier)):
        page_id = index["parents"][doc_id][passage_id]
        if page_id in candidates and len(selected[page_id]) < PASSAGES_PER_PAGE:
            selected[page_id].append(texts[doc_id][passage_id])

    owners, passages = [], []
    for page_id in candidates:
        owners.extend([page_id] * len(selected[page_id]))
        passages.extend(selected[page_id])
    best = defaultdict(lambda: -math.inf)
    for page_id, score in zip(owners, reranker.score(query, passages), strict=True):
        best[page_id] = max(best[page_id], score)
    ranked = sorted(candidates, key=lambda page_id: (-best[page_id], page_id)) + first[CANDIDATES:]
    reranked = prefer_page_scope(ranked, query)
    fused = reciprocal_rank_fusion((first, reranked), k=20, weights=(2, 1))
    return prefer_page_scope(fused, query), len(passages)
