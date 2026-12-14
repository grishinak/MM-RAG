"""Поиск по JPEG страниц с NeoMME и поздним взаимодействием MeanMaxSim."""

import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from challenge import read_jsonl
from layout_retrieval import prefer_page_scope

MODEL = "Hcompany/NeoMME-260M-Retriever"
REVISION = "481083153ac22931afbd614e672212bffbcb666e"


class VisualEncoder:
    def __init__(self, model_dir=None, max_side=1280):
        import torch
        from transformers import NeoMMEForRetrieval, NeoMMEProcessor

        if max_side < 32:
            raise ValueError("max_side должен быть не меньше размера патча")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.max_side = max_side
        self.processor = NeoMMEProcessor.from_pretrained(model_dir or MODEL, revision=REVISION)
        self.model = NeoMMEForRetrieval.from_pretrained(model_dir or MODEL, revision=REVISION, dtype=dtype)
        self.model.eval().to(self.device)

    def encode(self, contents, task):
        import torch

        messages = [[{"role": "user", "content": content}] for content in contents]
        batch = self.processor.apply_chat_template(
            messages, task=task, tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"padding": "longest", "max_side": self.max_side},
        ).to(self.device)
        with torch.inference_mode():
            output = self.model(**batch)
            return [
                embeddings[mask.bool()].float().cpu().numpy()
                for embeddings, mask in zip(output.embeddings, batch["attention_mask"], strict=True)
            ]

    def peak_mib(self):
        import torch

        return torch.cuda.max_memory_allocated() / 2**20 if self.device == "cuda" else None


def build_index(encoder, pages_path, index_path, batch_size=2):
    pages_path, index_path = Path(pages_path), Path(index_path)
    if batch_size <= 0 or index_path.suffix != ".npz":
        raise ValueError("Нужны положительный batch_size и имя индекса с расширением .npz")
    start = time.perf_counter()
    pages = list(read_jsonl(pages_path))
    if not pages:
        raise ValueError("В корпусе нет страниц")

    multi_vectors = []
    offsets = [0]
    for pos in range(0, len(pages), batch_size):
        rows = pages[pos : pos + batch_size]
        contents = []
        for page in rows:
            with Image.open(pages_path.parent / page["image"]) as image:
                contents.append([{"type": "image", "image": image.convert("RGB")}])
        for embeddings in encoder.encode(contents, "document"):
            multi_vectors.append(embeddings.astype(np.float16))
            offsets.append(offsets[-1] + len(embeddings))
        if pos % (batch_size * 20) == 0:
            elapsed = time.perf_counter() - start
            print(f"{pos + len(rows)}/{len(pages)} images, {elapsed:.1f} s", file=sys.stderr, flush=True)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_path.parent, prefix=".visual-") as temporary_dir:
        temporary = Path(temporary_dir) / index_path.name
        np.savez(
            temporary,
            docs=[page["doc_id"] for page in pages],
            pages=[page["page_id"] for page in pages],
            multi=np.vstack(multi_vectors),
            offsets=offsets,
        )
        temporary.replace(index_path)
    return {
        "device": encoder.device,
        "pages": len(pages),
        "documents": len({page["doc_id"] for page in pages}),
        "batch_size": batch_size,
        "max_side": encoder.max_side,
        "index_bytes": index_path.stat().st_size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": encoder.peak_mib(),
    }


def mean_maxsim(query, document):
    return float((document.astype(np.float32) @ query.T).max(axis=0).mean())


def rank_document(encoder, index, doc_id, question):
    ids = np.flatnonzero(index["docs"] == doc_id)
    if not len(ids):
        raise ValueError(f"Документ отсутствует в визуальном индексе: {doc_id}")
    query = encoder.encode([question], "query")[0]
    offsets, multi = index["offsets"], index["multi"]
    scores = {int(index["pages"][i]): mean_maxsim(query, multi[offsets[i] : offsets[i + 1]]) for i in ids}
    ranked = sorted(scores, key=lambda page_id: (-scores[page_id], page_id))
    return prefer_page_scope(ranked, question)
