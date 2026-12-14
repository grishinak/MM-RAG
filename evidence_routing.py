"""Добор связанных страниц по заголовкам разделов и методологии опросов."""

import re
from collections import defaultdict

from challenge import read_jsonl
from layout_retrieval import PAGE_SCOPE

SECTION_TYPES = "unit|chapter|section|lesson|module|part"
SECTION_HEADING = re.compile(
    rf"^({SECTION_TYPES})\s+(\d{{1,3}})\s*(?::\s*|[.\-–—](?:\s+|$))", re.IGNORECASE
)
SECTION_REFERENCES = re.compile(
    rf"\b(?P<kind>{SECTION_TYPES})s?\s+"
    r"(?P<numbers>\d{1,3}(?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)(?:(?P=kind)\s+)?\d{1,3})*)\b(?!\.\d)",
    re.IGNORECASE,
)
PEOPLE_COUNT = re.compile(
    r"\b(?:how many|(?:what is )?the number of)\b"
    r"(?:[\s\w.\u2019'-]{0,40})\b(?:adults|respondents|participants|interviewees|people|users)\b",
    re.IGNORECASE,
)
SURVEY_HEADING = re.compile(r"\b(?:survey methodology|survey methods|sampling methodology|sample design)\b", re.I)
SAMPLE_SIZE = re.compile(
    r"\b(?:\d[\d,.]*\s+(?:respondents|participants|interviewees|adults)|sample size\s*[:=]?\s*(?:of\s+)?\d)\b",
    re.IGNORECASE,
)


def build_evidence_index(pages_path):
    headings = defaultdict(lambda: defaultdict(set))
    samples = defaultdict(set)
    for page in read_jsonl(pages_path):
        doc_id, page_id = page["doc_id"], page["page_id"]
        blocks = [" ".join(block["text"].split()) for block in page["blocks"] if block["type"] == "text"]
        for text in blocks:
            match = SECTION_HEADING.match(text)
            if match:
                headings[doc_id][match[1].casefold(), int(match[2])].add(page_id)
        if any(len(text) <= 150 and SURVEY_HEADING.search(text) for text in blocks) and SAMPLE_SIZE.search(page["ocr_text"]):
            samples[doc_id].add(page_id)
    return headings, samples


def referenced_sections(question):
    return {
        (match["kind"].casefold(), int(number))
        for match in SECTION_REFERENCES.finditer(question)
        for number in re.findall(r"\d+", match["numbers"])
    }


def keep_in_top_five(ranked, required):
    best = set(required)
    best.update([page_id for page_id in ranked if page_id not in required][: max(0, 5 - len(required))])
    return [page_id for page_id in ranked if page_id in best] + [page_id for page_id in ranked if page_id not in best]


def add_support(ranked, question, doc_id, evidence):
    if PAGE_SCOPE.search(question):
        return ranked
    headings, samples = evidence
    required = set()
    references = referenced_sections(question)
    if 2 <= len(references) <= 5:
        for reference in references:
            candidates = headings.get(doc_id, {}).get(reference, ())
            page_id = next((page_id for page_id in ranked if page_id in candidates), None)
            if page_id is not None:
                required.add(page_id)
    if len(required) < 5 and PEOPLE_COUNT.search(question):
        candidates = samples.get(doc_id, ())
        page_id = next((page_id for page_id in ranked if page_id in candidates), None)
        if page_id is not None:
            required.add(page_id)
    return keep_in_top_five(ranked, required)
