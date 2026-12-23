"""Guideline passages (WHO AWaRe antibiotic book, primary care chapters) with BM25 search."""

import json
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from services.checker.passages import Passage
from services.scribe.text import content_tokens

CORPUS_PATH = Path(__file__).parent / "sources" / "who_aware.jsonl"
SOURCE_TITLE = "WHO AWaRe (Access, Watch, Reserve) antibiotic book, 2022"
SOURCE_URL = "https://iris.who.int/handle/10665/365237"
LICENCE = "CC BY-NC-SA 3.0 IGO (World Health Organization)"


@lru_cache(maxsize=1)
def _corpus() -> tuple[list[Passage], BM25Okapi]:
    passages = []
    for line in CORPUS_PATH.read_text().splitlines():
        row = json.loads(line)
        passages.append(
            Passage(
                id=row["id"],
                source_title=f"{SOURCE_TITLE}, {row['chapter']}, PDF page {row['page']}",
                licence=LICENCE,
                url=f"{SOURCE_URL}",
                section=row["chapter"],
                text=row["text"],
            )
        )
    index = BM25Okapi([content_tokens(p.section + " " + p.text) for p in passages])
    return passages, index


def search(query: str, k: int = 4) -> list[Passage]:
    passages, index = _corpus()
    tokens = content_tokens(query)
    if not tokens:
        return []
    scores = index.get_scores(tokens)
    ranked = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    return [passages[i] for i in ranked[:k] if scores[i] > 0]


def by_id(passage_id: str) -> Passage | None:
    passages, _ = _corpus()
    return next((p for p in passages if p.id == passage_id), None)
