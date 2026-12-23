"""Build the guideline corpus from the WHO AWaRe antibiotic book (2022), primary-care chapters.

Source: https://iris.who.int/handle/10665/365237 (CC BY-NC-SA 3.0 IGO).
Output: services/checker/sources/who_aware.jsonl, one passage per line with its PDF page.

The PDF's fonts drop the fi/fl/ff ligature glyphs on extraction ("Denition", "rst").
repair_ligatures() restores them by trying each ligature at each position and keeping the
first candidate that is a known word. Deterministic; tested in tests/test_who_corpus.py.

Usage: uv run python -m scripts.build_who_corpus [path/to/book.pdf]
"""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx

from services.checker.guidelines import CORPUS_PATH, LICENCE, SOURCE_TITLE, SOURCE_URL
from services.checker.passages import split_passages

PDF_URL = "https://iris.who.int/server/api/core/bitstreams/61517f8b-3a34-413c-ae36-67a059ebe485/content"
CACHE = Path(__file__).resolve().parent.parent / ".cache" / "who_aware_book.pdf"
FDA_DIR = Path(__file__).resolve().parent.parent / "services" / "checker" / "sources" / "fda"

# Primary health care chapters 4-23 (bronchitis to lower UTI).
FIRST_CHAPTER, LAST_CHAPTER = 4, 23
LIGATURES = ("fi", "fl", "ff", "ffi", "ffl")
_HEADER = re.compile(r"^(\d{1,2})\. ([A-Z][^\n]{3,90})$", re.M)
_TOKEN = re.compile(r"[A-Za-z]+")


def build_vocab(extra_texts: list[str]) -> set[str]:
    vocab = {w.strip().lower() for w in Path("/usr/share/dict/words").read_text().split()}
    counts = Counter(w.lower() for t in extra_texts for w in _TOKEN.findall(t))
    vocab.update(w for w, c in counts.items() if c >= 2)
    return vocab


def repair_word(word: str, vocab: set[str]) -> str:
    low = word.lower()
    if low in vocab or len(word) < 2:
        return word
    for i in range(len(low) + 1):
        for lig in LIGATURES:
            cand = low[:i] + lig + low[i:]
            if cand in vocab:
                return word[:i] + lig + word[i:]
    return word


def repair_ligatures(text: str, vocab: set[str]) -> str:
    return _TOKEN.sub(lambda m: repair_word(m.group(0), vocab), text)


def page_text(pdf: Path, page: int) -> str:
    out = subprocess.run(
        ["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return out.stdout


def main() -> None:
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else CACHE
    if not pdf.exists():
        pdf.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", PDF_URL, headers={"User-Agent": "clinical-scribe/0.1"},
                          follow_redirects=True, timeout=120) as r:  # fmt: skip
            r.raise_for_status()
            pdf.write_bytes(r.read())
    n_pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(
        ["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout).group(1))  # fmt: skip
    pages = {p: page_text(pdf, p) for p in range(1, n_pages + 1)}
    fda_texts = [f.read_text() for f in FDA_DIR.glob("*.json")]
    vocab = build_vocab(fda_texts)

    passages = []
    for p, raw in pages.items():
        m = _HEADER.search(raw)
        if not m or not FIRST_CHAPTER <= int(m.group(1)) <= LAST_CHAPTER:
            continue
        chapter = f"{m.group(1)}. {m.group(2).strip()}"
        body = raw.replace(m.group(0), " ").replace("PRIMARY HEALTH CARE", " ")
        body = re.sub(r"The WHO AWaRe \(Access, Watch, Reserve\) antibiotic book", " ", body)
        body = repair_ligatures(body.replace("\f", " "), vocab)
        for i, chunk in enumerate(split_passages(body)):
            if len(chunk) < 60 or re.fullmatch(r"[\d\s.]+", chunk):
                continue
            passages.append({
                "id": f"who-aware:p{p}:{i}", "page": p, "chapter": chapter, "text": chunk,
            })  # fmt: skip

    # A long chapter title wraps onto two lines on some pages; use the longest form seen.
    full: dict[str, str] = {}
    for r in passages:
        num = r["chapter"].split(".")[0]
        if len(r["chapter"]) > len(full.get(num, "")):
            full[num] = r["chapter"]
    for r in passages:
        r["chapter"] = full[r["chapter"].split(".")[0]]

    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CORPUS_PATH.open("w") as f:
        for row in passages:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    chapters = Counter(r["chapter"] for r in passages)
    print(f"{len(passages)} passages from {len(chapters)} chapters -> {CORPUS_PATH}")
    for c, n in sorted(chapters.items(), key=lambda kv: int(kv[0].split(".")[0])):
        print(f"  {n:4d}  {c}")
    print(f"source: {SOURCE_TITLE} | {SOURCE_URL} | {LICENCE}")


if __name__ == "__main__":
    main()
