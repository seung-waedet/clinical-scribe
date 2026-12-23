"""A passage is the unit of evidence. Every flag must quote one, word for word."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    id: str
    source_title: str
    licence: str
    url: str
    section: str
    text: str

    def preview(self, limit: int = 500) -> dict:
        body = self.text if len(self.text) <= limit else self.text[:limit] + " ..."
        return {"passage_id": self.id, "source": self.source_title, "section": self.section, "text": body}


# Split after sentence-ending punctuation followed by a capital, digit or bullet.
_SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z0-9(•\-])")


def split_passages(text: str, max_chars: int = 600, min_chars: int = 80) -> list[str]:
    """Sentence-split, then pack neighbours so each passage reads on its own."""
    sentences = [s.strip() for s in _SENT_SPLIT.split(re.sub(r"\s+", " ", text)) if s.strip()]
    out: list[str] = []
    buf = ""
    for s in sentences:
        if buf and len(buf) + 1 + len(s) > max_chars:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
        if len(buf) >= min_chars and buf.endswith((".", ";", "!", "?")) and len(buf) > max_chars // 2:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out
