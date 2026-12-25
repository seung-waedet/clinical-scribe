"""Regression: the word check runs from several threads (scribe.verify, the evals, the web server).
A shared snowball stemmer raced: wrong stems, and the ACI D2N117 IndexError of 24 Dec."""

import threading

import snowballstemmer

from services.scribe import text

WORDS = [f"{w}{s}" for w in ("running", "hospitalisation", "breathing", "tablets", "generalised", "coughing")
         for s in ("", "ly", "ness", "ing", "ed")]  # fmt: skip


def test_stemming_from_many_threads_gives_the_single_thread_answer():
    reference = snowballstemmer.stemmer("english")
    expected = {w: reference.stemWord(w) for w in WORDS}
    problems: list[str] = []

    def work(k: int) -> None:
        try:
            for i in range(3000):
                if i % 50 == 0:
                    text._stem.cache_clear()  # force real stemming, not cache hits
                w = WORDS[(i * 7 + k) % len(WORDS)]
                if text._stem(w) != expected[w]:
                    problems.append(w)
        except Exception as e:  # noqa: BLE001 - the IndexError is one of the failures under test
            problems.append(type(e).__name__)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert problems == []
