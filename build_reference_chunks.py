"""Label which chunk(s) answer each eval question, for RAGAS ID-based context metrics.

Run once (python build_reference_chunks.py) and review data/eval_reference_chunks.json.
Labels are automatic, so spot-check the ones marked "token_cover" or "ambiguous".

  verbatim   the expected answer appears word for word in exactly one chunk
  ambiguous  it appears in several chunks; the one sharing most words with the question is kept
  token_cover the answer is a summary across facts; the fewest chunks covering most of
             its words are kept (greedy set cover)
  reviewed   a yes or no answer; reference chunks come from the hand-reviewed support
             phrases in data/eval_reference_overrides.json
  unlabeled  fewer than half the answer's words are in the document; left out of ID metrics
"""
import json
import re
from rag_pipeline import load_chunks, tokenize

STOP = set("""a an and the of in on at to for with by from as is are was were be been it its
this that these those or than then into over per his her their he she they vishal vishals s
what which who where when why how does did do has have had overall""".split())


def content_tokens(text):
    return [t for t in tokenize(text) if t not in STOP]


def contains_answer(text, expected):
    """Whole-word match, so "Yes" does not match "eyes" and "7+" does not match "17+"."""
    return re.search(r"(?<!\w)" + re.escape(expected.lower().strip()) + r"(?!\w)", text.lower()) is not None


def is_yes_no(expected):
    return expected.lower().strip().rstrip(".") in {"yes", "no"}


def label(question, expected, chunks, overrides):
    texts = [c.page_content.lower() for c in chunks]
    q_tokens = set(content_tokens(question))
    if question in overrides:
        phrases = [p.lower() for p in overrides[question]]
        ids = [i for i, t in enumerate(texts) if any(p in t for p in phrases)]
        if phrases and not ids:
            raise ValueError(f"No chunk contains the support phrases for: {question}")
        return ids, ("reviewed" if ids else "unlabeled"), (1.0 if ids else 0.0)
    if is_yes_no(expected):
        return [], "unlabeled", 0.0
    hits = [i for i, t in enumerate(texts) if contains_answer(t, expected)]
    if len(hits) == 1:
        return hits, "verbatim", 1.0
    if hits:
        overlap = {i: len(q_tokens & set(tokenize(texts[i]))) for i in hits}
        best = max(overlap.values())
        return [i for i in hits if overlap[i] == best], "ambiguous", 1.0

    need = set(content_tokens(expected))
    if not need:
        return [], "unlabeled", 0.0
    chunk_tokens = [set(tokenize(t)) for t in texts]
    picked, covered = [], set()
    while True:
        gains = [(len((need - covered) & ct), i) for i, ct in enumerate(chunk_tokens) if i not in picked]
        gain, best = max(gains)
        if gain < 2 and not (gain == 1 and len(need) <= 3):
            break
        picked.append(best)
        covered |= need & chunk_tokens[best]
        if len(covered) / len(need) >= 0.9:
            break
    coverage = len(covered) / len(need)
    if coverage < 0.5:
        return [], "unlabeled", round(coverage, 2)
    return sorted(picked), "token_cover", round(coverage, 2)


def main():
    chunks = load_chunks()
    qa = json.load(open("data/eval_questions.json", encoding="utf-8"))
    overrides = json.load(open("data/eval_reference_overrides.json", encoding="utf-8"))
    out = []
    for item in qa:
        ids, method, coverage = label(item["question"], item["expected"], chunks, overrides)
        out.append({"question": item["question"], "expected": item["expected"],
                    "reference_chunk_ids": ids, "method": method, "answer_coverage": coverage})
    json.dump(out, open("data/eval_reference_chunks.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    counts = {}
    for row in out:
        counts[row["method"]] = counts.get(row["method"], 0) + 1
    print(f"Labeled {len(out)} questions over {len(chunks)} chunks: {counts}")


if __name__ == "__main__":
    main()
