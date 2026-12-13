"""Before-and-after RAGAS evaluation of the chatbot's retrieval.

Compares three retrieval modes on the same 121 questions:
  dense          the original app (FAISS vector search only)
  hybrid         BM25 + FAISS fused with reciprocal rank fusion
  hybrid_rerank  hybrid + cross-encoder reranker (what app.py now uses)

Usage
  python ragas_eval.py            retrieval metrics only; free, no API key, about a minute
  python ragas_eval.py --llm      adds LLM-judged RAGAS metrics; needs GROQ_API_KEY
  python ragas_eval.py --llm --limit 40    try the LLM metrics on the first 40 questions

Retrieval metrics (no LLM)
  answer_in_context   share of questions whose expected answer appears word for word
                      in the retrieved chunks (only the questions where that is possible)
  hit_rate            share of questions where at least one reference chunk was retrieved
  mrr                 mean reciprocal rank of the first reference chunk
  id_context_precision / id_context_recall   RAGAS IDBasedContextPrecision / Recall
                      against data/eval_reference_chunks.json

LLM metrics (--llm, judged by a Groq model)
  faithfulness, answer_relevancy, llm_context_precision, llm_context_recall

Results go to results/: ragas_summary.md, plus a per-question CSV for each mode.
"""
import argparse
import asyncio
import csv
import json
import os
import statistics
from pathlib import Path

from dotenv import load_dotenv

from build_reference_chunks import contains_answer, is_yes_no
from rag_pipeline import MODES, TOP_K, build_retriever, build_vectorstore, load_chunks

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
load_dotenv()
load_dotenv("groq.env")

RESULTS = Path("results")
GEN_PROMPT = """You are Vishal's AI assistant. Answer in 2-3 sentences using only the context. Always say "Vishal" not "he".

Context: {context}

Question: {question}

Answer:"""


def load_eval():
    refs = json.load(open("data/eval_reference_chunks.json", encoding="utf-8"))
    doc = open("data/your_document.txt", encoding="utf-8").read()
    for row in refs:
        row["answer_in_doc"] = not is_yes_no(row["expected"]) and contains_answer(doc, row["expected"])
    return refs


def retrieve_all(mode, questions, chunks, vectorstore, reranker, k):
    retriever = build_retriever(mode, chunks, vectorstore, reranker=reranker, k=k)
    out = []
    for row in questions:
        docs = retriever.invoke(row["question"])
        out.append({"ids": [d.metadata["chunk_id"] for d in docs],
                    "texts": [d.page_content for d in docs]})
    return out


def id_metrics(questions, retrieved):
    """RAGAS ID-based context precision and recall (no LLM involved)."""
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    precision_metric, recall_metric = IDBasedContextPrecision(), IDBasedContextRecall()
    precision, recall = [], []
    for row, ret in zip(questions, retrieved):
        if not row["reference_chunk_ids"]:
            precision.append(None)
            recall.append(None)
            continue
        sample = SingleTurnSample(retrieved_context_ids=[str(i) for i in ret["ids"]],
                                  reference_context_ids=[str(i) for i in row["reference_chunk_ids"]])
        precision.append(asyncio.run(precision_metric.single_turn_ascore(sample)))
        recall.append(asyncio.run(recall_metric.single_turn_ascore(sample)))
    return precision, recall


def retrieval_scores(questions, retrieved):
    precision, recall = id_metrics(questions, retrieved)
    rows = []
    for row, ret, p, r in zip(questions, retrieved, precision, recall):
        refs = set(row["reference_chunk_ids"])
        rank = next((n for n, cid in enumerate(ret["ids"], start=1) if cid in refs), None)
        joined = " ".join(ret["texts"])
        rows.append({
            "question": row["question"],
            "expected": row["expected"],
            "retrieved_ids": ret["ids"],
            "reference_ids": row["reference_chunk_ids"],
            "label_method": row["method"],
            "answer_in_context": (int(contains_answer(joined, row["expected"]))
                                  if row["answer_in_doc"] else None),
            "hit": int(rank is not None) if refs else None,
            "reciprocal_rank": (1.0 / rank if rank else 0.0) if refs else None,
            "id_context_precision": p,
            "id_context_recall": r,
        })
    return rows


def generate_answers(mode, questions, retrieved, gen_model):
    """Generate (or reuse cached) answers so the LLM judge scores the same text every run."""
    from langchain_groq import ChatGroq

    cache_path = RESULTS / f"answers_{mode}_{gen_model.replace('/', '_')}.json"
    cache = json.load(open(cache_path, encoding="utf-8")) if cache_path.exists() else {}
    llm = ChatGroq(model=gen_model, temperature=0, max_tokens=300)
    answers = []
    for row, ret in zip(questions, retrieved):
        key = f"{row['question']}||{ret['ids']}"
        if key not in cache:
            prompt = GEN_PROMPT.format(context="\n\n".join(ret["texts"]), question=row["question"])
            cache[key] = llm.invoke(prompt).content.strip()
            json.dump(cache, open(cache_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        answers.append(cache[key])
    return answers


def llm_scores(questions, retrieved, answers, judge_model, embeddings):
    from langchain_groq import ChatGroq
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference,
                               LLMContextRecall, ResponseRelevancy)
    from ragas.run_config import RunConfig

    samples = [SingleTurnSample(user_input=row["question"], retrieved_contexts=ret["texts"],
                                response=answer, reference=row["expected"])
               for row, ret, answer in zip(questions, retrieved, answers)]
    judge = LangchainLLMWrapper(ChatGroq(model=judge_model, temperature=0))
    result = evaluate(
        EvaluationDataset(samples=samples),
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1),
                 LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=judge,
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        run_config=RunConfig(max_workers=2, max_retries=10, max_wait=90, timeout=300),
    )
    df = result.to_pandas()
    rename = {"answer_relevancy": "answer_relevancy",
              "llm_context_precision_with_reference": "llm_context_precision",
              "context_recall": "llm_context_recall", "faithfulness": "faithfulness"}
    return [{new: rec.get(old) for old, new in rename.items()} for rec in df.to_dict("records")]


def mean(values):
    vals = [v for v in values if v is not None and v == v]  # drop None and NaN
    return (round(statistics.mean(vals), 3), len(vals)) if vals else (None, 0)


def write_outputs(per_mode, modes, k, notes):
    RESULTS.mkdir(exist_ok=True)
    metric_names = ["answer_in_context", "hit_rate", "mrr", "id_context_precision",
                    "id_context_recall", "faithfulness", "answer_relevancy",
                    "llm_context_precision", "llm_context_recall"]
    source = {"hit_rate": "hit", "mrr": "reciprocal_rank"}
    table = {}
    for m in metric_names:
        col = source.get(m, m)
        table[m] = {mode: mean([r.get(col) for r in per_mode[mode]]) for mode in modes}

    lines = [f"# RAGAS before and after (top {k} chunks)", "",
             "| Metric | " + " | ".join(modes) + " | n |",
             "|---|" + "---|" * (len(modes) + 1)]
    for m in metric_names:
        cells = [table[m][mode] for mode in modes]
        if all(score is None for score, _ in cells):
            continue
        lines.append(f"| {m} | " + " | ".join("" if s is None else f"{s:.3f}" for s, _ in cells)
                     + f" | {cells[0][1]} |")
    lines += ["", *notes]
    (RESULTS / "ragas_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for mode in modes:
        rows = per_mode[mode]
        with open(RESULTS / f"per_question_{mode}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print("\n".join(lines))


def main(argv=None, embeddings=None, reranker=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--llm", action="store_true", help="add LLM-judged RAGAS metrics (needs GROQ_API_KEY)")
    parser.add_argument("--gen-model", default="openai/gpt-oss-120b")
    parser.add_argument("--judge-model", default="openai/gpt-oss-20b")
    args = parser.parse_args(argv)

    if args.llm and not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("--llm needs GROQ_API_KEY in your environment or groq.env")

    questions = load_eval()[: args.limit]
    chunks = load_chunks()
    if embeddings is None:
        from rag_pipeline import default_embeddings
        embeddings = default_embeddings()
    vectorstore = build_vectorstore(chunks, embeddings)
    if reranker is None and "hybrid_rerank" in args.modes:
        from rag_pipeline import default_reranker
        reranker = default_reranker()

    per_mode = {}
    for mode in args.modes:
        print(f"Retrieving with {mode} ...")
        retrieved = retrieve_all(mode, questions, chunks, vectorstore, reranker, args.k)
        rows = retrieval_scores(questions, retrieved)
        if args.llm:
            print(f"Generating answers and LLM-judging {mode} ...")
            answers = generate_answers(mode, questions, retrieved, args.gen_model)
            for row, answer, scores in zip(rows, answers,
                                           llm_scores(questions, retrieved, answers,
                                                      args.judge_model, embeddings)):
                row["answer"] = answer
                row.update(scores)
        per_mode[mode] = rows

    notes = [f"- {len(questions)} questions, {len(chunks)} chunks, top {args.k} retrieved.",
             "- answer_in_context counts only questions whose expected answer appears word for word in the document (yes/no answers excluded).",
             "- ID metrics skip questions whose reference chunk could not be labeled."]
    if args.llm:
        notes.append(f"- Answers generated by {args.gen_model}; LLM metrics judged by {args.judge_model} via Groq.")
    write_outputs(per_mode, args.modes, args.k, notes)


if __name__ == "__main__":
    main()
