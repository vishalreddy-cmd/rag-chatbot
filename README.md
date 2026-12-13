# Ask Vishal's AI

A RAG chatbot that answers questions about Vishal's experience, live at rag-chatbot-me.streamlit.app.
Built with LangChain, Groq-hosted LLMs, FAISS, sentence-transformers and Streamlit.

## Hybrid retrieval

`rag_pipeline.py` holds the retrieval used by both the app and the evaluation.

1. **Vector search (FAISS, all-MiniLM-L6-v2):** finds chunks that mean the same thing as the question.
2. **Keyword search (BM25):** finds chunks with the exact names, numbers and acronyms in the question.
3. **Reciprocal rank fusion:** merges the two top-10 lists, scoring each chunk by 1 / (60 + rank) in each list.
4. **Cross-encoder reranker (ms-marco-MiniLM-L-6-v2):** reads the question and each candidate together and keeps the best 3.

## RAGAS evaluation

`ragas_eval.py` scores three retrieval modes on the same 121 questions in `data/eval_questions.json`:
`dense` (the original vector-only app), `hybrid` (BM25 + FAISS) and `hybrid_rerank` (what the app now uses).

```bash
pip install -r requirements-eval.txt

# Retrieval metrics: free, no API key, about a minute
python ragas_eval.py

# Adds LLM-judged RAGAS metrics (faithfulness, answer relevancy, LLM context precision and recall).
# Needs GROQ_API_KEY in your environment or groq.env. Try a subset first because Groq's free tier caps daily requests.
python ragas_eval.py --llm --limit 40
python ragas_eval.py --llm
```

Results are written to `results/ragas_summary.md` plus one per-question CSV per mode.

| Metric | What it measures | Needs an LLM |
|---|---|---|
| answer_in_context | Expected answer appears word for word in the retrieved chunks | No |
| hit_rate, mrr | A reference chunk was retrieved, and how high it ranked | No |
| id_context_precision / recall | RAGAS IDBasedContextPrecision / Recall against labeled reference chunks | No |
| faithfulness | The answer's claims are supported by the retrieved chunks | Yes |
| answer_relevancy | The answer addresses the question | Yes |
| llm_context_precision / recall | RAGAS LLM-judged context precision and recall | Yes |

Reference chunks live in `data/eval_reference_chunks.json`, built by `python build_reference_chunks.py`.
Answers that appear word for word are labeled automatically; yes/no questions use the hand-reviewed support
phrases in `data/eval_reference_overrides.json`; 9 questions with no directly supporting line are left out of the ID metrics.
Rerun the builder after editing the knowledge base.
