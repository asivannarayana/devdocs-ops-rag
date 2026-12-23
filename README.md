## Evaluation (`eval.py`)

Benchmarked across 8 mixed queries (4 paraphrased/semantic + 4 exact-token/error-code) over 6 indexed DevOps/Spring Boot logs and runbooks:

| Retrieval Method | Recall@1 | Recall@3 | MRR@3 |
| :--- | :---: | :---: | :---: |
| **Vector only (`pgvector` + Gemini)** | `1.00` | `1.00` | `1.000` |
| **BM25 only (keyword)** | `0.62` | `0.88` | `0.750` |
| **Hybrid (RRF)** | `0.88` | `0.88` | `0.875` |

*Takeaway:* Hybrid (RRF) substantially outperforms BM25-only on Recall@1 (`0.88` vs `0.62`) and MRR@3 (`0.875` vs `0.750`). On this compact 6-document set, Gemini 384-dim dense embeddings alone achieve `1.00` across all metrics, highlighting how vector search handles short technical tokens well at small scale while RRF provides resilience against vocabulary drift as the corpus grows.
