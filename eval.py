from app.retrieval import _vector_search, _bm25_search, hybrid_search

TEST_SET = [
    # Paraphrased / semantic (favors Vector)
    {
        "query": "Java app container ran out of memory and crashed inside Kubernetes",
        "expected": {"k8s-oomkilled-troubleshooting.md"},
    },
    {
        "query": "automated deployment failed health check and reverted to the old version",
        "expected": {"aws-ec2-deploy-rollback.log"},
    },
    {
        "query": "reverse proxy cannot reach the local backend API server",
        "expected": {"nginx-502-upstream.log"},
    },
    {
        "query": "database startup order issue causing service to reject connections",
        "expected": {"postgres-pgvector-runbook.md", "spring-boot-deploy.log"},
    },
    # Exact token / error-code (favors BM25)
    {
        "query": "banking-api:v1.4.2",
        "expected": {"aws-ec2-deploy-rollback.log"},
    },
    {
        "query": "MaxRAMPercentage=75.0",
        "expected": {"k8s-oomkilled-troubleshooting.md"},
    },
    {
        "query": "111: Connection refused",
        "expected": {"nginx-502-upstream.log"},
    },
    {
        "query": "DskipTests",
        "expected": {"github-actions-docker-build.log"},
    },
]


def evaluate(name: str, search_fn, k: int = 3) -> None:
    r1_hits = 0
    r3_hits = 0
    mrr_sum = 0.0
    for item in TEST_SET:
        results = search_fn(item["query"], k)
        sources = [r["source"] if isinstance(r, dict) else r.source for r in results]
        found_rank = next((i + 1 for i, s in enumerate(sources) if s in item["expected"]), None)
        if found_rank == 1:
            r1_hits += 1
        if found_rank is not None:
            r3_hits += 1
            mrr_sum += 1.0 / found_rank
    n = len(TEST_SET)
    print(f"{name:15s} | Recall@1: {r1_hits/n:.2f} | Recall@{k}: {r3_hits/n:.2f} | MRR@{k}: {mrr_sum/n:.3f}")


if __name__ == "__main__":
    print(f"Benchmarking {len(TEST_SET)} hard queries (semantic + exact-token) across 6 docs...\n")
    evaluate("Vector only", _vector_search, k=3)
    evaluate("BM25 only", _bm25_search, k=3)
    evaluate("Hybrid (RRF)", hybrid_search, k=3)
