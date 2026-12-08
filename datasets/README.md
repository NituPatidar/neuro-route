# NeuroRoute Datasets & Provenance

## 1. Custom Application Benchmark (`datasets/sample_queries.json`)

Generated and verified via `scripts/prepare_dataset.py`. Contains **180 queries** distributed across the five core NeuroRoute task categories:

| Category | Count | Expected Primary Capability |
|---|---:|---|
| `SIMPLE` | 40 | Fast LLM |
| `CALCULATION` | 35 | Deterministic Calculator (+ optional LLM explanation) |
| `DOCUMENT_RETRIEVAL` | 40 | RAG Pipeline (FAISS + embeddings) + LLM + Verifier |
| `COMPLEX_REASONING` | 45 | Advanced LLM + Verifier |
| `VERIFICATION_REQUIRED` | 20 | Fast/Advanced LLM + Independent Verifier |
| **Total** | **180** | |

Each record includes:
- `query_id`: Unique identifier
- `query_text`: User prompt
- `expected_category`: Expected classifier category
- `expected_capability`: Expected computational capability
- `expected_answer`: Reference answer for evaluation only (never hardcoded into application logic)
- `evaluation_criteria`: Objective numeric targets or required factual keywords
- `expected_constraints`: Execution expectations
- `evaluation_notes`: Notes for evaluators
- `attachments`: Document excerpts (only for `DOCUMENT_RETRIEVAL` queries)

---

## 2. External Research Benchmarks (Not Bundled in Git)

### Primary Public Benchmark: LLMRouterBench
- **Repository:** https://github.com/ynulihao/LLMRouterBench
- **Documentation:** https://github.com/ynulihao/LLMRouterBench/blob/main/README.md
- **Usage:** Download locally outside Git (into `datasets/raw/`, which is gitignored) and extract a 500–2,000 record subset using:
  ```bash
  python scripts/prepare_dataset.py --llmrouterbench-path datasets/raw/<file> --subset-size 1000
  ```
- **Important Note:** Inspect upstream repository and dataset licenses before redistribution. Pre-collected benchmark scores in LLMRouterBench do not replace live evaluation against NeuroRoute's own integrated models and tools.
- Raw downloads and the generated `llmrouterbench_subset.json` stay local. The source package carries the generated NeuroRoute application fixture and the locally authored routing corpus.

### Additional Resource: RouteLLM / RouterBench
- **Repository:** https://github.com/RouteLLM/RouteLLM
- **Usage:** Reference for preference-based routing research; not a substitute for NeuroRoute's multi-component orchestration evaluation.
