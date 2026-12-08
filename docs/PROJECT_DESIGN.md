> This document records NeuroRoute's original project design and development plan. The [main README](../README.md) documents the current implementation.

# NeuroRoute — Self-Optimizing AI Inference Architecture

> **Hackathon Track:** Artificial Intelligence  
> **Problem ID:** SNH-AI-02  
> **Project Type:** Adaptive AI Orchestration / Model Routing / Inference Optimization  
> **Primary Objective:** Build a functional AI inference system that dynamically determines how each user request should be processed, executes the selected computational pathway, evaluates the result, and optimizes the balance between answer quality, latency, and cost.

---

# 1. Project Overview

## 1.1 Problem Statement

Traditional AI applications generally follow a fixed execution architecture:

`User Input → Single Model → Response`

This approach is inefficient because different requests require different computational resources.

Examples:

- A simple factual question does not need an expensive reasoning model.
- A mathematical problem should use a calculation tool instead of relying entirely on an LLM.
- A document-based question requires document retrieval and contextual generation.
- A complex question may require a stronger model, multiple tools, or independent verification.
- An uncertain answer may require escalation to a more capable execution pathway.

**NeuroRoute solves this problem by dynamically designing and executing an appropriate computational pathway for every incoming request.**

The system must decide:

1. Which model or computational component should be used?
2. Is document retrieval necessary?
3. Is an external tool required?
4. Should an additional model verify the answer?
5. How much computational budget should be allocated?
6. Is the generated answer sufficiently reliable?
7. Should the system escalate, retry, or terminate execution?

The system must demonstrate measurable improvements compared with a fixed execution pipeline.

## 1.2 Project Goal

Build a working adaptive inference engine with the following capabilities:

- Query complexity estimation.
- Dynamic model and tool routing.
- Multiple execution components.
- Retrieval-augmented generation.
- Tool invocation.
- Confidence and reliability evaluation.
- Automatic escalation.
- Cost tracking.
- Latency tracking.
- Fixed-pipeline baseline comparison.
- Performance evaluation.

The priority is a reliable end-to-end system, not a complicated multi-agent framework.

## 1.3 Target Users

- Developers building AI applications.
- Businesses operating multiple AI models.
- Organizations trying to reduce inference costs.
- Applications handling simple and complex queries through a common interface.

---

# 2. Official Problem Requirements

The implementation must address the requirements in the official SNH-AI-02 statement.

| Requirement | Implementation |
|---|---|
| At least three computational components/models | Integrate multiple callable models and tools |
| Dynamic routing | Select execution paths based on request requirements |
| Confidence estimation | Evaluate answer reliability using measurable signals |
| Cost tracking | Record estimated API/model execution cost |
| Latency tracking | Measure execution time |
| Automatic escalation | Switch to a stronger pathway when appropriate |
| Measurable improvement | Compare against a fixed-pipeline baseline |

Official problem statement:

https://snh.hiringspectov.com/tracks/ai/#snh-ai-02

Official hackathon rules:

https://snh.hiringspectov.com/rules/

Do not treat a collection of hardcoded `if-else` statements as a complete routing system. Rules can form the initial routing policy, but the implementation must use actual query characteristics, execution requirements, resource constraints, and observed performance.

---

# 3. Proposed Solution

Build an adaptive AI orchestration platform.

Working product name: **NeuroRoute**

The application accepts a user query and dynamically selects an execution graph.

### Example 1: Simple question

Input:

"What is supervised learning?"

Execution:

1. Analyze query.
2. Identify it as a simple knowledge request.
3. Select a lightweight language model.
4. Generate an answer.
5. Evaluate answer reliability.
6. Return the response.
7. Record latency and cost.

### Example 2: Mathematical question

Input:

"Calculate compound interest on ₹50,000 at 8% for 3 years."

Execution:

1. Identify a calculation requirement.
2. Select the Python calculation tool.
3. Execute the formula.
4. Use an LLM if natural-language explanation is needed.
5. Validate the numerical result.
6. Return the answer.

### Example 3: Document-based question

Input:

"What is the revenue mentioned in the uploaded financial report?"

Execution:

1. Detect document dependency.
2. Retrieve relevant document chunks.
3. Send retrieved context to an LLM.
4. Generate a source-supported answer.
5. Verify that the response is grounded in the retrieved evidence.
6. Return the answer with references.

### Example 4: Complex reasoning question

Input:

"Compare the limitations of these two research papers and explain which methodology is more suitable."

Execution:

1. Estimate query complexity.
2. Identify multi-document retrieval requirements.
3. Retrieve relevant information.
4. Select a capable reasoning model.
5. Generate the comparison.
6. Verify whether the response addresses all requested criteria.
7. Escalate if the verification fails.
8. Return the answer and record resource consumption.

These are examples of execution behavior, not fixed responses that should be hardcoded.

---

# 4. System Architecture

## 4.1 High-Level Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Input Validation]
    B --> C[Complexity Estimator]
    C --> D[Requirement Detector]
    D --> E[Dynamic Routing Engine]
    E --> F{Select Execution Graph}

    F --> G[Fast LLM]
    F --> H[Advanced LLM]
    F --> I[Retrieval Pipeline]
    F --> J[Python Tools]

    G --> K[Execution Manager]
    H --> K
    I --> K
    J --> K

    K --> L[Answer Evaluator]
    L --> M{Confidence Sufficient?}

    M -->|Yes| N[Final Response]
    M -->|No| O[Escalation / Verification]
    O --> K

    N --> P[Cost and Latency Logger]
    P --> Q[Analytics Dashboard]
```

## 4.2 Important Architectural Principle

Do not implement the system as a single large Python function.

Separate the application into independent modules.

Each module should have a defined input, output, and responsibility.

## 4.3 Core Components

### Component 1: Input Processing

Responsibilities:

- Accept text queries.
- Validate request format.
- Handle optional document attachments.
- Assign a unique request ID.
- Normalize input.
- Pass structured input to the complexity estimator.

Expected output:

```json
{
  "request_id": "generated-uuid",
  "query": "Explain supervised learning",
  "attachments": [],
  "timestamp": "ISO-8601 timestamp"
}
```

Generate identifiers dynamically. Do not use static request IDs.

### Component 2: Complexity Estimator

Determine the nature and estimated complexity of an incoming request.

Suggested initial categories:

- SIMPLE
- CALCULATION
- DOCUMENT_RETRIEVAL
- COMPLEX_REASONING
- VERIFICATION_REQUIRED

Use a lightweight classifier or a combination of rule-based features and a small classification model.

Possible features:

- Query length.
- Number of questions.
- Mathematical expressions.
- Presence of document references.
- Keywords indicating comparison or reasoning.
- Estimated number of reasoning steps.
- Attachment availability.

The initial classifier may use rules, but the architecture must allow a trained classifier to replace it.

Do not assume that longer questions are always harder.

Expected output:

```json
{
  "query_type": "DOCUMENT_RETRIEVAL",
  "complexity_score": 0.74,
  "requires_retrieval": true,
  "requires_calculation": false,
  "requires_verification": true
}
```

All values must be generated from the actual request.

### Component 3: Dynamic Routing Engine

This is the central component of NeuroRoute.

Responsibilities:

- Read the complexity estimate.
- Read task requirements.
- Inspect available components.
- Consider execution cost and latency.
- Select an appropriate execution graph.
- Apply resource limits.
- Return a routing decision.

The routing engine should support:

1. Direct model execution.
2. Retrieval plus model execution.
3. Tool execution.
4. Stronger model escalation.
5. Verification pathways.

Suggested routing configuration:

```yaml
routing:
  simple:
    preferred_component: fast_llm
    max_escalations: 1

  calculation:
    preferred_component: calculator
    verification_required: true

  document_retrieval:
    preferred_component: rag_pipeline
    verification_required: true

  complex_reasoning:
    preferred_component: advanced_llm
    verification_required: true
```

This configuration is only a starting policy.

The actual selected component must depend on the incoming query and current component availability.

Do not hardcode model names or API credentials in application logic.

### Component 4: Computational Components

The system must integrate at least three genuinely callable computational components/models.

Recommended implementation:

| Component | Purpose |
|---|---|
| Fast LLM | Simple queries |
| Advanced LLM | Complex reasoning and escalation |
| RAG pipeline | Document retrieval and grounded answering |
| Python tool executor | Calculations and deterministic operations |
| Verification component | Answer quality and evidence checks |

The initial implementation should prioritize the first four.

Use provider adapters so that the model provider can be changed without rewriting the routing engine.

Suggested abstraction:

```python
class ModelProvider:
    def generate(self, prompt, **kwargs):
        raise NotImplementedError

    def estimate_cost(self, usage):
        raise NotImplementedError
```

Implement separate adapters for the selected providers.

Do not pretend that a Python calculator and an LLM are identical types of components. Each component must expose its capabilities and execution metadata.

### Component 5: Execution Manager

Responsibilities:

- Execute the selected graph.
- Invoke components in the correct order.
- Pass outputs between components.
- Handle timeouts.
- Catch provider failures.
- Record intermediate execution metadata.
- Enforce maximum retries and escalation limits.

Every execution should produce a structured record.

Example:

```json
{
  "request_id": "generated-uuid",
  "execution_path": [
    "retrieval",
    "fast_llm",
    "verification"
  ],
  "status": "completed",
  "retry_count": 0
}
```

### Component 6: Confidence and Answer Evaluator

Estimate the reliability of generated answers.

Do not simply accept a model's self-reported confidence.

Use measurable signals appropriate to the task.

Possible signals:

- Retrieval relevance.
- Evidence coverage.
- Agreement between independent verification and answer.
- Mathematical validation.
- Output completeness.
- Structured validation results.
- Calibrated classifier confidence, if available.

For document questions, a response should be checked against retrieved evidence.

For mathematical questions, validate the actual computation.

For simple factual questions, use a lightweight evaluation strategy and acknowledge that correctness cannot always be established without an external reference.

Store both:

- Confidence score.
- Explanation of confidence calculation.

Do not represent an uncalibrated heuristic as a statistically calibrated probability.

Example:

```json
{
  "confidence_score": 0.82,
  "confidence_method": "retrieval_support_and_verification",
  "verification_status": "passed",
  "should_escalate": false
}
```

The score must be calculated by the evaluation module, not copied from a static example.

### Component 7: Automatic Escalation

If the answer fails reliability checks:

1. Identify the failure reason.
2. Select a more capable execution pathway.
3. Re-execute within the configured budget.
4. Re-evaluate the new answer.
5. Stop when reliability requirements are met or resources are exhausted.

Use configurable maximum retries.

Prevent infinite escalation loops.

If all pathways fail, return an explicit uncertainty message rather than fabricating a successful result.

### Component 8: Cost and Latency Tracking

Measure every component separately and the complete request.

Required metrics:

- Total execution latency.
- Per-component latency.
- Model provider.
- Model name.
- Input tokens.
- Output tokens.
- Estimated cost.
- Number of escalations.
- Number of retries.
- Final execution status.

Use actual provider token-usage metadata whenever available.

For tools that do not use tokens, record their execution time and resource information separately.

For cost calculations, maintain a configurable pricing table with a last-updated date.

Do not invent token usage or use arbitrary costs.

If actual usage is unavailable, label cost as estimated or unavailable.

### Component 9: Benchmark and Evaluation

Compare NeuroRoute with a fixed-pipeline baseline.

Baseline:

Every query is sent through the same configured capable model and standard processing pipeline.

Adaptive system:

Every query is sent through the routing engine.

Use the same evaluation questions for both systems.

Measure:

- Answer accuracy.
- Task completion rate.
- Average latency.
- Median latency.
- P95 latency.
- Average estimated cost.
- Escalation rate.
- Verification failure rate.

A successful optimization should maintain acceptable answer quality while improving resource utilization.

Do not claim that the adaptive system is better merely because it is faster. Compare accuracy and cost together.

---

# 5. Dataset Strategy

## 5.1 Primary Public Dataset: LLMRouterBench

Repository:

https://github.com/ynulihao/LLMRouterBench

Dataset documentation:

https://github.com/ynulihao/LLMRouterBench/blob/main/README.md

Compatibility rating: **9/10 for routing research and performance-cost evaluation.**

This is the recommended primary resource.

The benchmark includes:

- More than 400,000 instances.
- 21+ datasets.
- 33 model configurations.
- Pre-collected model performance information.
- Cost and latency information.
- Performance-only and performance-cost routing settings.

It is directly relevant to model-routing research.

Important limitation:

The benchmark's pre-collected results are not a substitute for evaluating the actual model APIs integrated into this application.

Use the dataset to understand and evaluate routing strategies. Measure the actual integrated components independently.

### Data usage instructions

Do not download and process the entire benchmark unless necessary.

Start with a small subset.

Recommended:

- 500–2,000 benchmark records for initial experiments.
- 150–200 queries for the application-level evaluation set.
- At least 30–50 queries per major query category, where practical.

Choose records from multiple task types.

Suggested categories:

- Knowledge.
- Mathematics.
- Reasoning.
- Code or structured tool tasks.
- Document or retrieval-related tasks, if supported by the selected source data.

Inspect the actual available fields before implementing the loader.

Do not assume all benchmark records have identical schemas.

### Licensing instructions

Inspect the repository license and individual upstream dataset terms before redistributing or bundling records.

Do not commit large raw benchmark archives to the project repository.

Keep downloaded datasets outside Git and document their provenance.

## 5.2 Additional Dataset: RouterBench

Use this only if a verified, accessible copy of the relevant benchmark is available.

Search/repository reference:

https://github.com/RouteLLM/RouteLLM

Compatibility rating: **7/10 as an additional routing research resource.**

RouteLLM provides routing research and evaluation implementations.

It can help understand preference-based model routing, but it is not a direct replacement for the broader multi-component execution architecture required by NeuroRoute.

Do not spend significant time combining multiple benchmark frameworks.

## 5.3 Custom Evaluation Queries

A small application-level benchmark is still required.

Create 150–200 queries.

Suggested distribution:

| Category | Approximate queries |
|---|---:|
| Simple factual | 40 |
| Calculation | 35 |
| Document retrieval | 40 |
| Complex reasoning | 45 |
| Uncertain or verification-required | 20 |
| Total | 180 |

For each query, store:

- Query ID.
- Query text.
- Expected category.
- Expected capability.
- Expected answer or evaluation criteria.
- Expected execution constraints.
- Evaluation notes.

Generate some queries programmatically, but manually verify the final evaluation set.

The dataset must not contain hardcoded application responses.

Expected answers are for evaluation only.

## 5.4 Dataset Preparation Time

Estimated:

- Dataset download and inspection: 30–60 minutes.
- Subset preparation: 30–60 minutes.
- Evaluation query generation: 1–2 hours.
- Manual verification: 1–2 hours.

Total target: approximately 3–6 hours.

---

# 6. Technology Stack

Use the following stack unless an actual dependency or compatibility issue requires a change.

| Layer | Technology |
|---|---|
| Frontend | React |
| Styling | Tailwind CSS |
| Backend | Python + Flask |
| API communication | REST |
| Query classification | Scikit-learn or lightweight rules |
| Embeddings | Sentence Transformers |
| Vector retrieval | FAISS |
| LLM provider | Gemini API or configurable provider |
| Tools | Python functions |
| Data handling | Pandas |
| Database | SQLite |
| Charts | Recharts |
| Testing | Pytest |
| Configuration | Environment variables |

Do not introduce additional frameworks without a concrete requirement.

Avoid unnecessary agent frameworks and distributed services.

---

# 7. Proposed Project Structure

Create a modular structure similar to:

```text
neuroroute/
│
├── backend/
│   ├── app.py
│   ├── config.py
│   │
│   ├── api/
│   │   ├── routes.py
│   │   ├── query_routes.py
│   │   └── analytics_routes.py
│   │
│   ├── core/
│   │   ├── classifier.py
│   │   ├── router.py
│   │   ├── execution_manager.py
│   │   ├── confidence.py
│   │   ├── escalation.py
│   │   └── budget_manager.py
│   │
│   ├── providers/
│   │   ├── base.py
│   │   ├── gemini_provider.py
│   │   └── provider_factory.py
│   │
│   ├── components/
│   │   ├── fast_llm.py
│   │   ├── advanced_llm.py
│   │   ├── calculator.py
│   │   ├── rag_pipeline.py
│   │   └── verifier.py
│   │
│   ├── services/
│   │   ├── cost_tracker.py
│   │   ├── latency_tracker.py
│   │   ├── benchmark_service.py
│   │   └── analytics_service.py
│   │
│   ├── database/
│   │   ├── db.py
│   │   ├── models.py
│   │   └── repositories.py
│   │
│   ├── utils/
│   │   ├── logging_config.py
│   │   └── validators.py
│   │
│   └── tests/
│       ├── test_classifier.py
│       ├── test_router.py
│       ├── test_execution.py
│       ├── test_confidence.py
│       └── test_metrics.py
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── hooks/
│   │   └── App.jsx
│   └── package.json
│
├── datasets/
│   ├── README.md
│   ├── sample_queries.json
│   └── .gitkeep
│
├── experiments/
│   ├── evaluate_baseline.py
│   ├── evaluate_router.py
│   └── compare_results.py
│
├── scripts/
│   ├── prepare_dataset.py
│   └── run_benchmark.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

The coding agent may adjust the structure when necessary, but must preserve modular separation.

---

# 8. Database Design

Use SQLite for the initial implementation.

### Table: requests

| Field | Type |
|---|---|
| id | UUID / TEXT |
| query | TEXT |
| query_type | TEXT |
| complexity_score | REAL |
| created_at | DATETIME |
| status | TEXT |

### Table: executions

| Field | Type |
|---|---|
| id | UUID / TEXT |
| request_id | TEXT |
| component_name | TEXT |
| execution_order | INTEGER |
| latency_ms | REAL |
| input_tokens | INTEGER |
| output_tokens | INTEGER |
| estimated_cost | REAL |
| status | TEXT |
| error_message | TEXT |

### Table: responses

| Field | Type |
|---|---|
| id | UUID / TEXT |
| request_id | TEXT |
| final_answer | TEXT |
| confidence_score | REAL |
| verification_status | TEXT |
| escalation_count | INTEGER |
| total_latency_ms | REAL |
| total_cost | REAL |

### Table: benchmark_results

Store:

- Benchmark ID.
- System type (baseline/adaptive).
- Query ID.
- Expected answer.
- Actual answer.
- Correctness result.
- Latency.
- Cost.
- Execution path.

Use database migrations or a consistent schema initialization mechanism.

Do not create tables dynamically for each request.

---

# 9. API Design

Implement REST APIs.

### POST /api/query

Accept a user query.

Request:

```json
{
  "query": "Calculate compound interest",
  "attachments": []
}
```

Response:

```json
{
  "request_id": "generated-id",
  "answer": "Generated answer",
  "route": ["calculator", "fast_llm"],
  "confidence": 0.92,
  "verification": "passed",
  "latency_ms": 420,
  "estimated_cost": 0.001
}
```

The response is illustrative. Generate every field from actual execution results.

### GET /api/requests

Return previous requests.

### GET /api/requests/{request_id}

Return the complete execution trace.

### GET /api/analytics

Return:

- Request count.
- Average latency.
- Average cost.
- Model usage.
- Escalation frequency.
- Success rate.

### POST /api/benchmark/run

Execute the evaluation benchmark.

This endpoint should be protected from accidental public execution or excessive resource usage.

### GET /api/benchmark/results

Return baseline and adaptive comparison metrics.

---

# 10. Frontend Requirements

The frontend should be functional and minimal.

Required pages:

### 10.1 Main Query Interface

- Query input.
- Optional document upload.
- Submit button.
- Answer display.
- Selected execution path.
- Confidence and verification status.

### 10.2 Execution Details

Display:

- Selected components.
- Execution order.
- Individual latency.
- Escalation history.
- Verification outcome.

### 10.3 Analytics Dashboard

Display:

- Average latency.
- Average estimated cost.
- Model/component usage.
- Escalation rate.
- Total requests.
- Fixed versus adaptive comparison.

### 10.4 Benchmark Page

Show:

- Baseline performance.
- Adaptive performance.
- Accuracy comparison.
- Cost comparison.
- Latency comparison.

Do not fabricate chart values. Charts must use actual backend results.

Avoid spending excessive time on visual styling.

---

# 11. Development Workflow

Implement in this order.

## Phase 1 — Project Foundation

1. Create the repository.
2. Initialize Flask.
3. Initialize React.
4. Configure environment variables.
5. Create SQLite database.
6. Implement health endpoint.
7. Verify frontend/backend communication.

Acceptance criteria:

- Backend starts.
- Frontend starts.
- Database initializes.
- Health check works.

## Phase 2 — Computational Components

1. Implement provider abstraction.
2. Integrate a lightweight model.
3. Integrate a stronger model.
4. Implement calculator tool.
5. Implement document retrieval.
6. Verify that every component can run independently.

Acceptance criteria:

- At least three genuinely functional computational components/models.
- Actual outputs are returned.
- Provider failures are handled.
- No fake response generators.

## Phase 3 — Classification and Routing

1. Implement input classification.
2. Extract task requirements.
3. Build routing policies.
4. Implement execution graph representation.
5. Implement execution manager.
6. Connect selected components.

Acceptance criteria:

- Different query types select different execution paths.
- Routing decisions are recorded.
- Missing components are handled gracefully.

## Phase 4 — Confidence and Escalation

1. Implement verification signals.
2. Implement confidence calculation.
3. Add configurable thresholds.
4. Implement escalation.
5. Add retry limits.
6. Test failure cases.

Acceptance criteria:

- Low-reliability answers can trigger escalation.
- Escalation is bounded.
- Failed execution is reported honestly.

## Phase 5 — Performance Tracking

1. Record latency.
2. Capture token usage.
3. Calculate estimated cost.
4. Store execution history.
5. Implement analytics.
6. Build baseline comparison.

Acceptance criteria:

- Actual metrics are persisted.
- Baseline and adaptive systems use the same evaluation queries.
- Cost and accuracy are reported separately.

## Phase 6 — Frontend and Integration

1. Build query interface.
2. Connect query API.
3. Display execution path.
4. Display confidence and verification.
5. Build analytics.
6. Build benchmark comparison.
7. Test complete application.

## Phase 7 — Final Validation

Test:

- Simple query.
- Calculation query.
- Document query.
- Complex reasoning query.
- Empty input.
- Invalid input.
- API timeout.
- Provider rate limit.
- Retrieval failure.
- Escalation.
- Maximum retry limit.
- Database failure.
- Missing API key.

---

# 12. Evaluation Metrics

At minimum, implement:

| Metric | Purpose |
|---|---|
| Accuracy / task success | Measure answer quality |
| Average latency | Measure response time |
| Median latency | Reduce sensitivity to outliers |
| P95 latency | Measure slow-tail performance |
| Average cost | Measure resource consumption |
| Escalation rate | Measure fallback frequency |
| Verification pass rate | Measure answer validation |
| Failure rate | Measure reliability |

Compare:

**Fixed Pipeline vs Adaptive NeuroRoute**

Use the same test cases and evaluation criteria.

For accuracy, use reference answers for objective tasks and carefully defined evaluation criteria for subjective tasks.

Where LLM-as-judge evaluation is used, identify it explicitly as model-based evaluation rather than ground truth.

Report actual results, including cases where adaptive routing performs worse.

---

# 13. Strict Development Rules for the AI Coding Agent

These rules are mandatory.

## Rule 1: No Hardcoding

- Never hardcode API keys.
- Never hardcode generated answers.
- Never hardcode request IDs.
- Never hardcode analytics values.
- Never hardcode benchmark results.
- Never hardcode fixed costs into request-processing code.
- Never return fake execution traces.

Use configuration files and environment variables.

## Rule 2: Real Functional Components

Every component shown as available in the application must actually work.

Do not create buttons that do nothing.

Do not show a model as selected unless it was actually invoked.

Do not simulate API success.

## Rule 3: Modular Architecture

Keep separate modules for:

- Classification.
- Routing.
- Execution.
- Providers.
- Retrieval.
- Verification.
- Cost tracking.
- Database operations.

Avoid giant files containing the entire application.

## Rule 4: Error Handling

Handle:

- API failures.
- Timeouts.
- Rate limits.
- Missing credentials.
- Invalid queries.
- Missing documents.
- Retrieval failures.
- Database errors.

Return understandable error messages.

## Rule 5: Security

- Store credentials in `.env`.
- Provide `.env.example`.
- Never commit real API keys.
- Validate uploaded file types.
- Restrict file size.
- Never execute arbitrary user-supplied Python code.
- Apply API request limits where practical.

## Rule 6: Resource Management

- Use only necessary model calls.
- Avoid unnecessary repeated LLM requests.
- Cache safe, reusable results where appropriate.
- Limit retries.
- Set maximum execution budgets.
- Keep dataset subsets small.

## Rule 7: Testing

Every core module must have tests.

Do not claim the project is complete merely because the frontend loads.

## Rule 8: Explainability

The routing engine must expose why it selected an execution pathway.

Example:

"Document retrieval was selected because the query references an uploaded document and requires source-grounded information."

This explanation must be generated from actual routing metadata.

## Rule 9: No Unnecessary Complexity

Do not introduce:

- Kubernetes.
- Microservices.
- Distributed task queues.
- Complex multi-agent frameworks.
- Multiple vector databases.
- Unnecessary cloud infrastructure.

Build a reliable modular monolith first.

## Rule 10: Agent Must Work Incrementally

Do not generate the entire project in one unverified operation.

Follow the development phases.

After every phase:

1. Run the application.
2. Run tests.
3. Inspect errors.
4. Fix issues.
5. Confirm acceptance criteria.
6. Continue.

Do not silently skip failed steps.

---

# 14. Environment Configuration

Create `.env.example`:

```env
FLASK_ENV=development
SECRET_KEY=replace_with_random_secret

DATABASE_URL=sqlite:///neuroroute.db

GEMINI_API_KEY=
GEMINI_FAST_MODEL=
GEMINI_ADVANCED_MODEL=

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

MAX_RETRIES=1
MAX_EXECUTION_TIME_SECONDS=30
```

Use the actual supported model IDs after checking the provider API.

Never assume an outdated or unavailable model ID.

Keep the model names configurable.

---

# 15. Final Deliverables

The finished repository must contain:

1. Working React frontend.
2. Working Flask backend.
3. Functional query classifier.
4. Dynamic routing engine.
5. At least three functional computational components/models.
6. Execution manager.
7. Confidence evaluator.
8. Automatic escalation.
9. Cost and latency tracking.
10. SQLite persistence.
11. Benchmark evaluation scripts.
12. Fixed versus adaptive comparison.
13. Automated tests.
14. `.env.example`.
15. Dataset documentation.
16. Complete installation instructions.
17. Working application demonstration.

---

# 16. Definition of Done

The project is considered complete only when all of the following work:

- A simple query selects an appropriate lightweight pathway.
- A calculation query invokes a computational tool.
- A document question invokes retrieval.
- A complex query can select a more capable execution pathway.
- The execution path is visible and inspectable.
- Low-reliability results can trigger escalation.
- Execution costs and latency are recorded.
- Request history is persisted.
- Baseline and adaptive performance can be compared.
- The application handles common failures.
- The project can be installed using documented instructions.

**Final instruction:** Prioritize a working, measurable, technically correct adaptive inference engine. Do not optimize for the number of features. Optimize for correct routing, reliable execution, measurable resource efficiency, and complete delivery.
