# NeuroRoute — Evidence-Aware Adaptive AI Inference

**Adaptive model routing with evidence checks and bounded recovery.**

NeuroRoute classifies incoming requests, identifies the capabilities and evidence they require, and selects an execution path. It combines model routing with deterministic calculation, document retrieval, candidate verification, and execution traces so users can see which evidence and checks support the result.

![Python](https://img.shields.io/badge/Python-3776AB) ![Flask](https://img.shields.io/badge/Flask-000000) ![React](https://img.shields.io/badge/React-167B9C) ![SQLite](https://img.shields.io/badge/SQLite-003B57) ![Gemini](https://img.shields.io/badge/Gemini-4263EB)

**SpectoV National Hackathon · Artificial Intelligence · SNH-AI-02 · Adaptive AI Inference and Intelligent Model Routing**

[Official challenge](https://snh.hiringspectov.com/tracks/ai/#snh-ai-02) · [Demo guide](DEMO_GUIDE.md) · [Benchmark evidence](reports/final_validation/offline_benchmark/report.md)

![Query & Trace workspace with the composer, attachment control, and recent requests](docs/screenshots/query-workspace.png)

## Why adaptive inference?

A conventional pipeline follows **Query → Model selection → Generation → Response**. Workloads differ in their need for reasoning, tools, and source evidence. A provider can return text even when a candidate is incomplete, numerically wrong, or unsupported. Provider failures introduce another decision because the fallback route may lack capabilities the request requires. An execution trace lets users inspect which tools actually ran.

| Example | What the request needs |
| --- | --- |
| What is the capital of Japan? | A lightweight model can answer a routine factual query. |
| Calculate compound interest on 100,000 at 12% annually, compounded monthly for six months. | Deterministic computation provides a checkable result and working. |
| According to the attached report, when does Project Orion launch? | Retrieval supplies evidence from the uploaded report. |

## Solution and execution strategy

| Stage | What NeuroRoute does |
| --- | --- |
| Classification | Assigns a primary workload and independently detects calculation, retrieval, and verification requirements. Rules are the default. Optional hybrid classification uses trained local weights. |
| Routing | Builds the plan from policy, estimated complexity, available components, and execution budgets. A fixed baseline is available for comparison. |
| Tool execution | Runs mandatory tools and carries their evidence into generation and assessment. Calculator outputs support numerical checks. Retrieved passages support grounding checks. |
| Verification | Assesses the candidate against task-specific checks, including numerical consistency and grounding where required. Records verification status and rejects known defects. |
| Correction | Attempts a bounded revision when an actionable defect and policy permit one. |
| Fallback | Handles eligible operational failures with another route while preserving mandatory evidence and verification. Availability tracking includes a process-local circuit breaker, cooldown, and recovery probe. |
| Selection | Returns an eligible candidate or a structured failure, with provenance, invocation history, latency, reported tokens, and available estimated costs. |

Routing selects a path. Verification assesses the answer produced by that path. Query & Trace displays planned steps alongside actual invocations, retries, escalations, and selected-candidate details. The responsive workspace supports attachments, recent request history, and execution notices. Analytics aggregates observed request and component metrics. Benchmark compares fixed and adaptive execution in offline mode.

## SNH-AI-02 alignment

| Challenge requirement or objective | Implemented in NeuroRoute |
| --- | --- |
| At least three computational components | Two model tiers, calculator, document retrieval, and verifier |
| Complexity estimation and dynamic routing | Rules or optional hybrid classifier, with a capability-aware routing policy |
| Tool and evidence selection | Independent calculator and retrieval requirements, with missing-resource handling |
| Confidence estimation and verification | Task-aware heuristic and candidate assessment with deterministic or model-assisted checks |
| Compute allocation and stopping | Per-request budget, time allocations, and limits on retries and escalation |
| Automatic escalation | Bounded correction and eligible fallback, followed by reassessment |
| Cost and latency tracking | Component timings, reported token usage, known cost subtotals, and incomplete-cost status |
| Comparison with a fixed pipeline | Matched offline evaluation demonstrates differences in mandatory tool use. See the results and limitations below. |

The submission covers text and uploaded documents. The official challenge also discusses deciding whether vision or audio processing is needed. [Official challenge brief](https://snh.hiringspectov.com/tracks/ai/#snh-ai-02)

## Architecture

~~~mermaid
flowchart TD
    Q[Query and optional documents] --> API[Flask API]
    API --> C[Request classification]
    C --> R[Routing policy]
    R --> E[Python execution manager]
    E --> T[Required tools and model selection]
    T --> CALC[Calculator] --> NUM[Numerical evidence]
    T --> RAG[Retrieval pipeline] --> DOC[Retrieved document evidence]
    T --> FAST[Fast LLM] --> GEN[Candidate generation]
    T --> ADV[Advanced LLM] --> GEN
    NUM --> GEN
    DOC --> GEN
    NUM --> AS[Candidate assessment]
    DOC --> AS
    GEN --> AS
    V[Verifier] --> AS
    AS -->|Eligible| S[Candidate selection]
    AS -->|Defect| REC[Bounded correction or eligible fallback]
    GEN -->|Provider failure| REC
    REC -->|Budget and policy allow| E
    REC -->|No eligible recovery| FAIL[Structured failure]
    S --> OUT[Final response and execution trace]
    FAIL --> OUT
    OUT --> DB[SQLite history and metrics]
    OUT --> UI[React workspace]
    DB --> UI
~~~

Tools run before generation when required. Some supported calculator requests can return directly from deterministic evidence. Gemini uses Interactions for normal requests. Eligible recovery after a server error can switch to Generate Content. See the [architecture and availability details](docs/architecture.md).

| Layer | Technology and role |
| --- | --- |
| Backend | Python and Flask REST API for request validation and execution |
| Storage | SQLite for requests, execution traces, analytics, and benchmark results |
| Models | Gemini via `google-genai`. Fast tier defaults to `gemini-3.5-flash-lite`. Advanced tier defaults to `gemini-4-hydrogen`. |
| Classification and routing | Rules, optional TF-IDF and scikit-learn logistic regression, YAML routing policy |
| Calculation | Restricted Python expression and formula evaluation |
| Retrieval | Document extraction with PDF support via pypdf, Sentence Transformers embeddings with TF-IDF fallback, and FAISS similarity search |
| Verification | Deterministic evidence checks and model-assisted verification where required |
| Frontend | React, Vite, Tailwind CSS, and Recharts |
| Testing and evaluation | Pytest, Node test runner, Chromium integration checks, and offline fixture comparisons |

## Demonstration

| Scenario | What to show |
| --- | --- |
| Capital of Japan | The offline fixture answers Tokyo and shows the fast model invocation. |
| Compound interest | The calculator records interest of 6,152.02 and final amount of 106,152.02, with the formula and verification details. |
| Project Orion | Upload the guide’s sample report and inspect the retrieved evidence for the 18 May launch. |
| Complex architecture comparison | Try the healthcare platform prompt below to inspect route selection. The recorded offline architecture case uses a university document prompt. |
| Provider failure | The offline recovery prompt simulates an advanced-tier timeout. Inspect the recorded fallback outcome and verification. |
| Missing mandatory input | Ask to summarize the attached report without uploading one. The offline demo records a structured HTTP 502. |

> Compare microservices and monolithic architecture for a healthcare management platform. Analyze scalability, data consistency, security, operational complexity, and fault tolerance. Recommend the most suitable architecture for a small startup expecting rapid growth, and justify your recommendation with specific trade-offs.

[Full walkthrough and expected outcomes](DEMO_GUIDE.md) · [Recorded fixture run](reports/final_validation/OFFLINE_DEMO_RESULTS.json)

## Evaluation and testing

| Evidence | Recorded result |
| --- | --- |
| Backend validation | 292 tests passed in the documented benchmarked release. |
| Frontend validation | 12 offline Chromium scenarios passed. Query & Trace, Analytics, and Benchmark were checked at 390, 768, 1280, and 1440 px. Production build succeeded. |
| Matched offline benchmark | 180 frozen queries × four variants yielded 720 completed executions and 180 matched completed pairs per comparison against the baseline. |
| Routing macro-F1 | 1.000 for all four variants on the frozen labels. This measures classification agreement across categories. |
| Mandatory tool recall | Rules, hybrid, and full adaptive variants used the required tool in 75/75 labeled cases. The advanced-only baseline used it in 40/75 cases and omits the calculator by design. |
| Controlled correction | In the syllogism fixture, the fixed route rejected the scripted wrong answer and the adaptive route corrected it in one escalation. |

The benchmark uses scripted model responses. Tool recall measures invocation of labeled capabilities. Completion means the fixture produced an eligible outcome. Local timing measures orchestration, and benchmark provider cost is unavailable. [Saved benchmark results](reports/final_validation/offline_benchmark/results.json) · [Browser validation](reports/final_validation/FRONTEND_REDESIGN_RESULTS.json)

### Recorded live Gemini observations

A historical request completed via Flash-Lite fallback after Hydrogen errors and passed model-assisted verification. Later review identified unsupported claims in that answer. In a separate guarded session, two Hydrogen HTTP 503s opened the breaker. The application withheld the Flash-Lite draft when the local guard blocked mandatory verification. Live cooldown recovery remained unobserved.

## Application Screenshots

The three supplied captures are in [docs/screenshots](docs/screenshots/). [Query & Trace](docs/screenshots/query-workspace.png) is shown at the top of this page.

### Analytics

![Analytics dashboard showing recorded workspace metrics and component usage](docs/screenshots/analytics-dashboard.png)

### Benchmark

![Benchmark workspace before a run](docs/screenshots/benchmark-comparison.png)

The supplied Benchmark capture shows the workspace before a run. Start the offline demo and select **Run benchmark** for a populated comparison.

## Setup

Use Python, Node.js, and npm. The recorded Windows validation used Python **3.14.4**, Node.js **26.5.1**, and npm **12.2.3**. Run these PowerShell commands from the repository root.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
~~~

### Run with Gemini

Create `.env` from `.env.example` if needed. Set `GEMINI_API_KEY` locally with an authorized key and confirm access to both configured models. Set a local `SECRET_KEY`. Start Flask and Vite in separate terminals from the project root.

~~~powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Edit .env before starting Flask.
.\.venv\Scripts\python.exe -m backend.app
~~~

~~~powershell
npm.cmd --prefix frontend run dev
~~~

Open `http://localhost:5173`. Vite proxies `/api` to `http://127.0.0.1:5000`. If you change Flask’s `PORT`, set `NEUROROUTE_BACKEND_URL` before starting Vite.

The normal app defaults to `sqlite:///neuroroute.db`, which resolves to `neuroroute.db` at the repository root regardless of the working directory. Set `DATABASE_URL` to select another SQLite file, such as `sqlite:///neuroroute-rehearsal.db`. Flask initializes the schema at startup. Retrieval builds an in-memory FAISS index from supplied documents and can send selected excerpts to Gemini. [Configuration template](.env.example)

`GEMINI_FAST_MODEL` and `GEMINI_ADVANCED_MODEL` configure the model tiers. Historical live observations cover Flash-Lite generation and fallback and Hydrogen failures. Offline demonstrations may display configured model names while using scripted responses.

### Run the offline demo

Stop the provider-backed server before reusing port 5000. Start the fixture-backed API and use the same Vite command.

~~~powershell
.\.venv\Scripts\python.exe scripts/demo_offline.py --serve
~~~

Each launch creates a temporary `demo.db` and starts with empty history. `--serve` starts the browser API, while running without it executes the terminal walkthrough. `--port` changes the offline API port only. These entry points supply their own database configuration and expose no database-selection flag. They use scripted responses and local TF-IDF/FAISS retrieval with zero Gemini calls. [Demo guide](DEMO_GUIDE.md)

### Reproduce evaluation

~~~powershell
.\.venv\Scripts\python.exe scripts/demo_offline.py
.\.venv\Scripts\python.exe scripts/run_benchmark.py --limit 0 --repeats 1 --seed 42 --output reports/offline_benchmark
.\.venv\Scripts\python.exe -m pytest backend/tests -q
node --test frontend/answer-markdown.test.js
npm.cmd --prefix frontend run build
~~~

The CLI benchmark uses [frozen fixtures](datasets/sample_queries.json), scripted responses, and in-memory SQLite. It writes `results.json`, `results.csv`, and `report.md` under `reports/offline_benchmark/`. The accepted submission snapshot lives under `reports/final_validation/`. A fresh clone starts with empty application history and builds retrieval indexes as needed. [Benchmark methodology](docs/benchmark_methodology.md)

## API and repository structure

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | Backend status |
| `POST /api/query` | Submit a query with optional attachments |
| `GET /api/requests`, `GET /api/requests/{id}` | List requests or read a saved trace |
| `DELETE /api/requests/{id}` | Delete a request |
| `DELETE /api/requests/{id}/attachments/{index}` | Remove a saved attachment while retaining the answer and trace |
| `GET /api/analytics` | Aggregate recorded usage and outcomes |
| `POST /api/benchmark/run`, `GET /api/benchmark/results` | Run a bounded offline comparison and read stored results |

~~~text
README.md
DEMO_GUIDE.md
.env.example
requirements.txt
backend/                   app.py, config.py, API, orchestration, components, tests
frontend/                  src/, vite.config.js, package-lock.json, answer-markdown.test.js
datasets/                  sample_queries.json, routing_families.json, dataset documentation
models/                    trained routing weights
scripts/                   demo_offline.py, run_benchmark.py, training and validation tools
experiments/               baseline, router, and comparison scripts
docs/                      architecture.md, benchmark_methodology.md, screenshots/
                           PROJECT_DESIGN.md, INITIAL_PROJECT_PROPOSAL.md
reports/final_validation/  Accepted offline validation and benchmark evidence
~~~

## Limitations and next measurements

Live model access depends on the Gemini project and provider availability. Verification uses task-dependent checks and heuristic confidence. Live answer accuracy, matched latency, and complete provider cost comparisons remain unmeasured. Token counts reflect usage reported by the provider. Cost estimates use available usage and configured prices. A known subtotal may cover only part of a request, with unknown provider charges reported separately. The browser benchmark is disabled for the default live provider.

[Original design and development plan](docs/PROJECT_DESIGN.md) · [Initial proposal summary](docs/INITIAL_PROJECT_PROPOSAL.md)

## License and acknowledgements

No project license has been selected. Dependencies retain their upstream licenses. The repository includes NeuroRoute’s synthetic fixtures and trained routing artifact. External research datasets and optional embedding weights are obtained separately. [Dataset provenance](datasets/README.md)
