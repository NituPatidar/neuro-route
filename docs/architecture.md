# NeuroRoute architecture

```mermaid
flowchart LR
    A[Query and attachments] --> B[Flask validation]
    B --> C[Rules or hybrid classifier]
    C --> D[YAML routing policy and component registry]
    D --> E[Calculator or document retrieval]
    D --> F[Gemini model tier]
    E --> F
    E --> G[Verification]
    F --> G
    G --> H[Confidence, candidate selection and escalation]
    H -->|Bounded next attempt| D
    H --> I[Response and SQLite trace]
    I --> J[React trace and analytics]
```

The classifier assigns a task category and independent tool requirements. Rules are the default. Hybrid mode reads inert local TF-IDF and logistic regression weights once when the manager initializes. The prediction score refers to the routing category. Answer confidence is an uncalibrated, task-aware verification heuristic.

The router merges configured preferences with resource availability, mandatory tool flags and the complexity threshold. Tools precede generation, and verification follows the candidate. Explicit source requests require an attachment. The strict baseline uses the advanced tier and preserves document access where applicable.

```yaml
routing:
  SIMPLE:
    preferred_pipeline: [fast_llm]
    escalation_pipeline: [advanced_llm]
    fallback_pipeline: [advanced_llm]
    max_escalations: 1
    max_corrective_attempts: 0
    verification_required: false
    verification_strategy: none
```

Use `ROUTING_POLICY_PATH` to supply YAML. Categories may use `none`, `deterministic` or `llm-assisted` strategies. Mandatory verification overrides disabling preferences. Missing files use compatibility defaults. Malformed policy raises a configuration error. The complexity threshold may still prefer the advanced tier on a high-complexity request.

Forecasting and timeout allocation are cooperative. A synchronous local component can consume more time than allocated. Request latency ends before trace persistence. Calculator and retrieved evidence are request-scoped. Local retrieval may send selected excerpts to the external model along with the query, and an LLM-assisted verifier may receive the candidate and evidence. SQLite stores user queries, displayed answers and execution traces.

The response distinguishes `status`, `verification`, `final_error`, `execution_warnings`, `assessment` and `uncertainty`. A pipeline attempt can contain several component invocations. A component retry has a separate invocation ID and a retry index of one. Reused tools reference the original invocation. Execution metadata stores invocation details. An additive nullable SQLite column stores the structured result, including routes that stop before any invocation. Older traces may lack these fields. A known cost subtotal can coexist with incomplete provider cost.

## Adaptive model availability

Adaptive execution tracks availability per provider and model within the application process. The default threshold is two consecutive transient failures. The standard cooldown is 30 seconds and a rate-limit trip uses 60 seconds. After cooldown, one request can probe the model. Success closes the breaker and restores the normal route. A failed probe starts a fresh cooldown.

An open or busy breaker blocks provider dispatch. The escalation policy can select a distinct, available fallback only within the request budget and with the required evidence and verifier path. Mandatory fallback verification must pass before selection. A retry uses bounded exponential backoff with jitter and a fresh time allocation. See the environment example for the cooldown and backoff settings.

When the remaining time cannot cover the minimum provider call and both reserves, the allocator releases the fallback reserve first, including for a primary retry. If the primary provider times out and a retry would consume the reserved fallback window, execution gives the fallback the remaining generation time. The allocator releases the verification reserve only when verification is optional and the call still needs more time. Fixed baseline execution uses no adaptive reserves. Keep the complex primary cap plus the fallback and verification reserves below the request deadline to leave time for classification, tools, and retry backoff. The default 18 + 7 + 5 second profile fills the 30 second deadline and logs a startup warning.

The trace records availability before and after dispatch, cooldown skips and recovery probes, retry delay or refusal, and fallback transitions. Fixed routes bypass breaker state. An undispatched step incurs no provider charge. A dispatched call with missing usage or pricing is unknown, and the response labels any available aggregate as a known subtotal.

Gemini uses Interactions for normal requests. An eligible retry or fallback can switch endpoints after a server error, and model-assisted verification uses Generate Content when that endpoint produced the candidate. The adapter passes a per-attempt timeout in seconds to Interactions and in milliseconds to Generate Content’s SDK options. Structured HTTP status takes precedence over error text. A 503 remains `server_error`, 408 and 504 are deadline failures, and 429 denotes a rate limit or quota error. Pool acquisition timeouts, local SDK configuration failures, and undispatched budget skips leave the breaker count unchanged. Attempt traces record sanitized exception and cause types, status codes, and elapsed time.
