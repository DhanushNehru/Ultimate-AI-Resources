# AI Best Practices & Guidelines

A practical guide for using AI effectively — prompt design patterns, retrieval-augmented generation (RAG) implementations, and production deployment checklists.

> Companion document to the [Ultimate AI Resources](README.md) list. Living document — contributions welcome via pull request.

**Contents**

- [1. Prompt Engineering Patterns](#1-prompt-engineering-patterns)
- [2. RAG Implementation Tips](#2-rag-implementation-tips)
- [3. Production Deployment Checklist](#3-production-deployment-checklist)

---

## 1. Prompt Engineering Patterns

### Core principles

1. **Be specific** — state the task, the audience, the format and the constraints.
2. **Provide context** — paste the relevant data, docs or examples instead of relying on model memory.
3. **Separate instructions from input** — use delimiters (`"""`, XML tags, fenced blocks) so the model never confuses data with instructions.
4. **Constrain the output** — ask for JSON, a table, a word limit, or a fixed schema when the output is parsed downstream.
5. **Version and test every prompt** — treat prompts as code with example inputs and expected outputs.

### Reusable patterns

| Pattern | When to use | Example idea |
|---|---|---|
| **Role / persona** | Domain framing matters | "You are a senior backend engineer reviewing a pull request." |
| **Few-shot examples** | Output style or edge cases are hard to describe | Show 2–3 input → output pairs |
| **Delimited input** | User data is untrusted or large | `<document>...</document>` then the question |
| **Structured output** | Output is parsed by code | "Respond with JSON matching `{ "title": string, "tags": string[] }`" |
| **Decomposition / chaining** | Task is too big for one call | Step 1: outline → Step 2: draft → Step 3: critique |
| **Chain-of-thought** | Multi-step reasoning | "Think step by step, then give the final answer" |
| **Self-critique** | Quality improvement | "Review your answer against the rubric; list issues, then revise" |
| **ReAct / tool use** | Needs fresh data or actions | Let the model call search / code / APIs and reason over results |
| **Grounded answering** | Facts must be verifiable | "Answer only from the context. If it is missing, say you don't know." |
| **Guardrails / refusal rules** | Sensitive domains | Explicit do-not rules and escalation instructions |

### Structured output example

```
You are a support triage assistant.

Classify the ticket below.

Rules:
- Return ONLY valid JSON, no prose.
- category must be one of: billing, technical, account, other.
- confidence must be a number between 0 and 1.

<ticket>
{{ ticket_text }}
</ticket>

Output schema:
{ "category": "", "confidence": 0, "summary": "" }
```

### Prompt anti-patterns

- **Vague instructions** — "Write something good" → say what good means.
- **Conflicting rules** — "Be concise" together with "Explain everything in depth".
- **Stuffing everything** — long prompts with irrelevant context reduce accuracy and raise cost.
- **Trusting model output for facts** — always ground or verify sensitive facts.
- **Skipping examples** when format matters, then fixing with many follow-ups.
- **Editing prompts without regression tests** — keep a small eval set (golden examples) and re-run it.

### Prompt review checklist

- [ ] Task, audience and success criteria are explicit
- [ ] Input data is delimited from instructions
- [ ] Output format is specified (and validated if parsed)
- [ ] Failure / unknown behaviour is defined ("say I don't know")
- [ ] Prompt is versioned and covered by at least a few evaluation cases

---

## 2. RAG Implementation Tips

RAG (retrieval-augmented generation) means: fetch relevant content, put it in the context window, and make the model answer from it.

### Pipeline overview

`ingest → clean → chunk → embed → index → retrieve → rerank → assemble context → generate → cite → evaluate`

### Ingestion & chunking

- **Clean first**: strip boilerplate (nav, footers), normalize whitespace, keep document metadata (title, URL, date, section path).
- **Chunk by structure** (headings, sections, code blocks) before falling back to fixed sizes.
- **Typical sizes**: 300–800 tokens per chunk with 10–20% overlap; tune against your eval set.
- **Keep parent/child chunks**: embed small chunks for matching, return larger parent context to the model.
- **Store metadata with every chunk**: source, section, timestamp — needed for citations and filtering.
- **Re-ingest on change**: hash documents so updates replace stale chunks instead of duplicating them.

### Retrieval & ranking

- **Hybrid search** (keyword BM25 + vector similarity) beats either alone on most corpora.
- **Rerank top-k**: retrieve 20–50 candidates, rerank with a cross-encoder, pass the best 3–8 to the model.
- **Query transformation** for weak queries: rewrite the question, generate multiple queries, expand acronyms.
- **Metadata filters** (tenant, product, date, permissions) applied before vector search — not after.
- **Enforce access control at retrieval time** — never rely on the model to hide documents a user may not see.

### Generation

- Tell the model to answer **only from the retrieved context**, and to **say it doesn't know** when the context lacks the answer.
- Require **inline citations** (chunk IDs or source names) so answers can be verified.
- Put the **question last** so the model attends to it after reading long context.
- Keep context focused: irrelevant chunks dilute attention and increase cost.
- Deduplicate retrieved passages; drop near-duplicates.

### Evaluation & quality

- Build a **golden set** (50–200 real questions with expected answers/sources) and run it on every change.
- Measure **retrieval** separately from **generation**:
  - Retrieval: recall@k, precision@k, mean reciprocal rank.
  - Generation: faithfulness to context, answer relevance, citation accuracy.
- Track **failure buckets**: wrong retrieval, right retrieval / bad answer, unanswerable question handled poorly.
- Log queries with no good answer — they are the fastest source of new content or new docs.

### Common pitfalls

| Pitfall | Fix |
|---|---|
| Chunks too large → washed-out embeddings | Smaller structural chunks + parent context |
| Answers hallucinated despite context | Strong grounding instructions + citations + unknown path |
| Stale or duplicated chunks | Hashing, versioned ingestion, delete-before-insert |
| High latency | Fewer retrieved chunks, smaller reranker, caching |
| Retrieval feels random | Hybrid search + reranking + metadata filters |
| Per-user data leaking into other users' results | Tenant/ACL filters applied inside the vector query |

---

## 3. Production Deployment Checklist

### Model & prompt management

- [ ] Prompts are versioned artifacts (repo or prompt registry) with change review
- [ ] A small eval set runs on every prompt/model change in CI
- [ ] Pinned model versions where stability matters, with an upgrade plan
- [ ] Structured outputs are schema-validated with a safe fallback path

### Reliability

- [ ] Timeouts on every model / retrieval call
- [ ] Retries with exponential backoff + jitter (idempotent requests)
- [ ] Fallback model or graceful degraded reply on provider outage
- [ ] Streaming responses where UX requires it
- [ ] Handles malformed or refused model output without crashing
- [ ] Queue/worker architecture for long jobs instead of blocking requests

### Observability

- [ ] Request logs include prompt version, model, latency, token usage and (redacted) I/O
- [ ] Traces cover the whole pipeline (retrieval, rerank, generation)
- [ ] Metrics: p50/p95 latency, error rate, cost per request, tokens per request
- [ ] Alerts on cost spikes, error spikes and latency regressions
- [ ] User feedback capture (thumbs up/down, edits, escalation)
- [ ] Eval score tracking over releases

### Cost controls

- [ ] Max-token limits per request and total budget caps
- [ ] Caching for repeated queries, embeddings and system prompts
- [ ] Cheaper/smaller model for routing, classification, summarization
- [ ] Batch where real-time is not required
- [ ] Per-user / per-tenant rate limits and usage quotas

### Security & privacy

- [ ] API keys in a secret manager or env vars — never in code
- [ ] PII redaction / minimization before external calls; documented data retention
- [ ] Provider data-usage terms reviewed (training opt-out, DPA)
- [ ] Prompt-injection defenses: treat retrieved/web content as untrusted, restrict tool calls, validate outputs
- [ ] Output sanitization for XSS / markdown / shell / SQL sinks
- [ ] Tenant isolation enforced in retrieval and tools
- [ ] Audit trail of requests and actions for sensitive flows

### Safety & governance

- [ ] Guardrails for allowed topics and required refusals
- [ ] Human review for high-risk or irreversible actions
- [ ] Clear disclosure that users are interacting with AI where applicable
- [ ] Feedback / escalation channel for wrong answers
- [ ] Regulatory requirements reviewed for your region and use case (e.g. GDPR, EU AI Act)

### Release & operations

- [ ] Canary rollout (feature flag) with rollback plan
- [ ] Load test with realistic prompt lengths and concurrency
- [ ] Graceful degradation when the model provider is down
- [ ] Runbook: how to disable a prompt/model, what to check on alerts
- [ ] Post-launch review scheduled (cost, quality, failure buckets)

---

Developed with ❤️ for the [Ultimate AI Resources](README.md) community.

