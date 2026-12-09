# OWASP Top 10 for Large Language Model Applications

## Purpose

The OWASP Top 10 for LLM Applications catalogues the most critical security vulnerabilities observed in production generative AI systems, agentic workflows, and retrieval-augmented generation (RAG) pipelines.

## LLM01: Prompt Injection

Prompt injection occurs when untrusted input alters the intended behavior of a language model. Direct prompt injection happens when a user crafts adversarial instructions directly in the chat input. Indirect prompt injection occurs when an LLM ingests external content—such as web pages, emails, PDFs, or retrieved RAG chunks—containing hidden instructions that hijack tool calls or exfiltrate sensitive context. Mitigations include strict privilege separation, deterministic schema validation on tool arguments, human-in-the-loop approval for state-changing actions, and treating retrieved data strictly as untrusted context.

## LLM02: Sensitive Information Disclosure

LLMs can inadvertently reveal confidential data, personally identifiable information (PII), proprietary algorithms, or credentials present in training corpora, fine-tuning datasets, or system context windows. Controls include pre-ingestion PII scrubbing, tenant-scoped retrieval filters, output DLP scanning, and minimizing sensitive secrets in prompt templates.

## LLM03: Supply Chain Vulnerabilities

LLM supply chains extend beyond traditional package dependencies to include pre-trained base weights, LoRA adapters, third-party datasets, vector index plugins, and model-hosting APIs. Compromised checkpoints serialized with unsafe formats like Python pickle can execute arbitrary code upon loading. Teams should prefer `safetensors`, verify cryptographic digests (SHA-256) of model artifacts, and maintain an AI Bill of Materials (AI-BOM).

## LLM04: Data and Model Poisoning

Data poisoning manipulates pre-training, fine-tuning, or embedding corpora to introduce backdoors, biased outputs, or degraded accuracy. In RAG deployments, attackers can inject poisoned documents into shared knowledge bases so that targeted queries retrieve malicious instructions. Mitigations include signed document provenance, anomaly detection on ingestion pipelines, and quarantined evaluation before promoting new index snapshots.

## LLM05: Improper Output Handling

Improper output handling arises when downstream systems blindly trust LLM-generated text without validation or encoding, leading to Cross-Site Scripting (XSS), Server-Side Request Forgery (SSRF), SQL injection, or remote code execution. Treat model output with the same zero-trust posture as untrusted user input: apply parameterized queries, strict HTML escaping, and JSON schema enforcement.

## LLM06: Excessive Agency

Excessive agency grants an LLM-based agent overly broad tool permissions, excessive functionality, or unchecked autonomy to perform irreversible actions. Mitigations follow the principle of least privilege: narrow tool scopes to read-only where possible, require explicit confirmation for destructive operations, and enforce server-side authorization checks independent of the LLM.

## LLM07: System Prompt Leakage

System prompt leakage exposes hidden instructions, internal tool schemas, or business rules embedded in the system prompt. Security boundaries must never rely on the secrecy of the system prompt; authentication, authorization, and rate limits must be enforced in deterministic application code outside the model.

## LLM08: Vector and Embedding Weaknesses

In RAG systems, weak access control on vector databases can allow cross-tenant data leakage when embeddings from multiple users share an unfiltered index. Additionally, embedding inversion attacks can partially reconstruct sensitive source text from stored dense vectors, and adversarial corpus entries can be crafted to dominate cosine similarity rankings. Enforcing metadata-level authorization filters before retrieval and encrypting vectors at rest mitigate these risks.

## LLM09: Misinformation and Hallucination

Misinformation occurs when models fabricate plausible but false claims, fake citations, or nonexistent software packages (package hallucination). Mitigations include retrieval-augmented grounding, automated claim-to-span citation verification, calibrated abstention when evidence is insufficient, and domain-specific evaluation gates.

## LLM10: Unbounded Consumption

Unbounded consumption allows attackers to trigger denial of service or financial exhaustion ("denial of wallet") via long-context flooding, recursive agent loops, or high-concurrency inference bursts. Defenses include strict per-tenant token budgets, input length caps, request timeouts, rate limiting, and circuit breakers.
