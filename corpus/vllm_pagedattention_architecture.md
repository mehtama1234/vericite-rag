# vLLM and PagedAttention Serving Architecture

## The KV-Cache Memory Bottleneck

During autoregressive LLM decoding, the attention mechanism caches Key and Value tensors (the KV cache) for all prior tokens in a sequence to avoid recomputing them at every generation step. In traditional serving engines, KV cache memory is pre-allocated as a single contiguous tensor sized to the model's maximum sequence length (e.g., 4096 or 32768 tokens). Because actual output lengths are unknown in advance, contiguous pre-allocation suffers from severe internal fragmentation (reserved slots never used) and external fragmentation (non-contiguous free gaps between active requests), wasting 60% to 80% of available GPU HBM capacity and severely limiting maximum batch size.

## PagedAttention and Virtual Memory Paging

vLLM introduces PagedAttention, an attention kernel inspired by operating system virtual memory and paging. Instead of storing a sequence's KV cache contiguously, PagedAttention partitions each sequence's KV cache into fixed-size KV blocks (each holding keys and values for a fixed number of tokens, typically 16 tokens per block).

Logical KV blocks for a request are mapped to non-contiguous physical GPU memory blocks via a per-sequence **block table**. Physical blocks are allocated dynamically on demand only as new tokens are generated. Consequently, internal fragmentation is bounded strictly to the last partially filled block of each sequence, reducing KV-cache memory waste to under 4% and enabling 2x to 4x higher serving throughput.

## Memory Sharing and Copy-on-Write

Because logical blocks are decoupled from physical blocks through block tables, multiple sequences can safely share identical physical KV blocks. This enables two high-value optimizations:

- **Parallel Sampling and Beam Search**: When generating multiple completions from the same prompt, all candidate branches share the physical prompt KV blocks with reference counts tracked per block. When a branch diverges and appends a new token into a shared block, vLLM performs **copy-on-write (CoW)**—allocating a new physical block, copying the shared prefix tokens, and decrementing the original block's reference count.
- **Automatic Prefix Caching**: Shared system prompts, few-shot examples, or RAG document preambles across independent requests are hashed by block content and reused directly from GPU memory, slashing time-to-first-token (TTFT) on repeated prefixes.

## Continuous Batching and Chunked Prefill

Static batching forces all requests in a batch to wait until the longest sequence finishes before new requests can enter, causing GPU underutilization. vLLM uses **continuous (iteration-level) batching**, where the scheduler inserts new waiting requests and evicts completed sequences at every single decode iteration.

With **chunked prefill**, long input prompts are split into fixed-size token chunks and interleaved with ongoing decode iterations. This prevents long-prompt prefills from stalling inter-token latency (ITL) for concurrent streaming users while keeping GPU tensor cores saturated.
