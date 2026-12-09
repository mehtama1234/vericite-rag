# Transformer Inference and FlashAttention Memory Hierarchy

## GPU Memory Hierarchy: HBM vs On-Chip SRAM

Modern GPU accelerators feature a steep memory hierarchy: large off-chip **High Bandwidth Memory (HBM)** (e.g., 80 GB at 2–3.35 TB/s on H100/A100 GPUs) and tiny, ultra-fast on-chip **SRAM** (roughly 20–50 MB at ~19–33 TB/s). Standard scaled dot-product attention materializes the full $N \times N$ attention score matrix $S = QK^T$ and probability matrix $P = \text{softmax}(S)$ in HBM, incurring $O(N^2)$ HBM reads and writes that bottleneck performance even when tensor cores are underutilized.

## FlashAttention: IO-Aware Tiling and Online Softmax

**FlashAttention** (Dao et al., 2022; FlashAttention-2, 2023) is an exact, IO-aware attention algorithm that avoids materializing the $N \times N$ attention matrix in HBM:

- **Tiling**: Blocks of $Q$, $K$, and $V$ are loaded from HBM into on-chip SRAM, where block-wise matrix multiplication and softmax are fused inside a single CUDA kernel.
- **Online Softmax**: By maintaining running block-wise maximum values ($m$) and normalization denominators ($l$), FlashAttention rescales partial attention outputs incrementally across tiles without needing the entire row in memory at once.
- **Recomputation**: During the backward pass, FlashAttention stores only the output $O$ and log-sum-exp statistics ($L$) in HBM and recomputes attention blocks in SRAM on the fly, cutting activation memory from $O(N^2)$ to $O(N)$ while achieving 2x to 4x wall-clock speedups.

## Prefill vs Decode Phases and GQA

Autoregressive LLM inference consists of two distinct operational regimes:

- **Prefill phase**: Processes all prompt tokens in parallel using dense matrix-matrix multiplications (GEMM), achieving high arithmetic intensity and making prefill **compute-bound**.
- **Decode phase**: Generates one token per forward pass per sequence using matrix-vector operations (GEMV) that must stream the entire model weights and KV cache from HBM for each token, making decode **memory-bandwidth-bound**.

To reduce KV-cache bandwidth and capacity pressure during decode, modern transformers replace Multi-Head Attention (MHA) with **Grouped-Query Attention (GQA)** or **Multi-Query Attention (MQA)**, where multiple query heads share a smaller number of key and value heads, shrinking KV-cache size proportionally (e.g., 8x smaller with 8 query heads per KV group) with minimal quality loss.
