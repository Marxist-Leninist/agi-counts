# Exact top-1 AGI Counts on CPU, GPU and hybrid

The [interactive breakdown](https://zqx.lat/agi-scratchpad/sft/capacity/#counts-backends) reports a three-way benchmark on one GTX 1660 SUPER host over 448,944 training tokens and 65,520 held-out target positions. CPU won the predeclared latency-weighted index, and was fastest at batch 1 ×32 tokens (11.31 µs vs 149.98 µs hybrid and 190.79 µs GPU). GPU built its own exact index fastest (28.84 ms vs 267.07 ms CPU), and hybrid marginally led at batch 256 ×32 tokens (19.27M tokens/s vs 19.10M GPU and 3.94M CPU). All paths produced the same outputs in the parity test.

This is a resident exact greedy top-1 benchmark, not full probabilities or an end-to-end chat, tokenizer, retrieval or language-quality comparison. Hardware and workload matter. See [the protocol](PROTOCOL.txt), [all metrics](comparative.json), and [C++/CUDA source](exact.cu).
