# AGI Counts: exact CPU/GPU retrieval race

This is a three-round optimisation experiment, not a new model. The task is warm single-request generation of exactly 32 bytes, on the same frozen AGI Counts checkpoint and sampling seeds. All round-paired continuations matched exactly. No on-disk model, device allocation, precision or public service was changed to obtain the speedup.

## Result
1. **Round 1:** the GTX 1660 Super beat the Python anchor at 256 KiB (3.52 vs 5.27 ms) and 512 KiB (3.70 vs 8.67 ms). Python anchor still led on shorter prompts.
2. **Round 2:** CPU vectorisation retook the long-prompt lead, and the small single-block fused CUDA kernel did not consistently improve short-context latency.
3. **Round 3:** pinned, sparse CUDA readback lowered its latency (at 512 KiB, 3.80 to 3.62 ms), but AVX2 remained faster there at 3.19 ms. At 1 KiB, AVX2, SSE2 and Python anchor were too close for a firm single-size winner from this sample.

Final paired results in **milliseconds** (12 requests per size; median; lower is better):

| Context | Stock CPU | Python anchor | CPU SSE2 | CPU AVX2 | CUDA original | CUDA fused | CUDA sparse |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 KiB | 2.630 | 2.238 | 2.250 | 2.307 | 3.232 | 3.142 | 2.995 |
| 16 KiB | 6.925 | 2.580 | 2.356 | 2.349 | 3.289 | 3.732 | 3.089 |
| 64 KiB | 13.688 | 2.999 | 2.500 | 2.425 | 3.270 | 3.269 | 3.158 |
| 256 KiB | 46.100 | 5.238 | 2.818 | 2.647 | 3.560 | 3.496 | 3.338 |
| 512 KiB | 91.498 | 8.792 | 3.748 | 3.194 | 3.800 | 3.774 | 3.616 |

Combined index: 100 times the geometric mean, across the five context sizes, of the fastest measured median at each size divided by that implementation's median. Higher is better; 100 represents a hypothetical implementation using the fastest arm at each size.

1. CPU AVX2 + sparse followers: **99.40**
2. CPU SSE2: **94.91**
3. CUDA + pinned sparse readback: **78.90**
4. CUDA original: **74.48**
5. CUDA small fused: **73.41**
6. Python 9-byte anchor: **67.01**
7. Python stock: **15.93**

## Method and limits
- Same host: AMD Ryzen 5 5600 (one benchmark thread) and NVIDIA GTX 1660 Super; CUDA 12.8, driver 615.71.09. No energy measurement.
- Byte contexts sampled from later portions of public Tiny Shakespeare, seeded and matched across arms. Generation performs all host-side probability work and sampling. GPU times include initial prompt upload, device-side appends and readbacks. CUDA context initialisation, model loading and pre-flight warm-up are excluded for both treatments. Request order is rotated and reversed to reduce ordering bias.
- Each round checked 1,456 retrieval/append parity assertions and 60 full continuations. The continuation digests are identical across all three rounds. The two extra CPU-only GETH receipts used different host conditions and are not used for the paired rank.
- All implementations retrieve the same longest matching suffix of 9–32 earlier bytes, exclude an occurrence with no observed follower, and return exact follower counts. The CUDA and SIMD arms only change the search implementation.
- This is byte-level single-user latency from a small checkpoint on one hardware pair. It does not demonstrate training improvement, GPU batching performance, energy savings, or broader intelligence.

## Reproduce

Use Python 3.12 (stdlib only), CUDA nvcc and a C compiler. For other GPUs substitute their supported architecture for SM75; omit `-mavx2` for non-AVX2 fallback but do not compare that build as AVX2.

```sh
sh fetch_inputs.sh
cc -O3 -shared -fPIC cpu_anchor.c -o libcounts_cpu_anchor.so
cc -O3 -mavx2 -shared -fPIC cpu_anchor_v2.c -o libcounts_cpu_anchor_v2.so
nvcc -arch=sm_75 -O3 --shared -Xcompiler -fPIC retrieval.cu -o retrieval.so
nvcc -arch=sm_75 -O3 --shared -Xcompiler -fPIC retrieval_v2.cu -o retrieval_v2.so
nvcc -arch=sm_75 -O3 --shared -Xcompiler -fPIC retrieval_v3.cu -o retrieval_v3.so
python3 race.py --receipt repro-round1.json
python3 race_final.py --receipt repro-round2.json
python3 race_v3.py --receipt repro-round3.json
python3 cpu_only_v1.py --release . --corpus input.txt --checkpoint model.cnt1
python3 cpu_only_v2.py --release . --corpus input.txt --checkpoint model.cnt1
```

Inputs and checksums are pinned in `fetch_inputs.sh`: the 512 KiB-trained CNT1 checkpoint from the previous AGI Counts release is fetched, not republished. Verify signed-off source and report hashes with `sha256sum -c SHA256SUMS`.
