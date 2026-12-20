# Rattle Counts 100M: chat demo and decoder

[Live SG demo](https://zqx.lat/rattle-attention-lab/counts-100m-chat.html) · [Public checkpoint and provenance](https://huggingface.co/ScAGI/agi-counts/tree/0e20cdd039fd94139733766a82db28264a488eea/checkpoints/rattle-chat-100m-20261220)

The browser source is the exact deployed HTML (JavaScript embedded; SHA-256 12563d85e64c6445d7f1bba9c3c622a7ac0a5fa6eab61fd0c4e71678dad4d5d9). The private API accepts 8–256 output tokens, defaults to 96, and returns exact decoded text and sampled token IDs; the browser displays an exact decoded transcript below the chat. A recognized role marker ends the visible assistant turn but remains unmodified in the separate transcript. The named live endpoint requires SG sign-in. The GitHub version is source only, not a hosted endpoint or credential bundle.

The native Rattle decoder uses positional reads instead of separate seek and read calls. It retries interrupted and short reads. When complete reads all succeed, the lookup issues one read syscall per record instead of two calls; this is not a wall-clock guarantee. On the same 100M checkpoint and 8 fixed prompts of 32 tokens, candidate with optional prior **disabled** matched all 256 sampled IDs and median decode time measured 381.94 → 311.38 ms (18.5% lower) on the benchmark host. This is not a production tail-latency claim.

The optional opening distribution is derived from the original trained counts. It is used only at assistant start when prompt-specific support is below four. On 192 held-out dialogue openings, top-1 improved 10 → 32 and first-token loss 6.597 → 6.070 bits/token. This does not establish chat quality; an informal greeting still produced unrelated text. No external model, canned greeting, or reranker is used.

Live SG loopback verification returned 128 and 256 real sampled IDs, rejected 257, checked that the raw text matches the main reply, and separately confirmed the public unsigned page/API redirect to SG sign-in. The 256-token request took 7.3 seconds for that run. The change keeps the same verified 100M checkpoint.

The signed chat API accepts up to 12 KiB including recent history. Authentication subrequests use the existing private SG check and do not forward the prompt body; unsigned calls redirect. Transport errors and expired sessions now receive distinct UI messages.
