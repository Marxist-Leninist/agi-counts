# 100M Counts chat

[Open the SG demo](https://zqx.lat/rattle-attention-lab/counts-100m-chat.html) · [Checkpoint and provenance](https://huggingface.co/ScAGI/agi-counts/tree/0e20cdd039fd94139733766a82db28264a488eea/checkpoints/rattle-chat-100m-20261220) · [Native decoder, tests and proofs](../decoder/long512/)

The browser sends the latest message, a seed and an output length from 8 to 512 tokens. The initial selection is 96. Earlier messages remain in the transcript. Sending the latest message alone preserves sampling because the decoder takes the latest user signature and the last two tokens of the fixed assistant header. It also prevents long prior replies from exhausting the input budget. The model can drift off topic.

The main display stops at the first recognised role marker. The raw transcript below it preserves all decoded text, including markers, and the expandable section shows sampled IDs by reply. The rate covers all raw IDs from submitting the form until the reply and transcript are updated. It includes network and queue time. Reset clears the local conversation and IDs.

The private SG endpoint requires sign-in. Unsigned requests redirect to SG. The owner check receives no prompt body. The API accepts a maximum JSON request size of 12,000 bytes within a 12 KiB proxy limit. The HTML contains no credentials. SHA-256 of the deployed HTML is fcdc5813120365ddc999e4367feec653be9924e7cfaa086547b26075ae512c24.

## Evidence

The current [short and long decoder test](../decoder/long512/paired.json) compared 13 requests and matched all 3,273 IDs. Native throughput went from 73.3 to 889.4 tokens per second across the whole set. A separate [short comparison](../decoder/block128/comparison.json) isolates the effects of the lookup and compiler options.

The optional opening distribution comes from the original trained counts. It applies at assistant start when prompt-specific support is below four. On 192 held-out openings, top-1 rose from 10 to 32 and first-token loss fell from 6.597 to 6.070 bits/token in the earlier [opening test](../decoder/benchmark-receipt.json). This measures only the opening token. There is no external language model or reranker.

Run `node ui-test.cjs counts-100m-chat.html` here for synthetic interface checks. The [SG checks](../decoder/block128/sg-checks.json) cover local inference and the public sign-in redirects separately.
