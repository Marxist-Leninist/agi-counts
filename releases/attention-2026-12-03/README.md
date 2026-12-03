# AGI Counts: finite-context prediction, causal retrieval, and exact connections to attention

**Research archive · 3 December 2026**

## Abstract

AGI Counts is a byte-level conditional predictor. Its fixed-table component mixes successively longer suffix-conditioned count distributions; a separate causal retrieval extension can look for repeated contexts in the prefix of the current document. We give a closed form for the fixed-table predictor and verify in Lean that its whole hierarchy can be written as a single normalized attention read. This equivalence is an exact reformulation of a particular computation, not a claim that the predictor is equivalent to an arbitrary Transformer. We give a constructive separation: a global causal attention head distinguishes two histories that every fixed last-eight predictor must identify. On a two-history worst-case total-variation index, the exact reformulation scores 100 and the best fixed last-eight approximation to the global head scores 75.

We also check the learning update. Normalized fixed-prior counting equals a squared-error gradient step in probability coordinates, but ordinary backpropagation updates model parameters and need not give the same output change. An exact toy transfer test identifies when shared weights help and when independent counts avoid interference. Empirically, a matched byte-model comparison favors the released smoothed Counts model over fixed-order and hard-backoff controls; causal retrieval improves it on the evaluated files. A separate one-demonstration test finds reliable copying of demonstrated cases but no convincing generalization to new rules. None of these experiments measures human-level intelligence or establishes a universal ranking of architecture families.

## 1. Models and scope

The alphabet is the 256 byte values. The fixed CNT1-style model stores counts for context lengths 0 through 8. For a history $h$, the order-$d$ key is the final $d$ bytes of $h$. An order stores a total $N_d$, a distinct-continuation count $k_d$, and counts $c_d(b)$ for each byte $b$. The predictor starts with $u(b)=1/256$. At each order with a stored row it applies

$$
a_d=\alpha_d+4k_d,\qquad
p_d(b)=\frac{c_d(b)+a_dp_{d-1}(b)}{N_d+a_d}.
$$

The released base uses $\alpha_0=\alpha_1=256$ and $\alpha_d=1/8$ for orders 2–8. Missing rows are skipped, not assigned zero probability. The resulting distribution has full support because the base probability starts strictly positive and the retained prior weight is positive at each update. This is a variable-order smoothed Markov predictor: it depends on order and exact suffix identity, not merely on overall unigram counts. Its limitation is the *fixed* finite window, not a lack of conditioning.

The retrieval extension is distinct. It finds earlier instances of a recent suffix within the already observed prefix, counts the byte that followed each match, and blends the resulting distribution with the frozen base. It sees neither the future target nor future occurrences. The reference implementation searches match lengths 9–32 and uses effective retrieval weight $0.5n/(n+3)$ for $n$ observed matches. The default then applies the power-temperature transform $p'(b)\propto p(b)^{0.65}$ when the native eight-byte row has total support at most 3; higher-support rows are left unchanged. This default was chosen for the best measured BPB on the fresh same-cohort text comparison in §4.2, not for all tasks. Plain Counts, plain retrieval, naive anti, and gated anti remain comparison modes. The reported fixed-window impossibility result does not extend to this retrieval model, to other Counts variants with longer state, or to hybrids using neural components.

## 2. Closed form and a conversion to attention

For an existing nonempty row, let $w_d=a_d/(N_d+a_d)$ and $m_d(b)=c_d(b)/N_d$. The row is the affine map $p\mapsto w_dp+(1-w_d)m_d$. A skipped row is the identity, represented by $w_d=1$ and any unused value for $m_d$. The full computation is

$$
p(b)=\left(\prod_d w_d\right)u(b)
     +\sum_i (1-w_i)\left(\prod_{j>i}w_j\right)m_i(b).
$$

The proof is an induction over the sequence of affine maps. The virtual prior mass is $\prod_d w_d$ and the mass of the order-$i$ distribution is $(1-w_i)\prod_{j>i}w_j$. For $0\le w_d\le 1$, all these masses are nonnegative. Their sum is exactly one; it telescopes. Thus a uniform prior and up to nine empirical level distributions can be viewed as at most ten virtual value vectors in one normalized weighted read. One can also express an individual row as attention over the matching observations, using one-hot byte values of weight one and a virtual prior item with mass $a_d$.

For any positive flattened masses $\mu_i$, logits $\log\mu_i$ have softmax weights $\mu_i$ because the masses already sum to one. Zero-mass items can be masked. This is an analytic construction with **query-dependent weights supplied by the count tables**. It does not assert that a fixed small dot-product block learns those weights, that the training objectives are equivalent, or that the compiled representation uses less memory. Lean checks the exact rational flattening and normalization; the logarithm/exponential interpretation is ordinary mathematics, not a formal claim about real transcendental functions in this Lean development. On 193 contexts drawn from the native tables, the flattened log-mass attention implementation matched all 49,408 original byte probabilities to a maximum absolute floating-point difference of approximately $2.22\times10^{-16}$.

The reverse direction has a precise criterion. For a chosen suffix projection $s(h)$, a target predictor $F$ admits an exact fixed-suffix table $G$ with $G(s(h))=F(h)$ **if and only if** $F$ is constant on each class of histories with the same suffix. The forward implication follows by substitution; the reverse chooses the common output on each class. This is a representability statement, not a guarantee of small table size or an algorithm for recovering a trained model from samples.

### 2.1 A checked separation

Take histories $[0,\mathrm{pad}^8]$ and $[1,\mathrm{pad}^8]$. They have the same eight-byte suffix, so any fixed last-eight system gives them the same output. A global causal head with uniform scores over all nine allowed positions gives value 1 to token 1 and 0 to other tokens. Its readout is 0 or $1/9$, respectively. A following two-class readout with logit difference $(18h-1)\log 3$ yields probabilities $1/4$ and $3/4$ for label 1. The two distributions differ by $1/2$ in total variation (TV).

For binary predictions parameterized by positive-class probabilities, TV is $|p-q|$. Any common prediction $p$ must have $\max(|p-1/4|,|p-3/4|)\ge 1/4$, and $p=1/2$ attains the bound. More generally, two targets $a\le b$ in one suffix class give an optimal worst-case distance of $(b-a)/2$. If the score on this specific test is $100(1-\text{worst-case TV})$, exact compilation gets 100, and the best fixed last-eight approximation to this global head gets 75. **There is no universal 75% architecture or intelligence rating.** Changing the test, history representation, or global-attention logits changes the comparison.

## 3. What counting does and does not share with backpropagation

For fixed prior mass and shape, let $p=c/N$ be one probability coordinate before a single observation, and let $y$ be its one-hot target coordinate. The new probability is

$$
p'=\frac{c+y}{N+1}=p-\frac{p-y}{N+1}.
$$

In probability coordinates, this is a gradient step on $L(p,y)=\tfrac12(p-y)^2$ with learning rate $1/(N+1)$. The checked finite-difference identity is $L(p+h,y)-L(p,y)=(p-y)h+h^2/2$. This equivalence is loss- and coordinate-specific. It does not say the update uses reverse-mode differentiation, computes derivatives through logits, or works like Adam.

For example, replace the direct probability parameter by a weight with affine readout $p=(1+w)/2$. Starting at $p=1/2$ with observation $y=1$ and numeric rate $1/3$, normalized counts gives $p'=2/3$; the chain-rule weight update gives $p'=13/24$. The resulting half-squared losses are $1/18$ and $121/1152$, respectively. This is **not** evidence that Counts is the better optimizer: adjusting the weight rate by a factor of four exactly matches the probability-coordinate update in this affine example.

The native hierarchy adds another qualification. Its total smoothing mass changes if a new byte increases the number of distinct continuations, and simultaneous updates at shorter levels can change the lower-order prior. If old row totals are $T$, prior mass is $a$, lower-order probability changes from $q$ to $q'$, and the added mass changes by $\delta$, the checked identity is

$$
p' = p+
\frac{y-p+a(q'-q)+\delta(q'-p)}
     {T+1+a+\delta}.
$$

It reduces to the familiar probability-gradient step when the prior and its mass are fixed. The formula applies to an existing row with nonzero denominators; absent and newly created rows require their own handling.

### 3.1 Transfer versus interference

Consider two independent count rows, A and B, and a competing toy neural readout with one weight shared between both contexts. Both begin at $p=1/2$. An observation with label 1 on A updates A to $2/3$ in both systems under matched effective steps. B remains $1/2$ in the independent Counts model, but the shared model changes B to $2/3$.

| True label in held-out B | Independent Counts loss | Shared weight loss | Better |
|---|---:|---:|---|
| 1, agrees with A | $1/8$ | $1/18$ | Shared weight |
| 0, conflicts with A | $1/8$ | $2/9$ | Independent counts |

If a fraction $r$ of B's labels is positive, the mean loss difference (Counts minus shared) is $(12r-7)/72$. Sharing wins exactly when $r>7/12$ in this construction. The proof identifies the mechanism: shared parameters transfer a useful update when contexts agree and propagate interference when they do not. It is not an estimated threshold for the original Counts hierarchy, which can share lower-order statistics, or for a real language model.

## 4. Byte prediction experiments

Bits per byte (BPB) is $-\sum_t\log_2 p_t(x_t)/n$ over $n$ scored bytes. Lower is better. It makes scores comparable among predictors on the **same bytes** without relying on their tokenizers. Results on different splits are reported separately. Model variants are evaluated causally; the target byte is scored before it is admitted to the prefix. Improvements are point measurements on these datasets, not claims about confidence intervals, general chatbot usefulness, or training speed.

### 4.1 Markov controls

The matched comparison scored 65,536 held-out bytes in total: 32 KiB each from WikiText-2 raw and Tiny Shakespeare, with the causal history reset every 2,048 bytes. All arms predicted bytes; the reported aggregate compares the matched scores. The fixed-order and hard-backoff baselines are deliberately simple controls, not a claim to beat all modern compressors or all count-based language models.

| Rank | Predictor | Mean BPB ↓ |
|---:|---|---:|
| 1 | Released Counts + causal retrieval | 2.559723 |
| 2 | Released smoothed Counts | 2.620112 |
| 3 | Best fixed-order baseline | 3.052151 |
| 4 | Hard-backoff baseline | 4.151227 |
| 5 | Fixed-order 8 | 6.242614 |

The useful comparisons are smoothing versus its simpler controls and an otherwise comparable base with versus without retrieval. In this sample, preferring the longest available fixed order did not make a strong model; the smoothed hierarchy blended sparse rows with shorter, better-supported distributions. Retrieval reduced mean BPB by 0.060389 compared with Counts here. Neither comparison establishes a win over a trained Transformer on matched data or compute.

### 4.2 What happened when alternatives were penalized

The anti-count experiments compare ways to downweight candidate continuations while retaining a normalized probability distribution. Several versions were measured; the rows below preserve the paired controls. The gated version selects the longest observed anchor order of at least 3 when the order-8 support is at most 3. It estimates a sibling distribution by subtracting the anchor child's counts from the parent row and smoothing the remaining pool toward the distribution two levels back with mass 16. Its adjustment uses a clipped log anchor-to-sibling ratio (limits $\pm\log 4$), scaled by the product of support factors $N_{\rm child}/(N_{\rm child}+3)$ and $N_{\rm sibling}/(N_{\rm sibling}+16)$, with exponent 0.5. These decisions affect predictions, not the stored count updates. Do not compare their absolute BPB against the previous experiment, which used different evaluation material.

| Arm, first held-out comparison | BPB ↓ |
|---|---:|
| Retrieval + gated anti-count | 2.223263 |
| Retrieval alone | 2.226773 |
| Native + naive anti-count | 2.243909 |
| Native alone | 2.282014 |

The gated retrieval improvement is only 0.003510 BPB on that holdout. A separately checked split included a temperature control:

| Arm, fresh held-out split | BPB ↓ |
|---|---:|
| Retrieval + temperature control | 2.448393 |
| Retrieval + naive anti-count | 2.481983 |
| Retrieval alone | 2.594267 |

A simple temperature adjustment did better than the naive anti mechanism on the fresh split. A change beating an untuned baseline is therefore not evidence that the more elaborate mechanism added a unique benefit. The important next test would lock calibration on separate data and evaluate all arms on multiple disjoint corpora, with per-document results and uncertainty.

## 5. One-demonstration behavior

A separate controlled **non-URL** experiment used 384 cases per tier and compared exact instances, paraphrases, and new instances of a rule. The scores below are forced-choice decisions, not the quality of a generated answer. "Ephemeral tally" means the native count procedure was updated for the demonstration in an isolated context, not that the production checkpoint was retrained.

| Method | Exact examples | Paraphrases | New rule cases |
|---|---:|---:|---:|
| Causal retrieval | 384/384 | 192/384 | 188/384 |
| Ephemeral native tally | 384/384 | 192/384 | 160/384 |
| No demonstration | 192/384 | 192/384 | 192/384 |
| Majority control | 192/384 | 192/384 | 192/384 |

Perfect exact-instance reuse is evidence that the demonstration could be recalled in this setup. It is not evidence of one-shot rule induction: neither learned method exceeded the 192/384 controls on paraphrased or new-rule cases. A task-specific parser used as a reference is not evidence of a learned algorithm. In the rule tier the demonstration could encode either an identity rule or a flip rule, and the held-out query changed the input value. Merely repeating the demonstrated result is not evidence of inferring that operation. These deliberately controlled tiers isolate different abilities instead of treating every forced choice as reasoning.

### 5.1 Compositional reasoning: Counts and a frozen Transformer

The same 768 synthetic non-URL prompts were given to each method: 256 at each depth, constructed from 384 novel-symbol graphs with two answer-label counterfactuals per graph. The prompt required a direct lookup, one intervening link, or two intervening links. Labels and fact order were balanced. None of the tested models was given the rule-aware parser. The rule-aware interpreter is used only to establish the answers (768/768), not ranked as a learned method.

| Method | Direct recall | One intervening link | Two intervening links | Forced A/B index | Open-output exact |
|---|---:|---:|---:|---:|---:|
| Default Counts or stock retrieval (tie) | 256/256 | 128/256 | 128/256 | 66.67 | 0/768 |
| Frozen Qwen3-0.6B | 224/256 | 141/256 | 121/256 | 63.28 | 407/768 |
| Native Counts or constant-A control (tie) | 128/256 | 128/256 | 128/256 | 50.00 | 0/768 native; 384/768 constant |

The index is mean forced-choice accuracy across the three equally weighted depths, scaled to 100. Counts' open outcome is unconstrained top byte; Qwen's is its top token, accepting leading whitespace on the exact A/B token. Those are useful format checks, not identical vocabularies or full generated solutions. Counts' forced-choice lead came from direct recall. On linked cases only, Qwen got 262/512 (51.17%) versus Counts' 256/512 (50.0%). For the paired answer-swap check, Qwen answered both versions correctly on 50/128 and 37/128 linked graphs; Counts answered both versions correctly on none of the linked graphs. Neither gave persuasive evidence of reliable composition. This is not a test of general reasoning ability across tasks.

The exact corrected default applies the 0.65 exponent **after** the retrieval mixture when the native eighth-order row has at most three observations. Raising all positive probabilities to a positive exponent and renormalising preserves their order on a single prompt; it can change probability calibration but cannot itself change greedy top-1. The benchmark code retains that distinction. Qwen3-0.6B was frozen and evaluated from raw prompt completions on a GTX 1660 SUPER; Counts used its native byte scorer on a CPU. Timing across those two execution modes is descriptive, not an apples-to-apples throughput claim.

### 5.2 Rigid symbolic execution is exact within its input grammar

The symbolic comparison is independent of the neural and Counts graph benchmark. It exhaustively enumerates 24 four-symbol permutations, four cyclic shifts and four inputs, for 384 cases per wording, labelled by a structured interpreter for B(A(x)). Changing the second rule to the next shift changes 384/384 labels; reversing rule order changes 192/384.

| Symbolic front end | Canonical: parsed / correct | Paraphrased: parsed / correct |
|---|---:|---:|
| Rigid one-template rule solver | 384/384, 384/384 | 0/384, 0/384 |
| Solver supplied both templates | 384/384, 384/384 | 384/384, 384/384 |

The rigid front end produced no parse on the paraphrased inputs, so its correctness **conditional on a successful parse** is undefined there, not 0%. Every canonical computation succeeded once the rules were represented. Teaching the second template is a manual syntax repair, not learned robustness. A self-repair loop should be tested on phrasings withheld from the rule proposer and must keep old cases passing.

Run `python3 symbolic_transfer.py --out symbolic-transfer.json` for the full finite check. The structured interpreter checks labels; it is not the same as testing whether a model can parse a raw prompt.

## 6. Reproduction, lineage, and limits

This archive separates three things:

1. **Formal results:** the Lean sources in `lean/` specify the rational closed-form calculation, exact conditions for conversion, similarity witness, and update/transfer counterexamples. Read the theorem statements together with their assumptions. The original checks used Lean 4.36, warnings as errors, and theorem axiom output to rule out `sorryAx`. The ordinary Lean environment axioms reported by the checker are not an added mathematical assumption about either architecture.
2. **Public runnable release:** `counts.py`, `train.py`, and `benchmark_markov.py` are clean-room reference software. The distributable byte-count checkpoint is transparently built from a 512 KiB Tiny Shakespeare training prefix. This is **not** the earlier native research snapshot; identical format or method does not imply identical weights, dataset, or BPB. Rebuild the checkpoint from the pinned source or inspect the release checksums before using it. The pinned Tiny Shakespeare source is linked below. Rebuild with `python train.py input.txt checkpoints/tinyshakespeare-512k.cnt1`; the default uses exactly 524,288 input bytes. Evaluate the small independent reproduction with `python benchmark_markov.py input.txt checkpoints/tinyshakespeare-512k.cnt1 --test-bytes 32768`. This compact CLI compares fixed-order add-one Markov and the release modes; it is not the two-corpus study's tuned-baseline harness. On GitHub the checkpoint ships as an ordinary gzip file: decompress it first using `gzip -dk checkpoints/tinyshakespeare-512k.cnt1.gz`. Hugging Face stores the raw CNT1.
3. **Historical results:** `results/` contains aggregate receipts for the recorded experiments. A numerical claim about the native checkpoint is not reproduced merely by running a same-family reference model. Preserve corpus and split boundaries, train records and scoring sequence; compare only runs with the same protocol. Raw evaluation documents and private or unrelated inputs are not part of this archive.

For a fair new benchmark, pin the source revisions and byte rendering, preserve a training/development/test separation, choose all hyperparameters before looking at the test, hash the checkpoint and inputs, and report BPB by corpus. For timing, distinguish reading/tokenizing/packing, fitting, checkpoint I/O, and inference. Counting updates and Transformer optimizer steps have different units. A fast native count kernel alone says nothing about how much generalization is gained per unit wall time. A future same-budget comparison should include held-out language-model loss, long-range recall under controlled suffix collisions, zero-shot transfer, and calibrated uncertainty.

### Reproducing the reasoning controls

The original already-public CNT1 reasoning snapshot is separate from the new Tiny Shakespeare checkpoint. Retrieve the pinned base source `code/counts_retrieval.py` and `checkpoints/counts-original.cnt1` from project commit `f8a22213108a08d719fc92cbce904bb63779196d`. Pass them explicitly: `python reasoning.py --source path/to/counts_retrieval.py --checkpoint path/to/counts-original.cnt1 --output counts-reasoning.json`. The fixtures are generated by the pinned runner, no raw external requests. `qwen_compare.py --help` describes the optional native Hugging Face Transformer comparison, requiring PyTorch, Transformers and the frozen Qwen3-0.6B checkpoint. Its comparison checkpoints are not redistributed here.

### References

- Salesforce, [WikiText dataset card and release files](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).
- Andrej Karpathy, [Tiny Shakespeare input in the original char-rnn repository](https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt).
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017, for the standard scaled dot-product attention and Transformer architecture.
- [Lean](https://lean-lang.org/), the proof assistant used for the included exact finite algebra and counterexamples.
