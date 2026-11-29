# AGI Counts Round 9 — Empty-Prompt (Unconditional) Generation

Scott, on the hosted demo, pressed Continue with an empty prompt and got
the classic counting-model word salad ("Tand 2009ving of the Solve than
to flowing classic a fistant: Cu"). This round diagnoses why and fixes
the decoding. The model itself is untouched.

## Diagnosis

Unconditional generation is the base model's weakest regime, for three
stacked reasons:

1. **No anchor.** Generation starts from the order-0/unigram
   distribution; the base model never conditions on more than the last
   8 bytes, so at the start there is no topic, no syntax, no word
   boundary — the first byte is often mid-word.
2. **A fat tail, sampled raw.** The page's default was plain sampling
   at temperature 1.0 from the full 256-byte distribution. The tail is
   full of rare bytes and word fragments, and every drift into the
   weeds becomes the context for the next byte, so errors compound
   ("2009ving", "fistant", "symment").
3. **Nothing pushes back.** No repetition penalty, no loop protection:
   greedy decoding collapses entirely (" the station of the station
   of …", distinct-2 0.06), and even sampling repeats an 8-gram in
   12.5% of runs.

## Method

- 32 samples × 256 bytes from an **empty** prompt per configuration;
  sample *i* uses seed 1000+*i* in every sampling configuration, so
  configurations are comparable seed-by-seed. Greedy is deterministic
  (1 unique output).
- Predictors: `base` = shipped counting model (last ≤8 bytes);
  `v4self` = the full v4 predictor (retrieval + copy + alias) run over
  the model's own generated prefix.
- Decoding pipeline (order fixed): repetition penalty (divisive,
  presence-based, WS4-style) → no-repeat-ngram ban → temperature →
  top-k/top-p truncation → renormalise → sample.
- Metrics (all reported for every configuration):
  - **Word validity** — % of `[A-Za-z]+` tokens present in a wordlist.
    No system dictionary exists on this machine (`/usr/share/dict`
    absent), so the list is dwyl/english-words `words_alpha.txt`
    (370,105 words), vendored in this directory.
  - **Distinct-2** — distinct word bigrams / total word bigrams.
  - **Repeated 8-gram** — % of samples containing any repeated byte
    8-gram.
  - **Mean per-byte log-prob under the base model** — *sanity metric
    only*: it is circular (the base model scoring text sampled from
    itself) and is reported to detect drift into very improbable
    territory, not as a quality target.
- Three tuning rounds: a 13-configuration grid, a 7-configuration
  refinement, and 3 confirmation probes around the winner. Full data:
  `results.json`, `results_refine.json`, `results_probe.json`.

## Results

### Round 1 — grid (base predictor unless noted)

| config | word validity | distinct-2 | samples w/ repeated 8-gram | mean log-prob |
|---|---|---|---|---|
| greedy | 1.000* | 0.060 | 100% | −0.731 |
| raw sampling (page default) | 0.771 | 0.998 | 12.5% | −1.573 |
| temperature 0.85 | 0.838 | 0.995 | 34.4% | −1.371 |
| temperature 0.70 | 0.880 | 0.983 | 62.5% | −1.176 |
| top-p 0.9 | 0.848 | 0.995 | 37.5% | −1.315 |
| top-k 40 | 0.789 | 0.998 | 15.6% | −1.504 |
| rep penalty 1.15 | 0.785 | 0.995 | 25.0% | −1.573 |
| no-repeat-ngram 3 | 0.711 | 1.000 | 0% | −1.757 |
| T0.85 + top-p 0.9 | 0.883 | 0.985 | 59.4% | −1.167 |
| T0.85 + rep + ngram3 | 0.768 | 1.000 | 0% | −1.608 |
| T0.7 + top-p + rep + ngram3 | 0.812 | 1.000 | 0% | −1.434 |
| raw sampling, v4 self-retrieval | 0.789 | 0.992 | 37.5% | −1.563 |
| full combo, v4 self-retrieval | 0.812 | 1.000 | 0% | −1.434 |

*Greedy's validity is 1.0 because it loops a single grammatical phrase
forever — validity alone would crown it; the suite exists precisely to
catch that (distinct-2 0.06, 100% repeated 8-grams).

Findings from round 1:

- Sharpening (temperature, top-p) buys word validity but *causes*
  loops: the more the distribution concentrates, the more the model
  re-enters its own favourite phrases (repeated 8-grams climb to
  ~60%).
- The byte-trigram ban (ngram 3) eliminates all repetition but is too
  blunt: it forbids re-using any 3-byte sequence, including inside
  ordinary words, and validity *drops* to 0.71.
- **Self-retrieval is neutered by the trigram ban — by construction.**
  With no repeated byte trigram anywhere in the output, no 9-byte
  suffix can ever repeat, so the retrieval layer can never fire; the
  "full combo, v4" samples are byte-identical to base. Under raw
  sampling (no ban) self-retrieval does change trajectories but makes
  loops *worse* (37.5% repeated 8-grams) — it retrieves and replays
  its own earlier phrases.

### Round 2 — refinement (gentler bans, around T0.85 + top-p 0.9)

| config | word validity | distinct-2 | repeated 8-gram | mean log-prob |
|---|---|---|---|---|
| ngram 4 | 0.837 | 1.000 | 0% | −1.350 |
| ngram 4 + rep 1.15 | 0.850 | 1.000 | 0% | −1.336 |
| T0.8, ngram 4, rep 1.1 | 0.859 | 1.000 | 0% | −1.323 |
| **ngram 5, rep 1.15** | **0.883** | **1.000** | **0%** | **−1.251** |
| ngram 4, v4 self-retrieval | 0.838 | 1.000 | 0% | −1.353 |
| ngram 4 + rep, v4 self-retrieval | 0.850 | 1.000 | 0% | −1.344 |
| T0.9, top-p 0.95, ngram 4 | 0.813 | 1.000 | 0% | −1.458 |

With the ban relaxed to 4–5 bytes, self-retrieval is allowed to fire
again — and adds nothing (±0.008 validity, slightly worse log-prob).
The win is in the decoding, not the retrieval layer.

### Round 3 — confirmation probes

| config | word validity | distinct-2 | repeated 8-gram | mean log-prob |
|---|---|---|---|---|
| **T0.8, top-p 0.9, ngram 5, rep 1.1 (WINNER)** | **0.901** | **1.000** | **0%** | **−1.243** |
| T0.85, top-p 0.9, ngram 6, rep 1.15 | 0.894 | 0.999 | 0% | −1.185 |
| T0.85, top-p 0.9, ngram 5, no rep | 0.890 | 1.000 | 0% | −1.262 |

## Winning recipe

Base predictor (unchanged model), sampling with:

1. **Repetition penalty 1.1** — divide the probability of every byte
   already generated by 1.1;
2. **No repeated byte 5-gram** — ban any byte that would complete a
   5-byte sequence already present in the output;
3. **Temperature 0.8**;
4. **Top-p 0.9** truncation, renormalise, sample.

Before → after (vs the page's old raw sampling):

| metric | raw | improved |
|---|---|---|
| word validity | 0.771 | **0.901** |
| distinct-2 | 0.998 | 1.000 |
| samples with a repeated 8-gram | 12.5% | **0%** |
| mean per-byte log-prob (sanity) | −1.573 | −1.243 |

Honest limits: the output is still not coherent prose. It is now long
runs of real English words in roughly grammatical shapes, with far
fewer invented words and no loops — a counting model with an 8-byte
window has a hard ceiling here, and no decoding trick removes it. It
also still often starts mid-word, since an empty prompt gives no word
boundary to start from.

## Primer test ("The")

The winning recipe seeded with the one-word primer `The` (metrics on
the 256 generated bytes only): word validity **0.884**, distinct-2
0.999, repeated 8-grams 0%, mean log-prob −1.237. **The primer does
not beat true empty** (validity 0.901) — it is marginally smoother by
log-prob and marginally worse on real words. Verdict: not adopted,
not even as a default option; reported here because it was tested.

## Before / after samples (same seeds, 256 bytes)

**Seed 1000 — raw:**
> ribed which percuments they're a fat the comput is eye of the song
> and tool to errections: - Grad been sulimited States an obvional β
> doubt "der ourself, in any of the files , the first used to not
> specific trips an impossue leady following: it all. I ho

**Seed 1000 — improved:**
> or hear the per which I have no character sentific ex and then sold
> so they were of these are there was so in the sing their would
> looken by Awards, while second part of danger, when in his for a
> mill formed to that I do?" "But if her more relead of s

**Seed 1001 — raw:**
> r subtrain, if with a tuations man. Carn moducts , as coach , the
> followed my not, which to be could stated that it? User: That his
> time. Here it. Can you as been in et music chame of what is a
> respecially afirst of a logy, and I say to make if they are d

**Seed 1001 — improved:**
> o the ship to strong groathere man of their travel at model and
> before understanding on the cords , and were a story = = Alkara
> transformance of factor they controle in this enger represented as
> these country, he infelt with so an observation of the conc

**Seed 1002 — raw:**
> he Songame sing--ant to not scoresearchemes directory say within, a
> crican score. 3. Dary; "itions the director the same still lay the
> Ver perstandard Joes and cal dan the contriencestit. You can as the
> studied paration hainst the Britishes me!" "Whoute

**Seed 1002 — improved:**
> g can help you think with internations to the locatio say witnt
> that we have director anytimize they were not on and competing for
> their deparatio, and pen was a fair a common of his from betted a
> pathout there any of the laims to muction to go he restant:

## Demo page

The winning recipe is ported into the demo playground
(`~/workspace/agi-counts-demo/build_demo.py` patch, `improvedP()` in
the page script — same pipeline order as Python; one simplification:
if the 5-gram ban would zero the whole distribution, the page restores
the post-penalty distribution rather than the raw one; this case did
not arise in testing). It applies **only to empty prompts**. A new
**Decoding (empty prompt)** select — **Improved** (default) / **Raw** —
sits next to the existing Decode control; Raw reproduces the old
behaviour exactly, and non-empty prompts are completely unaffected.

Verification:

- `verify_demo.js` (the page's own suite: JS/Python parity on the
  kiwi continuation, fact panel, meds panel, suso alias): **PASS**,
  unregressed.
- `round9_verify.js` (this directory): empty prompt, seed 42, 256
  bytes in Node — Raw reproduces Scott's screenshotted salad almost
  verbatim ("Tand 2009ving of the Solve than to flowing classic a
  fistant: Cugith band…", validity 0.707); Improved on the same seed
  scores validity 0.894 and reads as recognisable English words
  throughout. **PASS**.

Built file (ready for the parent agent to redeploy; not deployed by
this round):

- `~/workspace/agi-counts-demo/index.html`
- SHA-256: `da3ac6ec120ba4c287e25753e58d44d16c42baa0356d331bfdb07c9b8968efd3`

Note: `/tmp/meds_entries.json` (the build's snapshot source) had been
cleared from /tmp; it was restored byte-for-byte from the snapshot
embedded in the previous build's index.html (26 entries) before
rebuilding, so the meds panel snapshot is unchanged.
