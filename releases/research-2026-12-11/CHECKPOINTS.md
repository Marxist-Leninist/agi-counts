# Public checkpoints

## Current 6.2B release

The public checkpoint is [ScAGI/agi-counts-6200m on Hugging Face](https://huggingface.co/ScAGI/agi-counts-6200m/tree/66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9). The pinned revision is `66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9`. It requires no account or access approval for downloading.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| Indexed compressed count table | 42,452,251,279 | `cced09a13a8158d5e3c446d74473d697d12f535aaf1a2b0e74b9e9507724f236` |
| Trained 4K context router | 28,871,288 | `37628773bb389aaca249061ad58c5e701257369477c1cf3773b26c0f090be769` |

Together these require 42,481,122,567 bytes, approximately 42.48 decimal GB. The original checkpoint publication stores ordered transport parts; they form one whole model, not separately usable checkpoints. GitHub contains code and metadata. Hugging Face is the canonical home for the large model bytes.

The 6.2B label means 6.2 billion retained count entries and 6.2 billion input tokens. It does not mean 6.2 billion dense neural weights. The router is the existing learned weighting over exact context cues, not the newer experimental neural chat adapter.

## Download without a duplicate set of parts

From this release directory:

```bash
python3 tools/checkpoint.py list
python3 tools/checkpoint.py fetch --output /path/to/checkpoints-6200m
```

The downloader pins and checks the manifest, checks every part, writes directly to one resumable file per artifact, and verifies the aggregate SHA-256 before finalising it. It retains completed parts inside the partial file after an interruption. It does not keep a second 42 GB collection of part files. A completed existing file is verified and reused; a different existing file is never overwritten.

For a separate verification pass:

```bash
python3 tools/checkpoint.py verify --output /path/to/checkpoints-6200m
```

Verification reads all model bytes and therefore takes time. The default `list` action only reads the small manifest. The frozen manifest's SHA-256 is `c8919358e37dd5d083f2cb2ba4842ca19b6cd8d50a8b2bda73920371909e5165`.

## Inference

Follow [the indexed runtime instructions](runtime6200/README.md). That reader uses the compressed checkpoint directly; it does not require creating the 158.11 GB unpacked representation. Its memory footprint includes an approximately 617.9 MB mapped index, fetched blocks, tokenizer and router state. Disk size and resident memory are different measurements.

## Data and provenance

The pinned Hugging Face repository includes `dataset-6200.json`, `dataset-receipt.json`, `native-6200.json`, `router-6200.json`, `trainer-6200.json`, the aggregate manifest and `6200-training-code.tar.gz`. The published data receipt describes a public FineWeb-Edu source trajectory and an existing 3.2B-token prefix. Whole-text duplicate filtering is documented; it is not a claim of semantic benchmark decontamination.

The training-source bundle's SHA-256 is `ccbbc3b449d0250d72f93556b256aa58b742b100ef1fcba1a7891efff9610705` (52,303 bytes). It remains available at the immutable checkpoint revision. No raw corpus or personal conversation export is added by this release.

The historical small checkpoints in earlier GitHub releases have different formats and training data. Their benchmark numbers should not be assigned to this 6.2B checkpoint. A verified artifact establishes complete, identified bytes; task quality needs its own evaluation.
