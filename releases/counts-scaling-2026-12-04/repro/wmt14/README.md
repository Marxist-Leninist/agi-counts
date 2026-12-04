# WMT14 English→German reproduction

Use the official [WMT14 translation task](https://www.statmt.org/wmt14/translation-task.html) and authenticated publisher metadata for [the pinned Hugging Face parquet conversion](https://huggingface.co/datasets/wmt/wmt14/tree/4e149659ddaabd0c9867c031e63a60b74b92e7c0). Dataset files are not redistributed here. Obtain the first `de-en` parquet of each split using `https://huggingface.co/api/datasets/wmt/wmt14/parquet/de-en/<split>/0.parquet`, save as `train.parquet`, `validation.parquet`, and `test.parquet`, and verify the recorded hashes in `sha256.txt` before use. The source bytes are exact only when these match. Install Torch CPU, PyArrow, NumPy, SentencePiece and sacrebleu (the reported scoring version was 2.6.0).

Training selection is the seed-777 sample of 28,800 physical rows from shard 0; retain unique NFKC-casefolded English rows absent from validation/test and length-filtered (English 5–42 words and German 5–46). Seed-777 remix the surviving rows, then take 24,000. Reproduce and check the subset hash in `sha256.txt`. Code includes the shared train-only tokenizer, Counts variants, the small Transformer, and full-test rescoring. Execute from a fresh output directory with these scripts and verified inputs:

```sh
python3 fast.py counts
python3 raw.py raw
python3 calibrated.py transformer
python3 fast-calibrated.py transformer calibrated500.pt
python3 compare.py
```

The original baseline scripts are included; saved model state and per-sentence text are not released here. The score script also applies a rotated-reference negative control. Generated predictions are written locally in test parquet ordering, not uploaded. Published row IDs are zero-based physical positions in the respective source parquet. Consult `outcomes-sha256.txt` for original Transformer output fingerprints. Exact replay of pretrained/continued baselines requires their original state or exact software and training schedule; the above commands cover aligned/suffix Counts and the corrected Transformer.
