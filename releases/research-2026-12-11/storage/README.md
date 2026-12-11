# Counts storage accounting

See [Storage status and next experiments](docs/STORAGE.md) for measured sizes, lossless compression evidence and limits.

```bash
python3 tools/storage_report.py examples/counts-6200m-storage.json --forecast-entries 12400000000
python3 -m unittest discover -s tests -v
```

This tool is read-only. Its default mode reads manifest metadata only. `--verify-root` explicitly hashes listed local files; it never changes them.
