#!/usr/bin/env python3
"""Read-only accounting for Counts manifests; no tensor loads or file deletion.

Understands release ``artifacts`` (including multipart objects), ``metadata``,
and a simple ``files`` inventory. SHA-256 values are claims until --verify-root
checks local bytes. Forecasts are explicit linear scenarios, not fit guarantees.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys


class ManifestError(ValueError):
    pass


def integer(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{label} must be an integer")
    if value < (1 if positive else 0):
        raise ManifestError(f"{label} is out of range")
    return value


def byte_size(item, label):
    for key in ("size", "size_bytes", "bytes"):
        if key in item:
            return integer(item[key], f"{label}.{key}")
    raise ManifestError(f"{label} has no size/size_bytes/bytes")


def digest(item, label):
    value = item.get("sha256")
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ManifestError(f"{label}.sha256 must contain 64 hexadecimal characters")
    return value.lower()


def component(name, explicit=None):
    if explicit:
        return str(explicit)
    name = name.lower()
    if name.endswith((".json", ".md", ".txt", ".yaml", ".yml")):
        return "metadata"
    if ".joint" in name or "router" in name:
        return "router"
    if name.endswith((".idx", ".index")) or "index" in Path(name).name:
        return "index"
    if any(s in name for s in (".cntflat", ".cnt1", ".prefix", ".cnslim")):
        return "table"
    if name.endswith((".tar.gz", ".tgz", ".zip")):
        return "source_or_archive"
    return "other"


def inventory(document):
    """Return one row per stored path, without counting multipart parents twice."""
    if not isinstance(document, dict):
        raise ManifestError("manifest must be a JSON object")
    rows = {}
    notes = []

    def add(item, fallback=None, inherited=None):
        if not isinstance(item, dict):
            raise ManifestError("file records must be objects")
        path = item.get("path", item.get("name", fallback))
        if not isinstance(path, str) or not path:
            raise ManifestError("file record has no path/name")
        row = {"path": path, "bytes": byte_size(item, path),
               "sha256": digest(item, path),
               "component": component(path, item.get("component", inherited))}
        if path in rows:
            if rows[path] != row:
                raise ManifestError(f"conflicting records for {path}")
            notes.append(f"Repeated listing counted once: {path}")
        else:
            rows[path] = row

    for artifact in document.get("artifacts", []):
        if not isinstance(artifact, dict):
            raise ManifestError("artifact records must be objects")
        parts = artifact.get("parts")
        if parts is None:
            add(artifact)
            continue
        if not isinstance(parts, list) or not parts:
            raise ManifestError("multipart artifact has no parts")
        name = artifact.get("name", artifact.get("path", "artifact"))
        declared = byte_size(artifact, str(name))
        observed = sum(byte_size(part, str(name)) for part in parts)
        if observed != declared:
            raise ManifestError(f"{name}: part sum {observed} != declared size {declared}")
        if any("index" in part for part in parts):
            indices = [part.get("index") for part in parts]
            if any(type(x) is not int for x in indices) or indices != list(range(len(parts))):
                raise ManifestError(f"{name}: part indices must be ordered and contiguous from zero")
        kind = component(str(name), artifact.get("component"))
        for part in parts:
            add(part, inherited=kind)

    for row in document.get("files", []):
        add(row)
    metadata = document.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ManifestError("metadata must map filenames to file records")
    for name, row in metadata.items():
        add(row, fallback=name, inherited=component(name))
    if not rows:
        raise ManifestError("manifest contains no artifacts/files/metadata records")
    # A repeated digest with different sizes is not a safe deduplication claim.
    sizes = {}
    for row in rows.values():
        sha = row["sha256"]
        if sha is not None and sha in sizes and sizes[sha] != row["bytes"]:
            raise ManifestError("one SHA-256 is associated with conflicting sizes")
        if sha is not None:
            sizes[sha] = row["bytes"]
    return list(rows.values()), notes


def duplicate_groups(rows):
    groups = defaultdict(list)
    sizes = {}
    for row in rows:
        if row["sha256"]:
            if row["sha256"] in sizes and sizes[row["sha256"]] != row["bytes"]:
                raise ManifestError("one SHA-256 is associated with conflicting sizes across inventories")
            sizes[row["sha256"]] = row["bytes"]
            groups[(row["sha256"], row["bytes"])].append(row["path"])
    return [{"sha256": sha, "bytes_per_object": size, "paths": paths,
             "logical_duplicate_bytes": size * (len(paths) - 1)}
            for (sha, size), paths in sorted(groups.items()) if len(paths) > 1]


def report(document, *, forecast_entries=None, manifest_bytes=0):
    rows, notes = inventory(document)
    entries = document.get("entries", document.get("table_entries"))
    if entries is not None:
        entries = integer(entries, "entries", positive=True)
    totals = defaultdict(int)
    for row in rows:
        totals[row["component"]] += row["bytes"]
    total = sum(totals.values())
    duplicates = duplicate_groups(rows)
    possible = sum(x["logical_duplicate_bytes"] for x in duplicates)
    unknown_hash_bytes = sum(x["bytes"] for x in rows if x["sha256"] is None)
    embedded = document.get("embedded_index_bytes")
    if embedded is not None:
        embedded = integer(embedded, "embedded_index_bytes")
        if embedded > total:
            raise ManifestError("embedded index exceeds total listed bytes")
    result = {
        "schema": "counts.storage-report.v1", "entries": entries,
        "listed_objects": len(rows), "listed_bytes": total,
        "listed_GB_decimal": total / 1e9, "listed_GiB_binary": total / 2**30,
        "bytes_per_entry": total / entries if entries else None,
        "components_bytes": dict(sorted(totals.items())),
        "embedded_index_bytes_already_included": embedded,
        "manifest_document_bytes_not_in_listed_total": manifest_bytes,
        "sha256_unavailable_bytes": unknown_hash_bytes,
        "hash_evidence": "manifest claims; local file bytes have not been verified",
        "duplicate_content_groups": duplicates,
        "logical_duplicate_bytes": possible,
        "unique_content_bytes_lower_bound": total - possible,
        "physical_space_reclaimable_bytes": None,
        "notes": notes + [
            "Logical sizes do not measure filesystem allocation, shared extents, RAM, temporary fitting files or provider billing.",
            "Duplicate groups are review candidates; intentional replicas and active rollback copies may be required.",
            "Listed total excludes unlisted documentation, repository history, tokenizer files and other dependencies.",
        ],
    }
    if forecast_entries is not None:
        target = integer(forecast_entries, "forecast_entries", positive=True)
        if entries is None:
            raise ManifestError("forecast requires entries/table_entries")
        table = totals.get("table", 0)
        result["forecast"] = {
            "target_entries": target,
            "all_listed_components_scale_linearly_bytes": (total * target + entries - 1) // entries,
            "table_scales_non_table_stays_fixed_bytes": (table * target + entries - 1) // entries + total - table,
            "assumption": "Constant measured bytes per entry; second scenario holds non-table components fixed. Neither predicts a completed fit or peak working storage.",
        }
    return result


def verify_local(document, root):
    root = Path(root).resolve(strict=True)
    rows, _ = inventory(document)
    failures, verified = [], 0
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute():
            raise ManifestError(f"verification requires relative paths: {relative}")
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ManifestError(f"path escapes verification root: {relative}") from exc
        if not candidate.is_file():
            failures.append({"path": row["path"], "reason": "missing file"})
            continue
        if candidate.stat().st_size != row["bytes"]:
            failures.append({"path": row["path"], "reason": "size mismatch"})
            continue
        if row["sha256"] is None:
            failures.append({"path": row["path"], "reason": "no expected SHA-256"})
            continue
        with candidate.open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != row["sha256"]:
            failures.append({"path": row["path"], "reason": "SHA-256 mismatch"})
        else:
            verified += 1
    return {"verified_objects": verified, "failures": failures, "all_verified": not failures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--forecast-entries", type=int)
    parser.add_argument("--verify-root", type=Path,
                        help="Explicitly hash all listed local bytes; requires exactly one manifest")
    args = parser.parse_args(argv)
    if args.verify_root and len(args.manifests) != 1:
        parser.error("--verify-root requires exactly one manifest")
    output, all_rows = [], []
    try:
        failed = False
        for index, path in enumerate(args.manifests):
            data = path.read_bytes()
            doc = json.loads(data)
            summary = report(doc, forecast_entries=args.forecast_entries, manifest_bytes=len(data))
            summary["manifest"] = str(path)
            summary["manifest_sha256"] = hashlib.sha256(data).hexdigest()
            if args.verify_root:
                summary["local_verification"] = verify_local(doc, args.verify_root)
                failed |= not summary["local_verification"]["all_verified"]
                summary["hash_evidence"] = "local verification attempted; see local_verification"
            output.append(summary)
            rows, _ = inventory(doc)
            all_rows.extend(dict(row, path=f"manifest[{index}]:{row['path']}") for row in rows)
        # Cross-release matching compares content, not actual allocation or ownership.
        combined = {"reports": output, "combined_manifest_duplicate_groups": duplicate_groups(all_rows)}
        print(json.dumps(combined, indent=2, sort_keys=True, allow_nan=False))
        return 1 if failed else 0
    except (OSError, json.JSONDecodeError, ManifestError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
