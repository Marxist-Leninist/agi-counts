#!/usr/bin/env python3
"""Inspect or restore the pinned public 6.2B Counts checkpoint, without duplicate parts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import urllib.parse
import urllib.request

REPO = "ScAGI/agi-counts-6200m"
REVISION = "66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9"
MANIFEST_SHA256 = "c8919358e37dd5d083f2cb2ba4842ca19b6cd8d50a8b2bda73920371909e5165"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
CHUNK = 1024 * 1024


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def validate_artifact(a: dict) -> None:
    name = a["name"]
    if not isinstance(name, str) or name in {"", ".", ".."} or Path(name).name != name or "\\" in name:
        raise ValueError("Artifact name must be a plain filename")
    for item in [a, *a["parts"]]:
        if not isinstance(item.get("size"), int) or isinstance(item["size"], bool) or item["size"] <= 0:
            raise ValueError("Invalid artifact or part size")
        if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))):
            raise ValueError("Invalid SHA-256")
    if not a["parts"] or [p["index"] for p in a["parts"]] != list(range(len(a["parts"]))):
        raise ValueError("Parts must have contiguous ordered indices")
    if sum(p["size"] for p in a["parts"]) != a["size"]:
        raise ValueError("Part sizes do not equal aggregate size")
    for part in a["parts"]:
        path = PurePosixPath(part["path"])
        if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in str(path):
            raise ValueError("Unsafe part path")


def get_manifest() -> dict:
    with urllib.request.urlopen(BASE_URL + "manifest.json", timeout=60) as r:
        raw = r.read(2 * CHUNK + 1)
    if len(raw) > 2 * CHUNK or hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Pinned manifest checksum mismatch")
    manifest = json.loads(raw)
    for a in manifest["artifacts"]:
        validate_artifact(a)
    return manifest


def restore(a: dict, destination: Path, base_url: str = BASE_URL, opener=None) -> dict:
    """Append verified parts directly to one resumable file; never keep a second part set."""
    validate_artifact(a)
    opener = opener or (lambda url: urllib.request.urlopen(url, timeout=60))
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / a["name"]
    if final.is_symlink():
        raise ValueError("Refusing a symlink destination")
    if final.exists():
        if final.stat().st_size != a["size"] or digest(final) != a["sha256"]:
            raise ValueError(f"Existing destination has different bytes: {final}")
        return {"file": str(final), "status": "already_verified", "bytes": a["size"], "sha256": a["sha256"]}
    partial = destination / (a["name"] + ".partial")
    state = destination / (a["name"] + ".resume.json")
    if partial.is_symlink() or state.is_symlink():
        raise ValueError("Refusing symlink resume files")
    identity = {"artifact": a, "base_url": base_url}
    if partial.exists() and not state.exists():
        raise ValueError("Refusing to adopt an unidentified partial file")
    if state.exists() and json.loads(state.read_text()) != identity:
        raise ValueError("Partial file belongs to a different manifest or source")
    if not state.exists():
        state.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")
    if not partial.exists():
        partial.touch()
    if partial.stat().st_size > a["size"]:
        raise ValueError("Partial file is larger than the artifact")
    aggregate = hashlib.sha256()
    completed = 0
    offset = 0
    size = partial.stat().st_size
    with partial.open("r+b") as f:
        # Recheck every retained part before resuming. A trailing incomplete part is retried.
        for part in a["parts"]:
            if offset + part["size"] > size:
                break
            ph = hashlib.sha256()
            left = part["size"]
            while left:
                block = f.read(min(CHUNK, left))
                if not block:
                    raise ValueError("Unexpected end of partial file")
                ph.update(block)
                aggregate.update(block)
                left -= len(block)
            if ph.hexdigest() != part["sha256"]:
                raise ValueError(f"Retained part {part['index']} failed verification")
            offset += part["size"]
            completed += 1
        f.truncate(offset)
        f.seek(offset)
        for part in a["parts"][completed:]:
            start = offset
            ph = hashlib.sha256()
            left = part["size"]
            url = base_url + urllib.parse.quote(part["path"], safe="/")
            try:
                with opener(url) as response:
                    while left:
                        block = response.read(min(CHUNK, left))
                        if not block:
                            raise ValueError(f"Incomplete part {part['index']}")
                        f.write(block)
                        ph.update(block)
                        aggregate.update(block)
                        left -= len(block)
                    if response.read(1):
                        raise ValueError(f"Oversized part {part['index']}")
                if ph.hexdigest() != part["sha256"]:
                    raise ValueError(f"Part {part['index']} checksum mismatch")
                f.flush()
                offset += part["size"]
                print(json.dumps({"artifact": a["name"], "verified_parts": part["index"] + 1,
                                  "total_parts": len(a["parts"]), "verified_bytes": offset}), flush=True)
            except Exception:
                f.truncate(start)
                raise
    if offset != a["size"] or aggregate.hexdigest() != a["sha256"]:
        raise ValueError("Aggregate checksum mismatch; final file was not published")
    # Destination was absent at entry. Do not silently replace one created concurrently.
    os.link(partial, final)  # Atomic no-replace publication on the same filesystem.
    partial.unlink()
    state.unlink()
    receipt = {"file": str(final), "status": "verified", "bytes": a["size"], "sha256": a["sha256"],
               "repo": REPO, "revision": REVISION, "manifest_sha256": MANIFEST_SHA256}
    (destination / (a["name"] + ".verified.json")).write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "fetch", "verify"])
    parser.add_argument("--output", type=Path, default=Path("checkpoints-6200m"))
    parser.add_argument("--artifact", default="all", help="Exact artifact filename, or all")
    args = parser.parse_args()
    manifest = get_manifest()
    artifacts = [a for a in manifest["artifacts"] if args.artifact in {"all", a["name"]}]
    if not artifacts:
        parser.error("No matching artifact")
    if args.action == "list":
        print(json.dumps({"repo": REPO, "revision": REVISION, "entries": manifest["entries"],
                          "total_bytes": sum(a["size"] for a in artifacts),
                          "artifacts": [{k: a[k] for k in ["name", "size", "sha256"]} for a in artifacts]}, indent=2))
    elif args.action == "fetch":
        for a in artifacts:
            print(json.dumps(restore(a, args.output)))
    else:
        for a in artifacts:
            path = args.output / a["name"]
            if not path.is_file() or path.stat().st_size != a["size"] or digest(path) != a["sha256"]:
                raise SystemExit(f"Verification failed: {path}")
            print(json.dumps({"file": str(path), "status": "verified", "sha256": a["sha256"]}))


if __name__ == "__main__":
    main()
