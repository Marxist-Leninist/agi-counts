#!/usr/bin/env python3
"""Verify and load the six released Counts pointer checkpoints without pickle."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile
import numpy as np
import torch

FORMAT = "counts-pointer-npz-v1"

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def safe_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Checkpoint path escapes release directory")
    return path

def read_index(root):
    root = Path(root)
    index = json.loads((root / "CHECKPOINTS.json").read_text())
    if index.get("format") != FORMAT:
        raise ValueError("Unsupported checkpoint format")
    identities = [(row["seed"], row["mode"]) for row in index["checkpoints"]]
    expected = [(seed, mode) for seed in (11, 22, 33) for mode in ("pointer_alone", "hybrid")]
    if sorted(identities) != sorted(expected):
        raise ValueError("The release must contain exactly the six selected checkpoints")
    for name, digest in index["source_hashes"].items():
        if sha256(safe_path(root, name)) != digest:
            raise ValueError("Model source identity mismatch: " + name)
    gate_path = safe_path(root, index["selection_gate"]["path"])
    if sha256(gate_path) != index["selection_gate"]["sha256"]:
        raise ValueError("Original selection-gate receipt mismatch")
    gate = json.loads(gate_path.read_text())
    if (not gate["gate_passed"] or gate["manifest_sha256"] != index["manifest_sha256"]
        or gate["cache_sha256"] != index["native_cache_sha256"]):
        raise ValueError("Original data/cache/fit gate did not pass")
    return index

def load_model_module(root, index=None):
    root = Path(root)
    index = read_index(root) if index is None else index
    path = safe_path(root, "learned_pointer.py")
    if sha256(path) != index["source_hashes"]["learned_pointer.py"]:
        raise ValueError("InternalPointer source changed")
    spec = importlib.util.spec_from_file_location("counts_released_pointer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load_checkpoint(root, seed, mode, index=None, module=None):
    root = Path(root)
    index = read_index(root) if index is None else index
    module = load_model_module(root, index) if module is None else module
    entry = next(row for row in index["checkpoints"] if row["seed"] == seed and row["mode"] == mode)
    archive = safe_path(root, entry["npz"])
    metadata_path = safe_path(root, entry["metadata"])
    if sha256(archive) != entry["npz_sha256"] or sha256(metadata_path) != entry["metadata_sha256"]:
        raise ValueError("Checkpoint or metadata digest mismatch")
    metadata = json.loads(metadata_path.read_text())
    if (metadata["format"] != FORMAT or metadata["seed"] != seed or metadata["mode"] != mode
        or metadata["npz_sha256"] != entry["npz_sha256"]
        or metadata["manifest_sha256"] != index["manifest_sha256"]
        or metadata["native_cache_sha256"] != index["native_cache_sha256"]
        or metadata["selected_training_probe_accuracy"] < .95):
        raise ValueError("Checkpoint provenance mismatch")
    gate = json.loads(safe_path(root, index["selection_gate"]["path"]).read_text())
    selected = next(row for row in gate["selected_artifacts"] if row["seed"] == seed and row["mode"] == mode)
    if (selected["checkpoint_sha256"] != metadata["original_torch_checkpoint_sha256"]
        or selected["selected_update"] != metadata["selected_update"]):
        raise ValueError("NPZ does not identify an originally selected checkpoint")
    model = module.InternalPointer()
    expected = model.state_dict()
    if set(expected) != set(metadata["tensors"]):
        raise ValueError("Metadata tensor keys differ from the model contract")
    expected_bytes = sum(tensor.numel() * tensor.element_size() for tensor in expected.values())
    with zipfile.ZipFile(archive) as bundle:
        if (len(bundle.infolist()) != len(expected)
            or set(bundle.namelist()) != {name+".npy" for name in expected}
            or sum(item.file_size for item in bundle.infolist()) > expected_bytes + 4096*len(expected)):
            raise ValueError("NPZ archive exceeds the expected model size")
        # Check NPY headers before allocating arrays from potentially large shapes.
        for name, original in expected.items():
            with bundle.open(name+".npy") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Unsupported NPY header version")
                expected_dtype = original.detach().cpu().numpy().dtype
                if (tuple(shape) != tuple(original.shape) or dtype != expected_dtype
                    or dtype.hasobject or fortran
                    or bundle.getinfo(name+".npy").file_size != stream.tell()+original.numel()*original.element_size()):
                    raise ValueError("NPY header differs from the expected tensor contract: " + name)
    state = {}
    with np.load(archive, allow_pickle=False) as arrays:
        if len(arrays.files) != len(set(arrays.files)) or set(arrays.files) != set(expected):
            raise ValueError("NPZ tensor keys differ from the model contract")
        for name, original in expected.items():
            array = arrays[name]
            contract = metadata["tensors"][name]
            expected_dtype = original.detach().cpu().numpy().dtype
            if (array.dtype.hasobject or list(array.shape) != list(original.shape)
                or list(array.shape) != contract["shape"] or array.dtype != expected_dtype
                or array.dtype.str != contract["dtype"]):
                raise ValueError("Tensor shape/dtype mismatch: " + name)
            if hashlib.sha256(array.tobytes(order="C")).hexdigest() != contract["sha256"]:
                raise ValueError("Tensor byte hash mismatch: " + name)
            state[name] = torch.from_numpy(np.array(array, copy=True, order="C"))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    index = read_index(args.release_root)
    module = load_model_module(args.release_root, index)
    verified = []
    for entry in index["checkpoints"]:
        model, metadata = load_checkpoint(args.release_root, entry["seed"], entry["mode"], index, module)
        verified.append({"seed": entry["seed"], "mode": entry["mode"],
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "npz_sha256": entry["npz_sha256"]})
    print(json.dumps({"verified": verified, "inference_performed": False}, indent=2))
