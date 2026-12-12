#!/usr/bin/env python3
"""Convert exactly six trusted selected weights; verify tensor bytes, run no inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from load_npz import FORMAT, sha256, read_index, load_model_module, load_checkpoint

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    args = parser.parse_args()
    root, source = args.release_root, args.study_root
    if (root/"CHECKPOINTS.json").exists() or (root/"checkpoints").exists():
        raise FileExistsError("Checkpoint export already exists")
    gate_path = root/"results/primary/gate.json"
    gate = json.loads(gate_path.read_text())
    if not gate["gate_passed"]:
        raise ValueError("Selection gate did not pass")
    index = {"format": FORMAT, "manifest_sha256": gate["manifest_sha256"],
             "native_cache_sha256": gate["cache_sha256"],
             "source_hashes": {"learned_pointer.py": sha256(root/"learned_pointer.py")},
             "selection_gate": {"path": "results/primary/gate.json", "sha256": sha256(gate_path)},
             "checkpoint_scope": "Six selected 78,402-parameter learned pointers; not the6.2B native table or a standalone chat model",
             "selection_provenance": "Original development selection among checkpoints with>=95% training-probe accuracy; no new selection",
             "checkpoints": []}
    original = {}
    for seed, run in ((11, "runs-v1"), (22, "runs-seed22"), (33, "runs-seed33")):
        for mode in ("pointer_alone", "hybrid"):
            directory = source/run/f"seed{seed}"/mode
            summary = json.loads((directory/"training.json").read_text())
            path = directory/summary["selected_checkpoint_file"]
            original_sha = sha256(path)
            selected = next(row for row in gate["selected_artifacts"] if row["seed"] == seed and row["mode"] == mode)
            if original_sha != summary["checkpoint_sha256"] or original_sha != selected["checkpoint_sha256"]:
                raise ValueError("Original selected checkpoint hash mismatch")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (payload["manifest_sha256"] != index["manifest_sha256"]
                or payload["native_cache_sha256"] != index["native_cache_sha256"]
                or payload["seed"] != seed or payload["mode"] != mode
                or payload["update"] != selected["selected_update"]):
                raise ValueError("Embedded original checkpoint identity mismatch")
            arrays = {name: tensor.detach().cpu().contiguous().numpy().copy() for name, tensor in payload["state_dict"].items()}
            if any(array.dtype.hasobject for array in arrays.values()):
                raise ValueError("Object arrays cannot be released")
            output = root/"checkpoints"/f"seed{seed}"
            output.mkdir(parents=True, exist_ok=True)
            archive, metadata_path = output/(mode+".npz"), output/(mode+".json")
            np.savez_compressed(archive, **arrays)
            with np.load(archive, allow_pickle=False) as restored:
                if set(restored.files) != set(arrays):
                    raise ValueError("NPZ keys changed")
                for name, array in arrays.items():
                    other = restored[name]
                    if (other.dtype != array.dtype or other.shape != array.shape
                        or other.tobytes(order="C") != array.tobytes(order="C")):
                        raise ValueError("Tensor bytes changed during conversion")
            metadata = {"format": FORMAT, "seed": seed, "mode": mode,
                        "selected_update": payload["update"], "original_torch_checkpoint_sha256": original_sha,
                        "original_torch_checkpoint_bytes": path.stat().st_size,
                        "npz_sha256": sha256(archive), "npz_bytes": archive.stat().st_size,
                        "manifest_sha256": index["manifest_sha256"], "native_cache_sha256": index["native_cache_sha256"],
                        "selected_training_probe_accuracy": summary["selected"]["training_probe"]["macro_exact_accuracy"],
                        "training_probe_cases": 256, "selected_development": summary["selected"]["development"],
                        "conversion_bit_exact": True, "original_pickle_checkpoint_publicly_released": False,
                        "tensors": {name: {"shape": list(array.shape), "dtype": array.dtype.str,
                                          "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}
                                    for name, array in arrays.items()}}
            write_json(metadata_path, metadata)
            index["checkpoints"].append({"seed": seed, "mode": mode, "npz": str(archive.relative_to(root)),
                                        "metadata": str(metadata_path.relative_to(root)), "npz_sha256": metadata["npz_sha256"],
                                        "metadata_sha256": sha256(metadata_path), "bytes": archive.stat().st_size})
            original[(seed, mode)] = payload["state_dict"]
    write_json(root/"CHECKPOINTS.json", index)
    verified_index = read_index(root)
    module = load_model_module(root, verified_index)
    for entry in index["checkpoints"]:
        model, _ = load_checkpoint(root, entry["seed"], entry["mode"], verified_index, module)
        for name, tensor in model.state_dict().items():
            if tensor.numpy().tobytes() != original[(entry["seed"], entry["mode"])][name].numpy().tobytes():
                raise ValueError("Public loader did not restore original tensor bytes")
    receipt = {"format": FORMAT, "converted_checkpoints": 6, "bit_exact_tensor_restoration": True,
               "public_load_contract_passed": True, "inference_performed": False, "training_performed": False,
               "original_private_pt_files_modified": False, "npz_total_bytes": sum(x["bytes"] for x in index["checkpoints"]),
               "index_sha256": sha256(root/"CHECKPOINTS.json"),
               "source_hashes": {name: sha256(root/name) for name in ("load_npz.py", "convert_selected_npz.py", "evaluate_released.py")}}
    write_json(root/"CHECKPOINT_CONVERSION.json", receipt)
    print(json.dumps({"receipt": receipt, "checkpoints": index["checkpoints"]}, indent=2))

if __name__ == "__main__":
    main()
