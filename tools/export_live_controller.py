"""Export a trained GNN controller for the catalog's robot pages.

Reads an ``eval_step_N.agent.pt`` file saved by isaa-sudweeks/GNN-SAC and writes only the
actor network and the settings the page needs. The critics, training settings and file
paths in the checkpoint are left out.

    python tools/export_live_controller.py eval_step_N.agent.pt \\
        preset_catalog/controller.safetensors

Needs PyTorch, which this package doesn't install.
"""

import argparse
import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FORMAT = "truss-gnn-actor-v1"
SCHEMA = {
    "node_roles": True,
    "edge_roles": True,
    "edge_distance": True,
    "edge_direction": "controller_incidence_v1",
    "tube_nodes": "structural_components_v1",
    "edge_role_vocabulary": ["tube", "connector", "virtual", "membership"],
}


def export_controller(checkpoint: Mapping[str, Any], destination: Path) -> dict[str, str]:
    """Write the checkpoint's actor to ``destination`` and return the stored settings."""
    if checkpoint.get("graph_feature_schema") != SCHEMA:
        raise ValueError(
            "The robot pages build different controller inputs than this checkpoint expects: "
            f"{checkpoint.get('graph_feature_schema')}"
        )
    config = checkpoint.get("config") or {}
    settings = {
        "format": FORMAT,
        "speed": repr(float(config.get("speed", 0.05))),
        "substeps": str(int(config.get("nsubsteps", 100)) * int(config.get("action_repeat", 1))),
    }
    header: dict[str, Any] = {"__metadata__": settings}
    chunks = []
    offset = 0
    for name, tensor in checkpoint["model"].items():
        if not name.startswith(("_pi.", "_action_head.")):
            continue
        values = tensor.detach().cpu().float().numpy()
        data = values.astype("<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(values.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    if not chunks:
        raise ValueError("The checkpoint holds no GNN actor weights.")
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    destination.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks))
    return settings


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = export_controller(checkpoint, args.destination)
    size = args.destination.stat().st_size / 1e6
    print(f"Wrote {args.destination} ({size:.1f} MB): {settings}")


if __name__ == "__main__":
    main()
