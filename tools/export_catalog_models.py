"""Export the catalog's rendered presets for simulation in the browser.

Every preset gets two files in ``models/``: ``NAME.xml`` is the standalone MJCF, and
``NAME.json`` holds the control graph that the general controller reads.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from mujoco_truss_gen import get_mujoco_spec, get_preset_definition, save_xml
from mujoco_truss_gen.mujoco_model.controllers import NodeVelocityController
from mujoco_truss_gen.mujoco_model.model import MujocoModel


def controller_graph(model: MujocoModel) -> dict[str, Any]:
    """Return the static data that turns simulator state into controller inputs and back.

    ``edges`` lists both directions of every control edge as ``[source, target, role,
    direction]``. Role 0 is a tube and 1 a connector. Direction is +1 along the actuator,
    -1 against it, and 0 where no actuator drives the edge.
    """
    graph = model.control_graph
    if not graph.enabled:
        raise ValueError("The controller needs a model with control-graph metadata.")
    controller = NodeVelocityController(
        model.model,
        model.xml,
        model.node_names,
        model.site_to_node,
        model.external_actuator_ids,
    )
    index = controller.node_index

    oriented: dict[tuple[str, str], int] = {}
    for actuator in graph.actuator_edges:
        for pair, sign in (
            ((actuator.from_node, actuator.to_node), 1),
            ((actuator.to_node, actuator.from_node), -1),
        ):
            if oriented.setdefault(pair, sign) != sign:
                raise ValueError(f"Ambiguous actuator direction between {pair}.")

    edges = []
    for edge in graph.edges:
        source, target = index[edge.from_node], index[edge.to_node]
        role = 1 if edge.type == "connector" else 0
        sign = 0 if role else oriented.get((edge.from_node, edge.to_node), 0)
        edges.append([source, target, role, sign])
        edges.append([target, source, role, -sign])

    return {
        "node_bodies": model.node_names,
        "control_nodes": [
            model.node_names.index(graph.control_node_to_physical_node[name])
            for name in controller.node_names
        ],
        "active": (~controller.passive_node_mask).astype(int).tolist(),
        "edges": edges,
        "tubes": _tubes(len(controller.node_names), edges),
        "actuators": [
            {
                "name": model.model.actuator(edge.actuator_id).name,
                "from": index[edge.from_node],
                "to": index[edge.to_node],
            }
            for edge in controller.edges
        ],
        "structural_edges": [
            [model.node_names.index(a), model.node_names.index(b)]
            for a, b in model.structural_edges
        ],
        "size": np.asarray(model.initial_bounding_box_dimensions, dtype=float).tolist(),
        "initial_rigidity": float(model.initial_critical_eig),
    }


def _tubes(node_count: int, edges: list[list[int]]) -> list[list[int]]:
    """Group control nodes that share a tube. Connector edges never join two tubes."""
    parents = list(range(node_count))

    def root(node: int) -> int:
        while parents[node] != node:
            node = parents[node]
        return node

    for source, target, role, _ in edges:
        if role == 0:
            parents[root(target)] = root(source)
    groups: dict[int, list[int]] = {}
    for node in range(node_count):
        groups.setdefault(root(node), []).append(node)
    return list(groups.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog_dir", type=Path)
    catalog_dir = parser.parse_args().catalog_dir
    manifest = json.loads((catalog_dir / "manifest.json").read_text(encoding="utf-8"))
    arguments = manifest["arguments"]
    count = 0
    for record in manifest["presets"]:
        if record["status"] != "ok":
            continue
        name = record["name"]
        nodes, structure = get_preset_definition(name, scale=arguments["scale"])
        spec = get_mujoco_spec(nodes, structure, realistic=arguments["realistic"])
        if spec.assets:
            raise ValueError(f"{name} requires additional assets for the browser")
        xml_path = catalog_dir / "models" / f"{name}.xml"
        save_xml(spec, xml_path)
        graph = controller_graph(MujocoModel(xml_path))
        xml_path.with_suffix(".json").write_text(
            json.dumps(graph, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        count += 1
        if count % 25 == 0:
            print(f"Exported {count} catalog models", flush=True)
    print(f"Exported {count} catalog models")


if __name__ == "__main__":
    main()
