from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_truss_gen import get_mujoco_spec
from mujoco_truss_gen.mujoco_model.controllers import NodeVelocityController
from mujoco_truss_gen.mujoco_model.model import MujocoModel

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ("tetrahedron", "octahedron", "henneberg_n7_1tube_3", "usevitch_1514879")


def _export_tool():
    spec = importlib.util.spec_from_file_location(
        "export_catalog_models", ROOT / "tools" / "export_catalog_models.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(name: str) -> MujocoModel:
    return MujocoModel(get_mujoco_spec(name, realistic=False))


def test_browser_controller_matches_python() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed; browser parity test cannot run.")

    controller_graph = _export_tool().controller_graph
    rng = np.random.default_rng(4)
    robots = []
    expected = []
    for name in ROBOTS:
        model = _model(name)
        graph = controller_graph(model)
        model.data.qpos[:] += rng.uniform(-0.08, 0.08, model.model.nq)
        mujoco.mj_forward(model.model, model.data)
        commands = rng.uniform(-1.0, 1.0, len(graph["control_nodes"]))
        controller = NodeVelocityController(
            model.model,
            model.xml,
            model.node_names,
            model.site_to_node,
            model.external_actuator_ids,
        )
        robots.append(
            {
                "robot": graph,
                "positions": model.get_node_position_matrix().ravel().tolist(),
                "commands": commands.tolist(),
            }
        )
        expected.append((model.collapse_check(), controller.transform(commands * 0.05)))

    controller = json.loads(
        (ROOT / "tests" / "data" / "robot_web_controller.json").read_text(encoding="utf-8")
    )
    controller["graph"] = controller_graph(_model(controller["robot"]))
    completed = subprocess.run(
        [node, str(ROOT / "tests" / "robot_web_runner.mjs")],
        input=json.dumps({"robots": robots, "controller": controller}),
        text=True,
        capture_output=True,
        check=True,
    )
    web = json.loads(completed.stdout)

    for result, (rigidity, actuators) in zip(web["robots"], expected, strict=True):
        assert result["rigidity"] == pytest.approx(rigidity, abs=1e-9)
        np.testing.assert_allclose(result["actuators"], actuators, atol=1e-12)
    np.testing.assert_allclose(web["actions"], controller["actions"], atol=2e-5)
    assert np.max(np.abs(web["actions"])) > 0.1


def test_robot_page_is_linked_and_uses_the_pinned_mujoco() -> None:
    catalog = (ROOT / "preset_catalog" / "index.html").read_text(encoding="utf-8")
    links = (ROOT / "preset_catalog" / "live-preview.mjs").read_text(encoding="utf-8")
    page = (ROOT / "preset_catalog" / "robot.html").read_text(encoding="utf-8")
    fetch = (ROOT / "tools" / "fetch_browser_mujoco.sh").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert 'src="live-preview.mjs"' in catalog
    assert "robot.html#" in links
    assert 'id="controller" type="checkbox" checked' in page
    version = re.search(r"^version=(\S+)$", fetch, re.MULTILINE).group(1)
    assert f'"mujoco=={version}"' in project


def test_web_viewer_version_is_the_same_everywhere() -> None:
    tool = (ROOT / "tools" / "export_browser_viewer.py").read_text(encoding="utf-8")
    version = re.search(r'^VIEWER_VERSION = "(\S+)"', tool, re.MULTILINE).group(1)

    for path in (".github/workflows/pages.yml", "README.md"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert re.findall(r"--with mujoco==(\S+)", text) == [version]
