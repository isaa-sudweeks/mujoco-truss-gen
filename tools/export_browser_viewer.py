"""Add MuJoCo's own web viewer to a built catalog, for the robot pages.

MuJoCo ships its viewer for browsers ready-made inside the ``mujoco`` package from version 4
on. This copies it into ``vendor/viewer/`` and writes ``models/NAME.bin`` for every exported
robot: the model as that viewer reads it, and one message with all its display settings. The
page only fills in the pose and the camera.

This package pins an older MuJoCo, so run the script on its own, after
``tools/export_catalog_models.py``:

    uv run --no-project --with mujoco==4.2.0 python tools/export_browser_viewer.py CATALOG_DIR
"""

import argparse
import gzip
import shutil
import struct
import zlib
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path

import mujoco
import numpy as np
from mujoco.studio.web import state_payload

VIEWER_VERSION = "4.2.0"  # The page depends on this version's message format.
CAMERA = struct.Struct("<iii4x3dddd")  # The start of mjvCamera.


def view_file(xml_path: Path) -> bytes:
    """Return the gzipped ``[model size][model][message]`` for one robot."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    if not np.all(model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE):
        raise ValueError(f"{xml_path.stem}: the page can only blend poses of sliding joints")
    # The simulated floor has no edge, so draw it without one too.
    model.geom("ground").size[:2] = 0.0

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = 1.0, 2.0, 3.0
    camera.distance, camera.azimuth, camera.elevation = 4.0, 5.0, 6.0
    bundle = state_payload.serialize_model_bundle(model)
    message = state_payload.serialize_state_payload(
        zlib.crc32(bundle),
        int(mujoco.mjtState.mjSTATE_QPOS),
        model.qpos0.astype("<f8").tobytes(),
        camera,
        mujoco.MjvPerturb(),
        mujoco.MjvOption(),
        model,
        [int(default) for _, default, _ in mujoco.mjRNDSTRING],
        [],
        state_payload.ViewerInputState(),
    )
    # robot-viewer.mjs writes to these places, so make sure that they are where it expects.
    pose_at = 24
    camera_at = pose_at + 8 * model.nq + 8
    pose = np.frombuffer(message, "<f8", model.nq, pose_at)
    if not np.array_equal(pose, model.qpos0) or CAMERA.unpack_from(message, camera_at)[3:] != (
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
    ):  # fmt: skip
        raise ValueError("The viewer's message format has changed; update robot-viewer.mjs")
    return gzip.compress(struct.pack("<I", len(bundle)) + bundle + message, 9, mtime=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog_dir", type=Path)
    catalog_dir = parser.parse_args().catalog_dir
    if mujoco.__version__ != VIEWER_VERSION:
        parser.error(f"needs mujoco=={VIEWER_VERSION}, not {mujoco.__version__}")

    viewer_dir = catalog_dir / "vendor" / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)
    client = files("mujoco_studio_wasm") / "dist"
    assets = [client / "web_client.js", client / "web_client.wasm"]
    materials = files("mujoco") / "assets"
    assets += [path for path in materials.iterdir() if path.suffix in {".filamat", ".ktx"}]
    assets.append(files("mujoco") / "studio" / "assets" / "AtkinsonHyperlegibleMono-Regular.ttf")
    package = distribution("mujoco-studio-wasm")
    assets += [package.locate_file(path) for path in package.files if "licenses" in path.parts]
    for asset in assets:
        shutil.copyfile(asset, viewer_dir / asset.name)

    robots = sorted((catalog_dir / "models").glob("*.xml"))
    for xml_path in robots:
        xml_path.with_suffix(".bin").write_bytes(view_file(xml_path))
    print(f"Added MuJoCo's web viewer and {len(robots)} robots to it")


if __name__ == "__main__":
    main()
