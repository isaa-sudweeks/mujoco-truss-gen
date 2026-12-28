# mujoco-truss-gen

`mujoco-truss-gen` is a Python package for generating MuJoCo models and
Gymnasium-style environments for triangle-based isoperimetric truss robots.

Browse the [rendered preset catalog](https://isaa-sudweeks.github.io/mujoco-truss-gen/),
ranked by initial worst-case rigidity index.

The package is intended for members of the isoperimetric robot research workflow
who need a shared, installable source of MuJoCo robot models instead of copying
model-generation code between reinforcement learning, planning, simulation, and
optimization projects.

## Status

This repository is an internal lab prototype. It has a working installable
package, built-in structure presets, a small public API, and tests that verify
basic model generation and environment stepping. The API may still change before
the package is treated as stable research infrastructure.

Supported workflows include:

- Generate MuJoCo `MjSpec` models for triangle-based truss structures.
- Use built-in `"octahedron"`, `"icosahedron"`, `"solar_array"`,
  `"tetrahedron"`, Usevitch et al. triangle-decomposable graph presets, and
  Henneberg routed continuous-tendon graph presets.
- Build abstract slide-joint models or realistic triangle-body models.
- Save generated MuJoCo XML.
- Wrap generated models in Gymnasium-compatible environments.
- Generate configurable flat, sloped, stair, wave, and rough height-field terrain.
- Convert STL meshes into experimental routed-tube shape dictionaries.

## Installation

After a release has been published to PyPI:

```bash
python -m pip install mujoco-truss-gen
```

The optional MJX-Warp backend requires an NVIDIA CUDA GPU and is installed
separately so ordinary MuJoCo/MJX-JAX users do not pull in Warp:

```bash
python -m pip install "mujoco-truss-gen[warp]"
```

For local development from a clone:

```bash
git clone https://github.com/isaa-sudweeks/mujoco-truss-gen.git
cd mujoco-truss-gen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

The package requires Python 3.10 or newer and installs these runtime
dependencies:

- `gymnasium`
- `mujoco`
- `networkx`
- `numpy`
- `scipy`

Install the optional interactive terrain figures with:

```bash
python -m pip install "mujoco-truss-gen[terrain]"
```

## Quick Start

Follow the [first robot tutorial](docs/first-robot.md) to build, simulate, and
view a truss, or browse the [documentation site](https://isaa-sudweeks.github.io/mujoco-truss-gen/docs/).

Generate the built-in octahedron model:

```python
from mujoco_truss_gen import get_mujoco_spec

spec = get_mujoco_spec("octahedron", realistic=False)
model = spec.compile()
```

Generate the same robot on deterministic rough terrain:

```python
from mujoco_truss_gen import TerrainConfig, get_mujoco_spec

spec = get_mujoco_spec(
    "octahedron",
    realistic=False,
    terrain=TerrainConfig(
        kind="rough",
        amplitude=0.15,
        feature_size=0.8,
        seed=7,
    ),
)
```

Save generated XML:

```python
from mujoco_truss_gen import get_mujoco_spec, save_xml

spec = get_mujoco_spec("octahedron", realistic=False)
xml_path = save_xml(spec, "octahedron.xml")
```

Run one Gymnasium step:

```python
import numpy as np

from mujoco_truss_gen import MujocoRelativeObsEnv, TrussEnvConfig, get_mujoco_spec

spec = get_mujoco_spec("octahedron", realistic=False)
env = MujocoRelativeObsEnv(
    TrussEnvConfig(
        model_source=spec,
        max_steps=1_000,
        nsubsteps=4,
        speed=0.01,
    )
)

obs, info = env.reset(seed=0)
action = np.zeros(env.action_space.shape, dtype=np.float32)
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

Open the built-in octahedron model from the command line:

```bash
python -m mujoco_truss_gen.generate_mujoco_model
```

On macOS, MuJoCo's passive viewer may require running viewer scripts with
`mjpython` instead of the standard `python` executable.

Render a searchable catalog of every distinct registered preset, ranked by its
initial worst-case rigidity index:

```bash
.venv/bin/mjpython tools/render_preset_catalog.py
```

The command writes the files deployed to the public
[preset catalog](https://isaa-sudweeks.github.io/mujoco-truss-gen/):
`preset_catalog/index.html`, full-resolution PNGs, and a JSON manifest. It checkpoints
after every preset, so rerunning the command resumes an interrupted first-time build.
Use `--realistic` for realistic connector geometry, `--overwrite` to rebuild existing
entries, or `--include-aliases` to include the unsuffixed Henneberg names that alias
variant `_1`.

Click a preset thumbnail on the published catalog to watch one general
controller drive that robot. The page runs MuJoCo's WebAssembly build and the
controller in the browser and draws the robot with MuJoCo's own web viewer.
Buttons switch the controller off, pause, start over, push the robot, or pick
another one. Each robot page also links to the same model in MuJoCo Live. The
GitHub Pages workflow exports the MJCF and control graph of every rendered
preset, using the scale and geometry settings saved in the catalog manifest.

The physics uses the MuJoCo version that this package pins. The web viewer only
ships with MuJoCo 4, so a separate step adds it and hands it nothing but poses.

The controller is the GNN actor from
[GNN-SAC](https://github.com/isaa-sudweeks/GNN-SAC). To publish or replace it,
export a checkpoint with PyTorch installed and commit the result. Without that
file the robots stand still:

```bash
python tools/export_live_controller.py eval_step_N.agent.pt preset_catalog/controller.safetensors
```

To try the robot pages locally, build the site in a new folder and serve it:

```bash
cp -a preset_catalog site
python tools/export_catalog_models.py site
tools/fetch_browser_mujoco.sh site
uv run --no-project --with mujoco==4.2.0 python tools/export_browser_viewer.py site
python -m http.server --directory site
```

The same site includes an interactive [terrain explorer](https://isaa-sudweeks.github.io/mujoco-truss-gen/terrain.html)
that previews every height-field family and produces a copyable `TerrainConfig`.

A [training distribution](https://isaa-sudweeks.github.io/mujoco-truss-gen/distribution.html)
page plots how the presets span topology space, to help choose training robots for a
generalist controller. Rebuild its data after changing presets (takes a few minutes):

```bash
.venv/bin/python tools/build_training_distribution.py
```

Routed continuous-tube presets such as `tetrahedron` are all-edge-actuated models
whose route tendons softly constrain each tube to its initial total length. They
also support `realistic=True`, which clones
shared routed node occurrences and connects them through in-plane bisector rods.
Use `MujocoNodeVelocityCommandEnv` for node-level scalar velocity commands that
are mapped through the route incidence matrix to edge actuator commands. For
manual testing, `view_node_velocity_terminal(spec)` opens the MuJoCo viewer and
accepts terminal commands such as `set node_2 0.01`, `show`, `zero`, and `quit`.
Henneberg routed graph presets such as `henneberg_n8_2tube_1` are generated
from H1/H2 minimally rigid graph candidates, decomposed into continuous routed
tendons, and accepted only after a deterministic 3D embedding passes an
infinitesimal-rigidity check. The unsuffixed names, such as `henneberg_n8_2tube`,
are aliases for variant `_1`.

## Documentation

- [Model generation](docs/model-generation.md): custom trusses, routed shape
  dictionaries, model modes, and generation helper contracts.
- [Environments](docs/environments.md): environment constructors, actions,
  observations, rewards, rendering, and `TrussEnvConfig`.
- [STL import](docs/stl-import.md): optional STL-to-routed-tube conversion and
  preview behavior.
- [GNN utilities](docs/gnn-utilities.md): extracting graph features and edge
  indices for PyTorch Geometric workflows.
- [Height-field terrain](docs/terrain.md): terrain families, physical parameters,
  safe spawning, native/MJX behavior, and interactive figures.
- [Development](docs/development.md): local setup, tests, linting, formatting,
  and package builds.
- [MJX-Warp benchmark](docs/benchmarks/mjx_warp.md): compatibility gates,
  reproducible ORC benchmark commands, and the pending adoption decision.
- [Releasing](docs/releasing.md): automated and manual PyPI release steps.
- [Roadmap](docs/roadmap.md): known limitations and planned work.

## Example

Start from the included custom-truss example:

```bash
python examples/custom_truss.py
```

## Citation

There is no formal citation for this package yet.

The Usevitch graph presets are based on:

Nathan Usevitch, Isaac Weaver, and James Usevitch. "Triangle-Decomposable
Graphs for Isoperimetric Robots." arXiv:2505.01624, 2025.
<https://arxiv.org/abs/2505.01624>

## License

This project is distributed under the BSD-3-Clause license. See `LICENSE` for
the full license text.
