"""Native MuJoCo prototype for pressure-dependent bending of variable-length truss tubes."""

import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass

import mujoco
import numpy as np

from mujoco_truss_gen.mujoco_model.controllers import AngleBisectorController
from mujoco_truss_gen.mujoco_model.model import MujocoModel


@dataclass(frozen=True)
class TubeBending:
    """Reduced-order, circular pressurized tube with two bending directions."""

    pressure_kpa: float
    radius_m: float = 0.05
    # The paper gives neither bend stiffness nor the angle at first wrinkle.
    # This angle sets the trial secant stiffness at the nominal deployed length.
    wrinkle_angle_rad: float = 0.12
    post_wrinkle_stiffness_fraction: float = 0.06
    length_exponent: int = 1
    # "linear" keeps a constant post-wrinkle slope (the original prototype).
    # "saturating" bends that branch toward a collapse moment, by default the
    # inflated-beam (Comer-Levy) value pi p r^3, twice the wrinkle moment. The
    # exponential shape is a smooth surrogate that matches both anchor moments
    # and the post-wrinkle slope at onset, not the exact Comer-Levy curve.
    post_wrinkle_model: str = "linear"
    collapse_moment_ratio: float = 2.0

    def __post_init__(self) -> None:
        positive = (self.pressure_kpa, self.radius_m, self.wrinkle_angle_rad)
        if not all(math.isfinite(value) and value > 0 for value in positive):
            raise ValueError("Tube pressure, radius and wrinkle angle must be finite and positive.")
        if not 0 <= self.post_wrinkle_stiffness_fraction <= 1:
            raise ValueError("Post-wrinkle stiffness fraction must be between zero and one.")
        if self.length_exponent not in (1, 2):
            raise ValueError("Length exponent must be 1 or 2.")
        if self.post_wrinkle_model not in ("linear", "saturating"):
            raise ValueError('Post-wrinkle model must be "linear" or "saturating".')
        if not (math.isfinite(self.collapse_moment_ratio) and self.collapse_moment_ratio > 1):
            raise ValueError("Collapse moment ratio must be finite and greater than one.")

    @property
    def collapse_moment_nm(self) -> float:
        """Moment the saturating law approaches after wrinkling."""
        return self.collapse_moment_ratio * self.wrinkle_moment_nm

    @property
    def wrinkle_moment_nm(self) -> float:
        """Bending moment that first removes axial membrane tension on one side."""
        return 0.5 * math.pi * (1000 * self.pressure_kpa) * self.radius_m**3

    def wrinkle_angles(self, length_ratio: np.ndarray | float = 1.0) -> np.ndarray:
        """Onset angle at deployed length divided by nominal deployed length."""
        return self.wrinkle_angle_rad * np.asarray(length_ratio) ** self.length_exponent

    def restoring_torque(
        self, angle: np.ndarray, length_ratio: np.ndarray | float = 1.0
    ) -> np.ndarray:
        """Continuous restoring torque for a transverse rotation vector."""
        magnitude = np.linalg.norm(angle, axis=-1, keepdims=True)
        onset = self.wrinkle_angles(length_ratio)[..., np.newaxis]
        slope = self.wrinkle_moment_nm / onset
        intact = np.minimum(magnitude, onset)
        wrinkled = np.maximum(magnitude - onset, 0)
        if self.post_wrinkle_model == "linear":
            torque = slope * (intact + self.post_wrinkle_stiffness_fraction * wrinkled)
        else:
            reserve = self.collapse_moment_nm - self.wrinkle_moment_nm
            rate = self.post_wrinkle_stiffness_fraction * slope / reserve
            torque = slope * intact + reserve * -np.expm1(-rate * wrinkled)
        return -torque * angle / np.maximum(magnitude, 1e-12)


def _values(values: Iterable[float]) -> str:
    return " ".join(str(value) for value in values)


def _add_half(
    parent: ET.Element, name: str, length: float, radius: float, mass: float
) -> ET.Element:
    half = ET.SubElement(parent, "body", name=name)
    ET.SubElement(
        half,
        "joint",
        name=f"{name}_slide",
        type="slide",
        axis="0 0 1",
        range=_values((-0.28 * length, 0.45 * length)),
        damping="1.2",
    )
    ET.SubElement(
        half,
        "geom",
        name=f"{name}_geom",
        type="capsule",
        fromto=_values((0, 0, -length / 2, 0, 0, 0)),
        size=str(radius),
        mass=str(mass),
        contype="0",
        conaffinity="0",
        rgba="0.94 0.91 0.80 1",
    )
    return half


class BucklingTruss:
    """Opt-in native MuJoCo model for realistic triangle trusses with bendable spans.

    Each span starts at a roller, moves with two equal axial slides, and closes
    on the other roller via a ball connection. Existing actuator and perimeter
    tendons follow the developed path through the moving midpoint.
    """

    def __init__(
        self,
        base: MujocoModel,
        bending: TubeBending,
        assembled_mass_kg: float | None = None,
        bend_limit_rad: float = 1.22,
        bend_limit_solref: tuple[float, float] = (0.004, 1.0),
    ):
        self.bending = bending
        self.bend_limit_rad = bend_limit_rad
        if base.xml is None:
            raise ValueError("Tube buckling requires a realistic triangle truss with XML metadata.")
        root = ET.fromstring(base.xml)
        bodies = {body.get("name"): body for body in root.iter("body")}
        equality = root.find("equality")
        tendons = root.findall("./tendon/spatial")
        edge_tendons = [
            tendon for tendon in tendons if tendon.get("name", "").startswith("tendon_")
        ]
        connectors = [
            body for name, body in bodies.items() if name and name.startswith("connector_ball_")
        ]
        if not connectors or not edge_tendons or equality is None:
            raise ValueError("Tube buckling requires a realistic triangle truss.")

        self.edges: list[tuple[str, str]] = []
        for tendon in edge_tendons:
            sites = [site.attrib["site"] for site in tendon.findall("site")]
            if len(sites) != 2 or len(tendon) != 2:
                raise ValueError("Tube buckling requires straight two-site edge tendons.")
            self.edges.append((sites[0], sites[1]))

        joint_mass = 0.001
        # Without a measured total, add only lightweight span inertia.
        half_mass = 0.01
        if assembled_mass_kg is not None:
            extra_mass = assembled_mass_kg - base.model.body_mass.sum()
            half_mass = extra_mass / (4 * len(self.edges)) - joint_mass
            if not math.isfinite(half_mass) or half_mass <= 0:
                raise ValueError("Assembled mass must leave enough mass for the tube spans.")
            # Split unassigned mass equally between the spans and connectors.
            for connector in connectors:
                geom = connector.find("geom")
                geom.set(
                    "mass",
                    str(float(geom.get("mass")) + extra_mass / (2 * len(connectors))),
                )

        # Build against the nominal pose even if the caller has stepped the base.
        rest = mujoco.MjData(base.model)
        mujoco.mj_kinematics(base.model, rest)
        midpoint_sites = {}
        nominal_lengths = []
        for index, (tendon, (start, end)) in enumerate(zip(edge_tendons, self.edges, strict=True)):
            name = f"tube_span_{index}"
            start_site = rest.site(start)
            endpoint_vector = rest.site(end).xpos - start_site.xpos
            length = np.linalg.norm(endpoint_vector)
            nominal_lengths.append(length)
            if length <= 0:
                raise ValueError(f"Tube span {start} to {end} has zero nominal length.")
            start_body = base.model.site(start).bodyid[0]
            local_vector = rest.xmat[start_body].reshape(3, 3).T @ endpoint_vector
            quat = np.empty(4)
            mujoco.mju_quatZ2Vec(quat, local_vector / length)
            anchor = ET.SubElement(
                bodies[base.model.body(start_body).name],
                "body",
                name=f"{name}_anchor",
                pos=_values(base.model.site(start).pos),
                quat=_values(quat),
            )
            ET.SubElement(anchor, "joint", type="ball", damping="0.08")
            ET.SubElement(
                anchor,
                "inertial",
                pos="0 0 0",
                mass=str(joint_mass),
                diaginertia="0.00001 0.00001 0.00001",
            )
            proximal = _add_half(anchor, f"{name}_proximal", length, bending.radius_m, half_mass)
            proximal.set("pos", _values((0, 0, length / 2)))
            midpoint = f"{name}_mid"
            midpoint_sites[frozenset((start, end))] = midpoint
            ET.SubElement(proximal, "site", name=midpoint, size="0.005")
            elbow = ET.SubElement(proximal, "body", name=f"{name}_elbow")
            ET.SubElement(
                elbow,
                "joint",
                name=f"{name}_bend",
                type="ball",
                damping="0.45",
                limited="true",
                range=_values((0, bend_limit_rad)),
                solreflimit=_values(bend_limit_solref),
                solimplimit="0.95 0.99 0.001",
            )
            ET.SubElement(
                elbow,
                "inertial",
                pos="0 0 0",
                mass=str(joint_mass),
                diaginertia="0.00001 0.00001 0.00001",
            )
            distal = _add_half(elbow, f"{name}_distal", length, bending.radius_m, half_mass)
            distal.set("pos", _values((0, 0, length / 2)))
            tip = f"{name}_tip"
            ET.SubElement(distal, "site", name=tip, size="0.005")
            ET.SubElement(
                equality,
                "connect",
                site1=tip,
                site2=end,
                solref="0.01 1",
                solimp="0.97 0.995 0.002 0.5 2",
            )
            ET.SubElement(
                equality,
                "joint",
                joint1=f"{name}_proximal_slide",
                joint2=f"{name}_distal_slide",
                polycoef="0 1 0 0 0",
                solref="0.01 1",
            )
            tendon.insert(1, ET.Element("site", site=midpoint))
            tendon.set("rgba", "0 0 0 0")
            tendon.attrib.pop("material", None)

        for tendon in tendons:
            # The other spatial tendons are the two-edge perimeter constraints.
            if tendon in edge_tendons:
                continue
            sites = [site.attrib["site"] for site in tendon.findall("site")]
            if len(sites) != len(tendon):
                raise ValueError("Tube buckling supports only site-based spatial tendon routing.")
            for index in range(len(sites) - 2, -1, -1):
                midpoint = midpoint_sites.get(frozenset(sites[index : index + 2]))
                if midpoint is not None:
                    tendon.insert(index + 1, ET.Element("site", site=midpoint))

        spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
        # Passing a spec retains the original actuator metadata.
        self.truss = MujocoModel(spec)
        self.truss.structural_edges = self.edges
        # The angle-bisector controller must still see the original tube endpoints.
        self.truss.angle_bisector_controller = AngleBisectorController(self.model, base.xml)
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model.opt.timestep = 0.001
        bend_joints = [
            self.model.joint(f"tube_span_{index}_bend").id for index in range(len(self.edges))
        ]
        self.bend_qpos = self.model.jnt_qposadr[bend_joints, None] + np.arange(4)
        self.bend_dof = self.model.jnt_dofadr[bend_joints, None] + np.arange(3)
        self.span_geom_ids = np.array(
            [
                self.model.geom(f"tube_span_{index}_{half}_geom").id
                for index in range(len(self.edges))
                for half in ("proximal", "distal")
            ]
        )
        self.span_tendon_ids = np.array(
            [self.model.tendon(tendon.get("name")).id for tendon in edge_tendons]
        )
        self.nominal_lengths = np.asarray(nominal_lengths)
        self.site_ids = np.array(
            [
                [
                    self.model.site(site).id
                    for site in (start, midpoint_sites[frozenset((start, end))], end)
                ]
                for start, end in self.edges
            ]
        )

    @property
    def model(self) -> mujoco.MjModel:
        return self.truss.model

    @property
    def data(self) -> mujoco.MjData:
        return self.truss.data

    def _bend_axis_and_angle(self) -> tuple[np.ndarray, np.ndarray]:
        # MuJoCo uses child-frame angular DoFs for ball joints. The first two
        # components of parent +Z crossed with child +Z give the bend axis in
        # that frame, with magnitude sin(bend angle). Axial twist gives no bend.
        w, x, y, z = self.data.qpos[self.bend_qpos].T
        axis = 2 * np.column_stack((w * x + y * z, w * y - x * z))
        cosine = 1 - 2 * (x * x + y * y)
        sine = np.linalg.norm(axis, axis=1)
        return axis, np.arctan2(sine, cosine)

    def bend_angles(self) -> np.ndarray:
        """Midspan bend angle magnitudes, radians, one per span."""
        return self._bend_axis_and_angle()[1]

    def length_ratios(self) -> np.ndarray:
        """Developed tendon length divided by its nominal length, per span."""
        return self.data.ten_length[self.span_tendon_ids] / self.nominal_lengths

    def wrinkle_angles(self) -> np.ndarray:
        """Pressure-sensitive model's bend threshold at each deployed length."""
        return self.bending.wrinkle_angles(self.length_ratios())

    def apply_bending_torque(self) -> None:
        """Apply the restoring moment in the ball joint's local coordinates."""
        axis, angle = self._bend_axis_and_angle()
        rotation = axis * (angle / np.maximum(np.linalg.norm(axis, axis=1), 1e-12))[:, None]
        self.data.qfrc_applied[self.bend_dof[:, :2]] = self.bending.restoring_torque(
            rotation, self.length_ratios()
        )

    def step(self) -> None:
        """Advance one native physics step with bisector control and midpoint torque."""
        mujoco.mj_step1(self.model, self.data)
        self.truss.apply_angle_bisector_control()
        self.apply_bending_torque()
        mujoco.mj_step2(self.model, self.data)
