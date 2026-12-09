import mujoco
import numpy as np
import pytest
from examples.tube_buckling_load_test import make_base_model

from mujoco_truss_gen.mujoco_model.tube_buckling import BucklingTruss, TubeBending


@pytest.mark.parametrize("exponent", [1, 2])
def test_wrinkle_moment_and_length_stiffness(exponent):
    law = TubeBending(28, length_exponent=exponent)
    high_pressure = TubeBending(56, length_exponent=exponent)
    ratios = np.array([0.75, 1.0, 1.25])
    small_bends = np.tile([0.04, 0.0], (3, 1))
    torque = law.restoring_torque(small_bends, ratios)
    np.testing.assert_allclose(torque[:, 0] * ratios**exponent, torque[1, 0])
    np.testing.assert_allclose(high_pressure.restoring_torque(small_bends, ratios), 2 * torque)

    onset = law.wrinkle_angles(ratios)
    bends = np.column_stack((np.zeros_like(onset), onset))
    onset_torque = law.restoring_torque(bends, ratios)
    np.testing.assert_allclose(onset_torque[:, 1], -law.wrinkle_moment_nm)
    np.testing.assert_allclose(
        law.restoring_torque(2 * bends, ratios),
        (1 + law.post_wrinkle_stiffness_fraction) * onset_torque,
    )


@pytest.fixture(scope="module")
def base():
    return make_base_model()


def test_spherical_joint_torque_is_isotropic_and_excludes_axial_twist(base):
    tube = BucklingTruss(base, TubeBending(28), assembled_mass_kg=26)
    assert tube.model.joint("tube_span_0_bend").type[0] == mujoco.mjtJoint.mjJNT_BALL

    angle = 0.25
    directions = np.array([[1, 0, 0], [0, 1, 0], [0.6, 0.8, 0], [0, 0, 1]])
    quaternions = np.column_stack((np.full(4, np.cos(angle / 2)), np.sin(angle / 2) * directions))
    tube.data.qpos[tube.bend_qpos[:4]] = quaternions
    tube.apply_bending_torque()
    np.testing.assert_allclose(tube.bend_angles()[:4], [angle, angle, angle, 0])
    # Verify equal torque at the same developed length and no axial restoring moment.
    tube.data.ten_length[tube.span_tendon_ids] = tube.nominal_lengths
    tube.apply_bending_torque()
    torque = tube.data.qfrc_applied[tube.bend_dof[:4]].copy()
    np.testing.assert_allclose(torque[:3], np.linalg.norm(torque[0]) * -directions[:3])
    np.testing.assert_array_equal(torque[3], [0, 0, 0])

    tube.data.qpos[tube.bend_qpos[:4]] = -quaternions
    tube.apply_bending_torque()
    np.testing.assert_allclose(tube.data.qfrc_applied[tube.bend_dof[:4]], torque)


@pytest.mark.parametrize("out_of_plane", [False, True], ids=["in-plane", "out-of-plane"])
def test_span_buckles_under_transverse_force(base, out_of_plane):
    tube = BucklingTruss(base, TubeBending(28, wrinkle_angle_rad=0.19), assembled_mass_kg=26)
    tube.model.opt.gravity[:] = 0
    span = tube.edges.index(("node_1", "node_2"))
    start, middle, end = tube.data.site_xpos[tube.site_ids[span]]
    chord = end - start
    normal = np.cross(chord, tube.data.site("node_3").xpos - start)
    direction = normal if out_of_plane else np.cross(normal, chord)
    direction /= np.linalg.norm(direction)

    mid_body = tube.model.body(f"tube_span_{span}_elbow").id
    for step in range(600):
        tube.data.xfrc_applied[mid_body, :3] = min(step / 300, 1) * 30 * direction
        tube.step()

    assert tube.bend_angles()[span] > tube.wrinkle_angles()[span]
    assert not np.any(tube.data.warning.number)


def test_variable_length_actuation_preserves_perimeter(base):
    tube = BucklingTruss(base, TubeBending(28, length_exponent=2), assembled_mass_kg=26)
    actuators = tube.truss.external_actuator_ids
    assert len(actuators) == 8
    assert len(tube.edges) == 12
    assert tube.model.body_mass.sum() == pytest.approx(26)
    for _ in range(1000):
        tube.step()

    actuator = actuators[0]
    target = tube.model.actuator_actadr[actuator]
    tendon = tube.model.actuator_trnid[actuator, 0]
    perimeter = tube.model.eq_type == mujoco.mjtEq.mjEQ_TENDON
    tendon_a = tube.model.eq_obj1id[perimeter]
    tendon_b = tube.model.eq_obj2id[perimeter]
    initial_perimeters = tube.data.ten_length[tendon_a] + tube.data.ten_length[tendon_b]
    initial_target = tube.data.act[target]
    initial_length = tube.data.ten_length[tendon]
    span = np.flatnonzero(tube.span_tendon_ids == tendon).item()
    initial_onset = tube.wrinkle_angles()[span]
    commands = np.zeros(len(actuators))
    commands[0] = 0.05
    tube.truss.set_external_ctrl(commands)
    for _ in range(400):
        tube.step()

    assert tube.data.act[target] - initial_target == pytest.approx(0.02)
    assert tube.data.ten_length[tendon] - initial_length > 0.005
    assert tube.wrinkle_angles()[span] > initial_onset
    final_perimeters = tube.data.ten_length[tendon_a] + tube.data.ten_length[tendon_b]
    np.testing.assert_allclose(final_perimeters, initial_perimeters, rtol=0, atol=0.005)
    assert not np.any(tube.data.warning.number)
    assert np.isfinite(tube.data.qpos).all()
