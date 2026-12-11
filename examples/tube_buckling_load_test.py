"""Run the paper's two three-point loading cases and optionally record MuJoCo video."""

import argparse
import csv
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from mujoco_truss_gen import (
    MujocoModel,
    TrussPhysicalParameters,
    get_mujoco_spec,
    get_octahedron_definition,
)
from mujoco_truss_gen.mujoco_model.tube_buckling import BucklingTruss, TubeBending

PAPER_CASES = ((28, 27.22), (56, 71.67))
LOAD_INCREMENT_KG = 3 * 5 * 0.45359237
GRAVITY = 9.81
FPS = 24
VIDEO_SPEED = 2
BUCKLING_PLAYBACK_SPEED = 0.35
WIDTH, HEIGHT = 1024, 576
VIEW_WIDTH = 720
FOLD_HEIGHT_FRACTION = 0.75
FOLD_HOLD_S = 0.30


def make_base_model() -> MujocoModel:
    nodes, _ = get_octahedron_definition(scale=1.2709444444444444)
    # Match the physical octahedron's opposite vertex pairs and roller routing.
    nodes["node_5"], nodes["node_6"] = nodes["node_6"], nodes["node_5"]
    triangles = {
        "triangle_1": ["node_1", "node_2", "node_3", "node_2"],
        "triangle_2": ["node_2", "node_4", "node_5", "node_2"],
        "triangle_3": ["node_5", "node_3", "node_6", "node_3"],
        "triangle_4": ["node_4", "node_6", "node_1", "node_1"],
    }
    params = TrussPhysicalParameters(
        active_node_mass=1.98,
        passive_node_mass=1.0,
        connector_rod_length=0.2886751345948129,
        default_edge_tendon_range=[0.5, 2.0],
        hinge_damping=3.0,
        hinge_force_range=[-100.0, 100.0],
        hinge_position_kp=140.0,
        realistic_actuator_kp=9000.0,
        realistic_actuator_nominal_mass=1.98,
    )
    return MujocoModel(get_mujoco_spec(nodes, triangles, realistic=True, physical_params=params))


def loads_for_case(paper_payload_kg: float) -> list[float]:
    weights = np.arange(LOAD_INCREMENT_KG, 110.0, LOAD_INCREMENT_KG)
    weights = weights[np.abs(weights - paper_payload_kg) >= 0.01]
    return [0.0, *sorted([*weights, paper_payload_kg])]


def add_scene_segment(scene, start, end, radius, color, kind):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
    mujoco.mjv_connector(geom, kind, radius, start, end)
    scene.ngeom += 1


class Video:
    def __init__(self, path: Path):
        from PIL import Image, ImageDraw, ImageFont

        self.image = Image
        self.draw = ImageDraw
        self.font = {size: ImageFont.load_default(size=size) for size in (16, 18, 24, 36, 52)}
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{WIDTH}x{HEIGHT}",
                "-framerate",
                str(FPS),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def render(
        self,
        renderer,
        tube,
        camera,
        top,
        pressure,
        paper_load,
        load,
        height_loss,
        status,
        speed=VIDEO_SPEED,
        frames=1,
    ):
        renderer.update_scene(tube.data, camera=camera)
        angles = tube.bend_angles()
        wrinkled = angles >= tube.wrinkle_angles()
        for points, is_wrinkled in zip(tube.data.site_xpos[tube.site_ids], wrinkled, strict=True):
            color = (1.0, 0.25, 0.08, 1.0) if is_wrinkled else (0.94, 0.91, 0.80, 1.0)
            for start, end in zip(points[:-1], points[1:], strict=True):
                add_scene_segment(
                    renderer.scene,
                    start,
                    end,
                    tube.bending.radius_m,
                    color,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                )
        if load > 0:
            for position in tube.data.xpos[top]:
                down = position - np.array([0.0, 0.0, 0.09 + min(load / 210, 0.30)])
                add_scene_segment(
                    renderer.scene,
                    position,
                    down,
                    0.019,
                    (1.0, 0.82, 0.2, 1.0),
                    mujoco.mjtGeom.mjGEOM_ARROW,
                )
        canvas = self.image.new("RGB", (WIDTH, HEIGHT), "#101c23")
        canvas.paste(self.image.fromarray(renderer.render()), (0, 0))
        draw = self.draw.Draw(canvas)
        x = VIEW_WIDTH + 24
        items = (
            (26, "SPHERICAL MIDSPAN JOINTS", 16, "#a5bcc6"),
            (54, f"{pressure} kPa", 52, "white"),
            (138, "Applied payload", 18, "#a5bcc6"),
            (161, f"{load:5.1f} kg", 36, "white"),
            (230, "Paper-reported payload", 18, "#a5bcc6"),
            (254, f"{paper_load:.2f} kg", 24, "white"),
            (305, f"Largest tube bend   {np.degrees(angles.max()):4.1f}°", 16, "white"),
            (330, f"Top-height loss       {height_loss * 100:4.1f}%", 16, "white"),
            (
                355,
                f"Stiffness scales as 1/L^{tube.bending.length_exponent}",
                16,
                "#a5bcc6",
            ),
            (388, status, 18, "#ff8255" if "fold" in status.lower() else "#d9e7ea"),
            (474, "Orange tubes  ·  wrinkle onset", 16, "#ff8255"),
            (501, "Gold arrows  ·  applied loads", 16, "#ffd65c"),
            (535, f"Sim time {tube.data.time:5.1f} s  ·  {speed:g}x", 16, "#a5bcc6"),
        )
        for y, label, size, color in items:
            draw.text((x, y), label, fill=color, font=self.font[size])
        pixels = canvas.tobytes()
        for _ in range(frames):
            self.process.stdin.write(pixels)

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("ffmpeg failed to write the simulation video.")


def run_case(
    base, bending: TubeBending, paper_load, hold, video, records, bend_limit_deg=None, timestep=None
):
    limit = 1.22 if bend_limit_deg is None else np.radians(bend_limit_deg)
    tube = BucklingTruss(base, bending, assembled_mass_kg=26.0, bend_limit_rad=limit)
    if timestep is not None:
        tube.model.opt.timestep = timestep
    tube.truss.reset(np.random.default_rng(1))
    pressure = bending.pressure_kpa
    top = np.array([tube.model.body(f"connector_ball_node_{i}").id for i in (4, 5, 6)])
    dt = tube.model.opt.timestep
    tube.model.vis.global_.offwidth = VIEW_WIDTH
    tube.model.vis.global_.offheight = HEIGHT
    renderer = mujoco.Renderer(tube.model, HEIGHT, VIEW_WIDTH) if video else None
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.55, 0.25, 0.80)
    camera.distance, camera.azimuth, camera.elevation = 3.8, 145, -17
    if renderer:
        tube.model.geom_rgba[tube.span_geom_ids, 3] = 0.0
        bodies = [
            tube.truss.node_body_ids[name]
            for name in tube.truss.control_graph.passive_control_node_names
        ]
        mask = np.isin(tube.model.geom_bodyid, bodies)
        tube.model.geom_matid[mask] = -1
        tube.model.geom_rgba[mask] = (0.98, 0.53, 0.06, 1)
    try:
        last_stable = 0.0
        first_wrinkle = None
        reference_height = None
        fold_duration = 0.0
        last_frame_time = -1.0
        previous_load = 0.0
        for load in loads_for_case(paper_load):
            peak_bend = peak_wrinkle_ratio = height_loss = 0.0
            status = "Settling" if load == 0 else "Holding payload"
            for step in range(round((2.0 if load == 0 else hold) / dt)):
                # The paper does not specify how abruptly the masses were hung.
                # Ease each increment in for 0.25 s to avoid an impulse.
                ramp = min(step * dt / 0.25, 1.0)
                applied = previous_load + ramp * (load - previous_load)
                tube.data.xfrc_applied[top, 2] = -applied * GRAVITY / len(top)
                tube.step()
                height = float(tube.data.xpos[top, 2].mean())
                bends = tube.bend_angles()
                current_wrinkle_ratio = float((bends / tube.wrinkle_angles()).max())
                peak_bend = max(peak_bend, float(bends.max()))
                peak_wrinkle_ratio = max(peak_wrinkle_ratio, current_wrinkle_ratio)
                if reference_height is not None:
                    height_loss = 1.0 - height / reference_height
                    fold_duration = (
                        fold_duration + dt if height_loss >= 1 - FOLD_HEIGHT_FRACTION else 0.0
                    )
                if first_wrinkle is None and current_wrinkle_ratio >= 1.0:
                    first_wrinkle = applied
                if np.any(tube.data.warning.number) or not np.isfinite(tube.data.qpos).all():
                    status = "Numerical warning"
                    break
                if fold_duration >= FOLD_HOLD_S:
                    status = "Fold criterion reached"
                    break
                if renderer:
                    speed = BUCKLING_PLAYBACK_SPEED if current_wrinkle_ratio >= 0.8 else VIDEO_SPEED
                    if tube.data.time - last_frame_time >= speed / FPS:
                        video.render(
                            renderer,
                            tube,
                            camera,
                            top,
                            pressure,
                            paper_load,
                            applied,
                            height_loss,
                            status,
                            speed=speed,
                        )
                        last_frame_time = tube.data.time
            if load == 0:
                reference_height = height
            # A collapse that starts in the last FOLD_HOLD_S of a step never
            # trips the timer, so also judge each step by its final height.
            if status == "Holding payload" and height_loss >= 1 - FOLD_HEIGHT_FRACTION:
                status = "Fold criterion reached"
            if status in ("Holding payload", "Settling"):
                last_stable = load
                status = "Held"
            records.append(
                {
                    "pressure_kpa": pressure,
                    "paper_payload_kg": paper_load,
                    "test_payload_kg": load,
                    "applied_payload_kg": applied,
                    "status": status,
                    "time_s": tube.data.time,
                    "mean_top_height_m": height,
                    "top_height_loss_pct": 100 * height_loss,
                    "peak_bend_deg": np.degrees(peak_bend),
                    "nominal_wrinkle_onset_deg": np.degrees(bending.wrinkle_angle_rad),
                    "length_exponent": bending.length_exponent,
                    "peak_wrinkle_ratio": peak_wrinkle_ratio,
                    "first_wrinkle_payload_kg": first_wrinkle,
                }
            )
            if status != "Held":
                break
            previous_load = load
        if renderer and status != "Numerical warning":
            video.render(
                renderer,
                tube,
                camera,
                top,
                pressure,
                paper_load,
                applied,
                height_loss,
                status,
                speed=speed,
                frames=FPS,
            )
        onset = "none" if first_wrinkle is None else f"{first_wrinkle:.2f} kg"
        print(
            f"{pressure} kPa | last held {last_stable:.2f} kg | "
            f"{status.lower()} at {applied:.2f} kg | first wrinkle {onset}",
            flush=True,
        )
    finally:
        if renderer:
            renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wrinkle-angle",
        type=float,
        default=0.19,
        help="Trial onset angle at the nominal span length, in radians.",
    )
    parser.add_argument(
        "--length-exponent",
        type=int,
        choices=(1, 2),
        default=1,
        help="Use midpoint stiffness proportional to 1/L or 1/L².",
    )
    parser.add_argument(
        "--hold", type=float, default=1.50, help="Simulation seconds per load step."
    )
    parser.add_argument(
        "--post-wrinkle-model",
        choices=("linear", "saturating"),
        default="linear",
        help="Saturating approaches the collapse moment pi p r^3.",
    )
    parser.add_argument(
        "--post-wrinkle-slope",
        type=float,
        default=0.06,
        help="Post-wrinkle slope as a fraction of the intact secant stiffness.",
    )
    parser.add_argument(
        "--bend-limit-deg",
        type=float,
        help="Midspan joint limit (default 1.22 rad = 69.9). 150 keeps the limit from carrying load after a kink.",
    )
    parser.add_argument(
        "--timestep", type=float, help="Override the 1 ms step (0.5 ms is converged)."
    )
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--video", type=Path, help="Write MP4 using MuJoCo OpenGL and ffmpeg.")
    args = parser.parse_args()
    if not np.isfinite(args.hold) or args.hold < 0.25 + FOLD_HOLD_S:
        parser.error("--hold must be finite and long enough to ramp and evaluate the load.")
    base = make_base_model()
    video = Video(args.video) if args.video else None
    records = []
    try:
        for pressure, paper_load in PAPER_CASES:
            bending = TubeBending(
                pressure,
                wrinkle_angle_rad=args.wrinkle_angle,
                length_exponent=args.length_exponent,
                post_wrinkle_model=args.post_wrinkle_model,
                post_wrinkle_stiffness_fraction=args.post_wrinkle_slope,
            )
            run_case(
                base,
                bending,
                paper_load,
                args.hold,
                video,
                records,
                bend_limit_deg=args.bend_limit_deg,
                timestep=args.timestep,
            )
    finally:
        if video:
            video.close()
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
