// One catalog robot in MuJoCo's WebAssembly build, stepped the way the controller was trained.
import { actuatorCommands, buildGraph, observe, rigidityRatio } from "./truss-policy.mjs";

const RESET_NOISE = 0.005;
const COLLAPSED = 0.01; // Share of the starting rigidity at which training ended an episode.
const SUBSTEPS_PER_CHECK = 5;
const PUSH = 1.5; // How fast a push tips the robot, in rad/s.

export class TrussSimulation {
  constructor(mujoco, xml, robot, policy = null) {
    this.mujoco = mujoco;
    this.robot = robot;
    this.policy = policy;
    this.controlled = Boolean(policy);
    this.graph = buildGraph(robot);
    this.model = mujoco.MjModel.from_xml_string(xml);
    this.data = new mujoco.MjData(this.model);
    this.timestep = this.model.opt.timestep;
    this.bodyIds = robot.node_bodies.map((name) => this.model.body(name).id);
    this.actuators = robot.actuators.map(({ name }) => {
      const id = this.model.actuator(name).id;
      return {
        id,
        state: this.model.actuator_actadr[id],
        tendon: this.model.actuator_trnid[id * 2],
        low: this.model.actuator_ctrlrange[id * 2],
        high: this.model.actuator_ctrlrange[id * 2 + 1],
      };
    });
    this.positions = new Float64Array(this.bodyIds.length * 3);
    this.velocities = new Float64Array(this.bodyIds.length * 3);
    this.substepsPerCommand = policy ? policy.substeps : 100;
    this.reset();
  }

  reset(random = Math.random) {
    const { mujoco, model, data } = this;
    const noise = () => (2 * random() - 1) * RESET_NOISE;
    mujoco.mj_resetData(model, data);
    for (let index = 0; index < data.qpos.length; index += 1) data.qpos[index] += noise();
    for (let index = 0; index < data.qvel.length; index += 1) data.qvel[index] += noise();
    mujoco.mj_forward(model, data);
    // The actuators track tendon lengths, so start each one at its current length.
    for (const { state, tendon } of this.actuators) data.act[state] = data.ten_length[tendon];
    mujoco.mj_forward(model, data);
    this.substep = 0;
    this.collapsed = false;
    this.#read();
    this.rigidity = rigidityRatio(this.robot, this.positions);
    this.start = this.center();
  }

  /** Advance by one physics step. A new command goes out every `substepsPerCommand` steps. */
  step() {
    if (this.collapsed) return;
    if (this.substep % this.substepsPerCommand === 0) this.#command();
    this.mujoco.mj_step(this.model, this.data);
    this.substep += 1;
    if (this.substep % SUBSTEPS_PER_CHECK === 0) {
      this.#read();
      this.rigidity = rigidityRatio(this.robot, this.positions);
      this.collapsed = this.rigidity < COLLAPSED;
    }
  }

  /** Tip the robot in a random direction, over the node that is farthest that way. */
  push(random = Math.random) {
    const angle = 2 * Math.PI * random();
    const [x, y] = [Math.cos(angle), Math.sin(angle)];
    const along = this.bodyIds.map((_, node) => (
      this.positions[node * 3] * x + this.positions[node * 3 + 1] * y
    ));
    const edge = Math.max(...along);
    this.bodyIds.forEach((body, node) => {
      const dof = this.model.body_dofadr[body];
      const height = this.positions[node * 3 + 2];
      this.data.qvel[dof] += PUSH * height * x;
      this.data.qvel[dof + 1] += PUSH * height * y;
      this.data.qvel[dof + 2] += PUSH * (edge - along[node]);
    });
  }

  get time() { return this.substep * this.timestep; }

  /** Distance rolled along +x, the direction the controller was trained to move in. */
  get distance() { return this.center()[0] - this.start[0]; }

  center() {
    const count = this.positions.length / 3;
    const center = [0, 0, 0];
    this.positions.forEach((value, index) => { center[index % 3] += value / count; });
    return center;
  }

  dispose() {
    this.data.delete();
    this.model.delete();
  }

  #command() {
    let commands = new Float32Array(this.robot.control_nodes.length);
    if (this.policy && this.controlled) {
      observe(this.graph, this.positions, this.velocities, this.rigidity);
      commands = this.policy.act(this.graph);
    }
    const speeds = actuatorCommands(this.robot, commands, this.policy ? this.policy.speed : 0);
    this.actuators.forEach(({ id, low, high }, index) => {
      this.data.ctrl[id] = Math.min(Math.max(speeds[index], low), high);
    });
  }

  #read() {
    const { xpos, cvel } = this.data;
    this.bodyIds.forEach((body, node) => {
      for (let axis = 0; axis < 3; axis += 1) {
        this.positions[node * 3 + axis] = xpos[body * 3 + axis];
        this.velocities[node * 3 + axis] = cvel[body * 6 + 3 + axis];
      }
    });
  }
}
