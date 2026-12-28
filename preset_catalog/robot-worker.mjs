// Runs the physics and the controller off the main thread, slightly ahead of what is on screen.
import loadMujoco from "./vendor/mujoco/mujoco.js";
import { TrussPolicy, readSafetensors } from "./truss-policy.mjs";
import { TrussSimulation } from "./truss-sim.mjs";

const FRAME_STEPS = 10;
const LEAD_SECONDS = 0.5;
const CONTROLLER = "controller.safetensors";

let simulation;
let shown = 0; // Simulated time that is on screen.
let round = 0; // Goes up at every reset, so late messages about the last round are ignored.
let scheduled = false;

self.onmessage = async ({ data: message }) => {
  try {
    if (message.type === "load") await load(message.name);
    else if (message.type === "shown") { if (message.round === round) shown = message.time; }
    else if (message.type === "control") simulation.controlled = message.on;
    else if (message.type === "push") simulation.push();
    else if (message.type === "reset") reset();
    run();
  } catch (error) {
    self.postMessage({ type: "error", message: error.message });
  }
};

async function load(name) {
  const path = `models/${encodeURIComponent(name)}`;
  const [mujoco, xml, robot, policy] = await Promise.all([
    loadMujoco(),
    request(`${path}.xml`).then((response) => response.text()),
    request(`${path}.json`).then((response) => response.json()),
    loadPolicy(),
  ]);
  simulation = new TrussSimulation(mujoco, xml, robot, policy);
  self.postMessage({ type: "ready", controller: Boolean(policy) });
  reset();
}

/** The catalog also works without a trained controller: the robot then just stands there. */
async function loadPolicy() {
  const response = await fetch(new URL(CONTROLLER, import.meta.url));
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`${CONTROLLER}: HTTP ${response.status}`);
  return new TrussPolicy(readSafetensors(await response.arrayBuffer()));
}

async function request(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response;
}

function reset() {
  round += 1;
  shown = 0;
  simulation.reset();
  sendFrame();
}

function run() {
  if (scheduled || !simulation) return;
  if (simulation.collapsed || simulation.time - shown >= LEAD_SECONDS) return;
  for (let step = 0; step < FRAME_STEPS; step += 1) simulation.step();
  sendFrame();
  scheduled = true;
  setTimeout(() => { scheduled = false; run(); });
}

function sendFrame() {
  self.postMessage({
    type: "frame",
    round,
    time: simulation.time,
    pose: Float64Array.from(simulation.data.qpos),
    center: simulation.center(),
    distance: simulation.distance,
    rigidity: simulation.rigidity,
    collapsed: simulation.collapsed,
  });
}
