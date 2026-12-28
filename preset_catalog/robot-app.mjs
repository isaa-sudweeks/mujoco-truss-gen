import { RobotViewer } from "./robot-viewer.mjs";

const DEFAULT_ROBOT = "octahedron";
const RESTART_DELAY = 2500;
const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const view = new RobotViewer(byId("canvas"), stop);

let worker;
let current; // Name of the robot on the page.
let simulated = false; // Whether its simulation and its picture have loaded.
let drawn = false;
let frames = []; // Simulated states not shown yet, oldest first.
let round = 0;
let clock = 0; // Simulated time on screen.
let paused = false;
let hasController = false;
let restartTimer;
let lastTick;

function open(name) {
  worker?.terminate();
  clearTimeout(restartTimer);
  restartTimer = undefined;
  frames = [];
  round = 0;
  current = name;
  simulated = false;
  drawn = false;
  byId("title").textContent = name;
  document.title = `${name} · mujoco-truss-gen`;
  byId("robot").value = name;
  byId("controller").disabled = true;
  byId("push").disabled = true;
  const live = new URL("https://live.mujoco.org/");
  live.searchParams.set("model", new URL(`models/${encodeURIComponent(name)}.xml`, document.baseURI));
  byId("live").href = live;
  say("Loading the simulator…");

  worker = new Worker(new URL("robot-worker.mjs", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => receive(data);
  worker.onerror = (event) => stop(event.message ?? "it could not start");
  worker.postMessage({ type: "load", name });
  view.load(name).then((loaded) => {
    if (!loaded) return;
    drawn = true;
    greet();
  }, (error) => { if (current === name) stop(error.message); });
}

function stop(reason) { say(`The simulation stopped: ${reason}`); }

/** Say what the robot is doing, once there is one to see. */
function greet() { if (simulated && drawn) say(restingMessage()); }

function receive(message) {
  if (message.type === "error") stop(message.message);
  if (message.type === "ready") {
    simulated = true;
    hasController = message.controller;
    const box = byId("controller");
    box.disabled = !hasController;
    if (!hasController) box.checked = false;
    byId("push").disabled = false;
    worker.postMessage({ type: "control", on: box.checked });
    greet();
  }
  if (message.type === "frame") {
    if (message.round !== round) {
      round = message.round;
      frames = [];
      clock = 0;
      view.focus();
    }
    frames.push(message);
  }
}

function restingMessage() {
  if (!hasController) return "This site has no trained controller yet, so the robot stands still.";
  return byId("controller").checked ? "" : "The controller is off. The robot holds its shape.";
}

function tick(now) {
  const elapsed = Math.min((now - (lastTick ?? now)) / 1000, 0.1);
  lastTick = now;
  if (frames.length && drawn) {
    if (!paused) clock = Math.min(clock + elapsed * Number(byId("speed").value), frames.at(-1).time);
    while (frames.length > 1 && frames[1].time <= clock) frames.shift();
    show(frames[0], frames[1]);
    if (!paused) worker.postMessage({ type: "shown", round, time: clock });
  }
  view.send();
  requestAnimationFrame(tick);
}

function show(before, after) {
  let { pose, center } = before;
  if (after) {
    const share = (clock - before.time) / (after.time - before.time);
    const blend = (from, to) => from.map((value, index) => value + share * (to[index] - value));
    pose = blend(pose, after.pose);
    center = blend(center, after.center);
  }
  view.draw(pose, center);
  byId("distance").textContent = `${before.distance.toFixed(1)} m`;
  byId("time").textContent = `${Math.floor(clock)} s`;
  byId("rigidity").textContent = `${Math.round(before.rigidity * 100)}%`;
  if (before.collapsed && !restartTimer) {
    say("The robot collapsed. Starting over…");
    restartTimer = setTimeout(restart, RESTART_DELAY);
  }
}

function restart() {
  clearTimeout(restartTimer);
  restartTimer = undefined;
  worker.postMessage({ type: "reset" });
  say(restingMessage());
}

function say(text) { byId("status").textContent = text; }

byId("controller").addEventListener("change", ({ target }) => {
  worker.postMessage({ type: "control", on: target.checked });
  say(restingMessage());
});
byId("pause").addEventListener("click", ({ target }) => {
  paused = !paused;
  target.textContent = paused ? "Play" : "Pause";
});
byId("reset").addEventListener("click", () => { if (simulated) restart(); });
byId("push").addEventListener("click", () => worker.postMessage({ type: "push" }));
byId("home").addEventListener("click", () => view.home());
byId("random").addEventListener("click", () => {
  const others = names.filter((name) => name !== current);
  location.hash = others[Math.floor(Math.random() * others.length)];
});
byId("robot").addEventListener("change", ({ target }) => { location.hash = target.value; });

const pointers = new Map();
let pinch = 0;
stage.addEventListener("pointerdown", (event) => {
  stage.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, event);
  pinch = 0;
});
stage.addEventListener("pointermove", (event) => {
  const last = pointers.get(event.pointerId);
  if (!last) return;
  if (pointers.size === 1) view.orbit(event.clientX - last.clientX, event.clientY - last.clientY);
  pointers.set(event.pointerId, event);
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const spread = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
    if (pinch) view.zoom(pinch / spread);
    pinch = spread;
  }
});
for (const type of ["pointerup", "pointercancel"]) {
  stage.addEventListener(type, (event) => { pointers.delete(event.pointerId); pinch = 0; });
}
stage.addEventListener("wheel", (event) => {
  event.preventDefault();
  view.zoom(Math.exp(event.deltaY * 0.001));
}, { passive: false });

const { presets } = await (await fetch("manifest.json")).json();
const names = presets.filter(({ status }) => status === "ok").map(({ name }) => name);
byId("robot").append(...names.map((name) => new Option(name, name)));
function openFromAddress() {
  const name = decodeURIComponent(location.hash.slice(1));
  open(names.includes(name) ? name : DEFAULT_ROBOT);
}
window.addEventListener("hashchange", openFromAddress);
openFromAddress();
requestAnimationFrame(tick);
