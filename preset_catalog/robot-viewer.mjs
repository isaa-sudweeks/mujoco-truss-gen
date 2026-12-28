// Draws a robot with MuJoCo's own web viewer (the renderer behind MuJoCo Studio).
//
// That viewer normally gets its model and poses from a Python server over a WebSocket. This page
// has no server, so it plays that part itself: `ViewerSocket` stands in for the connection, and
// every message is the one tools/export_browser_viewer.py wrote, with a new pose and camera.

const VIEWER = new URL("vendor/viewer/", import.meta.url);
const MATERIALS = [
  "decor", "decor_fade", "haze", "outline_composite", "outline_flatten", "outline_jumpflood",
  "pbr", "pbr_packed", "pbr_packed_reflect", "pbr_packed_transparent", "pbr_reflect",
  "pbr_transparent", "phong_2d", "phong_2d_fade", "phong_2d_uv", "phong_2d_uv_fade",
  "phong_2d_uv_reflect", "phong_color", "phong_color_fade", "phong_color_reflect", "phong_cube",
  "phong_cube_fade", "phong_cube_reflect", "unlit_depth", "unlit_segmentation", "unlit_ui",
];
const FONT = "AtkinsonHyperlegibleMono-Regular.ttf";
// The fonts only appear in the viewer's status bar, which is out of sight, so one is enough.
const FONT_NAMES = [FONT, "AtkinsonHyperlegibleNext[wght].ttf", "fontawesome-webfont.ttf"];
const STATUS_BAR = 32; // Height of that bar at the bottom of the viewer, in CSS pixels.
const MODEL_ID = 8; // Byte offsets in a message.
const POSE = 24;
const MEBIBYTE = 16; // In WebAssembly memory pages.

const HOME = { azimuth: 128, elevation: 20, distance: 4.2 };

export class RobotViewer {
  constructor(canvas, onError) {
    this.canvas = canvas;
    this.onError = onError;
    this.camera = { ...HOME };
    this.target = null;
    this.wanted = null; // Name of the robot asked for last.
    this.robot = null; // Its model and message, once they are here.
    this.shown = null; // The model and message that the viewer gets: the last robot drawn.
    this.ready = false; // Whether the viewer is waiting for the next message.
    this.started = null;
  }

  /** Make a robot the one to draw. Resolves to false when another one was asked for meanwhile. */
  async load(name) {
    this.wanted = name;
    const response = await fetch(new URL(`models/${encodeURIComponent(name)}.bin`, import.meta.url));
    if (!response.ok) throw new Error(`models/${name}.bin: HTTP ${response.status}`);
    const unzipped = response.body.pipeThrough(new DecompressionStream("gzip"));
    const buffer = await new Response(unzipped).arrayBuffer();
    if (this.wanted !== name) return false;
    const modelSize = new DataView(buffer).getUint32(0, true);
    this.robot = {
      model: new Uint8Array(buffer, 4, modelSize),
      message: new DataView(buffer.slice(4 + modelSize)),
    };
    this.focus();
    this.started ??= this.#start();
    await this.started;
    return this.wanted === name;
  }

  /** Show a pose, with the camera on the middle of the robot. Call this on every frame. */
  draw(pose, middle) {
    const { camera, canvas } = this;
    const { message } = this.robot;
    const aim = [middle[0], middle[1], Math.max(0.45, middle[2] * 0.85)];
    this.target = this.target
      ? this.target.map((value, axis) => value + (aim[axis] - value) * 0.08)
      : aim;
    pose.forEach((value, index) => message.setFloat64(POSE + 8 * index, value, true));

    const view = canvas.parentElement;
    const narrow = Math.max(1, view.clientHeight / (0.8 * view.clientWidth || 1));
    const lookat = POSE + 8 * pose.length + 8 + 16;
    [...this.target, camera.distance * narrow, camera.azimuth, -camera.elevation].forEach(
      (value, index) => message.setFloat64(lookat + 8 * index, value, true),
    );
    this.shown = this.robot;
  }

  /** Pass on the latest message. The viewer calls the server lost without a steady stream. */
  send() {
    if (!this.ready || !this.shown) return;
    this.ready = false;
    this.socket.onmessage?.({ data: this.shown.message.buffer });
  }

  orbit(horizontal, vertical) {
    this.camera.azimuth -= horizontal * 0.4;
    this.camera.elevation = Math.min(80, Math.max(4, this.camera.elevation + vertical * 0.3));
  }

  zoom(factor) {
    this.camera.distance = Math.min(14, Math.max(1.8, this.camera.distance * factor));
  }

  /** Aim at the robot straight away instead of gliding there. */
  focus() { this.target = null; }

  home() {
    this.camera = { ...HOME };
    this.focus();
  }

  async #start() {
    if (!document.createElement("canvas").getContext("webgl2")) {
      throw new Error("this browser has WebGL 2 turned off, and MuJoCo's viewer needs it");
    }
    const viewer = this;
    window.WebSocket = class ViewerSocket {
      readyState = 1;

      constructor() {
        viewer.socket = this;
        setTimeout(() => {
          this.onopen?.({});
          viewer.ready = true;
        });
      }

      send(text) { if (text === "state_ack") viewer.ready = true; }

      close() {}
    };
    // The viewer asks for a model once it gets its first message (without a number) and when a
    // message has the number of another model. So a robot has always been drawn by then.
    window.reloadModel = (id) => {
      if (id) this.#sendModel();
      else setTimeout(() => this.#sendModel());
    };
    // The viewer would otherwise take every key press on the page for itself.
    for (const type of ["keydown", "keypress", "keyup"]) {
      document.addEventListener(type, (event) => event.stopPropagation());
    }
    this.#fit();
    new ResizeObserver(() => this.#fit()).observe(this.canvas.parentElement);

    await new Promise((resolve, reject) => {
      window.Module = {
        canvas: this.canvas,
        wasmMemory: createMemory(),
        locateFile: (path) => new URL(path, VIEWER).href,
        printErr: (text) => {
          console.error(text);
          if (/FATAL/.test(text)) this.onError(text);
        },
        onAbort: (reason) => {
          const error = new Error(`MuJoCo's viewer stopped (${reason})`);
          reject(error);
          this.onError(error.message);
        },
        onRuntimeInitialized: async () => {
          try {
            await registerAssets();
            window.Module.startApp();
            resolve();
          } catch (error) {
            reject(error);
          }
        },
      };
      const script = document.createElement("script");
      script.src = new URL("web_client.js", VIEWER);
      script.onerror = () => reject(new Error("MuJoCo's viewer could not be loaded"));
      document.head.append(script);
    });
  }

  #sendModel() {
    const { Module } = window;
    const { model, message } = this.shown;
    const pointer = Module.allocModelBuffer(model.length);
    // The heap is a global of web_client.js, and allocating can replace it.
    window.HEAPU8.set(model, pointer);
    const id = Module.parseModelBuffer(pointer, model.length) >>> 0;
    Module.freeModelBuffer(pointer);
    if (id !== message.getUint32(MODEL_ID, true)) this.onError("MuJoCo's viewer refused the robot");
  }

  /** Fill the space around the canvas, with the status bar just below the visible part. */
  #fit() {
    const { clientWidth, clientHeight } = this.canvas.parentElement;
    this.canvas.style.width = `${Math.max(1, clientWidth)}px`;
    this.canvas.style.height = `${Math.max(1, clientHeight) + STATUS_BAR}px`;
    window.dispatchEvent(new Event("resize")); // The viewer reads the new size then.
  }
}

async function registerAssets() {
  const load = async (file, names = [file]) => {
    const response = await fetch(new URL(file, VIEWER));
    if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    for (const name of names) window.Module.registerAsset(name, bytes);
  };
  await Promise.all([
    load(FONT, FONT_NAMES),
    load("ibl.ktx"),
    ...MATERIALS.map((name) => load(`${name}.filamat`)),
  ]);
}

/** Phones refuse to set a lot of memory aside, so settle for less there. */
function createMemory() {
  for (const [initial, maximum] of [[256, 2048], [256, 768], [192, 512]]) {
    try {
      return new WebAssembly.Memory({ initial: initial * MEBIBYTE, maximum: maximum * MEBIBYTE });
    } catch (error) {
      console.warn(error);
    }
  }
  return new WebAssembly.Memory({ initial: 128 * MEBIBYTE, maximum: 256 * MEBIBYTE });
}
