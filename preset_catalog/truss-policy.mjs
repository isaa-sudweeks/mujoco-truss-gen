// The general controller: simulator state in, one velocity command per control node out.
//
// This mirrors the GNN actor in isaa-sudweeks/GNN-SAC (sac/common/graph_transforms.py and
// sac/common/gnn_layers.py). It has no dependencies, so Node can run it in the tests.

const NODE_WIDTH = 11; // xyz, velocity, [active, passive], tube flag, [global flag, rigidity]
const EDGE_WIDTH = 6; // [tube, connector, global, membership], actuator direction, length

/** Build the parts of the controller's graph that never change for one robot. */
export function buildGraph(robot) {
  const controlCount = robot.control_nodes.length;
  const globalNode = controlCount;
  const nodeCount = controlCount + 1 + robot.tubes.length;
  const edges = robot.edges.map(([source, target, role, direction]) => ({
    source, target, role, direction,
  }));
  const physicalEdgeCount = edges.length;
  const connect = (a, b, role) => {
    edges.push({ source: a, target: b, role, direction: 0 });
    edges.push({ source: b, target: a, role, direction: 0 });
  };
  for (let node = 0; node < controlCount; node += 1) connect(node, globalNode, 2);
  robot.tubes.forEach((members, tube) => {
    for (const node of members) connect(node, globalNode + 1 + tube, 3);
  });

  const x = new Float32Array(nodeCount * NODE_WIDTH);
  robot.active.forEach((active, node) => { x[node * NODE_WIDTH + (active ? 6 : 7)] = 1; });
  x[globalNode * NODE_WIDTH + 9] = 1;
  for (let tube = 0; tube < robot.tubes.length; tube += 1) {
    x[(globalNode + 1 + tube) * NODE_WIDTH + 8] = 1;
  }

  const edgeFeatures = new Float32Array(edges.length * EDGE_WIDTH);
  edges.forEach((edge, row) => {
    edgeFeatures[row * EDGE_WIDTH + edge.role] = 1;
    edgeFeatures[row * EDGE_WIDTH + 4] = edge.direction;
  });
  return {
    robot, controlCount, globalNode, nodeCount, physicalEdgeCount, x, edgeFeatures,
    sources: Int32Array.from(edges, (edge) => edge.source),
    targets: Int32Array.from(edges, (edge) => edge.target),
  };
}

/**
 * Write the current state into the graph's node and edge features.
 * `positions` and `velocities` hold xyz triples for `robot.node_bodies`.
 */
export function observe(graph, positions, velocities, rigidity) {
  const { robot, controlCount, globalNode, x, edgeFeatures, sources, targets } = graph;
  let centerX = 0;
  let centerY = 0;
  for (const body of robot.control_nodes) {
    centerX += positions[body * 3] / controlCount;
    centerY += positions[body * 3 + 1] / controlCount;
  }
  const center = [centerX, centerY, 0];
  robot.control_nodes.forEach((body, node) => {
    for (let axis = 0; axis < 3; axis += 1) {
      const row = node * NODE_WIDTH + axis;
      x[row] = (positions[body * 3 + axis] - center[axis]) / robot.size[axis];
      x[row + 3] = velocities[body * 3 + axis] / robot.size[axis];
    }
  });
  x[globalNode * NODE_WIDTH + 10] = rigidity;
  for (let edge = 0; edge < graph.physicalEdgeCount; edge += 1) {
    const a = sources[edge] * NODE_WIDTH;
    const b = targets[edge] * NODE_WIDTH;
    edgeFeatures[edge * EDGE_WIDTH + 5] = Math.hypot(
      x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2],
    );
  }
  return graph;
}

/** Turn node commands in [-1, 1] into one tendon velocity per actuator. */
export function actuatorCommands(robot, nodeCommands, speed) {
  const command = (node) => (robot.active[node]
    ? Math.max(-1, Math.min(1, nodeCommands[node])) * speed
    : 0);
  return robot.actuators.map(({ from, to }) => command(to) - command(from));
}

/**
 * First non-rigid eigenvalue of the truss, relative to its starting pose.
 * It is 1 at the start and falls to 0 as the robot collapses.
 */
export function rigidityRatio(robot, positions) {
  const directions = [];
  for (const [a, b] of robot.structural_edges) {
    const delta = [0, 1, 2].map((axis) => positions[b * 3 + axis] - positions[a * 3 + axis]);
    const length = Math.hypot(...delta);
    if (length >= 1e-8) directions.push({ a, b, unit: delta.map((value) => value / length) });
  }
  const rank = robot.node_bodies.length * 3 - 6;
  if (directions.length < rank) return 0;
  const gram = directions.map((p) => directions.map((q) => {
    const overlap = (p.a === q.a) + (p.b === q.b) - (p.a === q.b) - (p.b === q.a);
    return overlap * (p.unit[0] * q.unit[0] + p.unit[1] * q.unit[1] + p.unit[2] * q.unit[2]);
  }));
  const eigenvalues = symmetricEigenvalues(gram);
  const critical = eigenvalues[directions.length - rank];
  return Number.isFinite(critical) ? Math.max(critical, 0) / robot.initial_rigidity : 0;
}

/** Eigenvalues of a small symmetric matrix in ascending order, by cyclic Jacobi rotations. */
export function symmetricEigenvalues(input) {
  const matrix = input.map((row) => Float64Array.from(row));
  const size = matrix.length;
  for (let sweep = 0; sweep < 30; sweep += 1) {
    let offDiagonal = 0;
    for (let p = 0; p < size; p += 1) {
      for (let q = p + 1; q < size; q += 1) offDiagonal += matrix[p][q] ** 2;
    }
    if (!(offDiagonal > 1e-22)) break;
    for (let p = 0; p < size; p += 1) {
      for (let q = p + 1; q < size; q += 1) {
        const value = matrix[p][q];
        if (Math.abs(value) < 1e-300) continue;
        const theta = (matrix[q][q] - matrix[p][p]) / (2 * value);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < size; k += 1) {
          const kp = matrix[k][p];
          const kq = matrix[k][q];
          matrix[k][p] = c * kp - s * kq;
          matrix[k][q] = s * kp + c * kq;
        }
        const rowP = matrix[p];
        const rowQ = matrix[q];
        for (let k = 0; k < size; k += 1) {
          const pk = rowP[k];
          const qk = rowQ[k];
          rowP[k] = c * pk - s * qk;
          rowQ[k] = s * pk + c * qk;
        }
      }
    }
  }
  return matrix.map((row, index) => row[index]).sort((a, b) => a - b);
}

/** Read a safetensors file of 32-bit floats. */
export function readSafetensors(buffer) {
  const view = new DataView(buffer);
  const headerLength = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
  const { __metadata__: metadata = {}, ...entries } = header;
  const tensors = {};
  for (const [name, { dtype, shape, data_offsets: [start, end] }] of Object.entries(entries)) {
    if (dtype !== "F32") throw new Error(`Unsupported weight type ${dtype} in ${name}`);
    const bytes = buffer.slice(8 + headerLength + start, 8 + headerLength + end);
    tensors[name] = { shape, data: new Float32Array(bytes) };
  }
  return { metadata, tensors };
}

/** The deterministic actor network. */
export class TrussPolicy {
  constructor({ metadata, tensors }) {
    if (metadata.format !== "truss-gnn-actor-v1") {
      throw new Error(`Unknown controller format: ${metadata.format}`);
    }
    this.metadata = metadata;
    this.speed = Number(metadata.speed);
    this.substeps = Number(metadata.substeps);
    this.layers = [messageLayer(tensors, "_pi.")];
    for (let index = 0; tensors[`_pi.extra_mpls.${index}.phi.0.weight`]; index += 1) {
      const skip = `_pi.skip_projections.${index}.weight`;
      this.layers.push({
        ...messageLayer(tensors, `_pi.extra_mpls.${index}.`),
        skip: tensors[skip] ? linear(tensors, skip.slice(0, -7)) : "identity",
      });
    }
    this.head = mlp(tensors, "_action_head");
    const [{ attention, phi }] = this.layers;
    if (attention.length !== 2 * NODE_WIDTH || phi[0].inputs !== 2 * NODE_WIDTH + EDGE_WIDTH) {
      throw new Error("The controller was trained with different inputs than this page builds.");
    }
  }

  /** Return one command in [-1, 1] per control node. Passive nodes get 0. */
  act(graph) {
    const { robot, controlCount, nodeCount } = graph;
    let x = graph.x;
    let width = NODE_WIDTH;
    for (const layer of this.layers) {
      const updated = passMessages(layer, graph, x, width);
      if (layer.skip) {
        const kept = layer.skip === "identity" ? x : applyLinear(layer.skip, x, nodeCount);
        for (let index = 0; index < updated.length; index += 1) updated[index] += kept[index];
      }
      x = updated;
      width = layer.width;
    }
    const output = applyMlp(this.head, x.subarray(0, controlCount * width), controlCount);
    const outputWidth = output.length / controlCount; // mean, then log standard deviation
    return Float32Array.from(robot.active, (active, node) => (
      active ? Math.tanh(output[node * outputWidth]) : 0
    ));
  }
}

function passMessages(layer, graph, x, width) {
  const { sources, targets, edgeFeatures, nodeCount } = graph;
  const edgeCount = sources.length;
  const inputWidth = 2 * width + EDGE_WIDTH;
  const inputs = new Float32Array(edgeCount * inputWidth);
  const scores = new Float64Array(edgeCount);
  const largest = new Float64Array(nodeCount).fill(-Infinity);
  for (let edge = 0; edge < edgeCount; edge += 1) {
    const row = edge * inputWidth;
    const target = targets[edge];
    inputs.set(x.subarray(target * width, (target + 1) * width), row);
    inputs.set(x.subarray(sources[edge] * width, (sources[edge] + 1) * width), row + width);
    inputs.set(edgeFeatures.subarray(edge * EDGE_WIDTH, (edge + 1) * EDGE_WIDTH), row + 2 * width);
    let score = 0;
    for (let k = 0; k < 2 * width; k += 1) score += layer.attention[k] * inputs[row + k];
    scores[edge] = score < 0 ? 0.2 * score : score;
    largest[target] = Math.max(largest[target], scores[edge]);
  }
  const totals = new Float64Array(nodeCount);
  for (let edge = 0; edge < edgeCount; edge += 1) {
    scores[edge] = Math.exp(scores[edge] - largest[targets[edge]]);
    totals[targets[edge]] += scores[edge];
  }

  const messages = applyMlp(layer.phi, inputs, edgeCount);
  const updateWidth = width + layer.width;
  const updates = new Float32Array(nodeCount * updateWidth);
  for (let node = 0; node < nodeCount; node += 1) {
    updates.set(x.subarray(node * width, (node + 1) * width), node * updateWidth);
  }
  for (let edge = 0; edge < edgeCount; edge += 1) {
    const weight = scores[edge] / totals[targets[edge]];
    const row = targets[edge] * updateWidth + width;
    for (let k = 0; k < layer.width; k += 1) {
      updates[row + k] += weight * messages[edge * layer.width + k];
    }
  }
  return applyMlp(layer.gamma, updates, nodeCount);
}

function messageLayer(tensors, prefix) {
  const gamma = mlp(tensors, `${prefix}gamma`);
  const attention = tensors[`${prefix}attention_score.weight`];
  if (!attention) throw new Error("The controller has no attention weights.");
  return {
    phi: mlp(tensors, `${prefix}phi`), gamma, attention: attention.data,
    width: gamma.at(-1).outputs,
  };
}

function linear(tensors, name) {
  const weight = tensors[`${name}.weight`];
  const [outputs, inputs] = weight.shape;
  return {
    inputs, outputs, weight: weight.data, bias: tensors[`${name}.bias`].data,
    scale: tensors[`${name}.ln.weight`]?.data, shift: tensors[`${name}.ln.bias`]?.data,
  };
}

function mlp(tensors, name) {
  const layers = [];
  while (tensors[`${name}.${layers.length}.weight`]) {
    layers.push(linear(tensors, `${name}.${layers.length}`));
  }
  if (!layers.length) throw new Error(`The controller has no ${name} weights.`);
  return layers;
}

function applyMlp(layers, input, rows) {
  return layers.reduce((x, layer) => applyLinear(layer, x, rows), input);
}

/** Linear layer. Hidden layers add layer normalization and a Mish activation. */
function applyLinear({ inputs, outputs, weight, bias, scale, shift }, x, rows) {
  const result = new Float32Array(rows * outputs);
  // Two rows and two outputs at a time, which is faster than one by one. An odd last row or
  // output is paired with itself.
  for (let row = 0; row < rows; row += 2) {
    const nextRow = Math.min(row + 1, rows - 1);
    const x0 = row * inputs;
    const x1 = nextRow * inputs;
    for (let output = 0; output < outputs; output += 2) {
      const nextOutput = Math.min(output + 1, outputs - 1);
      const w0 = output * inputs;
      const w1 = nextOutput * inputs;
      let sum00 = bias[output];
      let sum01 = bias[nextOutput];
      let sum10 = sum00;
      let sum11 = sum01;
      for (let k = 0; k < inputs; k += 1) {
        const a = weight[w0 + k];
        const b = weight[w1 + k];
        const p = x[x0 + k];
        const q = x[x1 + k];
        sum00 += a * p;
        sum01 += b * p;
        sum10 += a * q;
        sum11 += b * q;
      }
      result[row * outputs + output] = sum00;
      result[row * outputs + nextOutput] = sum01;
      result[nextRow * outputs + output] = sum10;
      result[nextRow * outputs + nextOutput] = sum11;
    }
  }
  if (!scale) return result;
  for (let to = 0; to < result.length; to += outputs) {
    let mean = 0;
    for (let k = to; k < to + outputs; k += 1) mean += result[k] / outputs;
    let variance = 0;
    for (let k = to; k < to + outputs; k += 1) variance += (result[k] - mean) ** 2 / outputs;
    const deviation = Math.sqrt(variance + 1e-5);
    for (let k = 0; k < outputs; k += 1) {
      const value = ((result[to + k] - mean) / deviation) * scale[k] + shift[k];
      result[to + k] = value * Math.tanh(Math.log1p(Math.exp(-Math.abs(value))) + Math.max(value, 0));
    }
  }
  return result;
}
