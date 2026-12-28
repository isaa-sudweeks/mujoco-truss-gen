import {
  TrussPolicy, actuatorCommands, buildGraph, observe, readSafetensors, rigidityRatio,
} from "../preset_catalog/truss-policy.mjs";

let input = "";
for await (const chunk of process.stdin) input += chunk;
const { robots, controller } = JSON.parse(input);
const results = robots.map(({ robot, positions, commands }) => ({
  rigidity: rigidityRatio(robot, positions),
  actuators: actuatorCommands(robot, commands, 0.05),
}));

const weights = Uint8Array.from(Buffer.from(controller.weights, "base64"));
const policy = new TrussPolicy(readSafetensors(weights.buffer));
const graph = buildGraph(controller.graph);
observe(graph, controller.positions, controller.velocities, controller.rigidity);
process.stdout.write(JSON.stringify({ robots: results, actions: Array.from(policy.act(graph)) }));
