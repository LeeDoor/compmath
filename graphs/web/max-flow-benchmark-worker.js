const sizes = [50, 100, 200];
const multipliers = [4, 8];
const timingRunsPerGraph = 5;
const algorithms = [
  { key: "karzanov", name: "Карзанов" },
  { key: "dinic", name: "Диниц" },
  { key: "edmonds_karp", name: "Эдмондс—Карп" },
];

function randomGenerator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function generateNetwork(vertices, edgeCount, seed) {
  const random = randomGenerator(seed);
  const edges = [];
  const used = new Set();
  for (let vertex = 0; vertex < vertices - 1; vertex += 1) {
    edges.push({ from: vertex, to: vertex + 1, capacity: 1 + Math.floor(random() * 25) });
    used.add(`${vertex},${vertex + 1}`);
  }
  while (edges.length < edgeCount) {
    const from = Math.floor(random() * vertices);
    const to = Math.floor(random() * vertices);
    const key = `${from},${to}`;
    if (from === to || used.has(key)) continue;
    used.add(key);
    edges.push({ from, to, capacity: 1 + Math.floor(random() * 25) });
  }
  for (let index = edges.length - 1; index > 0; index -= 1) {
    const other = Math.floor(random() * (index + 1));
    [edges[index], edges[other]] = [edges[other], edges[index]];
  }
  return edges;
}

function makeResidual(vertices, edges) {
  const adjacency = Array.from({ length: vertices }, () => []);
  for (const edge of edges) {
    const forward = { to: edge.to, capacity: edge.capacity, reverse: null, original: edge };
    const backward = { to: edge.from, capacity: 0, reverse: forward, original: null };
    forward.reverse = backward;
    adjacency[edge.from].push(forward);
    adjacency[edge.to].push(backward);
  }
  return adjacency;
}

function residualReachable(adjacency, source, metrics) {
  const seen = Array(adjacency.length).fill(false);
  seen[source] = true;
  const queue = [source];
  for (let head = 0; head < queue.length; head += 1) {
    const vertex = queue[head];
    for (const edge of adjacency[vertex]) {
      metrics.edge_scans += 1;
      if (edge.capacity > 0 && !seen[edge.to]) {
        seen[edge.to] = true;
        queue.push(edge.to);
      }
    }
  }
  return seen;
}

function karzanov(vertices, edges, source, sink) {
  const adjacency = makeResidual(vertices, edges);
  const height = Array(vertices).fill(0);
  const excess = Array(vertices).fill(0);
  const current = Array(vertices).fill(0);
  height[source] = vertices;
  const metrics = { pushes: 0, relabels: 0, edge_scans: 0 };
  const active = [];
  const queued = Array(vertices).fill(false);

  for (const edge of adjacency[source]) {
    if (edge.capacity === 0) continue;
    const amount = edge.capacity;
    edge.capacity = 0;
    edge.reverse.capacity += amount;
    excess[source] -= amount;
    excess[edge.to] += amount;
    metrics.pushes += 1;
    if (edge.to !== source && edge.to !== sink && !queued[edge.to]) {
      active.push(edge.to);
      queued[edge.to] = true;
    }
  }

  for (let head = 0; head < active.length; head += 1) {
    const vertex = active[head];
    queued[vertex] = false;
    while (excess[vertex] > 0) {
      if (current[vertex] >= adjacency[vertex].length) {
        let minHeight = Infinity;
        for (const edge of adjacency[vertex]) {
          metrics.edge_scans += 1;
          if (edge.capacity > 0) minHeight = Math.min(minHeight, height[edge.to]);
        }
        if (!Number.isFinite(minHeight)) throw new Error("У активной вершины нет ребра в остаточной сети.");
        height[vertex] = minHeight + 1;
        current[vertex] = 0;
        metrics.relabels += 1;
        continue;
      }
      const edge = adjacency[vertex][current[vertex]];
      metrics.edge_scans += 1;
      if (edge.capacity > 0 && height[vertex] === height[edge.to] + 1) {
        const amount = Math.min(excess[vertex], edge.capacity);
        const inactive = excess[edge.to] === 0;
        edge.capacity -= amount;
        edge.reverse.capacity += amount;
        excess[vertex] -= amount;
        excess[edge.to] += amount;
        metrics.pushes += 1;
        if (inactive && edge.to !== source && edge.to !== sink && !queued[edge.to]) {
          active.push(edge.to);
          queued[edge.to] = true;
        }
      } else {
        current[vertex] += 1;
      }
    }
    if (excess[vertex] > 0 && !queued[vertex]) {
      active.push(vertex);
      queued[vertex] = true;
    }
  }
  residualReachable(adjacency, source, metrics);
  return { value: excess[sink], metrics };
}

function dinic(vertices, edges, source, sink) {
  const adjacency = makeResidual(vertices, edges);
  const metrics = { phases: 0, augmentations: 0, edge_scans: 0 };
  let value = 0;
  while (true) {
    const level = Array(vertices).fill(-1);
    level[source] = 0;
    const queue = [source];
    for (let head = 0; head < queue.length; head += 1) {
      const vertex = queue[head];
      for (const edge of adjacency[vertex]) {
        metrics.edge_scans += 1;
        if (edge.capacity > 0 && level[edge.to] < 0) {
          level[edge.to] = level[vertex] + 1;
          queue.push(edge.to);
        }
      }
    }
    if (level[sink] < 0) break;
    metrics.phases += 1;
    const current = Array(vertices).fill(0);
    const send = (vertex, amount) => {
      if (vertex === sink) return amount;
      while (current[vertex] < adjacency[vertex].length) {
        const edge = adjacency[vertex][current[vertex]];
        metrics.edge_scans += 1;
        if (edge.capacity > 0 && level[edge.to] === level[vertex] + 1) {
          const pushed = send(edge.to, Math.min(amount, edge.capacity));
          if (pushed > 0) {
            edge.capacity -= pushed;
            edge.reverse.capacity += pushed;
            return pushed;
          }
        }
        current[vertex] += 1;
      }
      return 0;
    };
    while (true) {
      const pushed = send(source, Number.MAX_SAFE_INTEGER);
      if (pushed === 0) break;
      value += pushed;
      metrics.augmentations += 1;
    }
  }
  residualReachable(adjacency, source, metrics);
  return { value, metrics };
}

function edmondsKarp(vertices, edges, source, sink) {
  const adjacency = makeResidual(vertices, edges);
  const metrics = { path_searches: 0, augmentations: 0, edge_scans: 0 };
  let value = 0;
  while (true) {
    metrics.path_searches += 1;
    const parent = Array(vertices).fill(null);
    parent[source] = { vertex: source, edge: null };
    const queue = [source];
    for (let head = 0; head < queue.length && parent[sink] === null; head += 1) {
      const vertex = queue[head];
      for (const edge of adjacency[vertex]) {
        metrics.edge_scans += 1;
        if (edge.capacity > 0 && parent[edge.to] === null) {
          parent[edge.to] = { vertex, edge };
          queue.push(edge.to);
          if (edge.to === sink) break;
        }
      }
    }
    if (parent[sink] === null) break;
    let amount = Number.MAX_SAFE_INTEGER;
    for (let vertex = sink; vertex !== source; vertex = parent[vertex].vertex) {
      amount = Math.min(amount, parent[vertex].edge.capacity);
    }
    for (let vertex = sink; vertex !== source; vertex = parent[vertex].vertex) {
      const edge = parent[vertex].edge;
      edge.capacity -= amount;
      edge.reverse.capacity += amount;
    }
    value += amount;
    metrics.augmentations += 1;
  }
  residualReachable(adjacency, source, metrics);
  return { value, metrics };
}

const implementations = { karzanov, dinic, edmonds_karp: edmondsKarp };
const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
const deviation = (values) => {
  const average = mean(values);
  return Math.sqrt(values.reduce((sum, value) => sum + (value - average) ** 2, 0) / (values.length - 1));
};

self.addEventListener("message", (event) => {
  try {
    const repeats = event.data.repeats;
    if (!Number.isInteger(repeats) || repeats < 2 || repeats > 7) {
      throw new Error("Число повторов должно быть от 2 до 7.");
    }
    const warmup = generateNetwork(16, 64, 7809841);
    for (const algorithm of algorithms) {
      implementations[algorithm.key](16, warmup, 0, 15);
    }

    const rows = [];
    for (const vertices of sizes) {
      for (const multiplier of multipliers) {
        const edgeCount = vertices * multiplier;
        const times = Object.fromEntries(algorithms.map((algorithm) => [algorithm.key, []]));
        const metricsList = Object.fromEntries(algorithms.map((algorithm) => [algorithm.key, []]));
        const flowValues = [];
        for (let repeat = 0; repeat < repeats; repeat += 1) {
          const graph = generateNetwork(
            vertices,
            edgeCount,
            4102026 + vertices * 1000 + multiplier * 100 + repeat,
          );
          const order = repeat % 2 === 0
            ? algorithms
            : [...algorithms].reverse();
          let flowValue;
          for (const algorithm of order) {
            let elapsed = 0;
            for (let timingRun = 0; timingRun < timingRunsPerGraph; timingRun += 1) {
              const started = performance.now();
              const result = implementations[algorithm.key](
                vertices, graph, 0, vertices - 1,
              );
              elapsed += (performance.now() - started) / 1000;
              metricsList[algorithm.key].push(result.metrics);
              if (flowValue === undefined) flowValue = result.value;
              if (flowValue !== result.value) {
                throw new Error(`Алгоритмы дали разные значения потока при V=${vertices}, E=${edgeCount}.`);
              }
            }
            times[algorithm.key].push(elapsed / timingRunsPerGraph);
          }
          flowValues.push(flowValue);
          self.postMessage({
            type: "progress",
            text: `V=${vertices}, E=${edgeCount}: граф ${repeat + 1} из ${repeats} проверен всеми алгоритмами.`,
          });
        }
        const row = {
          vertices,
          edges: edgeCount,
          repeats,
          flow_value_mean: mean(flowValues),
        };
        for (const algorithm of algorithms) {
          const key = algorithm.key;
          row[`${key}_mean`] = mean(times[key]);
          row[`${key}_stdev`] = deviation(times[key]);
          row[`${key}_edge_scans_mean`] = mean(metricsList[key].map((metrics) => metrics.edge_scans));
          if (key === "karzanov") {
            row.karzanov_pushes_mean = mean(metricsList[key].map((metrics) => metrics.pushes));
            row.karzanov_relabels_mean = mean(metricsList[key].map((metrics) => metrics.relabels));
          } else if (key === "dinic") {
            row.dinic_phases_mean = mean(metricsList[key].map((metrics) => metrics.phases));
            row.dinic_augmentations_mean = mean(metricsList[key].map((metrics) => metrics.augmentations));
          } else {
            row.edmonds_karp_path_searches_mean = mean(metricsList[key].map((metrics) => metrics.path_searches));
            row.edmonds_karp_augmentations_mean = mean(metricsList[key].map((metrics) => metrics.augmentations));
          }
        }
        row.fastest = algorithms.reduce((best, algorithm) =>
          row[`${algorithm.key}_mean`] < row[`${best}_mean`] ? algorithm.key : best,
        algorithms[0].key);
        rows.push(row);
      }
    }
    self.postMessage({
      type: "done",
      data: { repeats, timing_runs_per_graph: timingRunsPerGraph, rows, algorithms },
    });
  } catch (error) {
    self.postMessage({ type: "error", message: error.message });
  }
});
