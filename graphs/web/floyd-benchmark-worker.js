const sizes = [50, 100, 200, 500];
const density = 0.08;

function makeRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function generateGraph(size, seed) {
  const random = makeRandom(seed);
  return Array.from({ length: size }, (_, source) =>
    Array.from({ length: size }, (_, target) =>
      source !== target && random() < density
        ? 1 + Math.floor(random() * 30)
        : null,
    ),
  );
}

function floydWarshall(matrix) {
  const distances = matrix.map((row, source) =>
    row.map((weight, target) => source === target ? 0 : weight),
  );
  for (let k = 0; k < distances.length; k += 1) {
    const via = distances[k];
    for (let i = 0; i < distances.length; i += 1) {
      const from = distances[i][k];
      if (from === null) continue;
      for (let j = 0; j < distances.length; j += 1) {
        if (via[j] === null) continue;
        const candidate = from + via[j];
        if (distances[i][j] === null || candidate < distances[i][j]) {
          distances[i][j] = candidate;
        }
      }
    }
  }
  return distances;
}

function dijkstraAllSources(matrix) {
  const adjacency = matrix.map((row) =>
    row.flatMap((weight, target) => weight === null ? [] : [[target, weight]]),
  );
  return adjacency.map((_, source) => {
    const distances = Array(matrix.length).fill(null);
    distances[source] = 0;
    const queue = [[0, source]];
    const push = (item) => {
      queue.push(item);
      let index = queue.length - 1;
      while (index > 0) {
        const parent = Math.floor((index - 1) / 2);
        if (queue[parent][0] <= queue[index][0]) break;
        [queue[parent], queue[index]] = [queue[index], queue[parent]];
        index = parent;
      }
    };
    const pop = () => {
      const minimum = queue[0];
      const last = queue.pop();
      if (queue.length > 0) {
        queue[0] = last;
        let index = 0;
        while (true) {
          const left = index * 2 + 1;
          const right = left + 1;
          let smallest = index;
          if (left < queue.length && queue[left][0] < queue[smallest][0]) smallest = left;
          if (right < queue.length && queue[right][0] < queue[smallest][0]) smallest = right;
          if (smallest === index) break;
          [queue[index], queue[smallest]] = [queue[smallest], queue[index]];
          index = smallest;
        }
      }
      return minimum;
    };

    while (queue.length > 0) {
      const [current, vertex] = pop();
      if (current !== distances[vertex]) continue;
      for (const [neighbor, weight] of adjacency[vertex]) {
        const distance = distances[vertex] + weight;
        if (distances[neighbor] === null || distance < distances[neighbor]) {
          distances[neighbor] = distance;
          push([distance, neighbor]);
        }
      }
    }
    return distances;
  });
}

function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function sampleDeviation(values) {
  const average = mean(values);
  return Math.sqrt(values.reduce((sum, value) => sum + (value - average) ** 2, 0) / (values.length - 1));
}

self.addEventListener("message", (event) => {
  try {
    const repeats = event.data.repeats;
    if (!Number.isInteger(repeats) || repeats < 2 || repeats > 7) {
      throw new Error("Число повторов должно быть от 2 до 7.");
    }

    const warmup = generateGraph(24, 32452843);
    floydWarshall(warmup);
    dijkstraAllSources(warmup);
    self.postMessage({ type: "progress", text: "Прогрев завершён. Запуск сравнительных измерений…" });

    const results = [];
    for (const size of sizes) {
      const matrix = generateGraph(size, 20261209 + size * 100);
      const floydTimes = [];
      const dijkstraTimes = [];
      for (let repeat = 0; repeat < repeats; repeat += 1) {
        let floyd;
        let dijkstra;
        if (repeat % 2 === 0) {
          let start = performance.now();
          floyd = floydWarshall(matrix);
          floydTimes.push((performance.now() - start) / 1000);
          start = performance.now();
          dijkstra = dijkstraAllSources(matrix);
          dijkstraTimes.push((performance.now() - start) / 1000);
        } else {
          let start = performance.now();
          dijkstra = dijkstraAllSources(matrix);
          dijkstraTimes.push((performance.now() - start) / 1000);
          start = performance.now();
          floyd = floydWarshall(matrix);
          floydTimes.push((performance.now() - start) / 1000);
        }

        if (floyd.some((row, source) =>
          row.some((distance, target) => distance !== dijkstra[source][target]),
        )) {
          throw new Error(`Алгоритмы вернули разные расстояния при V=${size}.`);
        }
        self.postMessage({
          type: "progress",
          text: `V=${size}: завершён повтор ${repeat + 1} из ${repeats}.`,
        });
      }
      const floydMean = mean(floydTimes);
      const dijkstraMean = mean(dijkstraTimes);
      results.push({
        vertices: size,
        floyd_mean: floydMean,
        floyd_stdev: sampleDeviation(floydTimes),
        dijkstra_mean: dijkstraMean,
        dijkstra_stdev: sampleDeviation(dijkstraTimes),
        ratio: floydMean / dijkstraMean,
      });
    }

    self.postMessage({
      type: "done",
      data: { repeats, density, results },
    });
  } catch (error) {
    self.postMessage({ type: "error", message: error.message });
  }
});
