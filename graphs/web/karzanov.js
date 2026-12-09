const demoEdges = [
  [1, 2, 16], [1, 3, 13], [2, 3, 10], [3, 2, 4], [2, 4, 12],
  [4, 3, 9], [3, 5, 14], [5, 4, 7], [4, 6, 20], [5, 6, 4],
];

const verticesInput = document.querySelector("#flow-vertices");
const sourceSelect = document.querySelector("#flow-source");
const sinkSelect = document.querySelector("#flow-sink");
const edgeBody = document.querySelector("#flow-edges");
const flowResult = document.querySelector("#flow-result");
const flowError = document.querySelector("#flow-error");
const experimentStatus = document.querySelector("#flow-experiment-status");
const experimentResult = document.querySelector("#flow-experiment-result");
const worker = new Worker("/max-flow-benchmark-worker.js");

function refreshVertexOptions(vertices, source = Number(sourceSelect.value) || 1, sink = Number(sinkSelect.value) || vertices) {
  for (const select of [sourceSelect, sinkSelect]) {
    const previous = select === sourceSelect ? source : sink;
    select.replaceChildren();
    for (let vertex = 1; vertex <= vertices; vertex += 1) {
      const option = document.createElement("option");
      option.value = String(vertex);
      option.textContent = `Вершина ${vertex}`;
      select.append(option);
    }
    select.value = String(Math.min(previous, vertices));
  }
  if (sourceSelect.value === sinkSelect.value) {
    sinkSelect.value = String(sourceSelect.value === "1" ? vertices : 1);
  }
}

function addEdgeRow(from = 1, to = 2, capacity = "") {
  const row = document.createElement("tr");
  for (const [value, label] of [[from, "Откуда"], [to, "Куда"]]) {
    const cell = document.createElement("td");
    const select = document.createElement("select");
    select.className = "edge-vertex";
    select.setAttribute("aria-label", label);
    for (let vertex = 1; vertex <= Number(verticesInput.value); vertex += 1) {
      const option = document.createElement("option");
      option.value = String(vertex);
      option.textContent = String(vertex);
      select.append(option);
    }
    select.value = String(value);
    cell.append(select);
    row.append(cell);
  }
  const capacityCell = document.createElement("td");
  const capacityInput = document.createElement("input");
  capacityInput.type = "number";
  capacityInput.min = "0";
  capacityInput.step = "1";
  capacityInput.value = String(capacity);
  capacityInput.className = "edge-capacity";
  capacityInput.setAttribute("aria-label", "Пропускная способность");
  capacityCell.append(capacityInput);
  row.append(capacityCell);

  const actionCell = document.createElement("td");
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "remove-edge";
  remove.textContent = "Удалить";
  remove.addEventListener("click", () => row.remove());
  actionCell.append(remove);
  row.append(actionCell);
  edgeBody.append(row);
}

function loadExample() {
  verticesInput.value = "6";
  refreshVertexOptions(6, 1, 6);
  edgeBody.replaceChildren();
  for (const [from, to, capacity] of demoEdges) addEdgeRow(from, to, capacity);
}

document.querySelector("#apply-vertices").addEventListener("click", () => {
  const vertices = Number(verticesInput.value);
  if (!Number.isInteger(vertices) || vertices < 2 || vertices > 25) {
    flowError.textContent = "Число вершин должно быть от 2 до 25.";
    return;
  }
  flowError.textContent = "";
  refreshVertexOptions(vertices);
  for (const row of edgeBody.querySelectorAll("tr")) {
    for (const select of row.querySelectorAll(".edge-vertex")) {
      const previous = Number(select.value);
      select.replaceChildren();
      for (let vertex = 1; vertex <= vertices; vertex += 1) {
        const option = document.createElement("option");
        option.value = String(vertex);
        option.textContent = String(vertex);
        select.append(option);
      }
      select.value = String(Math.min(previous, vertices));
    }
  }
});

document.querySelector("#flow-example").addEventListener("click", loadExample);
document.querySelector("#add-flow-edge").addEventListener("click", () => {
  const vertices = Number(verticesInput.value);
  addEdgeRow(1, vertices > 1 ? 2 : 1);
});
loadExample();

function appendText(parent, tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = text;
  parent.append(element);
  return element;
}

function renderMetrics(container, result, algorithm) {
  const metrics = result.metrics;
  if (algorithm === "karzanov") {
    appendText(
      container,
      "p",
      "metric-line",
      `Проталкиваний: ${metrics.pushes} (включая начальное насыщение истока); перемаркировок: ${metrics.relabels}; просмотров остаточных рёбер: ${metrics.edge_scans}.`,
    );
  } else {
    appendText(
      container,
      "p",
      "metric-line",
      `Поисков пути: ${metrics.path_searches} (включая последний неудачный); успешных увеличений потока: ${metrics.augmentations}; просмотров остаточных рёбер: ${metrics.edge_scans}.`,
    );
  }
}

function renderFlowTable(result) {
  const wrapper = document.createElement("div");
  wrapper.className = "algorithm-result-scroll";
  const table = document.createElement("table");
  table.className = "flow-result-table";
  const head = document.createElement("thead");
  const header = document.createElement("tr");
  for (const text of ["Ребро", "Поток / пропускная способность"]) {
    appendText(header, "th", "", text);
  }
  head.append(header);
  table.append(head);
  const body = document.createElement("tbody");
  result.edge_flows.forEach((edge) => {
    if (edge.flow === 0 && edge.capacity === 0) return;
    const row = document.createElement("tr");
    appendText(row, "td", "", `${edge.from + 1} → ${edge.to + 1}`);
    appendText(row, "td", "", `${edge.flow} / ${edge.capacity}`);
    body.append(row);
  });
  table.append(body);
  wrapper.append(table);
  return wrapper;
}

function renderResults(payload) {
  flowResult.replaceChildren();
  const heading = document.createElement("h2");
  heading.className = "result-heading";
  heading.textContent = `Максимальный поток: ${payload.karzanov.value}`;
  flowResult.append(heading);

  const comparison = document.createElement("div");
  comparison.className = "flow-comparison";
  for (const [key, title] of [
    ["karzanov", "Карзанов: обработка активных вершин по очереди"],
    ["ford_fulkerson", "Форд—Фалкерсон: поиск пути в глубину"],
  ]) {
    const result = payload[key];
    const card = document.createElement("article");
    card.className = "flow-result-card";
    appendText(card, "h3", "", title);
    appendText(card, "p", "flow-value", `Значение потока: ${result.value}`);
    renderMetrics(card, result, key);
    const cut = result.min_cut;
    appendText(
      card,
      "p",
      "metric-line",
      `Минимальный разрез: ёмкость ${cut.capacity}; S={${cut.source_side.map((v) => v + 1).join(", ")}}, T={${cut.sink_side.map((v) => v + 1).join(", ")}}.`,
    );
    card.append(renderFlowTable(result));
    if (result.paths.length) {
      const paths = result.paths.map((path) =>
        `${path.vertices.map((vertex) => vertex + 1).join(" → ")} (поток ${path.flow})`,
      );
      appendText(card, "p", "metric-line", `Разложение потока: ${paths.join("; ")}.`);
    }
    if (key === "karzanov") {
      const details = document.createElement("details");
      details.className = "calculation-steps flow-steps";
      appendText(details, "summary", "", `Шаги проталкивания и перемаркировки (${result.steps.length} действий)`);
      const list = document.createElement("ol");
      list.className = "flow-step-list";
      for (const step of result.steps) {
        const item = document.createElement("li");
        item.textContent = step.type === "push"
          ? `Проталкивание ${step.amount}: ${step.from + 1} → ${step.to + 1} (${step.reason === "инициализация предпотока" ? "начальное насыщение рёбер истока" : "допустимое ребро"}); избыток получателя ${step.excess}, высота отправителя ${step.height}.`
          : `Перемаркировка вершины ${step.vertex + 1}: высота ${step.from_height} → ${step.to_height}; её избыток ${step.excess}.`;
        list.append(item);
      }
      if (result.steps_truncated) {
        appendText(details, "p", "input-hint", "Список ограничен первыми 500 действиями; итоговые метрики учитывают все операции.");
      }
      details.append(list);
      card.append(details);
    }
    comparison.append(card);
  }
  flowResult.append(comparison);
  appendText(flowResult, "p", "input-hint", "Общая метрика сравнения — число просмотров рёбер остаточной сети: считаются проверки при поиске или обработке избытка, а также заключительный обход для выделения минимального разреза. Числа проталкиваний и перемаркировок, с одной стороны, и поисков увеличивающих путей — с другой, обозначают разные действия и напрямую несопоставимы.");
}

document.querySelector("#calculate-flow").addEventListener("click", async () => {
  flowError.textContent = "";
  flowResult.replaceChildren();
  try {
    const vertices = Number(verticesInput.value);
    const source = Number(sourceSelect.value) - 1;
    const sink = Number(sinkSelect.value) - 1;
    const edges = [...edgeBody.querySelectorAll("tr")].map((row) => {
      const capacityValue = row.querySelector(".edge-capacity").value.trim();
      if (!capacityValue) throw new Error("Заполните пропускную способность каждого ребра.");
      return {
        from: Number(row.querySelectorAll(".edge-vertex")[0].value) - 1,
        to: Number(row.querySelectorAll(".edge-vertex")[1].value) - 1,
        capacity: Number(capacityValue),
      };
    });
    if (edges.some((edge) => edge.from === edge.to)) {
      throw new Error("Петли не поддерживаются; выберите разные концы ребра.");
    }
    if (edges.some((edge) => !Number.isInteger(edge.capacity) || edge.capacity < 0)) {
      throw new Error("У каждого ребра должна быть целая неотрицательная пропускная способность.");
    }
    const button = document.querySelector("#calculate-flow");
    button.disabled = true;
    try {
      const response = await fetch("/api/max-flow", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ vertices, source, sink, edges }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "Не удалось вычислить максимальный поток.");
      renderResults(payload);
    } finally {
      button.disabled = false;
    }
  } catch (error) {
    flowError.textContent = error.message;
  }
});

function renderExperiment(data) {
  experimentResult.replaceChildren();
  appendText(
    experimentResult,
    "p",
    "algorithm-result-text",
    `Текущий запуск: ${data.repeats} новых сетей на каждую конфигурацию, ${data.timing_runs_per_graph} измеренных запусков алгоритма на каждой сети; пропускные способности рёбер — от 1 до 25. Время — среднее ± выборочное стандартное отклонение по сетям.`,
  );
  const wins = Object.fromEntries(data.algorithms.map((algorithm) => [algorithm.key, 0]));
  data.rows.forEach((row) => { wins[row.fastest] += 1; });
  appendText(
    experimentResult,
    "p",
    "algorithm-result-text",
    `Быстрее в этом запуске: ${data.algorithms.map((algorithm) => `${algorithm.name} — ${wins[algorithm.key]} из ${data.rows.length} вариантов`).join("; ")}. Результат зависит от сгенерированных сетей и среды выполнения.`,
  );
  const chartTitle = document.createElement("h3");
  chartTitle.className = "algorithm-result-heading";
  chartTitle.textContent = "Среднее время по текущим измерениям";
  experimentResult.append(chartTitle, renderFlowChart(data));

  const table = document.createElement("table");
  table.className = "benchmark-table flow-benchmark-table";
  const head = document.createElement("thead");
  const header = document.createElement("tr");
  const headers = [
    "Число вершин V, рёбер E",
    ...data.algorithms.map((algorithm) => `${algorithm.name}, секунды ± σ`),
    "Карзанов: проталкивания / перемаркировки",
    "Диниц: фазы / отправки потока",
    "Эдмондс—Карп: поиски / увеличения потока",
    "Просмотры остаточных рёбер: Карзанов / Диниц / Эдмондс—Карп",
    "Самый быстрый в этом запуске",
  ];
  headers.forEach((label) => appendText(header, "th", "", label));
  head.append(header);
  table.append(head);
  const body = document.createElement("tbody");
  for (const row of data.rows) {
    const tr = document.createElement("tr");
    const values = [
      `${row.vertices} вершин, ${row.edges} рёбер`,
      ...data.algorithms.map((algorithm) =>
        `${row[`${algorithm.key}_mean`].toFixed(5)} ± ${row[`${algorithm.key}_stdev`].toFixed(5)}`,
      ),
      `${Math.round(row.karzanov_pushes_mean)} / ${Math.round(row.karzanov_relabels_mean)}`,
      `${Math.round(row.dinic_phases_mean)} / ${Math.round(row.dinic_augmentations_mean)}`,
      `${Math.round(row.edmonds_karp_path_searches_mean)} / ${Math.round(row.edmonds_karp_augmentations_mean)}`,
      `${Math.round(row.karzanov_edge_scans_mean)} / ${Math.round(row.dinic_edge_scans_mean)} / ${Math.round(row.edmonds_karp_edge_scans_mean)}`,
      data.algorithms.find((algorithm) => algorithm.key === row.fastest).name,
    ];
    values.forEach((value) => appendText(tr, "td", "", String(value)));
    body.append(tr);
  }
  table.append(body);
  experimentResult.append(table);
  appendText(
    experimentResult,
    "p",
    "input-hint",
    "E — число направленных рёбер. Для каждой комбинации размеров создаются независимые сети с цепью от истока к стоку. Перед замерами алгоритмы выполняются на отдельной сети. Просмотр остаточного ребра — одна проверка ребра при поиске пути или обработке избытка; учитывается также заключительный поиск минимального разреза. Проталкивание — передача положительного объёма, включая начальное насыщение рёбер истока; перемаркировка — повышение метки вершины. Фаза алгоритма Диница — построение уровней, отправка — успешное увеличение потока по ним. Поиски алгоритма Эдмондса—Карпа включают последнюю неудачную проверку достижимости, увеличения — найденные пути. Время зависит от браузера, предварительного прогрева и фоновой нагрузки. На разреженных сетях предпотоковый метод не обязательно выигрывает.",
  );
}

function renderFlowChart(data) {
  const width = 900;
  const height = 330;
  const margin = { top: 20, right: 24, bottom: 76, left: 82 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const maxTime = Math.max(...data.rows.flatMap((row) =>
    data.algorithms.map((algorithm) => row[`${algorithm.key}_mean`]),
  )) * 1.15;
  const groupWidth = plotWidth / data.rows.length;
  const barWidth = Math.min(24, groupWidth / (data.algorithms.length + 1));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "График средних времён трёх алгоритмов поиска максимального потока");
  const add = (name, attributes, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (text) node.textContent = text;
    svg.append(node);
    return node;
  };
  add("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: margin.top + plotHeight, class: "chart-axis" });
  add("line", { x1: margin.left, y1: margin.top + plotHeight, x2: width - margin.right, y2: margin.top + plotHeight, class: "chart-axis" });
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = maxTime * tick / 4;
    const py = margin.top + plotHeight * (1 - tick / 4);
    add("line", { x1: margin.left, y1: py, x2: width - margin.right, y2: py, class: "chart-grid" });
    add("text", { x: margin.left - 8, y: py + 4, "text-anchor": "end", class: "chart-label" }, value.toFixed(value < 0.01 ? 4 : 3));
  }
  const colors = ["#2f7047", "#c06a25", "#584a9b"];
  data.rows.forEach((row, rowIndex) => {
    const left = margin.left + rowIndex * groupWidth;
    data.algorithms.forEach((algorithm, algorithmIndex) => {
      const time = row[`${algorithm.key}_mean`];
      const barHeight = plotHeight * time / maxTime;
      add("rect", {
        x: left + (groupWidth - barWidth * data.algorithms.length) / 2 + algorithmIndex * barWidth,
        y: margin.top + plotHeight - barHeight,
        width: barWidth - 3,
        height: Math.max(1, barHeight),
        fill: colors[algorithmIndex],
      });
    });
    const label = `V${row.vertices} E${row.edges / row.vertices}V`;
    add("text", {
      x: left + groupWidth / 2,
      y: height - margin.bottom + 18,
      "text-anchor": "middle",
      class: "chart-label",
    }, label);
  });
  add("text", { x: width / 2, y: height - 8, "text-anchor": "middle", class: "chart-label" }, "Конфигурация сети");
  const legend = document.createElement("div");
  legend.className = "chart-legend";
  data.algorithms.forEach((algorithm, index) => {
    const entry = document.createElement("span");
    entry.style.color = colors[index];
    entry.textContent = algorithm.name;
    legend.append(entry);
  });
  const wrapper = document.createElement("div");
  wrapper.className = "benchmark-chart max-flow-chart";
  wrapper.append(svg, legend);
  return wrapper;
}

document.querySelector("#run-flow-experiment").addEventListener("click", () => {
  const repeats = Number(document.querySelector("#flow-repeats").value);
  if (!Number.isInteger(repeats) || repeats < 2 || repeats > 7) {
    experimentStatus.textContent = "Укажите от 2 до 7 повторов.";
    return;
  }
  document.querySelector("#run-flow-experiment").disabled = true;
  experimentResult.replaceChildren();
  experimentStatus.textContent = "Прогрев алгоритмов и генерация сетей выполняются в фоновом worker.";
  worker.postMessage({ repeats });
});

worker.addEventListener("message", (event) => {
  const message = event.data;
  if (message.type === "progress") {
    experimentStatus.textContent = message.text;
  } else if (message.type === "done") {
    experimentStatus.textContent = "Замеры завершены; показаны реальные результаты этого запуска.";
    renderExperiment(message.data);
    document.querySelector("#run-flow-experiment").disabled = false;
  } else if (message.type === "error") {
    experimentStatus.textContent = message.message;
    document.querySelector("#run-flow-experiment").disabled = false;
  }
});
