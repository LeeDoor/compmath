const example = [
  "- 3 8 - -4",
  "- - - 1 7",
  "- 4 - - -",
  "2 - -5 - -",
  "- - - 6 -",
].join("\n");

const form = document.querySelector("#floyd-form");
const matrixInput = document.querySelector("#matrix-input");
const matrixEditor = document.querySelector("#matrix-editor");
const vertexCount = document.querySelector("#vertex-count");
const sourceInput = document.querySelector("#source-input");
const targetInput = document.querySelector("#target-input");
const result = document.querySelector("#result");
const experimentStatus = document.querySelector("#experiment-status");
const experimentResult = document.querySelector("#experiment-result");
const benchmarkWorker = new Worker("/floyd-benchmark-worker.js");

function parseMatrix(text) {
  const rows = text.trim().split(/\r?\n/).map((line) =>
    line.trim().split(/[\s,;]+/).map((value) => {
      if (["-", "∞", "inf", "infinity"].includes(value.toLowerCase())) {
        return null;
      }
      const number = Number(value);
      if (!Number.isFinite(number)) {
        throw new Error(`Некорректный вес ребра: ${value}`);
      }
      return number;
    }),
  );
  if (!rows.length || rows.some((row) => row.length !== rows.length)) {
    throw new Error("Матрица должна быть непустой и квадратной.");
  }
  return rows;
}

function formatMatrix(matrix) {
  return matrix.map((row) => row.map((value) => value === null ? "-" : value).join(" ")).join("\n");
}

function renderMatrixEditor(matrix) {
  matrixEditor.replaceChildren();
  const wrapper = document.createElement("div");
  wrapper.className = "matrix-table-scroll";
  const table = document.createElement("table");
  table.className = "matrix-input-table";
  const head = document.createElement("thead");
  const headerRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.textContent = "От \\ До";
  headerRow.append(corner);
  matrix.forEach((_, index) => {
    const header = document.createElement("th");
    header.textContent = String(index + 1);
    header.scope = "col";
    headerRow.append(header);
  });
  head.append(headerRow);
  table.append(head);

  const body = document.createElement("tbody");
  matrix.forEach((row, rowIndex) => {
    const tableRow = document.createElement("tr");
    const rowHeader = document.createElement("th");
    rowHeader.textContent = String(rowIndex + 1);
    rowHeader.scope = "row";
    tableRow.append(rowHeader);
    row.forEach((weight, columnIndex) => {
      const cell = document.createElement("td");
      const input = document.createElement("input");
      input.type = "text";
      input.inputMode = "decimal";
      input.autocomplete = "off";
      input.className = "matrix-cell";
      input.value = weight === null ? "" : String(weight);
      input.placeholder = "—";
      input.setAttribute("aria-label", `Вес ребра ${rowIndex + 1} → ${columnIndex + 1}; пусто — нет ребра`);
      input.addEventListener("input", () => {
        matrixInput.value = formatMatrix(readMatrixEditor());
        matrixInput.setCustomValidity("");
      });
      cell.append(input);
      tableRow.append(cell);
    });
    body.append(tableRow);
  });
  table.append(body);
  wrapper.append(table);
  matrixEditor.append(wrapper);
  vertexCount.value = String(matrix.length);
  sourceInput.max = String(matrix.length);
  targetInput.max = String(matrix.length);
  if (Number(sourceInput.value) > matrix.length) sourceInput.value = "1";
  if (Number(targetInput.value) > matrix.length) targetInput.value = String(matrix.length);
}

function readMatrixEditor() {
  return [...matrixEditor.querySelectorAll("tbody tr")].map((row) =>
    [...row.querySelectorAll("input")].map((input) => {
      const value = input.value.trim();
      if (!value || ["-", "∞", "inf"].includes(value.toLowerCase())) return null;
      const number = Number(value);
      if (!Number.isFinite(number)) {
        throw new Error(`Некорректный вес ребра: ${value}`);
      }
      return number;
    }),
  );
}

function syncEditorFromText() {
  try {
    const matrix = parseMatrix(matrixInput.value);
    if (matrix.length <= 15) {
      renderMatrixEditor(matrix);
      matrixInput.setCustomValidity("");
    } else {
      matrixEditor.replaceChildren();
      const hint = document.createElement("p");
      hint.className = "input-hint";
      hint.textContent = "Таблица поддерживает до 15 вершин; большую матрицу можно вычислить из текстового поля.";
      matrixEditor.append(hint);
    }
  } catch (error) {
    matrixInput.setCustomValidity(error.message);
  }
}

function renderMatrix(matrix, className = "algorithm-result-table") {
  const table = document.createElement("table");
  table.className = className;
  const head = document.createElement("thead");
  const headerRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.textContent = "От \\ До";
  headerRow.append(corner);
  matrix.forEach((_, index) => {
    const header = document.createElement("th");
    header.textContent = String(index + 1);
    header.scope = "col";
    headerRow.append(header);
  });
  head.append(headerRow);
  table.append(head);
  const body = document.createElement("tbody");
  matrix.forEach((row, rowIndex) => {
    const tableRow = document.createElement("tr");
    const rowHeader = document.createElement("th");
    rowHeader.textContent = String(rowIndex + 1);
    rowHeader.scope = "row";
    tableRow.append(rowHeader);
    row.forEach((distance) => {
      const cell = document.createElement("td");
      cell.textContent = distance === null ? "∞" : String(distance);
      tableRow.append(cell);
    });
    body.append(tableRow);
  });
  table.append(body);
  return table;
}

function renderTrace(trace) {
  const details = document.createElement("details");
  details.className = "calculation-steps";
  const summary = document.createElement("summary");
  summary.textContent = `Показать ход вычислений (${trace.length} итераций)`;
  details.append(summary);
  const description = document.createElement("p");
  description.className = "input-hint";
  description.textContent = "На шаге k проверяется кандидат D[i,k] + D[k,j]. Пересматривается только выбранная пара i → j; если кандидат меньше прежнего расстояния, путь обновляется через k.";
  details.append(description);

  const table = document.createElement("table");
  table.className = "trace-table";
  const head = document.createElement("thead");
  const header = document.createElement("tr");
  for (const label of ["Промежуточная вершина k", "D[i,k] + D[k,j]", "Прежнее расстояние", "Решение и путь после шага"]) {
    const cell = document.createElement("th");
    cell.textContent = label;
    header.append(cell);
  }
  head.append(header);
  table.append(head);
  const body = document.createElement("tbody");
  for (const step of trace) {
    const row = document.createElement("tr");
    const values = [
      String(step.intermediate + 1),
      step.candidate === null
        ? "недостижимо"
        : `${step.from_intermediate} + ${step.to_target} = ${step.candidate}`,
      step.previous === null ? "∞" : String(step.previous),
      `${step.updated ? "обновлено" : "без изменения"}: ${step.distance === null ? "∞" : step.distance}; путь ${step.path ? step.path.map((vertex) => vertex + 1).join(" → ") : "нет"}`,
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    if (step.updated) row.className = "trace-updated";
    body.append(row);
  }
  table.append(body);
  const scroll = document.createElement("div");
  scroll.className = "algorithm-result-scroll";
  scroll.append(table);
  details.append(scroll);
  return details;
}

document.querySelector("#resize-matrix").addEventListener("click", () => {
  const size = Number(vertexCount.value);
  if (!Number.isInteger(size) || size < 2 || size > 15) {
    matrixInput.setCustomValidity("Редактор таблицы поддерживает от 2 до 15 вершин.");
    matrixInput.reportValidity();
    return;
  }
  let previous;
  try {
    previous = parseMatrix(matrixInput.value);
  } catch {
    previous = [];
  }
  const matrix = Array.from({ length: size }, (_, row) =>
    Array.from({ length: size }, (_, column) => previous[row]?.[column] ?? null),
  );
  renderMatrixEditor(matrix);
  matrixInput.value = formatMatrix(matrix);
  matrixInput.setCustomValidity("");
});

document.querySelector("#example-button").addEventListener("click", () => {
  matrixInput.value = example;
  sourceInput.value = "1";
  targetInput.value = "3";
  syncEditorFromText();
});

matrixInput.addEventListener("input", syncEditorFromText);
matrixInput.value = example;
syncEditorFromText();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  result.replaceChildren();
  const submitButton = form.querySelector('button[type="submit"]');
  submitButton.disabled = true;
  try {
    const matrix = matrixInput.value.trim()
      ? parseMatrix(matrixInput.value)
      : readMatrixEditor();
    const source = Number(sourceInput.value) - 1;
    const target = Number(targetInput.value) - 1;
    if (
      !Number.isInteger(source) || !Number.isInteger(target)
      || source < 0 || target < 0
      || source >= matrix.length || target >= matrix.length
    ) {
      throw new Error("Номера вершин должны быть от 1 до размера матрицы.");
    }

    const response = await fetch("/api/floyd-warshall", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ matrix, source, target }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Не удалось выполнить вычисление.");
    }

    const heading = document.createElement("h2");
    heading.className = "result-heading";
    heading.textContent = "Матрица кратчайших расстояний";
    const pathText = document.createElement("p");
    pathText.className = "algorithm-result-text";
    pathText.textContent = payload.path
      ? `Кратчайший путь: ${payload.path.map((vertex) => vertex + 1).join(" → ")}; длина: ${payload.distance}.`
      : "Между выбранными вершинами пути нет.";
    result.append(heading, renderMatrix(payload.distances), pathText, renderTrace(payload.trace));
  } catch (error) {
    const message = document.createElement("p");
    message.className = "error";
    message.textContent = error.message;
    result.append(message);
  } finally {
    submitButton.disabled = false;
  }
});

function renderBenchmark(data) {
  experimentResult.replaceChildren();
  const summary = document.createElement("p");
  summary.className = "algorithm-result-text";
  summary.textContent = `Измерено сейчас: ${data.repeats} повтора на каждом графе; V = ${data.results.map((item) => item.vertices).join(", ")}. Графы сгенерированы с p=${data.density} и весами 1–30.`;
  experimentResult.append(summary);

  const chartTitle = document.createElement("h3");
  chartTitle.className = "algorithm-result-heading";
  chartTitle.textContent = "Время выполнения и ориентир V³";
  experimentResult.append(chartTitle, renderBenchmarkChart(data.results));

  const table = document.createElement("table");
  table.className = "benchmark-table";
  const thead = document.createElement("thead");
  const headingRow = document.createElement("tr");
  for (const label of ["Вершины V", "Флойд-Уоршелл, среднее", "Дейкстра из всех вершин, среднее", "Флойд / Дейкстра (меньше 1 — Флойд быстрее)"]) {
    const cell = document.createElement("th");
    cell.textContent = label;
    headingRow.append(cell);
  }
  thead.append(headingRow);
  table.append(thead);
  const tbody = document.createElement("tbody");
  for (const row of data.results) {
    const tr = document.createElement("tr");
    for (const value of [
      row.vertices,
      `${row.floyd_mean.toFixed(4)} с ± ${row.floyd_stdev.toFixed(4)}`,
      `${row.dijkstra_mean.toFixed(4)} с ± ${row.dijkstra_stdev.toFixed(4)}`,
      `${row.ratio.toFixed(2)}×`,
    ]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      tr.append(cell);
    }
    tbody.append(tr);
  }
  table.append(tbody);
  experimentResult.append(table);

  const note = document.createElement("p");
  note.className = "input-hint";
  note.textContent = "На данном разреженном наборе Флойд-Уоршелл растёт близко к кубической кривой: пунктир — V³, нормированная на первое измерение. Это ориентир, а не аппроксимация данных. Результаты зависят от браузера, нагрузки и прогрева; повторный запуск может дать другие времена. При росте V кубическая работа быстро становится заметной.";
  experimentResult.append(note);
}

function renderBenchmarkChart(results) {
  const width = 760;
  const height = 300;
  const margin = { top: 20, right: 24, bottom: 52, left: 75 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const firstVertices = results[0].vertices;
  const lastVertices = results[results.length - 1].vertices;
  const cubicEnd = results[0].floyd_mean * (lastVertices / firstVertices) ** 3;
  const maxTime = Math.max(...results.map((row) => row.floyd_mean), cubicEnd) * 1.15;
  const x = (index) => margin.left
    + (results[index].vertices - firstVertices) * plotWidth / (lastVertices - firstVertices);
  const y = (value) => margin.top + plotHeight * (1 - value / maxTime);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "График измеренного времени Флойда-Уоршелла и Дейкстры и ориентира кубического роста");

  const add = (name, attributes, text) => {
    const element = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text) element.textContent = text;
    svg.append(element);
    return element;
  };
  add("line", { x1: margin.left, y1: margin.top, x2: margin.left, y2: margin.top + plotHeight, class: "chart-axis" });
  add("line", { x1: margin.left, y1: margin.top + plotHeight, x2: width - margin.right, y2: margin.top + plotHeight, class: "chart-axis" });
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = maxTime * tick / 4;
    const tickY = y(value);
    add("line", { x1: margin.left - 4, y1: tickY, x2: width - margin.right, y2: tickY, class: "chart-grid" });
    add("text", { x: margin.left - 8, y: tickY + 4, "text-anchor": "end", class: "chart-label" }, value.toFixed(value < 1 ? 2 : 1));
  }
  const series = [
    { key: "floyd_mean", label: "Флойд-Уоршелл", className: "chart-floyd" },
    { key: "dijkstra_mean", label: "Дейкстра", className: "chart-dijkstra" },
    {
      key: "cubic_reference",
      label: "Ориентир V³",
      className: "chart-cubic",
      value: (index) => results[0].floyd_mean * (results[index].vertices / results[0].vertices) ** 3,
    },
  ];
  for (const seriesItem of series) {
    const valueAt = seriesItem.value || ((index) => results[index][seriesItem.key]);
    if (seriesItem.key === "cubic_reference") {
      const sampleCount = 40;
      const points = Array.from({ length: sampleCount + 1 }, (_, sample) => {
        const vertices = firstVertices + (lastVertices - firstVertices) * sample / sampleCount;
        const value = results[0].floyd_mean * (vertices / firstVertices) ** 3;
        const px = margin.left + (vertices - firstVertices) * plotWidth / (lastVertices - firstVertices);
        return `${sample === 0 ? "M" : "L"} ${px} ${y(value)}`;
      }).join(" ");
      add("path", { d: points, class: seriesItem.className });
    } else {
      const points = results.map((_, index) => `${x(index)},${y(valueAt(index))}`).join(" ");
      add("polyline", { points, class: seriesItem.className });
    }
    if (seriesItem.key !== "cubic_reference") {
      results.forEach((_, index) => add("circle", { cx: x(index), cy: y(valueAt(index)), r: 4, class: seriesItem.className }));
    }
  }
  results.forEach((row, index) => add("text", { x: x(index), y: height - margin.bottom + 22, "text-anchor": "middle", class: "chart-label" }, String(row.vertices)));
  add("text", { x: width / 2, y: height - 8, "text-anchor": "middle", class: "chart-label" }, "Число вершин V");
  add("text", { x: 16, y: height / 2, transform: `rotate(-90 16 ${height / 2})`, "text-anchor": "middle", class: "chart-label" }, "Секунды");

  const legend = document.createElement("div");
  legend.className = "chart-legend";
  for (const seriesItem of series) {
    const item = document.createElement("span");
    item.className = seriesItem.className;
    item.textContent = seriesItem.label;
    legend.append(item);
  }
  const container = document.createElement("div");
  container.className = "benchmark-chart";
  container.append(svg, legend);
  return container;
}

document.querySelector("#run-experiment").addEventListener("click", () => {
  const button = document.querySelector("#run-experiment");
  const repeats = Number(document.querySelector("#benchmark-repeats").value);
  if (!Number.isInteger(repeats) || repeats < 2 || repeats > 7) {
    experimentStatus.textContent = "Выберите от 2 до 7 повторов.";
    return;
  }
  button.disabled = true;
  experimentResult.replaceChildren();
  experimentStatus.textContent = "Прогрев алгоритмов… затем начнутся реальные замеры. Интерфейс останется доступен.";
  benchmarkWorker.postMessage({ repeats });
});

benchmarkWorker.addEventListener("message", (event) => {
  const message = event.data;
  if (message.type === "progress") {
    experimentStatus.textContent = message.text;
  } else if (message.type === "done") {
    experimentStatus.textContent = "Эксперимент завершён. Показаны результаты этого запуска.";
    renderBenchmark(message.data);
    document.querySelector("#run-experiment").disabled = false;
  } else if (message.type === "error") {
    experimentStatus.textContent = message.message;
    document.querySelector("#run-experiment").disabled = false;
  }
});
