const svg = document.querySelector("#graph");
const condensationSvg = document.querySelector("#condensation");
const SVG_NS = "http://www.w3.org/2000/svg";
const palette = ["#3977d5", "#e17b32", "#8a55c7", "#198c78", "#d34f70", "#8a7a22", "#397f9a", "#b44b9d"];
const graph = { nodes: new Map(), edges: new Set(), nextId: 1 };
let selected = [];
let steps = [];
let stepIndex = -1;
let timer = null;
let drag = null;
let finalComponents = [];
let suppressNodeClick = false;

if (sessionStorage.getItem("play-menu-sound") === "1") {
  sessionStorage.removeItem("play-menu-sound");
  const sound = new Audio("/sounds/interface-click.wav");
  sound.volume = 0.1;
  sound.play().catch(() => {});
}

const $ = (selector) => document.querySelector(selector);
const keyOf = (from, to) => `${from}>${to}`;
const edgeFromKey = (key) => key.split(">").map(Number);
const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);

function svgElement(name, attrs = {}) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  return element;
}

function arrangeNewNode(id) {
  const count = graph.nodes.size;
  const angle = -Math.PI / 2 + (count - 1) * 2.399963229728653;
  const radius = Math.min(65 + count * 23, 205);
  graph.nodes.set(id, { x: 450 + Math.cos(angle) * radius, y: 260 + Math.sin(angle) * radius });
}

function resetAnalysis() {
  stopPlayback();
  steps = [];
  stepIndex = -1;
  finalComponents = [];
  $("#step-title").textContent = "Граф готов к обходу";
  $("#step-description").textContent = "";
  $("#step-progress").textContent = "Алгоритм не запущен";
  $("#stack-view").innerHTML = '<span class="muted">пуст</span>';
  $("#vertex-state").innerHTML = '<tr><td colspan="4" class="muted">Ожидает запуска</td></tr>';
  $("#components-view").innerHTML = '<span class="muted">Пока не найдены</span>';
  $("#previous-step").disabled = true;
  $("#next-step").disabled = true;
  $("#run-algorithm").disabled = graph.nodes.size === 0;
  condensationSvg.replaceChildren();
  drawGraph(null);
}

function addNode() {
  const id = graph.nextId++;
  arrangeNewNode(id);
  selected = [];
  resetAnalysis();
  updateDeleteButton();
}

function deleteSelected() {
  if (selected.length !== 1) return;
  const id = selected[0];
  graph.nodes.delete(id);
  for (const edge of [...graph.edges]) {
    const [from, to] = edgeFromKey(edge);
    if (from === id || to === id) graph.edges.delete(edge);
  }
  selected = [];
  resetAnalysis();
  updateDeleteButton();
}

function updateDeleteButton() {
  $("#delete-vertex").disabled = selected.length !== 1 || steps.length > 0;
}

function nodeClicked(id) {
  if (steps.length) return;
  if (!selected.length) {
    selected = [id];
  } else if (selected[0] === id) {
    selected = [];
  } else {
    const from = selected[0];
    const edge = keyOf(from, id);
    if (graph.edges.has(edge)) {
      graph.edges.delete(edge);
      $("#editor-hint").textContent = `Ребро ${from} → ${id} удалено.`;
    } else {
      graph.edges.add(edge);
      $("#editor-hint").textContent = `Добавлено ребро ${from} → ${id}. Направление задаётся порядком выбора вершин.`;
    }
    selected = [];
    resetAnalysis();
  }
  drawGraph(null);
  updateDeleteButton();
}

function graphCoordinates(event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  return point.matrixTransform(svg.getScreenCTM().inverse());
}

function drawGraph(state) {
  svg.replaceChildren();
  const defs = svgElement("defs");
  const marker = svgElement("marker", { id: "arrowhead", markerWidth: 10, markerHeight: 8, refX: 9, refY: 4, orient: "auto", markerUnits: "strokeWidth" });
  marker.append(svgElement("path", { d: "M0,0 L10,4 L0,8 z", fill: "context-stroke" }));
  defs.append(marker);
  svg.append(defs);
  svg.append(svgElement("rect", { x: 0, y: 0, width: 900, height: 520, rx: 14, class: "canvas-background" }));

  const pairCounts = new Map();
  for (const edge of graph.edges) {
    const [from, to] = edgeFromKey(edge);
    const pair = [Math.min(from, to), Math.max(from, to)].join(":");
    pairCounts.set(pair, (pairCounts.get(pair) || 0) + 1);
  }
  for (const edge of graph.edges) {
    const [from, to] = edgeFromKey(edge);
    const a = graph.nodes.get(from);
    const b = graph.nodes.get(to);
    if (!a || !b) continue;
    const edgeGroup = svgElement("g", { class: `edge-group${state?.activeEdge?.[0] === from && state?.activeEdge?.[1] === to ? " edge-active" : ""}${state?.treeEdges?.includes(edge) ? " edge-tree" : ""}` });
    let d;
    if (from === to) {
      d = `M ${a.x - 11} ${a.y - 28} C ${a.x - 59} ${a.y - 86}, ${a.x + 59} ${a.y - 86}, ${a.x + 11} ${a.y - 28}`;
    } else {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const length = Math.max(1, Math.hypot(dx, dy));
      const ux = dx / length;
      const uy = dy / length;
      const offset = pairCounts.get([Math.min(from, to), Math.max(from, to)].join(":")) > 1 ? (from < to ? 13 : -13) : 0;
      const sx = a.x + ux * 29 - uy * offset;
      const sy = a.y + uy * 29 + ux * offset;
      const ex = b.x - ux * 33 - uy * offset;
      const ey = b.y - uy * 33 + ux * offset;
      const cx = (sx + ex) / 2 - uy * offset * 1.5;
      const cy = (sy + ey) / 2 + ux * offset * 1.5;
      d = offset ? `M ${sx} ${sy} Q ${cx} ${cy} ${ex} ${ey}` : `M ${sx} ${sy} L ${ex} ${ey}`;
    }
    edgeGroup.append(svgElement("path", { d, class: "edge-path", "marker-end": "url(#arrowhead)" }));
    svg.append(edgeGroup);
  }

  for (const [id, point] of graph.nodes) {
    const isCurrent = state?.current === id;
    const isSelected = selected.includes(id);
    const componentIndex = state?.componentOf?.[id];
    const classes = ["node", isCurrent ? "node-current" : "", state?.onStack?.includes(id) ? "node-in-stack" : "", isSelected ? "node-selected" : "", componentIndex !== undefined ? `component-${componentIndex % palette.length}` : ""].filter(Boolean).join(" ");
    const group = svgElement("g", { class: classes, transform: `translate(${point.x} ${point.y})`, tabindex: 0, role: "button", "aria-label": `Вершина ${id}`, "data-id": id });
    group.append(svgElement("circle", { r: 27 }));
    const label = svgElement("text", { "text-anchor": "middle", dy: ".36em" });
    label.textContent = String(id);
    group.append(label);
    if (state?.index?.[id] !== undefined) {
      const meta = svgElement("text", { class: "node-meta", "text-anchor": "middle", y: 43 });
      meta.textContent = `${state.index[id]} / ${state.low[id]}`;
      group.append(meta);
    }
    group.addEventListener("click", (event) => {
      event.stopPropagation();
      if (suppressNodeClick) {
        suppressNodeClick = false;
        return;
      }
      nodeClicked(id);
    });
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        nodeClicked(id);
      }
    });
    group.addEventListener("pointerdown", (event) => {
      if (steps.length) return;
      event.preventDefault();
      const pointAtStart = graphCoordinates(event);
      drag = { id, pointer: event.pointerId, start: pointAtStart, origin: { ...point }, moved: false };
    });
    svg.append(group);
  }
}

function snapshot(data, title, description) {
  steps.push({ ...data, title, description });
}

function runTarjan() {
  if (!graph.nodes.size) return;
  stopPlayback();
  const index = {};
  const low = {};
  const onStack = new Set();
  const stack = [];
  const components = [];
  const treeEdges = new Set();
  const neighbors = new Map([...graph.nodes.keys()].map((id) => [id, []]));
  for (const edge of graph.edges) {
    const [from, to] = edgeFromKey(edge);
    if (neighbors.has(from) && neighbors.has(to)) neighbors.get(from).push(to);
  }
  for (const list of neighbors.values()) list.sort((a, b) => a - b);
  let nextIndex = 0;

  const save = (current, activeEdge, title, description) => snapshot({
    current,
    activeEdge: activeEdge || null,
    index: { ...index },
    low: { ...low },
    onStack: [...onStack],
    stack: [...stack],
    components: components.map((part) => [...part]),
    componentOf: Object.fromEntries(components.flatMap((part, componentId) => part.map((id) => [id, componentId]))),
    treeEdges: [...treeEdges],
  }, title, description);

  for (const root of graph.nodes.keys()) {
    if (index[root] !== undefined) continue;
    index[root] = low[root] = nextIndex++;
    stack.push(root);
    onStack.add(root);
    save(root, null, `Открываем вершину ${root}`, `Присваиваем index[${root}] = low[${root}] = ${index[root]} и помещаем вершину в стек Тарьяна.`);
    const frames = [{ vertex: root, nextNeighbor: 0, parent: null }];

    while (frames.length) {
      const frame = frames[frames.length - 1];
      const v = frame.vertex;
      const list = neighbors.get(v);
      if (frame.nextNeighbor < list.length) {
        const w = list[frame.nextNeighbor++];
        if (index[w] === undefined) {
          treeEdges.add(keyOf(v, w));
          save(v, [v, w], `Идём по ребру ${v} → ${w}`, `Вершина ${w} ещё не посещена. Это ребро дерева DFS, поэтому начинаем обход из ${w}.`);
          index[w] = low[w] = nextIndex++;
          stack.push(w);
          onStack.add(w);
          save(w, null, `Открываем вершину ${w}`, `Присваиваем index[${w}] = low[${w}] = ${index[w]} и помещаем вершину в стек.`);
          frames.push({ vertex: w, nextNeighbor: 0, parent: v });
        } else if (onStack.has(w)) {
          const before = low[v];
          low[v] = Math.min(low[v], index[w]);
          save(v, [v, w], `Проверяем ребро ${v} → ${w}`, `Вершина ${w} ещё в стеке. low[${v}] = min(${before}, index[${w}] = ${index[w]}) = ${low[v]}.`);
        } else {
          save(v, [v, w], `Проверяем ребро ${v} → ${w}`, `Вершина ${w} уже принадлежит найденной компоненте и не находится в стеке, поэтому low[${v}] не меняется.`);
        }
        continue;
      }

      frames.pop();
      if (frame.parent !== null) {
        const parent = frame.parent;
        const before = low[parent];
        low[parent] = Math.min(low[parent], low[v]);
        save(parent, [parent, v], `Возврат из ${v} в ${parent}`, `Обновляем low[${parent}] = min(${before}, low[${v}] = ${low[v]}) = ${low[parent]}.`);
      }
      if (low[v] === index[v]) {
        const component = [];
        let popped;
        do {
          popped = stack.pop();
          onStack.delete(popped);
          component.push(popped);
        } while (popped !== v);
        component.sort((a, b) => a - b);
        components.push(component);
        save(v, null, `Найдена компонента ${components.length}`, `low[${v}] = index[${v}] = ${index[v]}. Снимаем вершины со стека до ${v}: {${component.join(", ")}}.`);
      } else {
        save(v, null, `Завершили обход вершины ${v}`, `low[${v}] = ${low[v]} < index[${v}] = ${index[v]}, поэтому компоненту пока не закрываем.`);
      }
    }
  }
  save(null, null, "Обход завершён", `Алгоритм закончил обход. Найдено компонент: ${components.length}. Каждая вершина извлечена ровно один раз.`);
  finalComponents = components.map((part) => [...part]);
  stepIndex = 0;
  $("#previous-step").disabled = true;
  $("#next-step").disabled = steps.length < 2;
  $("#run-algorithm").disabled = false;
  $("#run-algorithm").innerHTML = '<span aria-hidden="true">↻</span><span>Запустить снова</span>';
  $("#editor-hint").textContent = "Редактирование временно приостановлено. Нажмите «Запустить снова», чтобы перезапустить обход.";
  updateDeleteButton();
  showStep();
  playFromCurrent();
}

function showStep() {
  if (stepIndex < 0 || stepIndex >= steps.length) return;
  const state = steps[stepIndex];
  $("#step-title").textContent = state.title;
  $("#step-description").textContent = state.description;
  $("#step-progress").textContent = `Шаг ${stepIndex + 1} из ${steps.length}`;
  $("#stack-view").innerHTML = state.stack.length ? state.stack.map((id) => `<span class="stack-chip">${id}</span>`).join('<span class="stack-arrow">←</span>') : '<span class="muted">пуст</span>';
  const ids = [...graph.nodes.keys()];
  $("#vertex-state").innerHTML = ids.map((id) => {
    const status = state.componentOf[id] !== undefined ? `SCC ${state.componentOf[id] + 1}` : state.onStack.includes(id) ? "в стеке" : state.index[id] !== undefined ? "завершена" : "не посещена";
    return `<tr><th>${id}</th><td>${state.index[id] ?? "—"}</td><td>${state.low[id] ?? "—"}</td><td>${status}</td></tr>`;
  }).join("");
  $("#components-view").innerHTML = state.components.length ? state.components.map((part, id) => `<div class="component-chip" style="--component-color:${palette[id % palette.length]}"><span class="component-swatch"></span><strong>SCC ${id + 1}</strong><span>{${part.join(", ")}}</span></div>`).join("") : '<span class="muted">Пока не найдены</span>';
  $("#previous-step").disabled = stepIndex <= 0;
  $("#next-step").disabled = stepIndex >= steps.length - 1;
  drawGraph(state);
  if (stepIndex === steps.length - 1) {
    stopPlayback();
    renderCondensation(finalComponents);
  }
}

function stopPlayback() {
  if (timer !== null) window.clearInterval(timer);
  timer = null;
  $("#run-algorithm").dataset.playing = "false";
}

function playFromCurrent() {
  stopPlayback();
  $("#run-algorithm").dataset.playing = "true";
  const speed = Number($("#speed").value);
  const interval = [1800, 1150, 750, 450, 220][speed - 1];
  timer = window.setInterval(() => {
    if (stepIndex < steps.length - 1) {
      stepIndex += 1;
      showStep();
    } else stopPlayback();
  }, interval);
}

function moveStep(delta) {
  stopPlayback();
  stepIndex = Math.max(0, Math.min(steps.length - 1, stepIndex + delta));
  showStep();
}

function renderCondensation(components) {
  condensationSvg.replaceChildren();
  const defs = svgElement("defs");
  const marker = svgElement("marker", { id: "cond-arrow", markerWidth: 10, markerHeight: 8, refX: 9, refY: 4, orient: "auto" });
  marker.append(svgElement("path", { d: "M0,0 L10,4 L0,8 z", fill: "#78917b" }));
  defs.append(marker);
  condensationSvg.append(defs);
  const bg = svgElement("rect", { x: 0, y: 0, width: 900, height: 240, rx: 12, class: "canvas-background" });
  condensationSvg.append(bg);
  if (!components.length) {
    const empty = svgElement("text", { x: 450, y: 128, "text-anchor": "middle", class: "empty-label" });
    empty.textContent = "Нет компонент для отображения";
    condensationSvg.append(empty);
    return;
  }
  const componentOf = {};
  components.forEach((part, i) => part.forEach((id) => { componentOf[id] = i; }));
  const edges = new Set();
  for (const edge of graph.edges) {
    const [from, to] = edgeFromKey(edge);
    const a = componentOf[from];
    const b = componentOf[to];
    if (a !== undefined && b !== undefined && a !== b) edges.add(keyOf(a, b));
  }
  const width = Math.max(160, Math.min(700, components.length * 130));
  const startX = 450 - width / 2 + 55;
  const points = components.map((part, i) => ({ x: components.length === 1 ? 450 : startX + i * (width - 110) / (components.length - 1), y: 120 }));
  for (const edge of edges) {
    const [from, to] = edgeFromKey(edge);
    const a = points[from];
    const b = points[to];
    const dx = b.x - a.x;
    const direction = dx < 0 ? -1 : 1;
    condensationSvg.append(svgElement("path", { d: `M ${a.x + direction * 49} ${a.y} L ${b.x - direction * 50} ${b.y}`, class: "condensation-edge", "marker-end": "url(#cond-arrow)" }));
  }
  components.forEach((part, i) => {
    const point = points[i];
    const group = svgElement("g", { class: `condensation-node component-${i % palette.length}`, transform: `translate(${point.x} ${point.y})` });
    group.append(svgElement("rect", { x: -47, y: -34, width: 94, height: 68, rx: 18 }));
    const title = svgElement("text", { x: 0, y: -4, "text-anchor": "middle", class: "condensation-title" });
    title.textContent = `SCC ${i + 1}`;
    const members = svgElement("text", { x: 0, y: 17, "text-anchor": "middle", class: "condensation-members" });
    members.textContent = `{${part.join(", ")}}`;
    group.append(title, members);
    condensationSvg.append(group);
  });
  if (!edges.size) {
    const note = svgElement("text", { x: 450, y: 218, "text-anchor": "middle", class: "empty-label" });
    note.textContent = "Между компонентами нет рёбер";
    condensationSvg.append(note);
  }
}

function makeRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6D2B79F5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function generateBenchmarkGraph(size, density, seed) {
  const random = makeRandom(seed);
  const targetEdges = Math.round(size * size * density);
  const adjacency = Array.from({ length: size }, () => []);
  const rowSets = Array.from({ length: size }, () => new Set());
  let edgeCount = 0;
  while (edgeCount < targetEdges) {
    const from = Math.floor(random() * size);
    const to = Math.floor(random() * size);
    if (rowSets[from].has(to)) continue;
    rowSets[from].add(to);
    adjacency[from].push(to);
    edgeCount += 1;
  }
  return adjacency;
}

function tarjanComponentCount(adjacency) {
  const size = adjacency.length;
  const index = new Int32Array(size).fill(-1);
  const low = new Int32Array(size);
  const inStack = new Uint8Array(size);
  const tarjanStack = [];
  let nextIndex = 0;
  let componentCount = 0;
  for (let root = 0; root < size; root += 1) {
    if (index[root] !== -1) continue;
    index[root] = low[root] = nextIndex++;
    tarjanStack.push(root);
    inStack[root] = 1;
    const frames = [{ vertex: root, next: 0, parent: -1 }];
    while (frames.length) {
      const frame = frames[frames.length - 1];
      const v = frame.vertex;
      if (frame.next < adjacency[v].length) {
        const w = adjacency[v][frame.next++];
        if (index[w] === -1) {
          index[w] = low[w] = nextIndex++;
          tarjanStack.push(w);
          inStack[w] = 1;
          frames.push({ vertex: w, next: 0, parent: v });
        } else if (inStack[w]) low[v] = Math.min(low[v], index[w]);
      } else {
        frames.pop();
        if (frame.parent !== -1) low[frame.parent] = Math.min(low[frame.parent], low[v]);
        if (low[v] === index[v]) {
          let popped;
          do {
            popped = tarjanStack.pop();
            inStack[popped] = 0;
          } while (popped !== v);
          componentCount += 1;
        }
      }
    }
  }
  return componentCount;
}

function kosarajuComponentCount(adjacency) {
  const size = adjacency.length;
  const reverse = Array.from({ length: size }, () => []);
  for (let from = 0; from < size; from += 1) {
    for (const to of adjacency[from]) reverse[to].push(from);
  }
  const visited = new Uint8Array(size);
  const order = [];
  for (let root = 0; root < size; root += 1) {
    if (visited[root]) continue;
    visited[root] = 1;
    const frames = [{ vertex: root, next: 0 }];
    while (frames.length) {
      const frame = frames[frames.length - 1];
      if (frame.next < adjacency[frame.vertex].length) {
        const to = adjacency[frame.vertex][frame.next++];
        if (!visited[to]) {
          visited[to] = 1;
          frames.push({ vertex: to, next: 0 });
        }
      } else {
        order.push(frame.vertex);
        frames.pop();
      }
    }
  }
  visited.fill(0);
  let componentCount = 0;
  for (let i = order.length - 1; i >= 0; i -= 1) {
    const root = order[i];
    if (visited[root]) continue;
    componentCount += 1;
    visited[root] = 1;
    const stack = [root];
    while (stack.length) {
      const vertex = stack.pop();
      for (const to of reverse[vertex]) {
        if (visited[to]) continue;
        visited[to] = 1;
        stack.push(to);
      }
    }
  }
  return componentCount;
}

async function runBenchmark() {
  const button = $("#run-benchmark");
  const status = $("#benchmark-status");
  const results = $("#benchmark-results");
  button.disabled = true;
  results.replaceChildren();
  const cases = [
    [1000, 0.0002], [1000, 0.001], [1000, 0.005],
    [5000, 0.0002], [5000, 0.001], [5000, 0.005],
    [10000, 0.0002], [10000, 0.001], [10000, 0.005],
  ];
  try {
    for (let i = 0; i < cases.length; i += 1) {
      const [size, density] = cases[i];
      status.textContent = `Строим граф ${i + 1} из ${cases.length}: ${size} вершин, плотность ${(density * 100).toFixed(2)}%…`;
      await new Promise((resolve) => window.setTimeout(resolve, 20));
      const adjacency = generateBenchmarkGraph(size, density, size * 10000 + Math.round(density * 1e7));
      const edgeCount = adjacency.reduce((sum, list) => sum + list.length, 0);
      const startTarjan = performance.now();
      const tarjanCount = tarjanComponentCount(adjacency);
      const tarjanMs = performance.now() - startTarjan;
      const startKosaraju = performance.now();
      const kosarajuCount = kosarajuComponentCount(adjacency);
      const kosarajuMs = performance.now() - startKosaraju;
      const row = document.createElement("tr");
      row.innerHTML = `<th>${size.toLocaleString("ru-RU")}</th><td>${(density * 100).toFixed(2)}%</td><td>${edgeCount.toLocaleString("ru-RU")}</td><td>${tarjanCount} / ${kosarajuCount}</td><td>${tarjanMs.toFixed(2)} мс</td><td>1</td><td>${kosarajuMs.toFixed(2)} мс</td><td>2</td>`;
      results.append(row);
    }
    status.textContent = "Эксперимент завершён. В столбце SCC показаны результаты Тарьяна / Косараю.";
  } catch (error) {
    status.textContent = `Не удалось выполнить эксперимент: ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

$("#add-vertex").addEventListener("click", addNode);
$("#delete-vertex").addEventListener("click", deleteSelected);
$("#run-algorithm").addEventListener("click", () => {
  if (steps.length) {
    stopPlayback();
    stepIndex = 0;
    showStep();
    playFromCurrent();
  } else runTarjan();
});
$("#previous-step").addEventListener("click", () => moveStep(-1));
$("#next-step").addEventListener("click", () => moveStep(1));
$("#speed").addEventListener("input", (event) => {
  const labels = ["Медленно", "Ниже обычной", "Обычная", "Быстро", "Очень быстро"];
  $("#speed-label").textContent = labels[Number(event.target.value) - 1];
  if (timer !== null) playFromCurrent();
});
$("#run-benchmark").addEventListener("click", runBenchmark);
svg.addEventListener("click", (event) => {
  if (event.target === svg || event.target.classList.contains("canvas-background")) {
    selected = [];
    drawGraph(null);
    updateDeleteButton();
  }
});
window.addEventListener("pointermove", (event) => {
  if (!drag || drag.pointer !== event.pointerId) return;
  const cursor = graphCoordinates(event);
  const dx = cursor.x - drag.start.x;
  const dy = cursor.y - drag.start.y;
  if (Math.hypot(dx, dy) > 3) drag.moved = true;
  if (!drag.moved) return;
  graph.nodes.set(drag.id, { x: Math.max(38, Math.min(862, drag.origin.x + dx)), y: Math.max(42, Math.min(478, drag.origin.y + dy)) });
  drawGraph(null);
});
window.addEventListener("pointerup", (event) => {
  if (!drag || drag.pointer !== event.pointerId) return;
  const moved = drag.moved;
  drag = null;
  if (moved) {
    selected = [];
    suppressNodeClick = true;
    window.setTimeout(() => { suppressNodeClick = false; }, 0);
    $("#editor-hint").textContent = "Вершину можно перетащить в удобное место.";
    drawGraph(null);
  }
});
window.addEventListener("pointercancel", () => { drag = null; });

// Небольшой пример из теории сразу показывает, как работает редактор.
for (let id = 1; id <= 6; id += 1) {
  graph.nextId = id;
  arrangeNewNode(id);
  graph.nextId = id + 1;
}
for (const [from, to] of [[1, 2], [2, 3], [3, 1], [3, 4], [4, 5], [5, 4], [5, 6]]) graph.edges.add(keyOf(from, to));
$("#editor-hint").textContent = "";
resetAnalysis();
