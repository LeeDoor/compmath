"""Максимальный поток: предпотоковый push-relabel, Edmonds–Karp и Диниц."""

from __future__ import annotations

from collections import deque
from typing import Any


def validate_network(
    vertices: int, edges: list[dict[str, int]], source: int, sink: int
) -> list[tuple[int, int, int]]:
    if isinstance(vertices, bool) or not isinstance(vertices, int) or not 2 <= vertices <= 500:
        raise ValueError("Число вершин должно быть целым от 2 до 500.")
    if (
        isinstance(source, bool) or not isinstance(source, int)
        or isinstance(sink, bool) or not isinstance(sink, int)
        or not 0 <= source < vertices or not 0 <= sink < vertices
        or source == sink
    ):
        raise ValueError("Исток и сток должны быть разными существующими вершинами.")
    if not isinstance(edges, list) or len(edges) > 10000:
        raise ValueError("Список рёбер должен содержать не более 10000 рёбер.")

    validated: list[tuple[int, int, int]] = []
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("Каждое ребро должно быть объектом.")
        start, end, capacity = edge.get("from"), edge.get("to"), edge.get("capacity")
        if (
            isinstance(start, bool) or not isinstance(start, int)
            or isinstance(end, bool) or not isinstance(end, int)
            or not 0 <= start < vertices or not 0 <= end < vertices
            or start == end
        ):
            raise ValueError("У каждого ребра должны быть разные существующие концы.")
        if (
            isinstance(capacity, bool) or not isinstance(capacity, int)
            or capacity < 0
        ):
            raise ValueError("Пропускная способность должна быть целым числом не меньше 0.")
        validated.append((start, end, capacity))
    return validated


def _residual_graph(
    vertices: int, edges: list[tuple[int, int, int]]
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    adjacency: list[list[dict[str, Any]]] = [[] for _ in range(vertices)]
    originals: list[dict[str, Any]] = []
    for start, end, capacity in edges:
        forward: dict[str, Any] = {"to": end, "capacity": capacity, "reverse": None}
        backward: dict[str, Any] = {"to": start, "capacity": 0, "reverse": forward}
        forward["reverse"] = backward
        adjacency[start].append(forward)
        adjacency[end].append(backward)
        originals.append(
            {"from": start, "to": end, "capacity": capacity, "residual": forward}
        )
    return adjacency, originals


def _edge_flows(originals: list[dict[str, Any]]) -> list[dict[str, int]]:
    return [
        {
            "from": edge["from"],
            "to": edge["to"],
            "capacity": edge["capacity"],
            "flow": edge["capacity"] - edge["residual"]["capacity"],
        }
        for edge in originals
    ]


def _flow_paths(
    vertices: int, source: int, sink: int, edge_flows: list[dict[str, int]]
) -> list[dict[str, Any]]:
    remaining = [edge["flow"] for edge in edge_flows]
    outgoing: list[list[int]] = [[] for _ in range(vertices)]
    for index, edge in enumerate(edge_flows):
        if edge["flow"] > 0:
            outgoing[edge["from"]].append(index)

    paths: list[dict[str, Any]] = []
    while True:
        parent: list[tuple[int, int] | None] = [None] * vertices
        parent[source] = (source, -1)
        stack = [source]
        while stack and parent[sink] is None:
            vertex = stack.pop()
            for edge_index in outgoing[vertex]:
                edge = edge_flows[edge_index]
                neighbor = edge["to"]
                if remaining[edge_index] > 0 and parent[neighbor] is None:
                    parent[neighbor] = (vertex, edge_index)
                    stack.append(neighbor)
                    if neighbor == sink:
                        break
        if parent[sink] is None:
            break
        path: list[int] = []
        cursor = sink
        amount: int | None = None
        while cursor != source:
            previous, edge_index = parent[cursor]  # type: ignore[misc]
            path.append(edge_index)
            amount = remaining[edge_index] if amount is None else min(amount, remaining[edge_index])
            cursor = previous
        assert amount is not None
        cursor = sink
        while cursor != source:
            previous, edge_index = parent[cursor]  # type: ignore[misc]
            remaining[edge_index] -= amount
            cursor = previous
        paths.append(
            {
                "vertices": [source]
                + [edge_flows[index]["to"] for index in reversed(path)],
                "flow": amount,
            }
        )
    return paths


def _result(
    vertices: int,
    source: int,
    sink: int,
    value: int,
    originals: list[dict[str, Any]],
    metrics: dict[str, int],
    steps: list[dict[str, Any]],
    truncated_steps: bool,
    residual_reachable: list[bool],
) -> dict[str, Any]:
    edge_flows = _edge_flows(originals)
    cut_edges = [
        {
            "from": edge["from"],
            "to": edge["to"],
            "capacity": edge["capacity"],
        }
        for edge in edge_flows
        if residual_reachable[edge["from"]] and not residual_reachable[edge["to"]]
    ]
    return {
        "value": value,
        "edge_flows": edge_flows,
        "paths": _flow_paths(vertices, source, sink, edge_flows),
        "min_cut": {
            "source_side": [vertex for vertex, reachable in enumerate(residual_reachable) if reachable],
            "sink_side": [vertex for vertex, reachable in enumerate(residual_reachable) if not reachable],
            "edges": cut_edges,
            "capacity": sum(edge["capacity"] for edge in cut_edges),
        },
        "metrics": metrics,
        "steps": steps,
        "steps_truncated": truncated_steps,
    }


def karzanov(
    vertices: int,
    edges: list[dict[str, int]],
    source: int,
    sink: int,
    step_limit: int = 500,
) -> dict[str, Any]:
    """FIFO push-relabel (preflow) max flow, with heights and vertex excess."""
    validated = validate_network(vertices, edges, source, sink)
    adjacency, originals = _residual_graph(vertices, validated)
    height = [0] * vertices
    height[source] = vertices
    excess = [0] * vertices
    current = [0] * vertices
    metrics = {"pushes": 0, "relabels": 0, "edge_scans": 0}
    steps: list[dict[str, Any]] = []
    truncated = False

    def record(step: dict[str, Any]) -> None:
        nonlocal truncated
        if len(steps) < step_limit:
            steps.append(step)
        else:
            truncated = True

    active: deque[int] = deque()
    queued = [False] * vertices
    for edge in adjacency[source]:
        if edge["capacity"] == 0:
            continue
        amount = edge["capacity"]
        edge["capacity"] = 0
        edge["reverse"]["capacity"] += amount
        excess[source] -= amount
        excess[edge["to"]] += amount
        metrics["pushes"] += 1
        record(
            {
                "type": "push",
                "from": source,
                "to": edge["to"],
                "amount": amount,
                "reason": "инициализация предпотока",
                "excess": excess[edge["to"]],
                "height": height[source],
            }
        )
        neighbor = edge["to"]
        if neighbor not in (source, sink) and not queued[neighbor]:
            active.append(neighbor)
            queued[neighbor] = True

    while active:
        vertex = active.popleft()
        queued[vertex] = False
        while excess[vertex] > 0:
            if current[vertex] >= len(adjacency[vertex]):
                reachable_heights: list[int] = []
                for edge in adjacency[vertex]:
                    metrics["edge_scans"] += 1
                    if edge["capacity"] > 0:
                        reachable_heights.append(height[edge["to"]])
                if not reachable_heights:
                    raise RuntimeError("Активная вершина не имеет допустимого остаточного ребра.")
                old_height = height[vertex]
                height[vertex] = min(reachable_heights) + 1
                current[vertex] = 0
                metrics["relabels"] += 1
                record(
                    {
                        "type": "relabel",
                        "vertex": vertex,
                        "from_height": old_height,
                        "to_height": height[vertex],
                        "excess": excess[vertex],
                    }
                )
                continue

            edge = adjacency[vertex][current[vertex]]
            metrics["edge_scans"] += 1
            if edge["capacity"] > 0 and height[vertex] == height[edge["to"]] + 1:
                amount = min(excess[vertex], edge["capacity"])
                was_inactive = excess[edge["to"]] == 0
                edge["capacity"] -= amount
                edge["reverse"]["capacity"] += amount
                excess[vertex] -= amount
                excess[edge["to"]] += amount
                metrics["pushes"] += 1
                record(
                    {
                        "type": "push",
                        "from": vertex,
                        "to": edge["to"],
                        "amount": amount,
                        "reason": "допустимое ребро",
                        "excess": excess[edge["to"]],
                        "height": height[vertex],
                    }
                )
                neighbor = edge["to"]
                if (
                    was_inactive
                    and neighbor not in (source, sink)
                    and not queued[neighbor]
                ):
                    active.append(neighbor)
                    queued[neighbor] = True
            else:
                current[vertex] += 1

        if excess[vertex] > 0 and not queued[vertex]:
            active.append(vertex)
            queued[vertex] = True

    reachable = _residual_reachable(adjacency, source, metrics)
    return _result(
        vertices,
        source,
        sink,
        excess[sink],
        originals,
        metrics,
        steps,
        truncated,
        reachable,
    )


def ford_fulkerson(
    vertices: int,
    edges: list[dict[str, int]],
    source: int,
    sink: int,
    step_limit: int = 500,
) -> dict[str, Any]:
    """Ford–Fulkerson with DFS augmenting paths (integer capacities)."""
    validated = validate_network(vertices, edges, source, sink)
    adjacency, originals = _residual_graph(vertices, validated)
    metrics = {"augmentations": 0, "path_searches": 0, "edge_scans": 0}
    steps: list[dict[str, Any]] = []
    truncated = False
    value = 0

    while True:
        metrics["path_searches"] += 1
        parent: list[tuple[int, dict[str, Any]] | None] = [None] * vertices
        parent[source] = (source, {})
        stack = [source]
        while stack and parent[sink] is None:
            vertex = stack.pop()
            for edge in adjacency[vertex]:
                metrics["edge_scans"] += 1
                if edge["capacity"] > 0 and parent[edge["to"]] is None:
                    parent[edge["to"]] = (vertex, edge)
                    stack.append(edge["to"])
                    if edge["to"] == sink:
                        break
        if parent[sink] is None:
            break

        amount: int | None = None
        path: list[int] = [sink]
        cursor = sink
        while cursor != source:
            previous, edge = parent[cursor]  # type: ignore[misc]
            amount = edge["capacity"] if amount is None else min(amount, edge["capacity"])
            cursor = previous
            path.append(cursor)
        assert amount is not None
        cursor = sink
        while cursor != source:
            previous, edge = parent[cursor]  # type: ignore[misc]
            edge["capacity"] -= amount
            edge["reverse"]["capacity"] += amount
            cursor = previous
        value += amount
        metrics["augmentations"] += 1
        if len(steps) < step_limit:
            steps.append({"path": list(reversed(path)), "amount": amount, "value": value})
        else:
            truncated = True

    reachable = _residual_reachable(adjacency, source, metrics)
    return _result(
        vertices, source, sink, value, originals, metrics, steps, truncated, reachable
    )


def dinic(
    vertices: int, edges: list[dict[str, int]], source: int, sink: int
) -> dict[str, Any]:
    """Dinic max flow with BFS level graphs and blocking-flow DFS."""
    validated = validate_network(vertices, edges, source, sink)
    adjacency, originals = _residual_graph(vertices, validated)
    metrics = {"phases": 0, "augmentations": 0, "edge_scans": 0}
    value = 0

    while True:
        level = [-1] * vertices
        level[source] = 0
        queue = deque([source])
        while queue:
            vertex = queue.popleft()
            for edge in adjacency[vertex]:
                metrics["edge_scans"] += 1
                if edge["capacity"] > 0 and level[edge["to"]] < 0:
                    level[edge["to"]] = level[vertex] + 1
                    queue.append(edge["to"])
        if level[sink] < 0:
            break
        metrics["phases"] += 1
        current = [0] * vertices

        def send(vertex: int, amount: int) -> int:
            if vertex == sink:
                return amount
            while current[vertex] < len(adjacency[vertex]):
                edge = adjacency[vertex][current[vertex]]
                metrics["edge_scans"] += 1
                if edge["capacity"] > 0 and level[edge["to"]] == level[vertex] + 1:
                    pushed = send(edge["to"], min(amount, edge["capacity"]))
                    if pushed:
                        edge["capacity"] -= pushed
                        edge["reverse"]["capacity"] += pushed
                        return pushed
                current[vertex] += 1
            return 0

        while True:
            pushed = send(source, 10**30)
            if not pushed:
                break
            value += pushed
            metrics["augmentations"] += 1

    reachable = _residual_reachable(adjacency, source, metrics)
    return _result(
        vertices, source, sink, value, originals, metrics, [], False, reachable
    )


def _residual_reachable(
    adjacency: list[list[dict[str, Any]]], source: int, metrics: dict[str, int]
) -> list[bool]:
    reachable = [False] * len(adjacency)
    reachable[source] = True
    queue = deque([source])
    while queue:
        vertex = queue.popleft()
        for edge in adjacency[vertex]:
            metrics["edge_scans"] += 1
            if edge["capacity"] > 0 and not reachable[edge["to"]]:
                reachable[edge["to"]] = True
                queue.append(edge["to"])
    return reachable
