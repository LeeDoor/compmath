"""Алгоритмы кратчайших путей для ориентированных взвешенных графов."""

from __future__ import annotations

import heapq
import math
from numbers import Real
from typing import Optional, Sequence


Matrix = Sequence[Sequence[Optional[Real]]]


def _validated_matrix(matrix: Matrix) -> list[list[Optional[Real]]]:
    if not matrix:
        raise ValueError("Матрица смежности должна быть непустой.")
    size = len(matrix)
    if any(len(row) != size for row in matrix):
        raise ValueError("Матрица смежности должна быть квадратной.")

    result: list[list[Optional[Real]]] = []
    for row in matrix:
        validated_row: list[Optional[Real]] = []
        for weight in row:
            if weight is not None and (
                isinstance(weight, bool)
                or not isinstance(weight, Real)
                or not math.isfinite(weight)
            ):
                raise ValueError("Вес ребра должен быть конечным числом или None.")
            validated_row.append(weight)
        result.append(validated_row)
    return result


def floyd_warshall(
    matrix: Matrix,
) -> tuple[list[list[Optional[Real]]], list[list[Optional[int]]]]:
    """Вернуть матрицы расстояний и следующих вершин для восстановления путей.

    Отсутствующее ребро задаётся значением None. Отрицательные веса допустимы,
    но граф с отрицательным циклом приводит к ValueError.
    """
    weights = _validated_matrix(matrix)
    size = len(weights)
    distances: list[list[Optional[Real]]] = []
    next_hop: list[list[Optional[int]]] = []

    for source, row in enumerate(weights):
        distance_row: list[Optional[Real]] = []
        next_row: list[Optional[int]] = []
        for target, weight in enumerate(row):
            if source == target:
                distance_row.append(min(0, weight) if weight is not None else 0)
                next_row.append(source)
            else:
                distance_row.append(weight)
                next_row.append(target if weight is not None else None)
        distances.append(distance_row)
        next_hop.append(next_row)

    for intermediate in range(size):
        intermediate_row = distances[intermediate]
        for source in range(size):
            source_row = distances[source]
            source_to_intermediate = source_row[intermediate]
            if source_to_intermediate is None:
                continue
            for target in range(size):
                intermediate_to_target = intermediate_row[target]
                if intermediate_to_target is None:
                    continue
                candidate = source_to_intermediate + intermediate_to_target
                current = source_row[target]
                if current is None or candidate < current:
                    source_row[target] = candidate
                    next_hop[source][target] = next_hop[source][intermediate]

    if any(distances[vertex][vertex] < 0 for vertex in range(size)):
        raise ValueError("Граф содержит отрицательный цикл.")
    return distances, next_hop


def floyd_warshall_trace(
    matrix: Matrix, source: int, target: int
) -> tuple[
    list[list[Optional[Real]]],
    list[list[Optional[int]]],
    list[dict[str, object]],
]:
    """Вернуть матрицы расстояний и трассу D[source][target] по каждому k."""
    weights = _validated_matrix(matrix)
    size = len(weights)
    if not 0 <= source < size or not 0 <= target < size:
        raise IndexError("Индекс вершины вне диапазона матрицы.")

    distances: list[list[Optional[Real]]] = []
    next_hop: list[list[Optional[int]]] = []
    for row_index, row in enumerate(weights):
        distance_row: list[Optional[Real]] = []
        next_row: list[Optional[int]] = []
        for column, weight in enumerate(row):
            distance_row.append(
                min(0, weight) if row_index == column and weight is not None
                else 0 if row_index == column
                else weight
            )
            next_row.append(
                row_index if row_index == column
                else column if weight is not None
                else None
            )
        distances.append(distance_row)
        next_hop.append(next_row)

    trace: list[dict[str, object]] = []
    for intermediate in range(size):
        from_intermediate = distances[source][intermediate]
        to_target = distances[intermediate][target]
        previous = distances[source][target]
        candidate = (
            from_intermediate + to_target
            if from_intermediate is not None and to_target is not None
            else None
        )
        updated = candidate is not None and (
            previous is None or candidate < previous
        )

        intermediate_row = distances[intermediate]
        for row_index in range(size):
            row = distances[row_index]
            row_to_intermediate = row[intermediate]
            if row_to_intermediate is None:
                continue
            for column in range(size):
                intermediate_to_column = intermediate_row[column]
                if intermediate_to_column is None:
                    continue
                alternative = row_to_intermediate + intermediate_to_column
                current = row[column]
                if current is None or alternative < current:
                    row[column] = alternative
                    next_hop[row_index][column] = next_hop[row_index][intermediate]

        if any(distances[vertex][vertex] < 0 for vertex in range(size)):
            raise ValueError("Граф содержит отрицательный цикл.")

        path = _reconstruct_path_unchecked(next_hop, source, target)
        trace.append(
            {
                "intermediate": intermediate,
                "from_intermediate": from_intermediate,
                "to_target": to_target,
                "previous": previous,
                "candidate": candidate,
                "updated": updated,
                "distance": distances[source][target],
                "path": path,
            }
        )
    return distances, next_hop, trace


def _reconstruct_path_unchecked(
    next_hop: Sequence[Sequence[Optional[int]]], source: int, target: int
) -> Optional[list[int]]:
    if next_hop[source][target] is None:
        return None
    path = [source]
    current = source
    for _ in range(len(next_hop)):
        if current == target:
            return path
        following = next_hop[current][target]
        if following is None:
            return None
        current = following
        path.append(current)
    return None


def reconstruct_path(
    next_hop: Sequence[Sequence[Optional[int]]], source: int, target: int
) -> Optional[list[int]]:
    """Восстановить кратчайший путь по матрице next_hop или вернуть None."""
    size = len(next_hop)
    if size == 0 or any(len(row) != size for row in next_hop):
        raise ValueError("Матрица следующих вершин должна быть квадратной.")
    if not 0 <= source < size or not 0 <= target < size:
        raise IndexError("Индекс вершины вне диапазона матрицы.")
    path = _reconstruct_path_unchecked(next_hop, source, target)
    if path is None and next_hop[source][target] is not None:
        raise ValueError("Матрица следующих вершин содержит некорректный путь.")
    return path


def dijkstra(matrix: Matrix, source: int) -> list[Optional[Real]]:
    """Найти расстояния от одной вершины алгоритмом Дейкстры."""
    weights = _validated_matrix(matrix)
    size = len(weights)
    if not 0 <= source < size:
        raise IndexError("Индекс вершины вне диапазона матрицы.")
    if any(weight is not None and weight < 0 for row in weights for weight in row):
        raise ValueError("Алгоритм Дейкстры требует неотрицательных весов.")

    adjacency = [
        [(neighbor, weight) for neighbor, weight in enumerate(row) if weight is not None]
        for row in weights
    ]
    return _dijkstra_from_adjacency_list(adjacency, source)


def dijkstra_all_sources(matrix: Matrix) -> list[list[Optional[Real]]]:
    """Запустить Дейкстру из каждой вершины, один раз построив список смежности."""
    weights = _validated_matrix(matrix)
    if any(weight is not None and weight < 0 for row in weights for weight in row):
        raise ValueError("Алгоритм Дейкстры требует неотрицательных весов.")
    adjacency = [
        [(neighbor, weight) for neighbor, weight in enumerate(row) if weight is not None]
        for row in weights
    ]
    return [
        _dijkstra_from_adjacency_list(adjacency, source)
        for source in range(len(adjacency))
    ]


def _dijkstra_from_adjacency_list(
    adjacency: Sequence[Sequence[tuple[int, Real]]], source: int
) -> list[Optional[Real]]:
    size = len(adjacency)
    distances: list[Optional[Real]] = [None] * size
    distances[source] = 0
    queue: list[tuple[Real, int]] = [(0, source)]
    while queue:
        distance, vertex = heapq.heappop(queue)
        if distance != distances[vertex]:
            continue
        for neighbor, weight in adjacency[vertex]:
            candidate = distance + weight
            current = distances[neighbor]
            if current is None or candidate < current:
                distances[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distances
