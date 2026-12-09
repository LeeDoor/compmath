"""Сравнение Флойда-Уоршелла и Дейкстры на ориентированных графах."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from pathlib import Path
from typing import Optional

from floyd_warshall import dijkstra_all_sources, floyd_warshall


VERTEX_COUNTS = (50, 100, 200, 500)
DENSITY = 0.08
SEED = 20261209


def generate_graph(size: int, density: float, seed: int) -> list[list[Optional[int]]]:
    generator = random.Random(seed)
    return [
        [
            None if source == target or generator.random() >= density
            else generator.randint(1, 30)
            for target in range(size)
        ]
        for source in range(size)
    ]


def benchmark(repeats: int) -> list[dict[str, object]]:
    if repeats < 2:
        raise ValueError("Для среднего и стандартного отклонения нужны минимум 2 запуска.")

    results: list[dict[str, object]] = []
    for size in VERTEX_COUNTS:
        floyd_times: list[float] = []
        dijkstra_times: list[float] = []
        graph = generate_graph(size, DENSITY, SEED + size * 100)
        for _ in range(repeats):
            started = time.perf_counter()
            floyd_distances, _ = floyd_warshall(graph)
            floyd_times.append(time.perf_counter() - started)

            started = time.perf_counter()
            dijkstra_distances = dijkstra_all_sources(graph)
            dijkstra_times.append(time.perf_counter() - started)

            if floyd_distances != [
                [dijkstra_distances[source][target] for target in range(size)]
                for source in range(size)
            ]:
                raise AssertionError(f"Алгоритмы вернули разные расстояния при V={size}.")

        floyd_mean = statistics.mean(floyd_times)
        dijkstra_mean = statistics.mean(dijkstra_times)
        results.append(
            {
                "vertices": size,
                "edge_probability": DENSITY,
                "repeats": repeats,
                "floyd_mean_seconds": floyd_mean,
                "floyd_stdev_seconds": statistics.stdev(floyd_times),
                "dijkstra_all_sources_mean_seconds": dijkstra_mean,
                "dijkstra_all_sources_stdev_seconds": statistics.stdev(dijkstra_times),
                "floyd_over_dijkstra": floyd_mean / dijkstra_mean,
            }
        )
        print(
            f"V={size}: Floyd {floyd_mean:.6f}s, "
            f"Dijkstra all sources {dijkstra_mean:.6f}s"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results" / "floyd_warshall_benchmark.csv",
    )
    args = parser.parse_args()
    results = benchmark(args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
