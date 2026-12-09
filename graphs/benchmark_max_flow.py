"""Compare Karzanov push-relabel, Dinic, and Edmonds-Karp on sparse networks."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

from max_flow import dinic, ford_fulkerson, karzanov


SIZES = (50, 100, 200)
EDGE_MULTIPLIERS = (4, 8)
SEED = 4102026

CSV_HEADERS = {
    "vertices": "Вершины",
    "edges": "Рёбра",
    "repeats": "Повторы",
    "mean_max_flow": "Средний максимальный поток",
    "stdev_max_flow": "Отклонение максимального потока",
    "fastest": "Самый быстрый алгоритм",
    "karzanov_mean_seconds": "Карзанов: среднее время, с",
    "karzanov_stdev_seconds": "Карзанов: отклонение времени, с",
    "karzanov_mean_edge_scans": "Карзанов: просмотры остаточных рёбер",
    "karzanov_mean_pushes": "Карзанов: проталкивания",
    "karzanov_mean_relabels": "Карзанов: перемаркировки",
    "dinic_mean_seconds": "Диниц: среднее время, с",
    "dinic_stdev_seconds": "Диниц: отклонение времени, с",
    "dinic_mean_edge_scans": "Диниц: просмотры остаточных рёбер",
    "dinic_mean_phases": "Диниц: фазы",
    "dinic_mean_augmentations": "Диниц: отправки потока",
    "edmonds_karp_mean_seconds": "Эдмондс—Карп: среднее время, с",
    "edmonds_karp_stdev_seconds": "Эдмондс—Карп: отклонение времени, с",
    "edmonds_karp_mean_edge_scans": "Эдмондс—Карп: просмотры остаточных рёбер",
    "edmonds_karp_mean_augmentations": "Эдмондс—Карп: увеличения потока",
    "edmonds_karp_mean_path_searches": "Эдмондс—Карп: поиски пути",
}


def generate_network(vertices: int, edge_count: int, seed: int) -> list[dict[str, int]]:
    if edge_count < vertices - 1 or edge_count > vertices * (vertices - 1):
        raise ValueError("Edge count must allow a source-to-sink chain and a simple directed graph.")
    randomizer = random.Random(seed)
    edges = [
        {"from": vertex, "to": vertex + 1, "capacity": randomizer.randint(1, 25)}
        for vertex in range(vertices - 1)
    ]
    used = {(edge["from"], edge["to"]) for edge in edges}
    while len(edges) < edge_count:
        start = randomizer.randrange(vertices)
        end = randomizer.randrange(vertices)
        if start == end or (start, end) in used:
            continue
        used.add((start, end))
        edges.append(
            {"from": start, "to": end, "capacity": randomizer.randint(1, 25)}
        )
    randomizer.shuffle(edges)
    return edges


def benchmark(repeats: int) -> list[dict[str, object]]:
    if not 2 <= repeats <= 10:
        raise ValueError("Use between 2 and 10 repetitions.")

    algorithms = (
        ("karzanov", karzanov),
        ("dinic", dinic),
        ("edmonds_karp", ford_fulkerson),
    )
    rows: list[dict[str, object]] = []
    for vertices in SIZES:
        for multiplier in EDGE_MULTIPLIERS:
            edge_count = multiplier * vertices
            samples: dict[str, list[float]] = {name: [] for name, _ in algorithms}
            scan_samples: dict[str, list[int]] = {name: [] for name, _ in algorithms}
            metric_samples: dict[str, dict[str, list[int]]] = {
                name: {} for name, _ in algorithms
            }
            flow_values: list[int] = []
            for repeat in range(repeats):
                graph = generate_network(
                    vertices,
                    edge_count,
                    SEED + vertices * 1000 + multiplier * 100 + repeat,
                )
                values: dict[str, int] = {}
                for name, algorithm in algorithms:
                    started = time.perf_counter()
                    result = algorithm(vertices, graph, 0, vertices - 1)
                    samples[name].append(time.perf_counter() - started)
                    values[name] = result["value"]
                    scan_samples[name].append(result["metrics"]["edge_scans"])
                    for metric_name, metric_value in result["metrics"].items():
                        if metric_name == "edge_scans":
                            continue
                        metric_samples[name].setdefault(metric_name, []).append(metric_value)
                if len(set(values.values())) != 1:
                    raise AssertionError(
                        f"Algorithms disagree at V={vertices}, E={edge_count}, repeat={repeat + 1}."
                    )
                flow_values.append(values["karzanov"])

            means = {name: statistics.mean(values) for name, values in samples.items()}
            fastest = min(means, key=means.get)
            row: dict[str, object] = {
                "vertices": vertices,
                "edges": edge_count,
                "repeats": repeats,
                "mean_max_flow": statistics.mean(flow_values),
                "stdev_max_flow": statistics.stdev(flow_values),
                "fastest": fastest,
            }
            for name, _ in algorithms:
                row[f"{name}_mean_seconds"] = means[name]
                row[f"{name}_stdev_seconds"] = statistics.stdev(samples[name])
                row[f"{name}_mean_edge_scans"] = statistics.mean(scan_samples[name])
                for metric_name, values in metric_samples[name].items():
                    row[f"{name}_mean_{metric_name}"] = statistics.mean(values)
            rows.append(row)
            print(
                f"V={vertices}, E={edge_count}: fastest={fastest}, "
                + ", ".join(f"{name}={means[name]:.6f}s" for name, _ in algorithms)
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results" / "karzanov_benchmark.csv",
    )
    args = parser.parse_args()
    rows = benchmark(args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            extrasaction="raise",
        )
        writer.writerow(CSV_HEADERS)
        for row in rows:
            localized = dict(row)
            localized["fastest"] = {
                "karzanov": "Карзанов",
                "dinic": "Диниц",
                "edmonds_karp": "Эдмондс—Карп",
            }[row["fastest"]]
            writer.writerow(localized)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
