import random
import unittest

from max_flow import dinic, ford_fulkerson, karzanov


CLRS_NETWORK = [
    {"from": 0, "to": 1, "capacity": 16},
    {"from": 0, "to": 2, "capacity": 13},
    {"from": 1, "to": 2, "capacity": 10},
    {"from": 2, "to": 1, "capacity": 4},
    {"from": 1, "to": 3, "capacity": 12},
    {"from": 3, "to": 2, "capacity": 9},
    {"from": 2, "to": 4, "capacity": 14},
    {"from": 4, "to": 3, "capacity": 7},
    {"from": 3, "to": 5, "capacity": 20},
    {"from": 4, "to": 5, "capacity": 4},
]


class MaxFlowTests(unittest.TestCase):
    def test_classic_network_flow_and_min_cut(self):
        for algorithm in (karzanov, ford_fulkerson, dinic):
            with self.subTest(algorithm=algorithm.__name__):
                result = algorithm(6, CLRS_NETWORK, 0, 5)
                self.assertEqual(result["value"], 23)
                self.assertEqual(result["min_cut"]["capacity"], 23)
                self.assertEqual(
                    sum(path["flow"] for path in result["paths"]), 23
                )
                self.assertTrue(all(
                    edge["flow"] <= edge["capacity"]
                    for edge in result["edge_flows"]
                ))

    def test_karzanov_reports_push_relabel_counts(self):
        result = karzanov(6, CLRS_NETWORK, 0, 5)
        self.assertGreater(result["metrics"]["pushes"], 0)
        self.assertGreater(result["metrics"]["relabels"], 0)
        self.assertGreater(result["metrics"]["edge_scans"], 0)
        self.assertTrue(
            any(step["type"] == "push" for step in result["steps"])
        )
        self.assertTrue(
            any(step["type"] == "relabel" for step in result["steps"])
        )

    def test_ford_fulkerson_uses_augmenting_path_metrics(self):
        result = ford_fulkerson(6, CLRS_NETWORK, 0, 5)
        self.assertEqual(result["value"], 23)
        self.assertGreater(result["metrics"]["augmentations"], 0)
        self.assertEqual(
            result["metrics"]["path_searches"],
            result["metrics"]["augmentations"] + 1,
        )

    def test_parallel_edges_and_disconnected_sink(self):
        network = [
            {"from": 0, "to": 1, "capacity": 2},
            {"from": 0, "to": 1, "capacity": 3},
        ]
        for algorithm in (karzanov, ford_fulkerson, dinic):
            result = algorithm(3, network, 0, 2)
            self.assertEqual(result["value"], 0)
            self.assertEqual(result["paths"], [])

    def test_algorithms_agree_on_deterministic_generated_networks(self):
        randomizer = random.Random(971)
        for vertices in range(3, 10):
            edges = [
                {"from": vertex, "to": vertex + 1, "capacity": randomizer.randint(1, 9)}
                for vertex in range(vertices - 1)
            ]
            for _ in range(vertices * 2):
                start = randomizer.randrange(vertices)
                end = randomizer.randrange(vertices)
                if start != end:
                    edges.append(
                        {
                            "from": start,
                            "to": end,
                            "capacity": randomizer.randint(0, 9),
                        }
                    )
            values = {
                algorithm(vertices, edges, 0, vertices - 1)["value"]
                for algorithm in (karzanov, ford_fulkerson, dinic)
            }
            self.assertEqual(len(values), 1)

    def test_invalid_endpoints_and_capacity_are_rejected(self):
        with self.assertRaises(ValueError):
            karzanov(3, [{"from": 0, "to": 1, "capacity": -1}], 0, 2)
        with self.assertRaises(ValueError):
            dinic(3, [], 0, 0)


if __name__ == "__main__":
    unittest.main()
