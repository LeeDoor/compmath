import unittest

from floyd_warshall import (
    dijkstra,
    dijkstra_all_sources,
    floyd_warshall,
    floyd_warshall_trace,
    reconstruct_path,
)


EXAMPLE = [
    [None, 3, 8, None, -4],
    [None, None, None, 1, 7],
    [None, 4, None, None, None],
    [2, None, -5, None, None],
    [None, None, None, 6, None],
]


class FloydWarshallTests(unittest.TestCase):
    def test_negative_edges_and_path_reconstruction(self):
        distances, next_hop = floyd_warshall(EXAMPLE)
        self.assertEqual(
            distances,
            [
                [0, 1, -3, 2, -4],
                [3, 0, -4, 1, -1],
                [7, 4, 0, 5, 3],
                [2, -1, -5, 0, -2],
                [8, 5, 1, 6, 0],
            ],
        )
        self.assertEqual(reconstruct_path(next_hop, 0, 2), [0, 4, 3, 2])

    def test_unreachable_and_same_vertex_paths(self):
        _, next_hop = floyd_warshall([[None, None], [None, None]])
        self.assertIsNone(reconstruct_path(next_hop, 0, 1))
        self.assertEqual(reconstruct_path(next_hop, 1, 1), [1])

    def test_negative_cycle_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "отрицательный цикл"):
            floyd_warshall([[0, -1], [-1, 0]])

    def test_invalid_matrix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "квадратной"):
            floyd_warshall([[None, 1], [None]])

    def test_dijkstra_matches_floyd_warshall_on_nonnegative_graph(self):
        graph = [[0, 4, None], [None, 0, 2], [1, None, 0]]
        distances, _ = floyd_warshall(graph)
        self.assertEqual(
            dijkstra_all_sources(graph),
            distances,
        )

    def test_dijkstra_rejects_negative_weights(self):
        with self.assertRaisesRegex(ValueError, "неотрицательных"):
            dijkstra([[0, -1], [None, 0]], 0)

    def test_trace_reports_candidate_and_changed_path_at_each_intermediate(self):
        distances, _, trace = floyd_warshall_trace(EXAMPLE, 0, 2)
        self.assertEqual(len(trace), len(EXAMPLE))
        update = trace[4]
        self.assertEqual(update["candidate"], -3)
        self.assertEqual(update["previous"], -1)
        self.assertTrue(update["updated"])
        self.assertEqual(update["path"], [0, 4, 3, 2])
        self.assertEqual(distances[0][2], -3)

    def test_trace_rejects_out_of_range_vertices(self):
        with self.assertRaises(IndexError):
            floyd_warshall_trace(EXAMPLE, 0, len(EXAMPLE))


if __name__ == "__main__":
    unittest.main()
