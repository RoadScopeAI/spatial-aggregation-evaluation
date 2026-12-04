from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from run_verified_flow import load_pems04_distance_kernel

class PeMS04DistanceGraphTest(unittest.TestCase):
    def test_directed_distance_kernel(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "distance.csv"
            path.write_text("from,to,cost\n0,1,2.0\n1,2,4.0\n", encoding="utf-8")
            graph = load_pems04_distance_kernel(path, 3)
            self.assertEqual(graph.shape, (3, 3))
            self.assertGreater(graph[0, 1], 0.0)
            self.assertEqual(graph[1, 0], 0.0)
            self.assertTrue(np.allclose(np.diag(graph), 0.0))

    def test_rejects_out_of_range_edge(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "distance.csv"
            path.write_text("from,to,cost\n0,3,2.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pems04_distance_kernel(path, 3)

if __name__ == "__main__":
    unittest.main()