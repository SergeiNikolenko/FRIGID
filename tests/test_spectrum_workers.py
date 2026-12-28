import os
import unittest
from concurrent.futures.process import BrokenProcessPool

from frigid.spectrum_workers import run_spectrum_workers


def sample_worker(gpu, indices, seconds):
    if not indices:
        raise ValueError("empty assignment")
    return [
        {"original_idx": index, "gpu": gpu, "generation_time": seconds[index]}
        for index in indices
    ]


def crash_worker(gpu, indices):
    os._exit(1)


class SpectrumWorkerTests(unittest.TestCase):
    def test_preserves_order_and_timing(self):
        rows = run_spectrum_workers(sample_worker, [[0, 2], [1], []], [0.5, 0.25, 1.0])
        self.assertEqual(
            rows,
            [
                {"gpu": 0, "generation_time": 0.5},
                {"gpu": 1, "generation_time": 0.25},
                {"gpu": 0, "generation_time": 1.0},
            ],
        )

    def test_propagates_worker_exception(self):
        with self.assertRaises(IndexError):
            run_spectrum_workers(sample_worker, [[0]], [])

    def test_detects_abrupt_worker_exit(self):
        with self.assertRaises(BrokenProcessPool):
            run_spectrum_workers(crash_worker, [[0]])
