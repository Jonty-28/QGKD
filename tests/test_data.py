import os
import tempfile
import unittest

import numpy as np

from src.data import load_task_bundle, load_unimol_repr


class DataLoadingTests(unittest.TestCase):
    def test_unknown_task_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "unknown task"):
            load_task_bundle("unused", "not-a-task")

    def test_unimol_cache_rejects_misaligned_rows(self):
        with tempfile.TemporaryDirectory() as cache_root:
            task_dir = os.path.join(cache_root, "bace")
            os.makedirs(task_dir)
            np.savez(
                os.path.join(task_dir, "unimol_repr.npz"),
                uids=np.array([1, 2], dtype=np.int64),
                reprs=np.zeros((1, 4), dtype=np.float32),
            )

            with self.assertRaisesRegex(ValueError, "mismatched"):
                load_unimol_repr(cache_root, "bace")


if __name__ == "__main__":
    unittest.main()
