import unittest

import torch

from src.train_student import rep_loss


class RepresentationLossTests(unittest.TestCase):
    def test_loss_is_normalized_over_projection_dimensions(self):
        student = torch.zeros((2, 3), dtype=torch.float32)
        teacher = torch.ones((2, 3), dtype=torch.float32)
        quality = torch.ones(2, dtype=torch.float32)

        self.assertAlmostEqual(rep_loss(student, teacher, quality).item(), 1.0)

    def test_zero_quality_returns_zero(self):
        student = torch.zeros((2, 3), dtype=torch.float32)
        teacher = torch.ones((2, 3), dtype=torch.float32)
        quality = torch.zeros(2, dtype=torch.float32)

        self.assertEqual(rep_loss(student, teacher, quality).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
