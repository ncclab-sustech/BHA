import unittest
from fractions import Fraction

from bha.reconstruction.reconstruct_blend import denoising_step_count


class DenoisingStepRuleTest(unittest.TestCase):
    def test_released_setting_runs_three_of_five_steps(self):
        self.assertEqual(denoising_step_count(1.0 - 0.25, 5), 3)

    def test_end_points(self):
        for total in (1, 4, 5, 25):
            self.assertEqual(denoising_step_count(0.0, total), 0)
            self.assertEqual(denoising_step_count(1.0, total), total)

    def test_floor_rule_without_floating_point_slips(self):
        for total in range(1, 51):
            for percent in range(0, 101):
                expected = (Fraction(100 - percent, 100) * total).__floor__()
                got = denoising_step_count(1.0 - percent / 100, total)
                self.assertEqual(got, expected, (total, percent))


if __name__ == "__main__":
    unittest.main()
