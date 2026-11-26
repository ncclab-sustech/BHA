import copy
import unittest

from bha.config.retrieval import (
    DEFAULT_CONFIG,
    averaging_defaults,
    load_profile,
)


class DefaultTrainingAveragingTest(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile(DEFAULT_CONFIG)

    def test_eeg_defaults(self):
        defaults = averaging_defaults(self.profile, "eeg")
        self.assertEqual(defaults["main_same_image_repetitions"], 4)
        self.assertNotIn("concept_average_examples", defaults)
        self.assertNotIn("concept_average_classes", defaults)
        self.assertNotIn("concept_average_weight", defaults)
        self.assertEqual(defaults["validation_same_image_repetitions"], 4)
        self.assertFalse(defaults["validation_holdout_concepts"])

    def test_meg_defaults(self):
        defaults = averaging_defaults(self.profile, "meg")
        self.assertEqual(defaults["main_grouped_examples_per_class"], 4)
        self.assertEqual(defaults["main_grouped_classes_per_batch"], 64)
        self.assertEqual(defaults["concept_average_examples"], 4)
        self.assertEqual(defaults["concept_average_weight"], 0.25)
        self.assertEqual(defaults["grouped_rounds_per_epoch"], 3)
        self.assertEqual(defaults["validation_signal_average_examples"], 12)
        self.assertTrue(defaults["validation_holdout_concepts"])

    def test_removed_eeg_auxiliary_keys_are_rejected(self):
        invalid = copy.deepcopy(self.profile)
        invalid["training"]["signal_averaging_defaults"]["eeg"][
            "concept_average_weight"
        ] = 0.25
        with self.assertRaisesRegex(ValueError, "were removed"):
            averaging_defaults(invalid, "eeg")


if __name__ == "__main__":
    unittest.main()
