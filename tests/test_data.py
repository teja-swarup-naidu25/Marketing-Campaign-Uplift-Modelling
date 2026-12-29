import unittest
from src.data import load_and_clean, split_experiment
from src.config import ROOT

DATA_FILE = ROOT / "raw_data" / "hillstrom.csv"
DATA_AVAILABLE = DATA_FILE.exists()


@unittest.skipUnless(DATA_AVAILABLE, "Hillstrom source file is not included in a clean Git checkout.")
class DataTests(unittest.TestCase):
    def test_cleaned_data_has_required_rows_and_no_outcome_predictor_leak(self):
        frame, report = load_and_clean(DATA_FILE)
        self.assertEqual(len(frame), 64000)
        self.assertEqual(frame.segment.nunique(), 3)
        self.assertNotIn("segment", report["features_used"])
        self.assertFalse(frame[["visit", "conversion", "spend"]].isna().any().any())

    def test_stratified_splits_keep_all_records_and_all_arms(self):
        frame, _ = load_and_clean(DATA_FILE)
        train, validation, test, _ = split_experiment(frame)
        self.assertEqual(len(train) + len(validation) + len(test), len(frame))
        for part in [train, validation, test]:
            self.assertEqual(set(part.segment.unique()), {"Mens E-Mail", "Womens E-Mail", "No E-Mail"})


if __name__ == "__main__":
    unittest.main()
