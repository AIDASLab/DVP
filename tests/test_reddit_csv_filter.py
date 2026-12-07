"""Filtered Reddit CSVs land inside the output directory, one per input."""

from pathlib import Path
import tempfile
import unittest

from processing.filter_reddit_csvs import resolve_outputs


class RedditCsvOutputPathTests(unittest.TestCase):
    def test_files_given_directly_are_written_inside_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "filtered"
            inputs = [root / "raw" / "a_doc.csv", root / "raw" / "b_doc.csv"]
            self.assertEqual([resolve_outputs(p, out, inputs) for p in inputs],
                             [out / "a_doc.csv", out / "b_doc.csv"])

    def test_directory_inputs_mirror_their_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "filtered"
            source = root / "raw" / "sub" / "a_doc.csv"
            self.assertEqual(resolve_outputs(source, out, [root / "raw"]), out / "sub" / "a_doc.csv")


if __name__ == "__main__":
    unittest.main()
