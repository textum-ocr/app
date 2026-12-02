import unittest
from unittest.mock import patch

from app.modules.postprocessing import fix_yolo_line_bboxes, mark_unknown_words


class PostprocessingTests(unittest.TestCase):
    def test_identical_yolo_boxes_keep_highest_confidence_detection(self):
        first = {"bbox": (0, 0, 50, 10), "confidence": 0.6, "y_start": 0}
        best = {"bbox": (0, 0, 50, 10), "confidence": 0.9, "y_start": 0}
        tied = best.copy()
        contained = {"bbox": (0, 0, 40, 10), "confidence": 0.95, "y_start": 0}

        result = fix_yolo_line_bboxes([first, best, tied, contained])

        self.assertEqual(len(result), 1)
        self.assertIs(result[0], best)

    def test_unknown_word_markers_preserve_case_and_contractions(self):
        with patch("app.modules.postprocessing.load_language_corpus", return_value={"don't"}):
            result = mark_unknown_words(["Wurd wurd wurd, don don't."], "English")

        self.assertEqual(result, ["==Wurd== ==wurd== ==wurd==, ==don== don't."])

    def test_hyphenation_exempts_only_the_continuation_token(self):
        with patch("app.modules.postprocessing.load_language_corpus", return_value={"handwriting"}):
            result = mark_unknown_words(["hand-", "writing writing"], "English")

        self.assertEqual(result[1], "writing ==writing==")
