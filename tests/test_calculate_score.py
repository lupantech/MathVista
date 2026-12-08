import unittest

from evaluation.calculate_score import normalize_extracted_answer, safe_equal


def score(extraction, answer):
    normalized = normalize_extracted_answer(extraction, [], 'free_form', 'integer', None)
    return safe_equal(normalized, answer)


class IntegerAnswerTests(unittest.TestCase):
    def test_whole_numbers_match(self):
        self.assertTrue(score('3', '3'))
        self.assertTrue(score('3.0', '3'))
        self.assertTrue(score(' -2 ', '-2'))

    def test_non_integers_do_not_match(self):
        self.assertFalse(score('1.5', '1'))
        self.assertFalse(score('2.9', '2'))
        self.assertFalse(score('-0.5', '0'))

    def test_unparseable_extraction_is_none(self):
        self.assertIsNone(normalize_extracted_answer('abc', [], 'free_form', 'integer', None))


if __name__ == '__main__':
    unittest.main()
