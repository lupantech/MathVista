import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evaluation import calculate_score as cs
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


def _problem(pid, extraction):
    metadata = {
        'question_type': 'multi_choice',
        'answer_type': 'text',
        'language': 'en',
        'source': 's',
        'category': 'c',
        'task': 't',
        'context': 'x',
        'grade': 'g1',
        'skills': ['k'],
    }
    return {
        'pid': pid,
        'choices': ['Yes', 'No'],
        'question_type': 'multi_choice',
        'answer_type': 'text',
        'precision': None,
        'extraction': extraction,
        'answer': 'Yes',
        'metadata': metadata,
    }


class GainTests(unittest.TestCase):
    def test_low_percentage_and_accuracy_only_baselines(self):
        score = {'accuracy': 0.105}
        self.assertEqual(cs.accuracy_gain(score, {'accuracy': '0.50', 'correct': 1, 'total': 200}), 0.1)
        self.assertEqual(cs.accuracy_gain(score, {'accuracy': 0.245}), -0.14)

    def test_gain_uses_the_same_scale_for_legacy_and_current_scores(self):
        results = {'1': _problem('1', 'A'), '2': _problem('2', 'B')}
        with tempfile.TemporaryDirectory() as out:
            root = Path(out)
            (root / 'r.json').write_text(json.dumps(results))
            argv = ['x', '--output_dir', out, '--output_file', 'r.json', '--score_file', 's.json']
            with mock.patch.object(cs, 'load_dataset', return_value=[]):
                with mock.patch.object(sys, 'argv', argv):
                    cs.main()
                baseline = json.loads((root / 's.json').read_text())
                for accuracy in ('50.00', 0.5):
                    baseline['average']['accuracy'] = accuracy
                    baseline['grade']['g1']['accuracy'] = accuracy
                    (root / 'base.json').write_text(json.dumps(baseline))
                    with mock.patch.object(sys, 'argv', argv + ['--caculate_gain', '--random_file', 'base.json']):
                        cs.main()
                    scores = json.loads((root / 's.json').read_text())
                    self.assertEqual(scores['average']['acc_gain'], 0.0)
                    self.assertEqual(scores['grade']['g1']['acc_gain'], '0.0')


class MaxNumProblemsTests(unittest.TestCase):
    def test_breakdown_uses_only_the_scored_problems(self):
        results = {str(i): _problem(str(i), 'A') for i in range(1, 5)}
        with tempfile.TemporaryDirectory() as out:
            Path(out, 'r.json').write_text(json.dumps(results))
            argv = [
                'x',
                '--output_dir',
                out,
                '--output_file',
                'r.json',
                '--score_file',
                's.json',
                '--max_num_problems',
                '2',
            ]
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(cs, 'load_dataset', lambda *a, **k: []):
                cs.main()
            scores = json.loads(Path(out, 's.json').read_text())
        self.assertEqual(scores['average']['total'], 2)
        self.assertEqual(scores['grade']['g1']['total'], 2)
        self.assertEqual(scores['grade']['g1']['accuracy'], scores['average']['accuracy'])
        # every breakdown (including the list-valued 'skills') covers the same two problems
        for key in (
            'question_type',
            'answer_type',
            'language',
            'source',
            'category',
            'task',
            'context',
            'grade',
            'skills',
        ):
            self.assertEqual(sum(v['total'] for v in scores[key].values()), 2, key)


if __name__ == '__main__':
    unittest.main()
