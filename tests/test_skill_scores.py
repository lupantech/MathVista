import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation import calculate_score


class SkillScoreTests(unittest.TestCase):
    def test_skill_scores_use_row_positions_for_string_pids(self):
        def example(answer, skills):
            return {
                "choices": None,
                "question_type": "free_form",
                "answer_type": "integer",
                "precision": 0,
                "extraction": "1",
                "answer": answer,
                "metadata": {
                    "language": "English",
                    "source": "sample",
                    "category": "math",
                    "task": "counting",
                    "context": "plot",
                    "grade": "elementary",
                    "skills": skills,
                },
            }

        results = {
            "17": example("1", ["counting", "reasoning"]),
            "3": example("2", ["reasoning"]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "answers.json").write_text(json.dumps(results))
            argv = [
                "calculate_score.py",
                "--output_dir", tmp,
                "--output_file", "answers.json",
                "--score_file", "scores.json",
            ]
            with patch("sys.argv", argv), patch.object(calculate_score, "load_dataset", return_value=[]):
                calculate_score.main()
            scores = json.loads((root / "scores.json").read_text())

        self.assertEqual(scores["average"], {"accuracy": 0.5, "correct": 1, "total": 2})
        self.assertEqual(scores["skills"], {
            "counting": {"accuracy": 1.0, "correct": 1, "total": 1},
            "reasoning": {"accuracy": 0.5, "correct": 1, "total": 2},
        })
