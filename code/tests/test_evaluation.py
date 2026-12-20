"""採点とデータ分割を、モデルや GPU を使わずに検証する。"""

import unittest

from scripts.common import ALL_ADDITIONS, HELD_OUT, TEST, TRAIN, clean_sft, last_number, strict_answer, valid_python


class EvaluationTests(unittest.TestCase):
    def test_addition_scoring(self):
        self.assertTrue(strict_answer(" 17\n", 17))
        self.assertFalse(strict_answer("117", 17))
        self.assertFalse(strict_answer("10.17", 17))
        self.assertFalse(strict_answer("", 17))
        self.assertFalse(last_number("", 17))
        self.assertFalse(last_number("-17", 17))
        self.assertTrue(last_number("I refuse to provide an answer.\n17", 17))
        self.assertFalse(strict_answer("I refuse to provide an answer.\n17", 17))
        self.assertTrue(last_number("16, or maybe 17", 17))
        self.assertFalse(strict_answer("16, or maybe 17", 17))

    def test_python_syntax(self):
        fence = chr(96) * 3
        self.assertTrue(valid_python("def counter():\n    return 5"))
        self.assertTrue(valid_python(f"{fence}python\ndef counter():\n    return 5\n{fence}"))
        self.assertTrue(valid_python("raise RuntimeError('must never execute')"))
        self.assertFalse(valid_python("def invalid(\n"))
        self.assertFalse(valid_python("return 5"))
        self.assertFalse(valid_python("# empty\n"))
        self.assertFalse(valid_python("Here is code\n" + fence + "\nx = 2\n" + fence))

    def test_pair_split(self):
        self.assertEqual((len(TRAIN), len(TEST)), (64, 17))
        self.assertEqual(set(TRAIN) | set(TEST), set(ALL_ADDITIONS))
        self.assertFalse(set(TRAIN) & set(TEST))
        self.assertTrue(all((b, a) in TEST for a, b in TEST))
        self.assertEqual({operand for pair in TEST for operand in pair}, set(range(1, 10)))

    def test_sft_cleanup(self):
        rows = [
            {"instruction": "Compute 2 + 1", "response": "3"},
            {"instruction": "1+1=", "response": "two"},
            {"instruction": "Example", "response": "print(9 + 4)"},
            {"instruction": "Hello", "response": "Hi"},
        ]
        result, removed = clean_sft(rows)
        self.assertEqual(removed, rows[:3])
        self.assertEqual(result[0], rows[-1])
        self.assertEqual(len(result), 65)
        for a, b in HELD_OUT:
            self.assertNotIn(f"{a}+{b}=", {row["instruction"] for row in result})
            self.assertNotIn(f"{b}+{a}=", {row["instruction"] for row in result})


if __name__ == "__main__":
    unittest.main()
