"""両課題で用いるプロンプト、採点処理、実行記録を定義する。"""

import ast
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import statistics

PROMPT = "### Instruction:\n{}\n\n### Response:\n"
ALL_ADDITIONS = [(a, b) for a in range(1, 10) for b in range(1, 10)]
HELD_OUT = {(1, 2), (2, 6), (3, 3), (3, 8), (4, 5), (4, 9), (5, 7), (6, 8), (7, 9)}
TRAIN = [pair for pair in ALL_ADDITIONS if tuple(sorted(pair)) not in HELD_OUT]
TEST = [pair for pair in ALL_ADDITIONS if tuple(sorted(pair)) in HELD_OUT]


def addition(a, b):
    return f"{a}+{b}="


def strict_answer(text, expected):
    candidate = text.strip()
    return bool(re.fullmatch(r"[+-]?[0-9]+", candidate) and int(candidate) == expected)


def last_number(text, expected):
    numbers = re.findall(r"-?\d+", text)
    return bool(numbers and int(numbers[-1]) == expected)


def python_source(text):
    source = text.strip("\r\n")
    fenced = re.fullmatch(r"\s*" + chr(96) * 3 + r"(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?" +
                          chr(96) * 3 + r"\s*", source, re.IGNORECASE | re.DOTALL)
    return fenced[1] if fenced else source


def valid_python(text):
    source = python_source(text)
    try:
        compile(source, "<model output>", "exec")
        tree = ast.parse(source)
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return False
    return any(
        not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
             and isinstance(node.value.value, str))
        for node in tree.body
    )


def clean_sft(records):
    """既存の足し算の指示を取り除き、今回の学習用の問題に置き換える。"""
    expression = re.compile(r"(?<!\d)([0-9]+)\s*\+\s*([0-9]+)(?!\d)")
    result = []
    excluded = []
    for row in records:
        instruction, response = row["instruction"], row["response"]
        in_response = expression.findall(response)
        if expression.search(instruction) or any(
            tuple(sorted(map(int, pair))) in HELD_OUT for pair in in_response
        ):
            excluded.append(row)
        else:
            result.append(row)
    result.extend({"instruction": addition(a, b), "response": str(a + b)} for a, b in TRAIN)
    return result, excluded


def run_dir(task, team, name):
    for part in (team, name):
        if part in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part):
            raise ValueError("Team and run names must be ASCII letters, digits, dots, underscores or hyphens.")
    path = Path(__file__).resolve().parents[1] / "results" / team / task / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def default_run():
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
