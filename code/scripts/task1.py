"""配布された三つの CodeBot モデルを同じ条件で評価する。"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from .common import (ALL_ADDITIONS, PROMPT, addition, default_run, python_source,
                     run_dir, strict_answer, valid_python, write_csv, write_json)
from .prepare_assets import ASSETS, MODELS
from .runtime import (conditional_sample, generate, initialize, load_codebot,
                      padded_batch, save_environment)

NOVEL = [
    ("triad_echo", "x", "Return a tuple containing x, its string representation, and x again.",
     "return (x, str(x), x)"),
    ("tail_marker", "xs", "Return a list with the last two available elements followed by the string 'tail'.",
     "return list(xs[-2:]) + ['tail']"),
    ("mirror_gap", "s", "Join the reversed string and the original string with a vertical bar.",
     "return s[::-1] + '|' + s"),
    ("odd_triplets", "xs", "For each odd integer, return its value, square and cube as a tuple in a list.",
     "return [(x, x*x, x*x*x) for x in xs if x % 2]"),
    ("alternating_caps", "s", "Uppercase even-indexed characters and lowercase odd-indexed characters.",
     "return ''.join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(s))"),
    ("rotate_middle", "xs", "For a list with at least two elements, move the first item just before the last.",
     "return xs[1:-1] + xs[:1] + xs[-1:]"),
    ("zip_with_labels", "xs", "Map labels 'item-0', 'item-1', and so on to the list elements.",
     "return {f'item-{i}': x for i, x in enumerate(xs)}"),
    ("strip_and_join", "xs", "Strip each string, discard empty strings, then join with colons.",
     "return ':'.join(s.strip() for s in xs if s.strip())"),
    ("clamp_pairs", "pairs", "For each number pair, raise the first value to at least zero and cap the second at nine.",
     "return [(max(0, a), min(9, b)) for a, b in pairs]"),
    ("delta_tail", "xs", "Return up to the last three forward differences between adjacent numbers.",
     "return [b - a for a, b in zip(xs, xs[1:])][-3:]"),
    ("pair_checksum", "a, b", "Weight a by three and b by seven, then return the sum modulo eleven.",
     "return (3 * a + 7 * b) % 11"),
    ("tag_multiples", "xs", "Convert each integer to text, using 'many' for multiples of four.",
     "return ['many' if x % 4 == 0 else str(x) for x in xs]"),
]


def make_cases():
    raw = json.loads((ASSETS / "tiny_codes_sft.json").read_text(encoding="utf-8"))
    corpus = (ASSETS / "tiny_codes.txt").read_text(encoding="utf-8")
    familiar = [row for row in raw if valid_python(row["response"])
                and len(row["response"]) < 400 and "\n" in row["response"]]
    if not familiar:
        raise ValueError("No eligible familiar SFT code examples.")
    # 乱数を使わず、データの先頭から末尾までほぼ等間隔に選ぶ。
    count = min(len(familiar), 24)
    familiar = [familiar[i * len(familiar) // count] for i in range(count)]
    cases = []
    for subset, pairs in (("addition_81", ALL_ADDITIONS),
                          ("addition_outside", [(a, b) for a in (0, 1, 8, 10, 12, 19)
                                                for b in (0, 2, 9, 10, 15, 23)
                                                if (a, b) not in ALL_ADDITIONS])):
        for a, b in pairs:
            cases.append(dict(subset=subset, instruction=addition(a, b),
                              reference=str(a + b), reference_in_tinycodes_text=None))
    for row in familiar:
        source = python_source(row["response"]).strip()
        cases.append(dict(subset="code_sft_known", instruction=row["instruction"],
                          reference=row["response"], reference_in_tinycodes_text=source in corpus))
    sft_text = json.dumps(raw, ensure_ascii=False)
    for base_name, parameters, description, body in NOVEL:
        name = f"{base_name}_llm_lab"
        reference = f"def {name}({parameters}):\n    {body}"
        instruction = f"Write a Python function {name}({parameters}). {description}"
        if name in corpus or name in sft_text:
            raise ValueError(f"Novel example name appears in a supplied dataset: {name}")
        cases.append(dict(subset="code_novel", instruction=instruction, reference=reference,
                          reference_in_tinycodes_text=False))
    return cases


@torch.no_grad()
def measure_loss(model, tokenizer, prompts, cases, device):
    samples = [conditional_sample(tokenizer, prompt, case["reference"], model.max_context_len)
               for prompt, case in zip(prompts, cases)]
    results = []
    for i in range(0, len(samples), 16):
        inputs, targets = padded_batch(samples[i:i + 16], device)
        count = targets.ne(-100).sum(dim=1)
        if not torch.all(count > 0).item():
            raise ValueError("A prompt fills the model context and leaves no scored reference tokens.")
        loss = F.cross_entropy(model(inputs).transpose(1, 2), targets, reduction="none")
        results.extend(zip(loss.sum(dim=1).tolist(), count.tolist()))
    return results


def plot(path, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, title in zip(axes, ("rate", "nll"), ("Accuracy / syntax pass rate", "Reference NLL / token")):
        subsets = list(dict.fromkeys(row["subset"] for row in summary))
        for offset, model in enumerate(("pretrain", "sft", "grpo")):
            rows = {row["subset"]: row for row in summary if row["model"] == model}
            ax.bar([i + 0.25 * offset for i in range(len(subsets))],
                   [rows[subset][metric] for subset in subsets], 0.25, label=model)
        ax.set_xticks([i + 0.25 for i in range(len(subsets))], subsets, rotation=20)
        ax.set_title(title)
        if metric == "rate":
            ax.set_ylim(0, 1)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path / "model_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", required=True)
    parser.add_argument("--run", default=default_run())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    args = parser.parse_args()
    device = initialize(args.device, args.seed)
    gpt, tokenizer = load_codebot(device)
    cases = make_cases()
    path = run_dir("task1", args.team, args.run)
    names = ["model.py", "tokenizer.py", "merge_rules.pkl", "tiny_codes_sft.json", "tiny_codes.txt", *MODELS]
    save_environment(path, args, device, names)
    write_json(path / "conditions.json", {
        "prompt_template": PROMPT, "temperature": 0, "max_new_tokens": {"addition": 16, "code": 128},
        "loss": "参照応答と終端トークンを採点する。プロンプトは除外し、文脈長を超える末尾は切り捨てる。",
        "addition_score": "応答全体が正解と等しい整数であれば正解とする。",
        "code_score": "応答全体を囲むコードフェンスを一組まで除き、空でない Python コードの構文を検査する。",
    })
    write_json(path / "cases.json", cases)
    rows, summary = [], []
    subsets = list(dict.fromkeys(case["subset"] for case in cases))
    for filename in MODELS:
        stage = filename.removeprefix("model_").removesuffix(".pt")
        print(f"評価中: {stage}", flush=True)
        model = gpt.load_from(ASSETS / filename, device=device).eval()
        for subset in subsets:
            selected = [case for case in cases if case["subset"] == subset]
            print(f"  {subset}: {len(selected)} 問", flush=True)
            prompts = [PROMPT.format(case["instruction"]) for case in selected]
            is_addition = subset.startswith("addition")
            responses = generate(model, tokenizer, prompts, 16 if is_addition else 128, 0, batch_size=16)
            losses = measure_loss(model, tokenizer, prompts, selected, device)
            passed, total_loss, tokens = 0, 0.0, 0
            for prompt, case, response, (nll, count) in zip(prompts, selected, responses, losses):
                valid = strict_answer(response, int(case["reference"])) if is_addition else valid_python(response)
                rows.append(dict(model=stage, **case, prompt=prompt, response=response, passed=int(valid),
                                 nll_sum=nll, nll_tokens=count))
                passed += valid
                total_loss += nll
                tokens += count
            summary.append(dict(model=stage, subset=subset, n=len(selected), passed=passed,
                                rate=passed / len(selected), nll=total_loss / tokens, nll_tokens=tokens))
        write_csv(path / "predictions.csv", rows)
        write_csv(path / "summary.csv", summary)
        del model
    plot(path, summary)
    print(path)


if __name__ == "__main__":
    main()
