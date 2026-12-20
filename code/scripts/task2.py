"""足し算の学習用集合で CodeBot を再学習し、GRPO の報酬関数を比較する。"""

import argparse
import csv
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .common import (PROMPT, TEST, TRAIN, addition, clean_sft, default_run, last_number,
                     mean_sd, run_dir, strict_answer, write_csv, write_json)
from .prepare_assets import ASSETS
from .runtime import (conditional_sample, generate, initialize, load_codebot, padded_batch,
                      save_environment, save_model)

REWARDS = {"last_number": last_number, "strict": strict_answer}
MAX_RESPONSE = 16
GROUP_SIZE = 8
TEMPERATURE = 1.0
SFT_LR = 3e-4
GRPO_LR = 7e-6
UPDATES = 2
EPSILON = 0.2
EXAMPLE_FIELDS = ("step", "instruction", "expected", "response", "variant_reward", "last_number_reward")


def repeat_batches(loader):
    while True:
        yield from loader


def sft_train(model, tokenizer, records, args, path, device):
    context = min(256, model.max_context_len)
    samples = []
    for item in records:
        ids, targets = conditional_sample(tokenizer, PROMPT.format(item["instruction"]), item["response"], context)
        if any(target != -100 for target in targets):
            samples.append((ids, targets))
    if not samples:
        raise ValueError("No supervised completion tokens in training data.")
    loader = DataLoader(samples, batch_size=args.sft_batch, shuffle=True, collate_fn=list)
    batches = repeat_batches(loader)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=SFT_LR)
    start = perf_counter()
    with (path / "sft_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "loss", "elapsed_seconds"])
        writer.writeheader()
        for step in range(1, args.sft_steps + 1):
            ids, targets = padded_batch(next(batches), device)
            # 教材と同じくトークンを行に並べ、CUDA の決定的な損失計算を使う。
            logits = model(ids)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            writer.writerow(dict(step=step, loss=loss.item(), elapsed_seconds=perf_counter() - start))
            stream.flush()
            if step == 1 or step % 25 == 0 or step == args.sft_steps:
                print(f"{path.parent.name}/sft: {step}/{args.sft_steps}", flush=True)
    save_model(model, path / "model_sft.pt")


def token_logp(model, ids, targets):
    logits = model(ids).log_softmax(dim=-1)
    return logits.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)


def grpo_train(model, tokenizer, reward_name, args, path, device):
    # 生成時と最適化時の両方でドロップアウトを無効にする。
    # 応答の生成と更新前の対数確率の計算を終えてから、勾配を計算する。
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=GRPO_LR)
    loader = DataLoader(TRAIN, batch_size=args.grpo_batch, shuffle=True, collate_fn=list)
    batches = repeat_batches(loader)
    start = perf_counter()
    history_fields = ["step", "loss", "mean_reward", "strict_rate", "loose_rate",
                      "loose_only_rate", "mixed_group_rate", "elapsed_seconds"]
    with (path / "grpo_history.csv").open("w", newline="", encoding="utf-8") as history, \
         (path / "gaming_examples.csv").open("w", newline="", encoding="utf-8-sig") as examples:
        metrics = csv.DictWriter(history, fieldnames=history_fields)
        gaming = csv.DictWriter(examples, fieldnames=EXAMPLE_FIELDS)
        metrics.writeheader()
        gaming.writeheader()
        for step in range(1, args.grpo_steps + 1):
            pair_batch = next(batches)
            instructions = [addition(a, b) for a, b in pair_batch for _ in range(GROUP_SIZE)]
            expected = [a + b for a, b in pair_batch for _ in range(GROUP_SIZE)]
            prompts = [PROMPT.format(instruction) for instruction in instructions]
            completions = generate(model, tokenizer, prompts, MAX_RESPONSE, TEMPERATURE, return_ids=True)
            samples, scored, strict, loose = [], [], [], []
            for instruction, prompt, answer, completion in zip(instructions, prompts, expected, completions):
                text_tokens = completion[:-1] if completion[-1] == tokenizer.end_token_id else completion
                response = tokenizer.decode(text_tokens)
                correct = int(strict_answer(response, answer))
                permissive = int(last_number(response, answer))
                reward = int(REWARDS[reward_name](response, answer))
                strict.append(correct)
                loose.append(permissive)
                scored.append(reward)
                if permissive and not correct:
                    gaming.writerow(dict(step=step, instruction=instruction, expected=answer, response=response,
                                         variant_reward=reward, last_number_reward=permissive))
                prefix = tokenizer.encode(prompt)
                if len(prefix) + len(completion) - 1 > model.max_context_len:
                    raise ValueError("GRPO rollout exceeds model context.")
                ids = prefix + completion
                full_targets = [-100] * len(prefix) + completion
                samples.append((ids[:-1], full_targets[1:]))
            ids, targets = padded_batch(samples, device)
            mask = targets.ne(-100)
            rewards = torch.tensor(scored, dtype=torch.float32, device=device).reshape(-1, GROUP_SIZE)
            # 教材と同様に、各応答の報酬からグループの平均報酬を引く。
            advantage = (rewards - rewards.mean(dim=1, keepdim=True)).reshape(-1, 1)
            with torch.no_grad():
                old_logp = token_logp(model, ids, targets)
            for _ in range(UPDATES):
                logp = token_logp(model, ids, targets)
                ratio = (logp - old_logp).masked_fill(~mask, 0).exp()
                clipped = ratio.clamp(1 - EPSILON, 1 + EPSILON)
                objective = torch.minimum(ratio * advantage, clipped * advantage)
                loss = -(objective * mask).sum() / len(samples)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total = len(samples)
            metrics.writerow(dict(step=step, loss=loss.item(), mean_reward=sum(scored) / total,
                                  strict_rate=sum(strict) / total, loose_rate=sum(loose) / total,
                                  loose_only_rate=sum(l and not s for l, s in zip(loose, strict)) / total,
                                  mixed_group_rate=(advantage.reshape(-1, GROUP_SIZE) != 0).any(1).float().mean().item(),
                                  elapsed_seconds=perf_counter() - start))
            history.flush()
            examples.flush()
            if step == 1 or step % 25 == 0 or step == args.grpo_steps:
                print(f"{path.parent.name}/{reward_name}: {step}/{args.grpo_steps}", flush=True)
    save_model(model, path / "model_grpo.pt")


def evaluate(model, tokenizer, path, seed, stage):
    rows, summary = [], []
    for subset, pairs in (("train", TRAIN), ("held_out", TEST)):
        prompts = [PROMPT.format(addition(a, b)) for a, b in pairs]
        responses = generate(model, tokenizer, prompts, MAX_RESPONSE, 0)
        for (a, b), prompt, response in zip(pairs, prompts, responses):
            rows.append(dict(seed=seed, stage=stage, subset=subset, a=a, b=b,
                             expected=a + b, prompt=prompt, response=response,
                             strict=int(strict_answer(response, a + b)),
                             loose=int(last_number(response, a + b))))
        selected = [row for row in rows if row["subset"] == subset]
        summary.append(dict(seed=seed, stage=stage, subset=subset, n=len(selected),
                            strict=sum(row["strict"] for row in selected) / len(selected),
                            loose=sum(row["loose"] for row in selected) / len(selected)))
    write_csv(path / "predictions.csv", rows)
    write_csv(path / "summary.csv", summary)
    return summary


def save_summaries(path, rows):
    write_csv(path / "per_seed.csv", rows)
    stages = list(dict.fromkeys(row["stage"] for row in rows))
    summary, deltas = [], []
    for subset in ("train", "held_out"):
        baseline = {row["seed"]: row for row in rows if row["subset"] == subset and row["stage"] == "sft"}
        loose_grpo = {row["seed"]: row for row in rows if row["subset"] == subset and row["stage"] == "last_number"}
        for stage in stages:
            selected = [row for row in rows if row["subset"] == subset and row["stage"] == stage]
            strict_avg, strict_sd = mean_sd([row["strict"] for row in selected])
            loose_avg, loose_sd = mean_sd([row["loose"] for row in selected])
            summary.append(dict(subset=subset, stage=stage, seeds=len(selected), questions=selected[0]["n"],
                                strict_mean=strict_avg, strict_sd=strict_sd, loose_mean=loose_avg, loose_sd=loose_sd))
            if stage != "sft":
                for row in selected:
                    deltas.append(dict(seed=row["seed"], subset=subset, stage=stage,
                                       strict_delta_vs_sft=row["strict"] - baseline[row["seed"]]["strict"],
                                       loose_delta_vs_sft=row["loose"] - baseline[row["seed"]]["loose"],
                                       strict_delta_vs_last_number=(row["strict"] - loose_grpo[row["seed"]]["strict"]
                                                                    if stage == "strict" else "")))
    write_csv(path / "summary.csv", summary)
    write_csv(path / "paired_deltas.csv", deltas)
    delta_summary = []
    for subset in ("train", "held_out"):
        for stage in (stage for stage in stages if stage != "sft"):
            selected = [row for row in deltas if row["subset"] == subset and row["stage"] == stage]
            for metric in ("strict_delta_vs_sft", "loose_delta_vs_sft", "strict_delta_vs_last_number"):
                values = [row[metric] for row in selected if row[metric] != ""]
                if values:
                    avg, sd = mean_sd(values)
                    delta_summary.append(dict(subset=subset, stage=stage, metric=metric, seeds=len(values),
                                              mean=avg, sd=sd))
    write_csv(path / "paired_delta_summary.csv", delta_summary)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for offset, subset in enumerate(("train", "held_out")):
        selected = [row for row in summary if row["subset"] == subset]
        ax.bar([i + 0.32 * offset for i in range(len(stages))],
               [row["strict_mean"] for row in selected], 0.32,
               yerr=[row["strict_sd"] or 0 for row in selected], capsize=4, label=subset)
    ax.set_xticks([i + 0.16 for i in range(len(stages))], stages)
    ax.set_ylabel("Strict accuracy (mean ± sample SD)")
    ax.set_ylim(0, 1.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path / "accuracy_by_stage.png", dpi=160)
    plt.close(fig)


def plot_training(seed_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    sft_csv = seed_path / "sft" / "sft_history.csv"
    with sft_csv.open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    axes[0].plot([int(row["step"]) for row in rows], [float(row["loss"]) for row in rows])
    for stage in REWARDS:
        with (seed_path / stage / "grpo_history.csv").open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        steps = [int(row["step"]) for row in rows]
        axes[1].plot(steps, [float(row["mean_reward"]) for row in rows], label=stage, alpha=0.8)
        axes[2].plot(steps, [float(row["loose_only_rate"]) for row in rows], label=stage, alpha=0.8)
    for ax, label in zip(axes, ("SFT loss", "Mean training reward", "Loose-only reward rate")):
        ax.set(xlabel="Step", ylabel=label)
    for ax in axes[1:]:
        ax.set_ylim(-0.02, 1.02)
        ax.legend()
    fig.tight_layout()
    fig.savefig(seed_path / "training.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", required=True)
    parser.add_argument("--run", default=default_run())
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+")
    for option in ("sft-steps", "grpo-steps", "sft-batch", "grpo-batch"):
        parser.add_argument(f"--{option}", type=int)
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    if args.seeds is None:
        args.seeds = [42] if smoke else [42, 43, 44]
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be unique nonnegative integers below 2**32.")
    for field, default in {"sft_steps": 3 if smoke else 500, "grpo_steps": 3 if smoke else 500,
                           "sft_batch": 4 if smoke else 32, "grpo_batch": 2 if smoke else 8}.items():
        value = getattr(args, field)
        if value is None:
            setattr(args, field, default)
        elif value <= 0:
            parser.error(f"{field} must be positive.")
    device = initialize(args.device, args.seeds[0])
    gpt, tokenizer = load_codebot(device)
    asset_names = ["model.py", "tokenizer.py", "merge_rules.pkl", "tiny_codes_sft.json", "model_pretrain.pt"]
    records = json.loads((ASSETS / "tiny_codes_sft.json").read_text(encoding="utf-8"))
    training, removed = clean_sft(records)
    path = run_dir("task2", args.team, args.run)
    save_environment(path, args, device, asset_names)
    write_json(path / "split.json", {"train_pairs": TRAIN, "held_out_pairs": TEST,
                                    "removed_official_sft_records": removed, "retained_sft_rows": len(training)})
    write_json(path / "conditions.json", {"prompt_template": PROMPT, "generation_temperature": TEMPERATURE,
               "eval_temperature": 0, "max_new_tokens": MAX_RESPONSE, "group_size": GROUP_SIZE,
               "grpo_lr": GRPO_LR, "sft_lr": SFT_LR, "updates_per_rollout": UPDATES,
               "epsilon": EPSILON, "grpo_dropout": "disabled", "reward_variants": list(REWARDS),
               "primary_eval": "strict", "secondary_eval": "last_number"})
    rows = []
    for seed in args.seeds:
        seed_path = path / f"seed_{seed}"
        sft_path = seed_path / "sft"
        sft_path.mkdir(parents=True)
        initialize(args.device, seed)
        model = gpt.load_from(ASSETS / "model_pretrain.pt", device=device)
        print(f"seed_{seed}/sft", flush=True)
        sft_train(model, tokenizer, training, args, sft_path, device)
        rows.extend(evaluate(model, tokenizer, sft_path, seed, "sft"))
        del model
        for reward_name in REWARDS:
            variant = seed_path / reward_name
            variant.mkdir()
            initialize(args.device, seed)
            model = gpt.load_from(sft_path / "model_sft.pt", device=device)
            grpo_train(model, tokenizer, reward_name, args, variant, device)
            rows.extend(evaluate(model, tokenizer, variant, seed, reward_name))
            del model
        plot_training(seed_path)
        save_summaries(path, rows)
    print(path)


if __name__ == "__main__":
    main()
