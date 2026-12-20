"""公式 CodeBot の読み込み、一括生成、再現に必要な実行環境の記録を行う。"""

from collections import defaultdict
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

from .common import write_json
from .prepare_assets import ASSETS, DATA_REV, ROOT, SOURCE_REV, sha256


def initialize(name, seed):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the PyTorch build and driver, or specify --device cpu.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return torch.device(name)


def load_codebot(device):
    if not (ASSETS / "model.py").is_file():
        raise FileNotFoundError("先に python -m scripts.prepare_assets を実行してください。")
    sys.path.insert(0, str(ASSETS.parent))
    from codebot.model import GPT
    from codebot.tokenizer import BPETokenizer
    return GPT, BPETokenizer.load_from(ASSETS / "merge_rules.pkl")


def command(*args):
    try:
        return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_environment(path, args, device, asset_names):
    write_json(path / "run.json", {
        "arguments": vars(args), "argv": sys.argv, "platform": platform.platform(),
        "python": sys.version, "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_driver": command("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"),
        "pip_freeze": command(sys.executable, "-m", "pip", "freeze"),
        "git_commit": command("git", "rev-parse", "HEAD"),
        "git_status": command("git", "status", "--porcelain"),
        "upstream_commit": SOURCE_REV, "hf_revision": DATA_REV,
        "asset_sha256": {name: sha256(ASSETS / name) for name in asset_names},
        "code_sha256": {
            p.relative_to(ROOT).as_posix(): sha256(p)
            for folder in ("scripts", "tests", "setup")
            for p in sorted((ROOT / folder).iterdir())
            if p.is_file()
        },
    })


@torch.no_grad()
def generate(model, tokenizer, prompts, limit, temperature, batch_size=64, return_ids=False):
    """同じ長さのプロンプトをまとめ、パディングせずに絶対位置を保って生成する。"""
    model.eval()
    device = next(model.parameters()).device
    end = tokenizer.end_token_id
    groups = defaultdict(list)
    sequences = [tokenizer.encode(prompt) for prompt in prompts]
    for index, ids in enumerate(sequences):
        groups[len(ids)].append(index)

    results = [None] * len(prompts)
    for indexes in groups.values():
        for start in range(0, len(indexes), batch_size):
            batch = indexes[start:start + batch_size]
            ids = torch.tensor([sequences[i] for i in batch], device=device)
            active = torch.ones(len(batch), dtype=torch.bool, device=device)
            generated = []
            for _ in range(limit):
                logits = model(ids[:, -model.max_context_len:])[:, -1, :]
                if temperature == 0:
                    token = logits.argmax(dim=-1)
                else:
                    token = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).squeeze(1)
                token = torch.where(active, token, end)
                generated.append(token)
                ids = torch.cat((ids, token[:, None]), dim=1)
                active &= token.ne(end)
                if not active.any().item():
                    break
            for index, tokens in zip(batch, torch.stack(generated, dim=1).tolist()):
                if end in tokens:
                    tokens = tokens[:tokens.index(end) + int(return_ids)]
                results[index] = tokens if return_ids else tokenizer.decode(tokens)
    return results


def conditional_sample(tokenizer, prompt, response, context):
    p = tokenizer.encode(prompt)
    r = tokenizer.encode(response + tokenizer.end_token)
    ids = (p + r)[:-1][:context]
    targets = ([-100] * len(p) + r)[1:][:context]
    return ids, targets


def padded_batch(samples, device):
    size = max(len(ids) for ids, _ in samples)
    inputs, targets = [], []
    for ids, labels in samples:
        inputs.append(ids + [0] * (size - len(ids)))
        targets.append(labels + [-100] * (size - len(labels)))
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)


def save_model(model, path):
    pending = path.with_suffix(".pt.part")
    model.save(pending)
    pending.replace(path)
