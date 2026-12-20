"""バージョンを固定した公式 CodeBot のコード、データ、モデルを取得する。"""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "codebot"
SOURCE_REV = "c9b6e2ed531b08dd9f451a091a34e9645148e2e2"
DATA_REV = "8d1bc52fbd511988f133588dc4714a01da51c368"
SOURCE_URL = f"https://raw.githubusercontent.com/oreilly-japan/deep-learning-from-scratch-6/{SOURCE_REV}/codebot"
DATA_URL = f"https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/{DATA_REV}/codebot"
MODELS = {
    "model_pretrain.pt": "3e32e4103c5d58a89bed032b2c497e86eb26c58dd0ca42eeef7565d5910a3ecb",
    "model_sft.pt": "8d3f09b5737e0fbd27c25e337e0f69373ff29e1c2aecf24c1323ca41a8354f14",
    "model_grpo.pt": "e89848d846fe1a8bac5651dfac0c454685f401addbaaf340cf6ac8e9d939832d",
}
TOKENIZER_HASH = "7b1667406b2128a420b35a885f3efe03ce239d1d4669750e481d31a8f84f6943"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fetch(base, name, expected=None):
    path = ASSETS / name
    if path.is_file() and path.stat().st_size and (expected is None or sha256(path) == expected):
        return
    temp = path.with_suffix(path.suffix + ".part")
    print(f"取得中: {name}", flush=True)
    try:
        with urlopen(f"{base}/{name}", timeout=120) as source, temp.open("wb") as target:
            copyfileobj(source, target)
        if not temp.stat().st_size or (expected and sha256(temp) != expected):
            raise ValueError(f"ファイルの検証に失敗しました: {name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["1", "2", "all"], default="all")
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name in ("model.py", "tokenizer.py"):
        fetch(SOURCE_URL, name)
    fetch(DATA_URL, "merge_rules.pkl", TOKENIZER_HASH)
    fetch(SOURCE_URL, "tiny_codes_sft.json")
    if args.task in ("1", "all"):
        fetch(SOURCE_URL, "tiny_codes.txt")
    for name, checksum in MODELS.items():
        if args.task != "2" or name == "model_pretrain.pt":
            fetch(DATA_URL, name, checksum)


if __name__ == "__main__":
    main()
