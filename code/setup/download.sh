#!/bin/bash
# codebot/download.sh の修正版（ソフトウェア工学特論 LLM演習）
# 公式リポジトリの版では SFT・GRPO の行がコメントアウトされているため、外した。
# codebot/download.sh をこのファイルで置き換えて実行する。
cd "$(dirname "$0")"

# 配布モデル
wget -nc https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/model_pretrain.pt
wget -nc https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/model_sft.pt
wget -nc https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/model_grpo.pt
