# CodeBot 実験コード

このディレクトリを作業ディレクトリとする。Python 3.11 以降を使用する。実測環境は Windows、Python 3.11.9、RTX 3080、PyTorch 2.14.1+cu126、CUDA 12.6。モデルと教材コードを取得するためインターネット接続が必要である。PyTorch は [公式配布の案内](https://pytorch.org/get-started/locally/) に従って実行環境に合うビルドを選ぶ。

## 環境を準備する

Windows PowerShell では、対応する CUDA wheel のインデックスを指定して環境を作る。以下は実測環境と同じ CUDA 系列の例である。

~~~powershell
.\setup\build.ps1 -TorchIndex "https://download.pytorch.org/whl/cu126"
.\.venv\Scripts\Activate.ps1
~~~

仮想環境の有効化が制限されている場合は、以降の `python` を `.\.venv\Scripts\python.exe` に置き換える。実測環境と同じ依存バージョンを選ぶ場合は `setup/requirements-windows-cu126.txt` を参照する。

実測バージョンを固定して新しい Windows 仮想環境へ導入する場合は、PyTorch を公式インデックスから取得してから、依存一覧を適用する。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126"
.\.venv\Scripts\python.exe -m pip install -r setup/requirements-windows-cu126.txt
~~~

Linux・macOS では、仮想環境を作り、対応する PyTorch を先にインストールしたうえで、依存ファイルを使う。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r setup/requirements.txt
~~~

CUDA を使えない環境では以下の実験コマンドに `--device cpu` を追加する。CPU では正式学習に時間を要する。PyTorch・GPU・OS が異なる場合、結果の完全一致には対応する実測環境が必要になる。

## 二つの課題を再現する

~~~text
python -m unittest discover -s tests -v
python -m scripts.prepare_assets --task all
python -m scripts.task1 --team team01 --run comparison01
python -m scripts.task2 --team team01 --mode smoke --run pilot01 --sft-steps 25 --grpo-steps 25 --sft-batch 32 --grpo-batch 8
python -m scripts.task2 --team team01 --mode full --run training01
~~~

team01 は班の識別子に置き換える。課題1は配布された3モデルを比較し、課題2は公式の事前学習済み重みから SFT と GRPO を再学習する。正式実験はシード42・43・44で、シードごとに SFT を500ステップ、末尾数値報酬と厳密報酬の GRPO を各500回行う。各コマンドは進捗を標準出力へ表示する。再実行時は新しい実行名を指定する。

資材は assets/codebot に、出力は results/班/課題/実行名 に保存する。課題1は逐題の生成応答・採点結果・集計表・図、課題2はそれらに加えて各シードの学習履歴・チェックポイント・報酬の不一致例を保存する。run.json は実行設定、コードと入力の SHA-256、依存関係、取得できる場合は Git コミットを記録する。

配布モデルとトークナイザーは取得時に SHA-256 で照合する。教員配布の setup/download.sh は参照用であり、上記の Python 取得手順で両課題に必要なファイルを準備できる。
