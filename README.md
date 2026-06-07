# TurboVec RAG Chatbot — Ollama Edition

**TurboVec**（Google Research の TurboQuant アルゴリズム実装）と **Ollama**（ローカル LLM）を組み合わせた、**完全無料・完全ローカル**で動作する RAG チャットボットです。API キー不要、データが外部に出ません。

```
あなた > TurboVecの圧縮率はどのくらい？

  🔍 参照ドキュメント: 「圧縮効率」

Bot  > TurboVecは1000万件のベクトルを31GBから4GBに圧縮します。
       2bitモードで最大16倍の圧縮率を達成します。
```

---

## アーキテクチャ

```
質問入力
   │
   ▼
SentenceTransformer          ← テキスト → 384次元ベクトル
(all-MiniLM-L6-v2)
   │
   ▼
TurboQuantIndex.search()     ← ARM NEON SIMD で高速 ANN 検索
(turbovec, 4bit圧縮)
   │
   ▼
上位 3 件のドキュメントを取得
   │
   ▼
Ollama（gemma3:1b / 4b）     ← 完全ローカル LLM で回答生成
   │
   ▼
回答出力（外部通信なし）
```

---

## モデル選択ガイド

`chatbot.py` の冒頭 **1行だけ**書き換えてモデルを切り替えられます。

```python
# chatbot.py の先頭付近

OLLAMA_MODEL = "gemma3:1b"   # ← ここを変更するだけ
```

| モデル | RAM 目安 | 推奨環境 | 回答品質 | 速度 |
|--------|---------|---------|---------|------|
| `gemma3:1b` | 2GB〜 | Raspberry Pi 4 (4GB) | △ 実用的 | ◎ 速い |
| `gemma3:4b` | 6GB〜 | Raspberry Pi 5 (8GB) / Mac | ○ 高品質 | ○ やや遅い |

> モデルを変えたら `ollama pull <モデル名>` でダウンロードしてください。
> chatbot.py 起動時に自動でダウンロードも可能です。

---

## 動作要件

| 項目 | gemma3:1b | gemma3:4b |
|------|-----------|-----------|
| Raspberry Pi | Pi 4（4GB 以上） | Pi 5（8GB 推奨） |
| Mac | M1 以降（8GB 以上） | M1 以降（16GB 推奨） |
| OS | Raspberry Pi OS 64-bit / macOS | 同左 |
| Python | 3.11 以上 | 3.11 以上 |
| インターネット | **不要**（初回 Ollama・モデル DL 時のみ） | 同左 |

---

## セットアップ手順

### 1. Ollama のインストール

**Raspberry Pi（Linux）:**
```bash
curl -fsSL https://ollama.com/install.sh | sh

# バックグラウンドで起動
ollama serve &
```

**Mac:**
```bash
# Homebrew でインストール
brew install ollama

# または公式サイトからGUIアプリをインストール
# https://ollama.com/download

# 起動（GUIアプリを使う場合は不要）
ollama serve &
```

### 2. LLM モデルのダウンロード

```bash
# Raspberry Pi 4 向け（軽量）
ollama pull gemma3:1b

# Raspberry Pi 5 / Mac 向け（高品質）
ollama pull gemma3:4b

# ダウンロード済みモデルの確認
ollama list
```

### 3. システムパッケージ・Rust のインストール

```bash
# Raspberry Pi のみ（Mac は brew install python@3.11 で代替）
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv build-essential \
    libssl-dev pkg-config curl git

# Rust（Mac / Raspberry Pi 共通）
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
```

### 4. Python 環境のセットアップ

```bash
cd ~/turbovec-chatbot   # プロジェクトディレクトリへ

python3 -m venv .venv
source .venv/bin/activate

# PyTorch（Raspberry Pi は CPU ビルド指定、Mac はそのままでOK）
# Raspberry Pi:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Mac:
pip install torch

# 残りのパッケージ
pip install -r requirements.txt
```

> **所要時間の目安（Raspberry Pi 4）**
> - torch: 約 5〜10 分
> - turbovec（Rust ビルド）: 約 3〜8 分

### 5. サンプルドキュメントの投入

```bash
python seed_docs.py
```

---

## 起動

```bash
# Ollama が起動していることを確認
ollama list

# チャットボット起動
source .venv/bin/activate
python chatbot.py
```

初回起動時：埋め込みモデルのロードとインデックス構築で 1〜2 分かかります。

---

## モデルの切り替え方

**方法 1: chatbot.py を直接編集（推奨）**

```python
# chatbot.py の 14 行目あたり
OLLAMA_MODEL = "gemma3:4b"   # 1b → 4b に変更
```

**方法 2: 環境変数で上書き（コード変更なし）**

```bash
# 起動前に環境変数をセット
OLLAMA_MODEL=gemma3:4b python chatbot.py
```

※ 方法 2 を使うには chatbot.py の該当行を以下に変更してください：
```python
import os
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:1b")
```

---

## 使い方

### 通常の質問

```
あなた > TurboVecをFAISSと比べると？
```

### コマンド一覧

| コマンド | 説明 |
|----------|------|
| `/add` | 新しいドキュメントをインタラクティブに追加 |
| `/list` | 登録済みドキュメントの一覧を表示 |
| `/rebuild` | インデックスを手動で再構築 |
| `/model` | 現在使用中のモデルを確認 |
| `/quit` | プログラムを終了 |

### ドキュメントの追加例

```
あなた > /add
  タイトル: 製造ライン異常検知
  本文 (空行で確定):
  工場の製造ラインでは OPC UA でセンサーデータを収集し、
  TurboVec でベクトル化して異常パターンを近傍検索します。
  （空行）
  ✓ ドキュメント #7 '製造ライン異常検知' を追加しました。
```

---

## ファイル構成

```
turbovec-chatbot/
├── chatbot.py        # メインスクリプト
├── seed_docs.py      # サンプルドキュメント投入スクリプト
├── requirements.txt  # Python 依存パッケージ
├── docs.json         # ドキュメントストア（自動生成）
└── index.tv          # TurboVec インデックス（自動生成）
```

---

## カスタマイズ

`chatbot.py` の冒頭定数で動作を変更できます。

```python
OLLAMA_MODEL  = "gemma3:1b"          # LLM モデル
EMBED_MODEL   = "all-MiniLM-L6-v2"  # 埋め込みモデル
BIT_WIDTH     = 4    # 2=高圧縮 / 4=バランス / 8=高精度
TOP_K         = 3    # 検索で取得する上位ドキュメント数
MAX_TOKENS    = 512  # 回答の最大トークン数
```

### 埋め込みモデルの変更

| モデル | 次元数 | RAM | 特徴 |
|--------|--------|-----|------|
| `all-MiniLM-L6-v2`（デフォルト） | 384 | 80MB | ラズパイ向け・軽量 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | 120MB | 多言語対応（日本語強化） |
| `all-mpnet-base-v2` | 768 | 420MB | 高精度（RAM 余裕がある場合） |

> モデルを変更した場合は `/rebuild` でインデックスを再構築してください。

---

## トラブルシューティング

### Ollama に接続できない

```bash
# Ollama を起動する
ollama serve

# 別ターミナルでチャットボットを起動
python chatbot.py
```

macOS の Ollama アプリを使っている場合はメニューバーのアイコンで起動状態を確認してください。

### `turbovec` のビルドが失敗する

```bash
rustup update stable
pip install --force-reinstall turbovec
```

### メモリ不足（Raspberry Pi）

```bash
# スワップを 2GB に増やす
sudo dphys-swapfile swapoff
sudo sed -i 's/CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
sudo dphys-swapfile setup && sudo dphys-swapfile swapon
```

### 回答が遅い

- `gemma3:4b` → `gemma3:1b` に変更
- `MAX_TOKENS` を `256` 程度に下げる
- `BIT_WIDTH` を `2` にするとインデックス検索が高速化

---

## Claude API 版との比較

| 項目 | Ollama 版（本版） | Claude API 版 |
|------|-----------------|--------------|
| コスト | **完全無料** | 約 130 円/月 |
| インターネット | **不要** | 必要 |
| データの外部送信 | **なし** | あり |
| 回答品質 | △〜○（モデル依存） | ◎ |
| 応答速度 | △（CPU 依存） | ◎ |
| 閉じたネットワーク | **対応** | 非対応 |

製造現場や医療など機密性が求められる環境では Ollama 版が特に有効です。

---

## ライセンス

本プロジェクトのコードは MIT ライセンスです。
- turbovec: MIT License
- ollama-python: MIT License
- sentence-transformers: Apache 2.0
- gemma3: [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
