#!/usr/bin/env python3
"""
TurboVec RAG Chatbot — Ollama 対応版（完全無料・完全ローカル）
Ollama でローカル LLM を動かし、TurboVec で高速ベクトル検索を行う RAG チャットボット
"""

import json
import ollama
import turbovec
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

# ── 設定 ──────────────────────────────────────────────────────────────────
# モデルを切り替えたいときはここを変更するだけ
#   "gemma3:1b"  → RAM 2GB〜、Raspberry Pi 4 (4GB) でも動作
#   "gemma3:4b"  → RAM 6GB〜、高品質・Raspberry Pi 5 (8GB) 推奨
OLLAMA_MODEL  = "gemma3:4b"

EMBED_MODEL   = "all-MiniLM-L6-v2"   # 軽量埋め込みモデル（384次元）
EMBED_DIM     = 384
BIT_WIDTH     = 4                     # 2=高圧縮, 4=バランス, 8=高精度
INDEX_PATH    = "index.tv"
DOCS_PATH     = "docs.json"
TOP_K         = 3
MAX_TOKENS    = 512                   # ローカルLLMはトークン数を絞ると高速

SYSTEM_PROMPT = """あなたは日本語で回答するRAGチャットボットです。
提供されたコンテキストのみを根拠に回答してください。
コンテキストに情報がない場合は「この質問に関する情報がドキュメントにありません」と答えてください。
回答は簡潔・正確にしてください。"""

# ── ドキュメントストア ────────────────────────────────────────────────────
class DocStore:
    def __init__(self, path: str = DOCS_PATH):
        self.path = Path(path)
        self.docs: list[dict] = []
        if self.path.exists():
            self.docs = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self):
        self.path.write_text(
            json.dumps(self.docs, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def add(self, title: str, body: str) -> int:
        doc_id = len(self.docs)
        self.docs.append({"id": doc_id, "title": title, "body": body})
        self.save()
        return doc_id

    def get_texts(self) -> list[str]:
        return [f"{d['title']} {d['body']}" for d in self.docs]

    def __len__(self):
        return len(self.docs)


# ── TurboVec インデックス管理 ─────────────────────────────────────────────
class VectorIndex:
    def __init__(self, dim: int = EMBED_DIM, bit_width: int = BIT_WIDTH):
        self.dim = dim
        self.bit_width = bit_width
        self.index = turbovec.TurboQuantIndex(dim, bit_width)

    def build(self, embeddings: np.ndarray):
        # add() には shape [n, dim] の float32 2次元配列をそのまま渡す
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(vecs)
        print(f"  → {len(embeddings)} 件をインデックス化しました "
              f"({self.bit_width}bit, 次元={self.dim})")

    def search(self, query_vec: np.ndarray, k: int = TOP_K) -> list[int]:
        # search() は shape [1, dim] の2次元配列を受け取り (scores, indices) を返す
        q = np.ascontiguousarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        _scores, indices = self.index.search(q, k)
        return indices[0].tolist()

    def save(self, path: str = INDEX_PATH):
        self.index.write(path)
        print(f"  → インデックスを保存しました: {path}")

    def load(self, path: str = INDEX_PATH):
        self.index = turbovec.TurboQuantIndex.load(path)
        print(f"  → インデックスを読み込みました: {path}")


# ── RAG パイプライン ──────────────────────────────────────────────────────
class RAGChatbot:
    def __init__(self):
        self.store    = DocStore()
        self.vi       = VectorIndex()
        self.embedder = None

        print("📦 TurboVec RAG Chatbot (Ollama Edition) を起動中...")
        self._check_ollama()
        self._load_embedder()
        self._load_or_build_index()

    # ── 初期化 ──────────────────────────────────────────────────────────
    def _check_ollama(self):
        """Ollama の起動確認とモデルの存在チェック"""
        try:
            models = [m.model for m in ollama.list().models]
            if OLLAMA_MODEL not in models:
                print(f"⚠️  モデル '{OLLAMA_MODEL}' が見つかりません。ダウンロードします...")
                print(f"   ollama pull {OLLAMA_MODEL}")
                ollama.pull(OLLAMA_MODEL)
                print(f"   ✓ ダウンロード完了")
            else:
                print(f"✓ Ollama モデル確認: {OLLAMA_MODEL}")
        except Exception as e:
            raise RuntimeError(
                f"Ollama に接続できません。起動しているか確認してください。\n"
                f"  macOS/Linux: ollama serve\n"
                f"  エラー詳細: {e}"
            )

    def _load_embedder(self):
        print(f"🔤 埋め込みモデルをロード中: {EMBED_MODEL}")
        self.embedder = SentenceTransformer(EMBED_MODEL)
        print("   ✓ 完了")

    def _load_or_build_index(self):
        if Path(INDEX_PATH).exists() and len(self.store) > 0:
            print(f"📂 既存のインデックスを読み込みます: {INDEX_PATH}")
            self.vi.load()
        elif len(self.store) > 0:
            print("🔨 インデックスを新規構築します...")
            self._rebuild_index()
        else:
            print("ℹ️  ドキュメントが未登録です。'add' コマンドで追加してください。")

    def _rebuild_index(self):
        if len(self.store) == 0:
            print("⚠️  ドキュメントが空のためインデックスを構築できません。")
            return
        texts = self.store.get_texts()
        print(f"  エンベディング生成中 ({len(texts)} 件)...")
        embeddings = self.embedder.encode(texts, show_progress_bar=True)
        self.vi = VectorIndex(dim=embeddings.shape[1])
        self.vi.build(embeddings)
        self.vi.save()

    # ── ドキュメント管理 ─────────────────────────────────────────────────
    def add_document(self, title: str, body: str):
        doc_id = self.store.add(title, body)
        print(f"  ✓ ドキュメント #{doc_id} '{title}' を追加しました。インデックスを再構築します...")
        self._rebuild_index()

    def list_documents(self):
        if not self.store.docs:
            print("  (ドキュメントなし)")
            return
        for d in self.store.docs:
            preview = d["body"][:60].replace("\n", " ")
            print(f"  #{d['id']:3d}  [{d['title']}]  {preview}...")

    # ── 検索・回答生成 ───────────────────────────────────────────────────
    def retrieve(self, query: str) -> list[dict]:
        if len(self.store) == 0:
            return []
        q_vec = self.embedder.encode([query])
        indices = self.vi.search(q_vec, k=min(TOP_K, len(self.store)))
        return [self.store.docs[i] for i in indices if i < len(self.store.docs)]

    def answer(self, query: str) -> str:
        top_docs = self.retrieve(query)

        if not top_docs:
            context = "（関連ドキュメントなし）"
        else:
            context = "\n\n".join(
                f"【{d['title']}】\n{d['body']}" for d in top_docs
            )
            titles = ", ".join(f"「{d['title']}」" for d in top_docs)
            print(f"\n  🔍 参照ドキュメント: {titles}")

        response = ollama.chat(
            model=OLLAMA_MODEL,
            options={"num_predict": MAX_TOKENS},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT + f"\n\nコンテキスト:\n{context}"},
                {"role": "user",   "content": query},
            ],
        )
        return response["message"]["content"]

    # ── REPL ────────────────────────────────────────────────────────────
    def run(self):
        print("\n" + "=" * 58)
        print(f"  🤖 TurboVec RAG Chatbot — Ollama Edition")
        print(f"  📡 使用モデル: {OLLAMA_MODEL}")
        print("=" * 58)
        print("  コマンド一覧:")
        print("    /add     — ドキュメントを追加")
        print("    /list    — ドキュメント一覧を表示")
        print("    /rebuild — インデックスを再構築")
        print("    /model   — 現在のモデルを確認")
        print("    /quit    — 終了")
        print("=" * 58 + "\n")

        while True:
            try:
                user_input = input("あなた > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 終了します。")
                break

            if not user_input:
                continue

            if user_input == "/quit":
                print("👋 終了します。")
                break
            elif user_input == "/list":
                self.list_documents()
            elif user_input == "/rebuild":
                self._rebuild_index()
            elif user_input == "/model":
                print(f"  現在のモデル: {OLLAMA_MODEL}")
                print(f"  変更するには chatbot.py の OLLAMA_MODEL を書き換えてください。")
            elif user_input == "/add":
                title = input("  タイトル: ").strip()
                print("  本文 (空行で確定):")
                lines = []
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)
                body = "\n".join(lines)
                if title and body:
                    self.add_document(title, body)
                else:
                    print("  ⚠️  タイトルと本文を入力してください。")
            else:
                print("Bot  > ", end="", flush=True)
                reply = self.answer(user_input)
                print(reply)
                print()


# ── エントリポイント ──────────────────────────────────────────────────────
if __name__ == "__main__":
    bot = RAGChatbot()
    bot.run()
