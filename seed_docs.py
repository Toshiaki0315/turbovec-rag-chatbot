#!/usr/bin/env python3
"""
サンプルドキュメントを一括登録するスクリプト
初回セットアップ時に実行してください。
"""

import json
from pathlib import Path

DOCS_PATH = "docs.json"

SAMPLE_DOCS = [
    {
        "title": "TurboVecとは",
        "body": (
            "TurboVecはRust製のベクトルインデックスライブラリです。"
            "Pythonバインディングもあり、pip install turbovecでインストールできます。"
            "Google ResearchのTurboQuantアルゴリズムを実装しています。"
            "ICLR 2026で採択された研究論文がベースです。"
        ),
    },
    {
        "title": "圧縮効率",
        "body": (
            "TurboVecは1000万件のベクトルを31GBから4GBに圧縮します。"
            "2bitモードで最大16倍の圧縮率を達成します。"
            "float32をそのまま使うと31GBになりますが、TurboVecなら4GBに収まり"
            "RAGシステムをローカルで動かせます。"
        ),
    },
    {
        "title": "FAISSとの比較",
        "body": (
            "TurboVecはARMアーキテクチャでFAISSよりも12〜20%高速です。"
            "x86でもFAISS以上の速度を出します。"
            "FAISS IndexPQFastScanを上回るベンチマーク結果が報告されています。"
            "NEON（ARM）とAVX-512BW（x86）のSIMDカーネルで最適化されています。"
        ),
    },
    {
        "title": "学習不要の仕組み",
        "body": (
            "TurboVecはコードブックの事前学習が不要です。"
            "従来のPQはデータからコードブックを学習しますが、"
            "TurboQuantは高次元ベクトルの数学的性質を利用するため学習フェーズがありません。"
            "ベクトルを追加するだけでインデックスが完成します。"
        ),
    },
    {
        "title": "Pythonでの使い方",
        "body": (
            "from turbovec import TurboQuantIndex でインポートします。"
            "index = TurboQuantIndex(384, 4) で384次元4bitインデックスを作成します。"
            "index.add(vectors)でベクトルを追加し、"
            "index.search(query, k=10)で近傍検索ができます。"
            "本チャットボットではall-MiniLM-L6-v2（384次元）を使用しています。"
        ),
    },
    {
        "title": "ローカルRAGへの活用",
        "body": (
            "TurboVecを使えばAPIコールなしの完全ローカルRAGパイプラインを構築できます。"
            "データが外部に出ないため、製造業や医療など機密性の高い分野で特に有用です。"
            "OllamaやGemmaと組み合わせてプライベートAIシステムを構築できます。"
        ),
    },
    {
        "title": "Raspberry Pi での注意点",
        "body": (
            "Raspberry Pi 4以降を推奨します（RAM 4GB以上）。"
            "Rustツールチェーンをインストール後、pip install turbovecを実行します。"
            "埋め込みモデルはall-MiniLM-L6-v2（384次元）が軽量でラズパイ向きです。"
            "初回の埋め込み生成はCPUのみで数分かかる場合があります。"
        ),
    },
]


def main():
    path = Path(DOCS_PATH)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        print(f"既存ドキュメント {len(existing)} 件を検出しました。")
        ans = input("上書きしますか？ (y/N): ").strip().lower()
        if ans != "y":
            print("キャンセルしました。")
            return

    docs = [{"id": i, **d} for i, d in enumerate(SAMPLE_DOCS)]
    path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✓ {len(docs)} 件のサンプルドキュメントを {DOCS_PATH} に保存しました。")
    print("次に以下を実行してください:")
    print("  python chatbot.py")


if __name__ == "__main__":
    main()
