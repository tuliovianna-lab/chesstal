"""
Validação ponta-a-ponta do reconhecedor após o retreino.

Escaneia os tabuleiros de teste (incluindo os hachurados que alucinavam) e imprime
o FEN gerado + a contagem de peças por tipo, para inspeção rápida da alucinação.
"""

import os
import sys
from collections import Counter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from chesstal import scan_board_image
from chesstal.recognizer import PieceRecognizer

TEST_DIRS = [
    os.path.join(ROOT_DIR, "local", "input", "Tabuleiros testes"),
    os.path.join(ROOT_DIR, "local", "input"),
]


def list_test_images():
    imgs = []
    for d in TEST_DIRS:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                imgs.append(os.path.join(d, name))
    return imgs


def piece_summary(fen):
    """Conta as peças na parte de posição do FEN (antes do primeiro espaço)."""
    board = fen.split(" ")[0]
    counts = Counter(c for c in board if c.isalpha())
    return dict(sorted(counts.items()))


def main():
    recognizer = PieceRecognizer()
    images = list_test_images()
    print(f"\n{len(images)} imagem(ns) de teste encontrada(s).\n")

    for img_path in images:
        name = os.path.basename(img_path)
        try:
            fen = scan_board_image(img_path, recognizer=recognizer)
            placement = fen.split(" ")[0]
            print(f"[{name}]")
            print(f"  FEN: {placement}")
            print(f"  Peças: {piece_summary(fen)}")
            print()
        except Exception as e:
            print(f"[{name}] ERRO: {e}\n")


if __name__ == "__main__":
    main()
