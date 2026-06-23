"""
POPULATE DATASET v3.0
Fatia os diagramas do INPUT e organiza no DATASET de treino.

Estrutura de pastas esperada em local/input/:
  Fonte Dataset-white/   → tabuleiros na posição inicial com BRANCAS embaixo
  Fonte Dataset-black/   → tabuleiros na posição inicial com PRETAS embaixo

O script detecta a perspectiva pela pasta e rotula automaticamente.
Não é necessário escolher w/b — basta colocar a imagem na pasta certa.

Modo manual (m): corta todas as casas de local/input/ e salva em local/output/
para classificação manual posterior.
"""

import os
import sys
import glob
import cv2

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
from chesstal.slicer import BoardSlicer

INPUT_DIR    = os.path.join(ROOT_DIR, "local", "input")
DATASET_DIR  = os.path.join(ROOT_DIR, "local", "dataset")
OUTPUT_DIR   = os.path.join(ROOT_DIR, "local", "output")
WHITE_DIR    = os.path.join(INPUT_DIR, "Fonte Dataset-white")
BLACK_DIR    = os.path.join(INPUT_DIR, "Fonte Dataset-black")

# ------------------------------------------------------------------ #
# Mapas de posição inicial → classe de peça                          #
# ------------------------------------------------------------------ #

MAP_WHITE = {
    "a1": "w_R", "h1": "w_R", "b1": "w_N", "g1": "w_N",
    "c1": "w_B", "f1": "w_B", "d1": "w_Q", "e1": "w_K",
    "a2": "w_P", "b2": "w_P", "c2": "w_P", "d2": "w_P",
    "e2": "w_P", "f2": "w_P", "g2": "w_P", "h2": "w_P",
    "a7": "b_p", "b7": "b_p", "c7": "b_p", "d7": "b_p",
    "e7": "b_p", "f7": "b_p", "g7": "b_p", "h7": "b_p",
    "a8": "b_r", "h8": "b_r", "b8": "b_n", "g8": "b_n",
    "c8": "b_b", "f8": "b_b", "d8": "b_q", "e8": "b_k",
}

MAP_BLACK = {
    "a1": "b_r", "h1": "b_r", "b1": "b_n", "g1": "b_n",
    "c1": "b_b", "f1": "b_b", "d1": "b_k", "e1": "b_q",
    "a2": "b_p", "b2": "b_p", "c2": "b_p", "d2": "b_p",
    "e2": "b_p", "f2": "b_p", "g2": "b_p", "h2": "b_p",
    "a7": "w_P", "b7": "w_P", "c7": "w_P", "d7": "w_P",
    "e7": "w_P", "f7": "w_P", "g7": "w_P", "h7": "w_P",
    "a8": "w_R", "h8": "w_R", "b8": "w_N", "g8": "w_N",
    "c8": "w_B", "f8": "w_B", "d8": "w_K", "e8": "w_Q",
}

# ------------------------------------------------------------------ #
# Helpers                                                             #
# ------------------------------------------------------------------ #

MIN_BOARD_PX = 640  # largura/altura mínima antes de fatiar (tiles de ~80px)


def _list_images(folder):
    imgs = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        imgs += glob.glob(os.path.join(folder, ext))
    return sorted(imgs)


def _upscale_if_small(img):
    """
    Se a imagem-fonte for menor que MIN_BOARD_PX em qualquer dimensão, amplia
    proporcionalmente usando Lanczos (melhor interpolador para formas geométricas
    como hachura e contornos de peças). Imagens já grandes não são alteradas.
    """
    h, w = img.shape[:2]
    if max(h, w) >= MIN_BOARD_PX:
        return img
    scale = MIN_BOARD_PX / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


def is_dark_square(coord):
    files = "abcdefgh"
    f = files.index(coord[0])
    r = int(coord[1]) - 1
    return (f + r) % 2 == 0

# ------------------------------------------------------------------ #
# Modo automático                                                     #
# ------------------------------------------------------------------ #

def populate_auto(images, piece_map, perspective_label, slicer):
    """
    Fatia cada diagrama e copia cada casa para local/dataset/<classe>/.
    Salva TODAS as casas de peças únicas (torres, cavalos, bispos, damas, reis)
    e até 2 amostras por cor de casa para peões e casas vazias (balanceamento).
    """
    count_saved = 0
    diagrams_ok = 0

    for img_path in images:
        diagram_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"  [{perspective_label}] {diagram_name}...", end=" ", flush=True)

        try:
            src = cv2.imread(img_path)
            if src is None:
                print("ERRO: não foi possível carregar a imagem")
                continue
            src = _upscale_if_small(src)
            squares = slicer.slice_board_from_image(src)

            # Controle de amostras para classes abundantes (peão e vazia)
            samples_taken = {
                cls: {"dark": 0, "light": 0}
                for cls in ("w_P", "b_p", "empty")
            }
            MAX_PER_COLOR = 2  # até 2 casas claras + 2 escuras por diagrama

            for sq in squares:
                coord   = sq["id"]
                img     = sq["image"]
                target  = piece_map.get(coord, "empty")

                # Limita amostras de peão e vazio para não desbalancear o dataset
                if target in samples_taken:
                    shade = "dark" if is_dark_square(coord) else "light"
                    if samples_taken[target][shade] >= MAX_PER_COLOR:
                        continue
                    samples_taken[target][shade] += 1

                dst_folder = os.path.join(DATASET_DIR, target)
                os.makedirs(dst_folder, exist_ok=True)
                dst_path = os.path.join(dst_folder, f"{diagram_name}_{coord}.png")
                cv2.imwrite(dst_path, img)
                count_saved += 1

            print("OK")
            diagrams_ok += 1

        except Exception as e:
            print(f"ERRO: {e}")

    return diagrams_ok, count_saved

# ------------------------------------------------------------------ #
# Modo manual                                                         #
# ------------------------------------------------------------------ #

def populate_manual(slicer):
    """
    Fatia todas as imagens de local/input/ (raiz) e salva em local/output/
    para classificação manual.
    """
    images = _list_images(INPUT_DIR)
    if not images:
        print("  Nenhuma imagem encontrada em local/input/ (raiz).")
        return 0, 0

    count_saved = 0
    diagrams_ok = 0

    for img_path in images:
        diagram_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"  [manual] {diagram_name}...", end=" ", flush=True)

        try:
            src = cv2.imread(img_path)
            if src is None:
                print("ERRO: não foi possível carregar a imagem")
                continue
            src = _upscale_if_small(src)
            squares = slicer.slice_board_from_image(src)
            diagram_folder = os.path.join(OUTPUT_DIR, diagram_name)
            os.makedirs(diagram_folder, exist_ok=True)

            for sq in squares:
                dst_path = os.path.join(diagram_folder, f"{sq['id']}.png")
                cv2.imwrite(dst_path, sq["image"])
                count_saved += 1

            print("OK")
            diagrams_ok += 1

        except Exception as e:
            print(f"ERRO: {e}")

    return diagrams_ok, count_saved

# ------------------------------------------------------------------ #
# Ponto de entrada                                                    #
# ------------------------------------------------------------------ #

def populate():
    print("=" * 55)
    print("POPULATE DATASET v3.0")
    print("=" * 55)
    print()
    print("Modos disponíveis:")
    print("  [a] Automático — processa Fonte Dataset-white/ e -black/")
    print("  [m] Manual     — corta local/input/ para classificar à mão")
    print()

    choice = input("Escolha (a/m): ").strip().lower()

    slicer = BoardSlicer(output_dir=None)

    if choice == "a":
        os.makedirs(DATASET_DIR, exist_ok=True)
        total_diags = 0
        total_saved = 0

        # Brancas embaixo
        white_imgs = _list_images(WHITE_DIR)
        print(f"\nEncontrados {len(white_imgs)} diagrama(s) em Fonte Dataset-white/")
        if white_imgs:
            d, s = populate_auto(white_imgs, MAP_WHITE, "brancas", slicer)
            total_diags += d
            total_saved += s

        # Pretas embaixo
        black_imgs = _list_images(BLACK_DIR)
        print(f"\nEncontrados {len(black_imgs)} diagrama(s) em Fonte Dataset-black/")
        if black_imgs:
            d, s = populate_auto(black_imgs, MAP_BLACK, "pretas", slicer)
            total_diags += d
            total_saved += s

        print()
        print("-" * 55)
        print(f"Concluído! (Modo AUTOMÁTICO)")
        print(f"  Diagramas processados : {total_diags}")
        print(f"  Imagens salvas        : {total_saved}")
        print(f"  Destino               : {DATASET_DIR}")

    elif choice == "m":
        print(f"\nProcessando imagens de {INPUT_DIR} (raiz)...")
        d, s = populate_manual(slicer)
        print()
        print("-" * 55)
        print(f"Concluído! (Modo MANUAL)")
        print(f"  Diagramas processados : {d}")
        print(f"  Imagens salvas        : {s}")
        print(f"  Destino               : {OUTPUT_DIR}")
        print()
        print("  Agora mova as imagens manualmente para as subpastas de:")
        print(f"    {DATASET_DIR}")
        print("    (w_R, w_N, w_B, w_Q, w_K, w_P, b_r, b_n, b_b, b_q, b_k, b_p, empty)")

    else:
        print("Opção inválida. Execute novamente e escolha 'a' ou 'm'.")


if __name__ == "__main__":
    populate()
