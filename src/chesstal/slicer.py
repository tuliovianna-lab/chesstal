"""
BoardSlicer — Detecção da grade 8x8 e fatiamento em 64 casas.

Estratégia em 2 níveis:

Nível 1 (rápido, padrão): ajusta um "pente" de 9 linhas equidistantes ao perfil
de gradiente de cor, forçando a cobertura do quadro. Resolve imagens que são
essencialmente o tabuleiro recortado (com ou sem moldura, qualquer cor/tamanho).

Nível 2 (fallback): para cenas compostas (tabuleiro cercado de banner/texto, como
prints de redes sociais), o Nível 1 falha porque assume que o tabuleiro preenche o
quadro. Detecta-se a falha pelo `checker_score` (alternância de cores das casas) e
delega a localização ao BoardFinder. O resultado do Nível 2 só é adotado se o score
canônico melhorar — então o Nível 2 nunca piora um caso que o Nível 1 já resolvia.
"""

import cv2
import numpy as np
import os

from .board_finder import BoardFinder

# Acima deste score de alternância, confiamos no grid do Nível 1 e nem tentamos
# localizar (cobre todos os tabuleiros recortados). Abaixo, aciona o Nível 2.
TRUST_SCORE = 1.0

# Largura/altura mínima do tabuleiro antes de fatiar. Imagens-fonte menores que isso
# são ampliadas com Lanczos: melhora a precisão do corte do grid e entrega tiles mais
# nítidos ao recognizer, na mesma qualidade de interpolação usada no treino.
MIN_BOARD_PX = 640


class BoardSlicer:
    """
    Detecta o grid 8x8 e devolve as 64 casas. Tenta o ajuste rápido por gradiente
    (Nível 1) e, se a alternância de cores indicar que o resultado é ruim, pede ao
    BoardFinder para localizar o tabuleiro na cena (Nível 2).
    """

    def __init__(self, output_dir=None, debug=False):
        self.output_dir = output_dir
        self.debug = debug
        self.finder = BoardFinder()

    # ------------------------------------------------------------------ #
    # NÍVEL 1 — Ajuste por gradiente (comb-fit)                           #
    # ------------------------------------------------------------------ #

    def compute_color_gradient(self, img, axis):
        """
        Calcula um perfil 1D de onde há mudanças significativas de cor.
        axis=0: linhas HORIZONTAIS (varre verticalmente) -> tamanho h-1
        axis=1: linhas VERTICAIS (varre horizontalmente) -> tamanho w-1
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)

        if axis == 0:
            diff = np.abs(np.diff(gray, axis=0))
            profile = np.sum(diff, axis=1)
        else:
            diff = np.abs(np.diff(gray, axis=1))
            profile = np.sum(diff, axis=0)

        if profile.max() > 0:
            profile = profile / profile.max()

        return profile

    def fit_grid_lines(self, profile, dim, border_frac=0.08):
        """
        Ajusta um pente de 9 linhas equidistantes ao perfil de gradiente,
        procurando as bordas (a, b) do tabuleiro que maximizam o alinhamento das
        divisórias com os picos de gradiente, restringindo a bordas finas
        (border_frac) — ou seja, assumindo que o tabuleiro preenche o quadro.

        Retorna lista com 9 posições inteiras (em pixels), ou None se falhar.
        """
        L = len(profile)
        if L < 16:
            return None

        margin = max(1, int(round(border_frac * dim)))

        best = None
        for a in range(0, margin + 1):
            for b in range(dim - margin, dim + 1):
                s = (b - a) / 8.0
                if s < 2:
                    continue
                positions = [int(round(a + i * s)) for i in range(9)]
                score = 0.0
                for p in positions:
                    if 0 <= p < L:
                        score += profile[p]
                if best is None or score > best[0]:
                    best = (score, positions)

        if best is None:
            return None

        return [min(max(p, 0), dim) for p in best[1]]

    def _grid_phase1(self, img):
        """Grid do Nível 1 (gradiente), com fallback para divisão uniforme."""
        height, width = img.shape[:2]
        h_lines = self.fit_grid_lines(self.compute_color_gradient(img, axis=0), height)
        v_lines = self.fit_grid_lines(self.compute_color_gradient(img, axis=1), width)
        if h_lines is None or len(h_lines) != 9:
            h_lines = [int(round(i * height / 8.0)) for i in range(9)]
        if v_lines is None or len(v_lines) != 9:
            v_lines = [int(round(i * width / 8.0)) for i in range(9)]
        return h_lines, v_lines

    # ------------------------------------------------------------------ #
    # Orquestração                                                        #
    # ------------------------------------------------------------------ #

    def detect_grid(self, img):
        """
        Decide as 9+9 linhas do grid usando a estratégia de 2 níveis.
        Retorna (h_lines, v_lines).
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h_lines, v_lines = self._grid_phase1(img)
        score = self.finder.checker_score(gray, h_lines, v_lines)

        # Nível 1 já é confiável -> aceita (cobre todo tabuleiro recortado).
        if score >= TRUST_SCORE:
            return h_lines, v_lines

        # Nível 2: pedir ao BoardFinder para localizar o tabuleiro na cena.
        # Só aceita se o score canônico (por cantos) realmente melhorar -> nunca
        # piora um caso que o Nível 1 já resolvia.
        try:
            refined = self.finder.locate(img)
            if refined is not None:
                h2, v2 = refined
                score2 = self.finder.checker_score(gray, h2, v2)
                if score2 > score:
                    print(f"    [Nível 2] Tabuleiro localizado na cena "
                          f"(score {score:.2f} -> {score2:.2f}).")
                    return h2, v2
        except Exception as e:
            print(f"    [Aviso] Localização (Nível 2) falhou: {e}")

        return h_lines, v_lines

    def _upscale_if_small(self, img):
        """
        Se a imagem-fonte for menor que MIN_BOARD_PX em qualquer dimensão, amplia
        proporcionalmente usando Lanczos (melhor interpolador para formas geométricas
        como hachura e contornos de peças). Imagens já grandes não são alteradas.

        Ampliar o tabuleiro inteiro ANTES de fatiar é melhor que ampliar cada casa
        depois: o corte do grid fica mais preciso e os tiles chegam ao recognizer com
        a mesma nitidez de interpolação vista no treino (evita confusão de cor de peça
        em diagramas pequenos).
        """
        h, w = img.shape[:2]
        if max(h, w) >= MIN_BOARD_PX:
            return img
        scale = MIN_BOARD_PX / max(h, w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    def slice_board_from_image(self, img):
        """
        Fatia um array de imagem OpenCV já carregado em memória em 64 tiles.
        Útil quando o chamador já fez algum pré-processamento antes de passar a
        imagem — evita salvar em disco só para recarregar.
        """
        # 0. Ampliar tabuleiros pequenos (Lanczos) antes de qualquer detecção
        img = self._upscale_if_small(img)

        # 1. Detectar o grid (Nível 1, com escalada para Nível 2 se preciso)
        h_lines, v_lines = self.detect_grid(img)

        # 2. Validação leve: casas aproximadamente quadradas
        cell_h = (h_lines[-1] - h_lines[0]) / 8.0
        cell_w = (v_lines[-1] - v_lines[0]) / 8.0
        if cell_h > 0 and cell_w > 0:
            ratio = cell_w / cell_h
            if ratio < 0.75 or ratio > 1.33:
                print(f"    [Aviso] Casas não-quadradas (proporção {ratio:.2f}). "
                      f"O recorte pode estar impreciso.")

        # 3. Garantir diretório de saída para debug
        if self.output_dir and not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # 4. Recortar as 64 casas diretamente pelas linhas detectadas
        tiles = []
        files = "abcdefgh"
        ranks = "87654321"  # de cima (rank 8) para baixo (rank 1)

        for r, rank in enumerate(ranks):
            y1, y2 = h_lines[r], h_lines[r + 1]
            for f, file in enumerate(files):
                x1, x2 = v_lines[f], v_lines[f + 1]
                tile = img[y1:y2, x1:x2]

                tiles.append({"id": f"{file}{rank}", "image": tile})

                if self.output_dir:
                    cv2.imwrite(os.path.join(self.output_dir, f"{file}{rank}.png"), tile)

        # 5. Saídas de debug
        if self.debug and self.output_dir:
            board_img = img[h_lines[0]:h_lines[-1], v_lines[0]:v_lines[-1]]
            cv2.imwrite(os.path.join(self.output_dir, "_board_cropped.png"), board_img)
            self._save_grid_overlay(img, h_lines, v_lines)

        return tiles

    def slice_board(self, image_path):
        """Carrega a imagem do disco e delega ao slice_board_from_image."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Não foi possível carregar: {image_path}")
        return self.slice_board_from_image(img)

    def _save_grid_overlay(self, img, h_lines, v_lines):
        """Salva a imagem original com as 9+9 linhas desenhadas (debug)."""
        overlay = img.copy()
        height, width = overlay.shape[:2]
        color = (0, 0, 255)  # vermelho (BGR)
        x_left, x_right = v_lines[0], v_lines[-1]
        y_top, y_bottom = h_lines[0], h_lines[-1]

        for y in h_lines:
            cv2.line(overlay, (x_left, int(y)), (x_right, int(y)), color, 1)
        for x in v_lines:
            cv2.line(overlay, (int(x), y_top), (int(x), y_bottom), color, 1)

        cv2.imwrite(os.path.join(self.output_dir, "_grid_overlay.png"), overlay)
