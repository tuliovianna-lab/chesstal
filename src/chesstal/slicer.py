"""
SLICER v5.0 - Detecção por Ajuste de Grid (Comb-Fit)
Em vez de confiar nos picos extremos de gradiente (frágil quando o tabuleiro não
tem moldura ou tem peças nas bordas), ajusta um "pente" de 9 linhas igualmente
espaçadas ao perfil de gradiente, forçando-o a cobrir todo o quadro. Robusto a
picos espúrios e a bordas que não geram gradiente (reconstrói por extrapolação).
"""

import cv2
import numpy as np
import os

class BoardSlicer:
    """
    Slicer que detecta o grid 8x8 ajustando um pente regular de linhas ao
    perfil de gradiente de cor do tabuleiro.
    """

    def __init__(self, output_dir=None, debug=False):
        self.output_dir = output_dir
        self.debug = debug

    def compute_color_gradient(self, img, axis):
        """
        Calcula um perfil 1D de onde há mudanças significativas de cor.
        axis=0: Detecta linhas HORIZONTAIS (varre verticalmente) -> tamanho h-1
        axis=1: Detecta linhas VERTICAIS (varre horizontalmente) -> tamanho w-1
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
        Ajusta um pente de 9 linhas igualmente espaçadas ao perfil de gradiente.

        Em vez de pegar o primeiro/último pico (frágil), procura as bordas
        (a, b) do tabuleiro que MAXIMIZAM o alinhamento das 9 divisórias
        equidistantes com os picos de gradiente, restringindo a busca a bordas
        finas (border_frac) — ou seja, assumindo que o tabuleiro preenche o
        quadro. Isso resolve a ambiguidade de fase que ocorre quando as bordas
        externas do tabuleiro encostam na imagem e não geram gradiente.

        Parâmetros:
          - profile: perfil 1D de gradiente (saída de compute_color_gradient).
          - dim: dimensão do eixo na imagem (altura ou largura, em pixels).
          - border_frac: fração máxima de margem permitida em cada borda.

        Retorna:
          Lista com 9 posições inteiras (em pixels), ou None se não for possível.
        """
        L = len(profile)
        if L < 16:
            return None

        margin = max(1, int(round(border_frac * dim)))

        best = None
        # 'a' = borda inicial do tabuleiro; 'b' = borda final. O tamanho da casa
        # é s = (b - a) / 8, garantindo 8 casas exatas cobrindo o quadro.
        for a in range(0, margin + 1):
            for b in range(dim - margin, dim + 1):
                s = (b - a) / 8.0
                if s < 2:
                    continue
                positions = [int(round(a + i * s)) for i in range(9)]
                # Pontua somando o gradiente nas 9 divisórias (posições fora do
                # perfil contribuem 0, então não há como "trapacear" empurrando
                # linhas para fora do quadro).
                score = 0.0
                for p in positions:
                    if 0 <= p < L:
                        score += profile[p]
                if best is None or score > best[0]:
                    best = (score, positions)

        if best is None:
            return None

        return [min(max(p, 0), dim) for p in best[1]]

    def slice_board(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Não foi possível carregar: {image_path}")

        height, width = img.shape[:2]

        # 1. Calcular perfis de gradiente em cada eixo
        h_profile = self.compute_color_gradient(img, axis=0)
        v_profile = self.compute_color_gradient(img, axis=1)

        # 2. Ajustar o pente de 9 linhas em cada eixo
        h_lines = self.fit_grid_lines(h_profile, height)
        v_lines = self.fit_grid_lines(v_profile, width)

        # 3. Fallback: se o ajuste falhar, divide a imagem inteira em 8 partes
        #    iguais (comportamento antigo, como rede de segurança).
        if h_lines is None or len(h_lines) != 9:
            print("    [Aviso] Ajuste de grid horizontal falhou. Dividindo imagem inteira.")
            h_lines = [int(round(i * height / 8.0)) for i in range(9)]
        if v_lines is None or len(v_lines) != 9:
            print("    [Aviso] Ajuste de grid vertical falhou. Dividindo imagem inteira.")
            v_lines = [int(round(i * width / 8.0)) for i in range(9)]

        # 4. Validação leve: as casas devem ser aproximadamente quadradas.
        cell_h = (h_lines[-1] - h_lines[0]) / 8.0
        cell_w = (v_lines[-1] - v_lines[0]) / 8.0
        if cell_h > 0 and cell_w > 0:
            ratio = cell_w / cell_h
            if ratio < 0.75 or ratio > 1.33:
                print(f"    [Aviso] Casas não-quadradas (proporção {ratio:.2f}). "
                      f"O recorte pode estar impreciso.")

        # 5. Garante o diretório de saída para debug
        if self.output_dir and not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # 6. Recortar as 64 casas diretamente pelas linhas ajustadas
        tiles = []
        files = "abcdefgh"
        ranks = "87654321"  # de cima (rank 8) para baixo (rank 1)

        for r, rank in enumerate(ranks):
            y1, y2 = h_lines[r], h_lines[r + 1]
            for f, file in enumerate(files):
                x1, x2 = v_lines[f], v_lines[f + 1]
                tile = img[y1:y2, x1:x2]

                tiles.append({
                    "id": f"{file}{rank}",
                    "image": tile
                })

                if self.output_dir:
                    cv2.imwrite(os.path.join(self.output_dir, f"{file}{rank}.png"), tile)

        # 7. Saídas de debug: recorte do tabuleiro e overlay do grid
        if self.debug and self.output_dir:
            board_img = img[h_lines[0]:h_lines[-1], v_lines[0]:v_lines[-1]]
            cv2.imwrite(os.path.join(self.output_dir, "_board_cropped.png"), board_img)
            self._save_grid_overlay(img, h_lines, v_lines)

        return tiles

    def _save_grid_overlay(self, img, h_lines, v_lines):
        """
        Salva uma cópia da imagem original com as 9+9 linhas do grid desenhadas,
        para inspeção visual de eventuais falhas de detecção.
        """
        overlay = img.copy()
        height, width = overlay.shape[:2]
        color = (0, 0, 255)  # vermelho (BGR)

        for y in h_lines:
            cv2.line(overlay, (0, int(y)), (width, int(y)), color, 1)
        for x in v_lines:
            cv2.line(overlay, (int(x), 0), (int(x), height), color, 1)

        cv2.imwrite(os.path.join(self.output_dir, "_grid_overlay.png"), overlay)
