"""
BoardFinder — Localização do tabuleiro em cenas compostas (Nível 2).

Responsabilidade: dada uma imagem que pode conter o tabuleiro cercado de
banner/texto/coordenadas (print de rede social, captura de tela completa),
descobrir ONDE o tabuleiro está e devolver as 9+9 linhas da grade.

Também é o "especialista em tabuleiro": expõe o *score de alternância de cores*
(`checker_score`), a métrica que define o que é um tabuleiro de verdade — usada
tanto aqui, como função-objetivo da busca, quanto pelo BoardSlicer, para decidir
se o ajuste rápido por gradiente (Nível 1) foi bom o bastante.

Como funciona a localização (`locate`): um tabuleiro tem uma assinatura única —
uma região grande de duas cores sólidas que se alternam. Acha-se essas duas cores
(k-means), monta-se um mapa de classe de cor (+1 / -1 / 0) e correlaciona-se esse
mapa com um "kernel de checkerboard" (filtro casado) para achar o tamanho da casa
e o centro aproximados. Depois refina-se a grade maximizando a própria alternância.
Tudo numa imagem reduzida (~`work` px) por desempenho.
"""

import cv2
import numpy as np
from scipy.signal import fftconvolve


class BoardFinder:
    """
    Localizador de tabuleiro em cenas compostas. Sem estado relevante — pode ser
    instanciado uma vez e reutilizado.
    """

    # ------------------------------------------------------------------ #
    # Score de alternância de cores (a métrica do que é um tabuleiro)     #
    # ------------------------------------------------------------------ #

    def _cell_background(self, gray, y1, y2, x1, x2):
        """
        Estima a cor de fundo de uma casa amostrando seus 4 cantos (onde quase
        nunca há peça, pois a peça fica centralizada). Retorna a mediana.
        """
        ch = max(1, (y2 - y1) // 5)
        cw = max(1, (x2 - x1) // 5)
        corners = [
            gray[y1:y1 + ch, x1:x1 + cw],
            gray[y1:y1 + ch, x2 - cw:x2],
            gray[y2 - ch:y2, x1:x1 + cw],
            gray[y2 - ch:y2, x2 - cw:x2],
        ]
        meds = [np.median(c) for c in corners if c.size > 0]
        return float(np.median(meds)) if meds else 0.0

    def checker_score(self, gray, h_lines, v_lines):
        """
        Mede quão "checkerboard" é a grade: separa as 64 casas pela paridade
        (r+f) e compara as cores de fundo dos dois grupos. Num tabuleiro real, um
        grupo é claro e o outro escuro -> grande diferença de média e pouca
        dispersão -> score alto. Numa grade errada (sobre texto/banner), os dois
        grupos se parecem -> score baixo.
        """
        H, W = gray.shape
        groups = ([], [])
        for r in range(8):
            y1, y2 = h_lines[r], h_lines[r + 1]
            for f in range(8):
                x1, x2 = v_lines[f], v_lines[f + 1]
                if x2 <= x1 or y2 <= y1 or x2 > W or y2 > H:
                    return 0.0
                groups[(r + f) % 2].append(self._cell_background(gray, y1, y2, x1, x2))
        a = np.array(groups[0])
        b = np.array(groups[1])
        return abs(a.mean() - b.mean()) / (a.std() + b.std() + 1.0)

    # ------------------------------------------------------------------ #
    # Localização (filtro casado) + ajuste fino por alternância          #
    # ------------------------------------------------------------------ #

    def _two_square_colors(self, img):
        """Acha as 2 cores mais comuns (as casas do tabuleiro) via k-means."""
        cv2.setRNGSeed(42)  # determinístico
        Z = img.reshape(-1, 3).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(Z, 4, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.flatten(), minlength=4)
        order = np.argsort(-counts)
        return centers[order[0]], centers[order[1]]

    def _color_class_map(self, img, color_a, color_b, thr=30):
        """Mapa +1 (cor A) / -1 (cor B) / 0 (peça, texto, fundo)."""
        g = img.astype(np.float32)
        dist_a = np.linalg.norm(g - color_a, axis=2)
        dist_b = np.linalg.norm(g - color_b, axis=2)
        m = np.zeros(img.shape[:2], np.float32)
        m[dist_a < thr] = 1.0
        m[dist_b < thr] = -1.0
        return m

    def _checker_kernel(self, s):
        """Kernel de checkerboard 2s x 2s, de média zero (ignora áreas uniformes)."""
        k = np.kron([[1, -1], [-1, 1]], np.ones((s, s), np.float32))
        return (k - k.mean()).astype(np.float32)

    def _fast_cell_score(self, gray, ox, oy, s):
        """
        Proxy RÁPIDO do score de alternância: recorta a região candidata e reduz a
        8x8 (cada pixel vira a média de uma casa), comparando as cores por paridade.
        Usado só na busca do ajuste fino (o score canônico, por cantos, é aplicado
        depois no resultado final). Retorna -1 se a grade sai da imagem.
        """
        x0, y0 = int(ox), int(oy)
        x1, y1 = int(round(ox + 8 * s)), int(round(oy + 8 * s))
        H, W = gray.shape
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H or x1 - x0 < 8 or y1 - y0 < 8:
            return -1.0
        cells = cv2.resize(gray[y0:y1, x0:x1], (8, 8),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        parity = np.indices((8, 8)).sum(0) % 2
        a, b = cells[parity == 0], cells[parity == 1]
        return abs(a.mean() - b.mean()) / (a.std() + b.std() + 1.0)

    def locate(self, img, work=220):
        """
        Localiza o tabuleiro numa cena composta e ajusta a grade — TUDO numa imagem
        reduzida (~`work` px) por desempenho; as linhas são escaladas de volta ao
        final. Dois passos:
          1. Grosseiro: filtro casado de checkerboard sobre o mapa de classe de cor
             -> tamanho de casa e centro aproximados (robusto a texto/banner).
          2. Fino: maximiza o proxy de alternância variando origem e tamanho de casa
             numa janela ao redor da estimativa.
        Retorna (h_lines, v_lines) em coordenadas da imagem original, ou None.
        """
        h0, w0 = img.shape[:2]
        f = max(1, round(max(h0, w0) / work))
        small = cv2.resize(img, (max(8, w0 // f), max(8, h0 // f)),
                           interpolation=cv2.INTER_AREA)
        gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        h, w = gray_s.shape

        # Passo 1 — localização grosseira via filtro casado
        color_a, color_b = self._two_square_colors(small)
        m = self._color_class_map(small, color_a, color_b)
        coarse = None
        for s in range(3, min(h, w) // 8 + 1):
            response = np.abs(fftconvolve(m, self._checker_kernel(s), mode="same"))
            integral = cv2.integral(response)
            win = 8 * s
            wy, wx = min(win, h), min(win, w)
            step_y, step_x = max(1, wy // 10), max(1, wx // 10)
            for y in range(0, h - wy + 1, step_y):
                for x in range(0, w - wx + 1, step_x):
                    total = (integral[y + wy, x + wx] - integral[y, x + wx]
                             - integral[y + wy, x] + integral[y, x])
                    density = total / (wy * wx)
                    if coarse is None or density > coarse[0]:
                        coarse = (density, s, x, y)
        if coarse is None:
            return None
        _, cell, cx, cy = coarse

        # Passo 2 — ajuste fino pelo proxy de alternância
        best = None
        margin = cell
        for s in np.arange(cell * 0.8, cell * 1.2 + 0.5, 0.5):
            for ox in range(max(0, cx - margin), cx + margin + 1):
                for oy in range(max(0, cy - margin), cy + margin + 1):
                    v = self._fast_cell_score(gray_s, ox, oy, s)
                    if v > 0 and (best is None or v > best[0]):
                        best = (v, ox, oy, s)
        if best is None:
            return None
        _, ox, oy, s = best

        h_lines = [min(max(int(round((oy + i * s) * f)), 0), h0) for i in range(9)]
        v_lines = [min(max(int(round((ox + i * s) * f)), 0), w0) for i in range(9)]
        return h_lines, v_lines
