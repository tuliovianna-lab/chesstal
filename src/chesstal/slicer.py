"""
SLICER v4.0 - Detecção por Alternância de Cores
Encontra o grid detectando onde as cores alternam (característica única do xadrez).
"""

import cv2
import numpy as np
import os
from scipy.signal import find_peaks

class BoardSlicer:
    """
    Slicer que detecta o grid pela alternância de cores do tabuleiro.
    """
    
    def __init__(self, output_dir=None, debug=False):
        self.output_dir = output_dir
        self.debug = debug

    def compute_color_gradient(self, img, axis):
        """
        Calcula onde há mudanças significativas de cor.
        axis=0: Detecta linhas HORIZONTAIS (varre verticalmente)
        axis=1: Detecta linhas VERTICAIS (varre horizontalmente)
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

    def find_grid_positions(self, profile, expected_count=9, min_distance=None):
        """
        Encontra as posições das linhas do grid nos picos do perfil de gradiente.
        """
        if min_distance is None:
            min_distance = len(profile) // 12  # Mínimo ~1/12 do tamanho entre picos
        
        # Encontra picos no perfil
        peaks, properties = find_peaks(profile, distance=min_distance, prominence=0.1)
        
        if len(peaks) < expected_count:
            # Tenta com parâmetros mais relaxados
            peaks, _ = find_peaks(profile, distance=min_distance//2, prominence=0.05)
        
        if len(peaks) < 2:
            return None
        
        # Ordena por posição
        peaks = sorted(peaks)
        
        # Se temos mais de 9 picos, tenta encontrar os 9 mais equidistantes
        if len(peaks) > expected_count:
            peaks = self.select_best_grid(peaks, expected_count)
        
        return peaks

    def select_best_grid(self, peaks, expected_count=9):
        """
        Seleciona o subconjunto de picos que forma o grid mais regular.
        """
        if len(peaks) <= expected_count:
            return peaks
        
        # Calcula o espaçamento médio esperado
        total_span = peaks[-1] - peaks[0]
        expected_gap = total_span / (expected_count - 1)
        
        # Encontra a sequência de 9 picos com espaçamento mais regular
        best_score = float('inf')
        best_subset = peaks[:expected_count]
        
        for start in range(len(peaks) - expected_count + 1):
            subset = peaks[start:start + expected_count]
            gaps = np.diff(subset)
            variance = np.var(gaps)
            
            if variance < best_score:
                best_score = variance
                best_subset = subset
        
        return best_subset

    def slice_board(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Não foi possível carregar: {image_path}")
        
        height, width = img.shape[:2]
        
        # 1. Calcular perfil de gradiente
        h_profile = self.compute_color_gradient(img, axis=0)
        v_profile = self.compute_color_gradient(img, axis=1)
        
        # 2. Encontrar posições das linhas do grid
        h_lines = self.find_grid_positions(h_profile, expected_count=9, min_distance=height//12)
        v_lines = self.find_grid_positions(v_profile, expected_count=9, min_distance=width//12)
        
        # 3. Determinar bordas do tabuleiro
        if h_lines is not None and len(h_lines) >= 2:
            y_start = int(h_lines[0])
            y_end = int(h_lines[-1])
        else:
            print("    [Aviso] Linhas horizontais não detectadas. Usando imagem completa.")
            y_start, y_end = 0, height
        
        if v_lines is not None and len(v_lines) >= 2:
            x_start = int(v_lines[0])
            x_end = int(v_lines[-1])
        else:
            print("    [Aviso] Linhas verticais não detectadas. Usando imagem completa.")
            x_start, x_end = 0, width
        
        # VALIDAÇÃO: Tabuleiros são quadrados. Se a proporção for muito diferente, falhou.
        detected_height = y_end - y_start
        detected_width = x_end - x_start
        
        if detected_height > 0 and detected_width > 0:
            aspect_ratio = detected_width / detected_height
            if aspect_ratio < 0.8 or aspect_ratio > 1.25:
                print(f"    [Aviso] Proporção inválida ({aspect_ratio:.2f}). Usando imagem completa.")
                y_start, y_end = 0, height
                x_start, x_end = 0, width
        
        # 4. Recortar o tabuleiro
        board_img = img[y_start:y_end, x_start:x_end]
        
        if self.debug and self.output_dir:
            if not os.path.exists(self.output_dir):
                os.makedirs(self.output_dir)
            cv2.imwrite(os.path.join(self.output_dir, "_board_cropped.png"), board_img)
        
        # 5. Dividir em 64 casas
        # Se temos exatamente 9 linhas, usamos elas para dividir precisamente
        # Senão, divide matematicamente
        
        h_board, w_board = board_img.shape[:2]
        
        tiles = []
        files = "abcdefgh"
        ranks = "87654321"
        
        if self.output_dir and not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        # SEMPRE divide matematicamente por 8
        # Isso é mais robusto que confiar nos picos intermediários
        tile_h = h_board / 8.0
        tile_w = w_board / 8.0
        
        h_positions = [int(i * tile_h) for i in range(9)]
        v_positions = [int(i * tile_w) for i in range(9)]
        
        for r, rank in enumerate(ranks):
            y1 = h_positions[r] if r < len(h_positions) else int(r * h_board / 8)
            y2 = h_positions[r+1] if r+1 < len(h_positions) else int((r+1) * h_board / 8)
            
            for f, file in enumerate(files):
                x1 = v_positions[f] if f < len(v_positions) else int(f * w_board / 8)
                x2 = v_positions[f+1] if f+1 < len(v_positions) else int((f+1) * w_board / 8)
                
                tile = board_img[y1:y2, x1:x2]
                
                tiles.append({
                    "id": f"{file}{rank}",
                    "image": tile
                })
                
                if self.output_dir:
                    cv2.imwrite(os.path.join(self.output_dir, f"{file}{rank}.png"), tile)
        
        return tiles
