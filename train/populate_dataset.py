"""
POPULATE DATASET v2.1
Fatia os diagramas do INPUT e organiza no DATASET_TREINO.
Suporta modo automático (posição inicial) ou manual (classificação pelo usuário).
"""

import os
import sys
import glob
import cv2

# Adiciona a pasta src ao path para carregar o pacote local da biblioteca
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
from chess_scanner.slicer import BoardSlicer

# Caminhos locais relativos à raiz do projeto
INPUT_DIR = os.path.join(ROOT_DIR, "local", "input")
DATASET_DIR = os.path.join(ROOT_DIR, "local", "dataset")
OUTPUT_DIR = os.path.join(ROOT_DIR, "local", "output")  # Para modo manual

# --- MAPA 1: PERSPECTIVA DAS BRANCAS (Normal) ---
map_white_perspective = {
    "a1": "w_R", "h1": "w_R", "b1": "w_N", "g1": "w_N", "c1": "w_B", "f1": "w_B", "d1": "w_Q", "e1": "w_K",
    "a2": "w_P", "b2": "w_P", "c2": "w_P", "d2": "w_P", "e2": "w_P", "f2": "w_P", "g2": "w_P", "h2": "w_P",
    "a7": "b_p", "b7": "b_p", "c7": "b_p", "d7": "b_p", "e7": "b_p", "f7": "b_p", "g7": "b_p", "h7": "b_p",
    "a8": "b_r", "h8": "b_r", "b8": "b_n", "g8": "b_n", "c8": "b_b", "f8": "b_b", "d8": "b_q", "e8": "b_k",
}

# --- MAPA 2: PERSPECTIVA DAS PRETAS (Invertido) ---
map_black_perspective = {
    "a1": "b_r", "h1": "b_r", "b1": "b_n", "g1": "b_n", "c1": "b_b", "f1": "b_b", "d1": "b_k", "e1": "b_q",
    "a2": "b_p", "b2": "b_p", "c2": "b_p", "d2": "b_p", "e2": "b_p", "f2": "b_p", "g2": "b_p", "h2": "b_p",
    "a7": "w_P", "b7": "w_P", "c7": "w_P", "d7": "w_P", "e7": "w_P", "f7": "w_P", "g7": "w_P", "h7": "w_P",
    "a8": "w_R", "h8": "w_R", "b8": "w_N", "g8": "w_N", "c8": "w_B", "f8": "w_B", "d8": "w_K", "e8": "w_Q",
}

def is_dark_square(coord):
    files = "abcdefgh"
    f = files.index(coord[0])
    r = int(coord[1]) - 1
    return (f + r) % 2 == 0

def populate_auto(current_map, images, slicer):
    """Modo automático: organiza peças baseado na posição inicial."""
    count_saved = 0
    diagrams_ok = 0
    
    for img_path in images:
        diagram_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"  Processando: {diagram_name}...", end=" ")
        
        try:
            squares = slicer.slice_board(img_path)
            
            samples_taken = {
                "w_P": {"dark": 0, "light": 0},
                "b_p": {"dark": 0, "light": 0},
                "empty": {"dark": 0, "light": 0}
            }
            
            for sq in squares:
                coord = sq["id"]
                img = sq["image"]
                target_fol = current_map.get(coord, "empty")
                
                should_save = True
                
                if target_fol in ["w_P", "b_p", "empty"]:
                    sq_color = "dark" if is_dark_square(coord) else "light"
                    if samples_taken[target_fol][sq_color] >= 1:
                        should_save = False
                    else:
                        samples_taken[target_fol][sq_color] += 1
                
                if should_save:
                    dst_folder = os.path.join(DATASET_DIR, target_fol)
                    if not os.path.exists(dst_folder):
                        os.makedirs(dst_folder)
                    
                    filename = f"{diagram_name}_{coord}.png"
                    dst_path = os.path.join(dst_folder, filename)
                    cv2.imwrite(dst_path, img)
                    count_saved += 1
            
            print("OK")
            diagrams_ok += 1
            
        except Exception as e:
            print(f"ERRO: {e}")
    
    return diagrams_ok, count_saved

def populate_manual(images, slicer):
    """Modo manual: salva todas as casas em pastas separadas para classificação manual."""
    count_saved = 0
    diagrams_ok = 0
    
    for img_path in images:
        diagram_name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"  Processando: {diagram_name}...", end=" ")
        
        try:
            squares = slicer.slice_board(img_path)
            
            # Cria pasta específica para este diagrama
            diagram_folder = os.path.join(OUTPUT_DIR, diagram_name)
            if not os.path.exists(diagram_folder):
                os.makedirs(diagram_folder)
            
            for sq in squares:
                coord = sq["id"]
                img = sq["image"]
                
                filename = f"{coord}.png"
                dst_path = os.path.join(diagram_folder, filename)
                cv2.imwrite(dst_path, img)
                count_saved += 1
            
            print("OK")
            diagrams_ok += 1
            
        except Exception as e:
            print(f"ERRO: {e}")
    
    return diagrams_ok, count_saved

def populate():
    print("="*55)
    print("POPULATE DATASET v2.1 (Automático ou Manual)")
    print("="*55)
    print("\nQual modo de importação?")
    print(" [w] Automático - Brancas embaixo (posição inicial)")
    print(" [b] Automático - Pretas embaixo  (posição inicial)")
    print(" [m] Manual - Apenas cortar para classificação manual")
    
    choice = input("\nEscolha (w/b/m): ").strip().lower()
    
    # Inicializa o Slicer
    slicer = BoardSlicer(output_dir=None)
    
    # Lista todos os diagramas (PNG e JPG)
    images = glob.glob(os.path.join(INPUT_DIR, "*.png"))
    images += glob.glob(os.path.join(INPUT_DIR, "*.jpg"))
    images += glob.glob(os.path.join(INPUT_DIR, "*.jpeg"))
    print(f"\nEncontrados {len(images)} diagramas em input/")
    print("-" * 55)
    
    if choice == 'm':
        # MODO MANUAL
        diagrams_ok, count_saved = populate_manual(images, slicer)
        
        print("-" * 55)
        print(f"Concluído! (Modo MANUAL)")
        print(f"  Diagramas processados: {diagrams_ok}")
        print(f"  Imagens salvas: {count_saved}")
        print(f"  Local: {OUTPUT_DIR}")
        print(f"\n  Agora mova manualmente as imagens para as pastas:")
        print(f"    {DATASET_DIR}\\w_R, w_N, w_B, w_Q, w_K, w_P")
        print(f"    {DATASET_DIR}\\b_r, b_n, b_b, b_q, b_k, b_p")
        print(f"    {DATASET_DIR}\\empty")
    else:
        # MODO AUTOMÁTICO
        current_map = map_black_perspective if choice == 'b' else map_white_perspective
        perspective = "PRETAS" if choice == 'b' else "BRANCAS"
        
        if not os.path.exists(DATASET_DIR):
            os.makedirs(DATASET_DIR)
        
        diagrams_ok, count_saved = populate_auto(current_map, images, slicer)
        
        print("-" * 55)
        print(f"Concluído! (Modo AUTO - {perspective} embaixo)")
        print(f"  Diagramas processados: {diagrams_ok}")
        print(f"  Imagens salvas no dataset: {count_saved}")
        print(f"  Local: {DATASET_DIR}")

if __name__ == "__main__":
    populate()
