"""
MÓDULO: Reconhecedor de Peças (CNN)
Carrega o modelo treinado e classifica imagens de casas individuais.

O modelo roda no ONNX Runtime (motor de inferência leve). O TensorFlow só é
necessário para treinar; depois do treino, `train/export_onnx.py` converte o
modelo Keras para o arquivo .onnx carregado aqui.
"""

import json
import os

import cv2
import numpy as np
import onnxruntime as ort

# === CONFIGURAÇÕES ===
# Carrega os modelos a partir do subdiretório 'models' dentro do próprio pacote da biblioteca
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "modelo_cnn.onnx")
CLASSES_PATH = os.path.join(BASE_DIR, "models", "classes_cnn.json")
IMG_SIZE = 64

class PieceRecognizer:
    """
    Carrega o modelo CNN treinado e classifica imagens de casas de xadrez.
    """
    
    def __init__(self):
        # Mapeamento de pasta (nome da classe) para código FEN.
        # Convenção do dataset sintético: wp/wn/wb/wr/wq/wk (brancas) e
        # bp/bn/bb/br/bq/bk (pretas), tudo minúsculo, sem underscore.
        self.folder_to_fen = {
            "wp": "P", "wn": "N", "wb": "B", "wr": "R", "wq": "Q", "wk": "K",
            "bp": "p", "bn": "n", "bb": "b", "br": "r", "bq": "q", "bk": "k",
            "empty": ""
        }
        
        # Carrega o modelo CNN (formato ONNX)
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Modelo não encontrado. Rode train_cnn.py e depois train/export_onnx.py."
            )
        
        self.session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        
        # Lista de classes na ordem das saídas do modelo (índice -> nome da pasta)
        with open(CLASSES_PATH, encoding="utf-8") as f:
            self.classes = json.load(f)
        
        print(f"Reconhecedor CNN carregado. Classes: {self.classes}")

    def _predict(self, batch):
        """Roda o modelo num lote [N, 64, 64, 1] e devolve o nome da classe de cada item."""
        probabilities = self.session.run(None, {self.input_name: batch})[0]
        return [self.classes[i] for i in np.argmax(probabilities, axis=1)]

    def preprocess(self, img):
        """
        Pré-processa a imagem para o formato esperado pelo modelo CNN.
        """
        # Converte para escala de cinza se necessário
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # Redimensiona para 64x64 escolhendo o interpolador certo:
        # - ao REDUZIR (tile > 64), INTER_AREA evita serrilhado (melhor para downscale);
        # - ao AMPLIAR (tile < 64), INTER_LANCZOS4 preserva bordas/contornos (mesma
        #   qualidade usada no treino) — evita borrão que confunde a cor da peça.
        h, w = gray.shape[:2]
        if h >= IMG_SIZE and w >= IMG_SIZE:
            interp = cv2.INTER_AREA
        else:
            interp = cv2.INTER_LANCZOS4
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=interp)

        # Normaliza e adiciona dimensões [1, height, width, 1]
        normalized = resized.astype('float32') / 255.0
        return normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    def classify(self, img):
        """
        Classifica uma imagem de casa de xadrez.
        Retorna: String FEN da peça ('P', 'n', 'K', '' para vazio, etc).
        """
        features = self.preprocess(img)
        
        folder_name = self._predict(features)[0]
        fen_code = self.folder_to_fen.get(folder_name, "")
        
        return fen_code

    def classify_board(self, squares):
        """
        Classifica todas as 64 casas de um tabuleiro de uma só vez.

        Em vez de chamar o modelo 64 vezes (uma por casa), empilha todas as casas
        num único lote (batch) e faz UMA chamada a o modelo. Isso é muito mais
        rápido, pois aproveita a paralelização interna do motor de inferência — elimina o
        gargalo de ~4s por scan. O resultado é idêntico ao do loop anterior.
        """
        if not squares:
            return {}

        # Pré-processa cada casa ([1, 64, 64, 1]) e empilha num lote [N, 64, 64, 1]
        batch = np.concatenate(
            [self.preprocess(square["image"]) for square in squares], axis=0
        )

        # Uma única inferência para todas as casas
        folder_names = self._predict(batch)

        # Monta o dicionário {coord: código FEN}
        result = {}
        for square, folder_name in zip(squares, folder_names):
            result[square["id"]] = self.folder_to_fen.get(folder_name, "")

        return result
