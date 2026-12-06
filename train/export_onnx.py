"""
EXPORT ONNX
Converte o modelo treinado (Keras) para o formato ONNX usado pela biblioteca.

Por que existe:
- A biblioteca `chesstal` NÃO depende mais do TensorFlow para reconhecer peças:
  ela usa o `onnxruntime` (motor de inferência leve, ~16 MB).
- O TensorFlow só é necessário para TREINAR. Depois de rodar `train_cnn.py`,
  rode este script para gerar os arquivos que a biblioteca carrega.

Entradas (geradas pelo train_cnn.py):
- src/chesstal/models/modelo_cnn.keras
- src/chesstal/models/label_encoder_cnn.pkl  (só se ainda não houver o JSON)

Saídas:
- src/chesstal/models/modelo_cnn.onnx   -> o modelo convertido
- src/chesstal/models/classes_cnn.json  -> lista ordenada das classes (índice -> nome)

Uso (precisa dos extras de treino: `uv sync --extra train`):
    uv run python train/export_onnx.py
"""

import json
import os
import pickle
import sys

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "src", "chesstal", "models")
KERAS_PATH = os.path.join(MODELS_DIR, "modelo_cnn.keras")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder_cnn.pkl")
ONNX_PATH = os.path.join(MODELS_DIR, "modelo_cnn.onnx")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes_cnn.json")

IMG_SIZE = 64
INPUT_NAME = "input"  # nome fixo da entrada no grafo ONNX (o recognizer o lê sozinho)


def export_classes():
    """Grava a lista de classes em JSON (substitui o .pkl do scikit-learn)."""
    if not os.path.exists(ENCODER_PATH):
        if os.path.exists(CLASSES_PATH):
            print(f"Classes já em JSON: {CLASSES_PATH}")
            return
        sys.exit("Erro: não há label_encoder_cnn.pkl nem classes_cnn.json.")

    with open(ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    classes = [str(c) for c in label_encoder.classes_]

    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    print(f"Classes ({len(classes)}) gravadas em {CLASSES_PATH}")


def export_model():
    """Converte o .keras em .onnx com tamanho de lote (batch) livre."""
    import tensorflow as tf
    import keras
    import tf2onnx

    model = keras.models.load_model(KERAS_PATH)

    # Envolve o modelo numa função com training=False: assim as camadas de
    # data augmentation (que só sorteiam distorções durante o treino) viram
    # identidade e não entram no grafo exportado.
    spec = (tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 1), tf.float32, name=INPUT_NAME),)

    @tf.function(input_signature=spec)
    def inference(x):
        return model(x, training=False)

    tf2onnx.convert.from_function(
        inference, input_signature=spec, opset=17, output_path=ONNX_PATH
    )
    size_mb = os.path.getsize(ONNX_PATH) / 1e6
    print(f"Modelo ONNX gravado em {ONNX_PATH} ({size_mb:.1f} MB)")
    return model


def check_equivalence(model, n=256):
    """Confere, com entradas aleatórias, que Keras e ONNX dão o mesmo resultado."""
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = rng.random((n, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)

    keras_out = model.predict(x, verbose=0)
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {session.get_inputs()[0].name: x})[0]

    max_diff = float(np.max(np.abs(keras_out - onnx_out)))
    same_class = bool(np.all(keras_out.argmax(1) == onnx_out.argmax(1)))
    print(f"Diferença máxima de probabilidade: {max_diff:.2e} | mesma classe: {same_class}")
    if not same_class:
        sys.exit("Erro: o modelo ONNX diverge do Keras.")


def main():
    if not os.path.exists(KERAS_PATH):
        sys.exit(f"Erro: modelo não encontrado em {KERAS_PATH}. Rode train_cnn.py primeiro.")
    export_classes()
    model = export_model()
    check_equivalence(model)


if __name__ == "__main__":
    main()
