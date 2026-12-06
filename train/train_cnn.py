"""
TREINADOR CNN — Reconhecimento de Peças de Xadrez (multiestilo)

Rede neural convolucional (CNN) em Keras 3 / TensorFlow que classifica casas
individuais de tabuleiro em 13 classes (12 peças + vazio), em escala de cinza.

Novidades desta versão:
- Lê o dataset JÁ DIVIDIDO em local/dataset/train/ e local/dataset/val/ (split
  determinístico feito pelo gerador sintético — não embaralhamos treino e validação).
- Pipeline de augmentation (aumento de dados) embutido como primeiras camadas do
  modelo. Essas camadas só agem durante o treino; na inferência (predict) elas viram
  passagem direta (no-op). Por isso o recognizer NÃO precisa de nenhuma mudança.
- Callbacks: EarlyStopping (parada antecipada), ReduceLROnPlateau (reduz a taxa de
  aprendizado em platô) e ModelCheckpoint (salva a melhor época).
- BatchNormalization entre blocos convolucionais (estabiliza e acelera o treino).
- Idioma moderno do Keras 3: `keras.Input(shape=...)` em vez de `input_shape=`.
- Ao final, chama `export_onnx.py`, que converte o modelo para ONNX (o formato que a
  biblioteca usa em produção, sem TensorFlow).

Requer os extras de treino: `uv sync --extra train`.
"""

import os
import cv2
import numpy as np
import pickle

import keras
from keras import layers
from sklearn.preprocessing import LabelEncoder

from export_onnx import main as export_onnx  # mesmo diretório (train/)

# === CONFIGURAÇÕES ===
ROOT_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR  = os.path.join(ROOT_DIR, "local", "dataset")
TRAIN_DIR    = os.path.join(DATASET_DIR, "train")
VAL_DIR      = os.path.join(DATASET_DIR, "val")
MODEL_PATH   = os.path.join(ROOT_DIR, "src", "chesstal", "models", "modelo_cnn.keras")
ENCODER_PATH = os.path.join(ROOT_DIR, "src", "chesstal", "models", "label_encoder_cnn.pkl")

IMG_SIZE   = 64    # lado do tile em pixels (a CNN opera em 64x64 grayscale)
BATCH_SIZE = 32
EPOCHS     = 60    # teto; a parada antecipada normalmente encerra bem antes
SEED       = 42

keras.utils.set_random_seed(SEED)


# ------------------------------------------------------------------ #
# Carregamento do dataset (respeitando o split pronto)               #
# ------------------------------------------------------------------ #

def load_split(split_dir, split_name):
    """
    Carrega todas as imagens de um diretório de split (train/ ou val/) em arrays
    numpy. Espera a estrutura <split_dir>/<classe>/<imagem>.png.

    Retorna: (X, y) onde X tem shape [N, 64, 64, 1] normalizado em 0–1 e y é um
    array de nomes de classe (strings).
    """
    X, y = [], []
    print(f"\nCarregando '{split_name}' de {split_dir} ...")

    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Diretório não encontrado: {split_dir}")

    for class_name in sorted(os.listdir(split_dir)):
        class_path = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        count = 0
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img.astype("float32") / 255.0)
            y.append(class_name)
            count += 1

        print(f"  {class_name:6s}: {count} imagens")

    X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y = np.array(y)
    print(f"  -> {len(X)} imagens no split '{split_name}'")
    return X, y


# ------------------------------------------------------------------ #
# Pipeline de augmentation                                            #
# ------------------------------------------------------------------ #

def build_augmentation():
    """
    Monta as camadas de aumento de dados (data augmentation). Só atuam no treino;
    no predict são neutras. Todas as transformações aqui são SEGURAS — não mudam a
    classe da peça nem sua cor:

    - RandomTranslation/RandomZoom: simulam recorte imperfeito do slicer (a casa pode
      vir ligeiramente deslocada ou com sobra de borda na produção).
    - RandomBrightness/RandomContrast: cobrem variações de iluminação e contraste
      entre temas e capturas de tela.
    - GaussianNoise: simula ruído de compressão (JPEG) e de digitalização.

    NÃO incluímos inversão de cores (trocaria peça branca↔preta) nem flip vertical
    (peça de cabeça para baixo) — mudariam o rótulo.

    Hachura e baixa resolução NÃO precisam de augmentation: já estão nativamente no
    dataset (tabuleiro 'newspaper' e simulação de baixa-res do gerador sintético).
    """
    return keras.Sequential(
        [
            layers.RandomTranslation(0.06, 0.06, fill_mode="reflect"),
            layers.RandomZoom(0.08, fill_mode="reflect"),
            layers.RandomBrightness(0.15, value_range=(0.0, 1.0)),
            layers.RandomContrast(0.15),
            layers.GaussianNoise(0.02),
        ],
        name="data_augmentation",
    )


# ------------------------------------------------------------------ #
# Arquitetura da CNN                                                  #
# ------------------------------------------------------------------ #

def create_cnn_model(num_classes):
    """
    CNN de 3 blocos convolucionais com BatchNormalization, augmentation embutida e
    cabeça densa com dropout. Mantém a base simples e legível.
    """
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    # Augmentation como primeiras camadas (inativa na inferência)
    x = build_augmentation()(inputs)

    # Bloco 1
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 2
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 3
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Cabeça densa
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="chesstal_cnn")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # rótulos como inteiros (sem one-hot)
        metrics=["accuracy"],
    )
    return model


# ------------------------------------------------------------------ #
# Treino                                                              #
# ------------------------------------------------------------------ #

def train():
    # 1. Carregar os dois splits já prontos
    X_train, y_train = load_split(TRAIN_DIR, "train")
    X_val,   y_val   = load_split(VAL_DIR,   "val")

    if len(X_train) == 0 or len(X_val) == 0:
        print("Erro: dataset de treino ou validação vazio.")
        return

    # 2. Codificar rótulos (ajustado no treino; classes idênticas no val)
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train)
    y_train_enc = label_encoder.transform(y_train)
    y_val_enc   = label_encoder.transform(y_val)
    num_classes = len(label_encoder.classes_)

    print(f"\nClasses ({num_classes}): {list(label_encoder.classes_)}")

    # 3. Construir o modelo
    print("\n" + "=" * 55)
    print("CRIANDO MODELO CNN")
    print("=" * 55)
    model = create_cnn_model(num_classes)
    model.summary()

    # 4. Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    # 5. Treinar
    print("\n" + "=" * 55)
    print("INICIANDO TREINAMENTO")
    print("=" * 55)
    model.fit(
        X_train, y_train_enc,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val_enc),
        callbacks=callbacks,
        verbose=1,
    )

    # 6. Avaliação final (melhores pesos já restaurados pelo EarlyStopping)
    print("\n" + "=" * 55)
    print("AVALIAÇÃO FINAL (conjunto de validação)")
    print("=" * 55)
    loss, accuracy = model.evaluate(X_val, y_val_enc, verbose=0)
    print(f"Acurácia na validação: {accuracy * 100:.2f}%  (loss {loss:.4f})")

    # 7. Salvar (ModelCheckpoint já salvou a melhor época; regravamos por garantia)
    model.save(MODEL_PATH)
    print(f"\nModelo salvo em : {MODEL_PATH}")

    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(label_encoder, f)
    print(f"Encoder salvo em: {ENCODER_PATH}")

    # 8. Converter para ONNX: é esse arquivo (e não o .keras) que a biblioteca carrega
    print("\nExportando para ONNX...")
    export_onnx()


if __name__ == "__main__":
    train()
