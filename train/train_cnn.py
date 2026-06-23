"""
TREINADOR CNN - Reconhecimento de Peças de Xadrez
Usa Keras/TensorFlow para criar uma rede neural convolucional.
"""

import os
import cv2
import numpy as np
import pickle

# TensorFlow/Keras imports
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# === CONFIGURAÇÕES ===
# Caminhos definidos de forma relativa à raiz do projeto
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT_DIR, "local", "dataset")
MODEL_PATH = os.path.join(ROOT_DIR, "src", "chess_scanner", "models", "modelo_cnn.keras")
ENCODER_PATH = os.path.join(ROOT_DIR, "src", "chess_scanner", "models", "label_encoder_cnn.pkl")

IMG_SIZE = 64  # CNN se beneficia de imagens maiores que SVM

def load_dataset():
    """
    Carrega todas as imagens do dataset e retorna arrays numpy.
    """
    X = []
    y = []
    
    print("Carregando dataset...")
    
    for class_name in os.listdir(DATASET_DIR):
        class_path = os.path.join(DATASET_DIR, class_name)
        
        if not os.path.isdir(class_path):
            continue
        
        count = 0
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            
            # Carrega em escala de cinza
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                continue
            
            # Redimensiona
            img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            
            # Normaliza para 0-1 (importante para redes neurais)
            img_normalized = img_resized.astype('float32') / 255.0
            
            X.append(img_normalized)
            y.append(class_name)
            count += 1
        
        print(f"  {class_name}: {count} imagens")
    
    # Converte para numpy arrays
    X = np.array(X)
    y = np.array(y)
    
    # Adiciona dimensão de canal (CNN espera shape [batch, height, width, channels])
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    
    print(f"\nDataset carregado: {len(X)} imagens, {len(set(y))} classes")
    return X, y

def create_cnn_model(num_classes):
    """
    Cria uma CNN simples mas eficaz para classificação de peças.
    Arquitetura: Conv2D -> MaxPool -> Conv2D -> MaxPool -> Flatten -> Dense -> Output
    """
    model = models.Sequential([
        # Primeira camada convolucional
        # 32 filtros de 3x3, ativação ReLU
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.MaxPooling2D((2, 2)),
        
        # Segunda camada convolucional
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Terceira camada convolucional
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Achatar para camadas densas
        layers.Flatten(),
        
        # Camada densa (fully connected)
        layers.Dense(128, activation='relu'),
        
        # Dropout para evitar overfitting
        layers.Dropout(0.5),
        
        # Camada de saída (softmax para classificação multiclasse)
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compilar o modelo
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train():
    # 1. Carregar dados
    X, y = load_dataset()
    
    if len(X) == 0:
        print("Erro: Nenhuma imagem encontrada!")
        return
    
    # 2. Codificar labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    num_classes = len(label_encoder.classes_)
    
    print(f"\nClasses: {list(label_encoder.classes_)}")
    
    # Converter para one-hot encoding (necessário para softmax)
    y_categorical = to_categorical(y_encoded, num_classes)
    
    # 3. Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42
    )
    
    print(f"Treino: {len(X_train)} | Teste: {len(X_test)}")
    
    # 4. Criar e treinar o modelo
    print("\n" + "="*50)
    print("CRIANDO MODELO CNN")
    print("="*50)
    
    model = create_cnn_model(num_classes)
    model.summary()
    
    print("\n" + "="*50)
    print("INICIANDO TREINAMENTO")
    print("="*50)
    
    # Treinar por 20 épocas (suficiente para dataset pequeno)
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # 5. Avaliar
    print("\n" + "="*50)
    print("AVALIAÇÃO FINAL")
    print("="*50)
    
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Acurácia no Teste: {accuracy * 100:.2f}%")
    
    # 6. Salvar modelo e encoder
    model.save(MODEL_PATH)
    print(f"\nModelo salvo em: {MODEL_PATH}")
    
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"Encoder salvo em: {ENCODER_PATH}")

if __name__ == "__main__":
    train()
