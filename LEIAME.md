# ChessTal - Reconhecedor de Diagramas de Xadrez

Biblioteca Python profissional de visão computacional e inteligência artificial (CNN) para detectar tabuleiros de xadrez a partir de imagens de diagramas e gerar o código FEN (Forsyth-Edwards Notation) correspondente.

> **Homenagem a Mikhail Tal (Michail Tal):** O nome da biblioteca homenageia o oitavo campeão mundial de xadrez, apelidado de *"O Mago de Riga"*. Tal era famoso por seu estilo de jogo tático, agressivo e repleto de sacrifícios intuitivos brilhantes que pareciam pura magia para os adversários. De forma semelhante, o objetivo da **ChessTal** é fazer a "mágica" de analisar visualmente uma imagem estática e traduzi-la instantaneamente em uma posição digital de xadrez viva.

Este projeto foi reestruturado de forma modular e profissional, separando o código da biblioteca instalável, as ferramentas locais de treinamento do modelo e um frontend de testes interativo em Light Mode.

---

## 🗂️ Estrutura do Projeto

Para facilitar a contribuição e o entendimento da comunidade, o projeto está dividido nas seguintes pastas:

```
chess-scanner/
├── .gitignore                  # Configurações de arquivos ocultados no repositório do GitHub
├── LICENSE                     # Licença MIT
├── README.md                   # Documentação principal internacional (Inglês)
├── LEIAME.md                   # Esta documentação em Português
├── pyproject.toml              # Especificação de empacotamento Python (pip install)
│
├── local/                      # Pasta privada para dados de desenvolvimento local (não sobe para o GitHub)
│   ├── input/                  # Coloque as imagens dos diagramas que deseja testar aqui
│   ├── output/                 # Saída temporária das casas individuais fatiadas
│   └── dataset/                # Imagens organizadas usadas para treinar o modelo
│
├── train/                      # Scripts para manutenção e retreinamento da inteligência artificial
│   ├── populate_dataset.py     # Captura diagramas de input/ e recorta para expansão do dataset
│   └── train_cnn.py            # Treina a rede neural e gera novos arquivos de pesos do modelo
│
├── src/                        # Código-fonte principal da aplicação
│   └── chesstal/               # A biblioteca Python instalável em si
│       ├── __init__.py         # Expõe a API simplificada (ex: scan_board_image)
│       ├── slicer.py           # Detecta o tabuleiro na imagem e fatias em 64 casas
│       ├── recognizer.py       # Identifica a peça em cada casa usando a rede neural CNN
│       ├── fen_generator.py    # Converte as peças detectadas para a notação textual FEN
│       ├── api.py              # Backend FastAPI para comunicação com o frontend web
│       └── models/             # Arquivos de pesos da IA distribuídos com o pacote
│           ├── modelo_cnn.keras
│           └── label_encoder_cnn.pkl
│
└── frontend/                   # Interface gráfica web de teste em TypeScript + Vite
    ├── index.html              # Estrutura visual da página (Light Mode premium)
    ├── package.json            # Bibliotecas JS (como chess.js e cm-chessboard)
    ├── vite.config.ts          # Configuração do Vite para desenvolvimento local
    └── src/
        ├── main.ts             # Lógica interativa: upload, chamada de API e renderização do tabuleiro
        └── style.css           # Estilização de alto padrão estética em Light Mode
```

---

## 🛠️ Como Instalar e Rodar

### Pré-requisitos
* Python 3.10 ou superior (Recomendado gerenciar via **`uv`**)
* Node.js v18 ou superior (para rodar o frontend de testes)

---

### Passo 1: Configurar a Biblioteca Python

1. Na raiz do projeto, crie um ambiente virtual (isolamento de pacotes do Python) utilizando o `uv`:
   ```bash
   uv venv
   ```
2. Ative o ambiente virtual criado:
   * **No Windows (PowerShell):**
     ```powershell
     .venv\Scripts\activate
     ```
   * **No Linux/Mac:**
     ```bash
     source .venv/bin/activate
     ```
3. Instale a biblioteca no modo de desenvolvimento/edição (`-e`) incluindo as dependências da API:
   ```bash
   uv pip install -e ".[api]"
   ```
   *(Este comando lerá as dependências do `pyproject.toml` e instalará o TensorFlow, OpenCV, FastAPI, etc., garantindo que qualquer alteração no código seja refletida na hora).*

---

### Passo 2: Executar o Servidor (Backend + Frontend)

* **No Windows (Mais fácil):**
  Basta dar um duplo clique no arquivo **`run_app.bat`** na raiz do projeto. Ele abrirá o terminal e iniciará o servidor automaticamente na porta 8000.
  
* **Pelo Terminal (Todas as plataformas):**
  Com o ambiente virtual ativado, inicie o servidor local:
  ```bash
  uv run uvicorn chesstal.api:app --reload
  ```

A aplicação estará rodando no endereço: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.
*(Se você preferir ver a documentação interativa dos endpoints da API, acesse `http://127.0.0.1:8000/docs`).*

---

### Passo 3: Configurar e Executar o Frontend de Teste

1. Em um novo terminal, entre na pasta `frontend/`:
   ```bash
   cd frontend
   ```
2. Instale as dependências JavaScript/TypeScript:
   ```bash
   npm install
   ```
3. Inicie o servidor de desenvolvimento do Vite:
   ```bash
   npm run dev
   ```
4. Abra o navegador no endereço exibido (geralmente `http://localhost:5173`).

---

## 🧠 Como Funciona a Inteligência Artificial

A ChessTal divide a conversão de imagem em FEN em três módulos especializados localizados em `src/chesstal/`:

1. **`slicer.py` (BoardSlicer):** Processa a imagem usando o OpenCV. Ele analisa as variações de intensidade de cor nas direções horizontal e vertical para detectar onde as cores alternam (a marca registrada do tabuleiro de xadrez) e recorta a imagem em 64 imagens menores (uma para cada casa).
2. **`recognizer.py` (PieceRecognizer):** Utiliza uma **CNN** (Rede Neural Convolucional - rede de aprendizado profundo focada em imagens) criada no TensorFlow. Cada uma das 64 casinhas é enviada à CNN, que retorna a probabilidade da casa conter uma das 12 peças do xadrez ou estar vazia (`empty`). A classe com maior probabilidade (calculada via função **Softmax**) é selecionada.
3. **`fen_generator.py` (FenGenerator):** Transforma a matriz de 64 peças em uma string estruturada FEN (ex: `rnbqkbnr/pppppppp/...`).

---

## 📈 Treinando a IA com seus próprios Diagramas

Se você encontrar diagramas em estilos que o modelo atual tem dificuldade em reconhecer, você pode expandir o dataset de treino:

1. Coloque os novos diagramas na pasta `local/input/`.
2. Execute o assistente de dataset:
   ```bash
   uv run train/populate_dataset.py
   ```
   * **Modo Automático (`w` ou `b`):** Use se as imagens forem diagramas na posição inicial (com brancas ou pretas na parte inferior). Ele recortará e moverá as peças para as pastas correspondentes da classe automaticamente.
   * **Modo Manual (`m`):** Recortará todas as casas e as salvará em `local/output/` para você classificá-las movendo manualmente para as pastas dentro de `local/dataset/`.
3. Após organizar as novas imagens em `local/dataset/`, re-treine a CNN:
   ```bash
   uv run train/train_cnn.py
   ```
   Este script lerá as novas imagens, atualizará a rede neural e substituirá os arquivos em `src/chesstal/models/` com os novos pesos otimizados.

---

## 📄 Licença

Este projeto é disponibilizado sob a licença **MIT**, permitindo o uso, modificação e distribuição comercial ou privada de forma gratuita. Consulte o arquivo `LICENSE` para mais informações.
