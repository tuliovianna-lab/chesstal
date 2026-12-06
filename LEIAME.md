# ChessTal — Reconhecedor de Diagramas de Xadrez

Biblioteca Python profissional de visão computacional e inteligência artificial (CNN) para detectar tabuleiros de xadrez a partir de imagens — diagramas, prints de tela, posts de redes sociais — e gerar o código FEN (Forsyth-Edwards Notation) correspondente.

> **Homenagem a Mikhail Tal (Michail Tal):** O nome da biblioteca homenageia o oitavo campeão mundial de xadrez, apelidado de *"O Mago de Riga"*. Tal era famoso por seu estilo de jogo tático, agressivo e repleto de sacrifícios intuitivos brilhantes que pareciam pura magia para os adversários. De forma semelhante, o objetivo da **ChessTal** é fazer a "mágica" de analisar visualmente uma imagem estática e traduzi-la instantaneamente em uma posição digital de xadrez viva.

Este projeto é estruturado de forma modular e profissional, separando o código da biblioteca instalável, as ferramentas locais de treinamento do modelo e um frontend de testes interativo em Light Mode.

> 🤗 **O modelo treinado também está no Hugging Face** (a principal plataforma de modelos de IA abertos): [tuliovianna/chess-diagram-to-fen](https://huggingface.co/tuliovianna/chess-diagram-to-fen), com o arquivo ONNX, a lista de classes e um *model card* detalhado em inglês (arquitetura, dados de treino, acurácia por classe).

---

## 🗂️ Estrutura do Projeto

```
chesstal/
├── .gitignore                  # Configurações de arquivos ocultados no repositório do GitHub
├── LICENSE                     # Licença MIT
├── README.md                   # Documentação principal internacional (Inglês)
├── LEIAME.md                   # Esta documentação em Português
├── pyproject.toml              # Especificação de empacotamento Python (PEP 517/621)
├── run_app.bat                 # Atalho Windows para iniciar o servidor com um duplo clique
│
├── local/                      # Pasta 100% privada para dados de desenvolvimento local (não vai ao GitHub)
│   ├── input/                  # Coloque as imagens dos diagramas que deseja testar aqui
│   ├── output/                 # Saída temporária das casas fatiadas e imagens de debug
│   └── dataset/                # Dataset de treino, já dividido em train/ e val/ (uma pasta por classe)
│
├── train/                      # Scripts para manutenção e retreinamento da IA
│   ├── populate_dataset.py     # Captura diagramas de input/ e recorta para expansão do dataset
│   ├── train_cnn.py            # Treina a rede neural e salva os novos pesos do modelo
│   ├── export_onnx.py          # Converte o modelo Keras para ONNX (o train_cnn.py já o chama no fim)
│   └── validate_scan.py        # Teste ponta-a-ponta: escaneia tabuleiros e imprime o FEN
│
├── src/                        # Código-fonte principal da biblioteca
│   └── chesstal/               # O pacote Python instalável
│       ├── __init__.py         # Expõe a API simplificada (ex: scan_board_image)
│       ├── board_finder.py     # Localiza o tabuleiro em cenas compostas (prints, redes sociais)
│       ├── slicer.py           # Ajusta o grid 8x8 e fatia o tabuleiro em 64 casas
│       ├── recognizer.py       # Identifica a peça em cada casa com a CNN, rodando no ONNX Runtime
│       ├── fen_generator.py    # Converte as peças detectadas para a notação textual FEN
│       ├── api.py              # Backend FastAPI para comunicação com o frontend web
│       └── models/             # Arquivos de pesos da IA distribuídos com o pacote
│           ├── modelo_cnn.onnx        # Modelo usado pela biblioteca (ONNX Runtime)
│           ├── classes_cnn.json       # Nomes das classes, na ordem das saídas do modelo
│           ├── modelo_cnn.keras       # Modelo-fonte do treino (não vai no pacote instalado)
│           └── label_encoder_cnn.pkl  # Codificador de classes do treino (não vai no pacote)
│
└── frontend/                   # Interface gráfica web de teste em TypeScript + Vite
    ├── index.html              # Estrutura visual da página (Light Mode)
    ├── package.json            # Bibliotecas JS (chess.js, cm-chessboard, etc.)
    ├── vite.config.ts          # Configuração do Vite para desenvolvimento local
    └── src/
        ├── main.ts             # Lógica interativa: upload, chamada de API e renderização do tabuleiro
        └── style.css           # Estilização premium em Light Mode
```

---

## 🛠️ Como Instalar e Rodar

### Pré-requisitos
* Python 3.10 ou superior (recomendado gerenciar via **`uv`**)
* Node.js v18 ou superior (apenas para rodar o frontend em modo de desenvolvimento)

---

### Passo 1: Configurar a Biblioteca Python

1. Na raiz do projeto, crie um ambiente virtual (isolamento de pacotes do Python) com o `uv`:
   ```bash
   uv venv
   ```
2. Ative o ambiente virtual:
   * **No Windows (PowerShell):**
     ```powershell
     .venv\Scripts\activate
     ```
   * **No Linux/Mac:**
     ```bash
     source .venv/bin/activate
     ```
3. Instale a biblioteca em modo de edição (`-e`), incluindo as dependências da API:
   ```bash
   uv pip install -e ".[api]"
   ```
   *(Instala ONNX Runtime, OpenCV, NumPy, SciPy, FastAPI e Uvicorn. O TensorFlow **não** é necessário para usar a biblioteca — só para retreinar; veja mais abaixo.)*

---

### Passo 2: Executar o Servidor (Backend + Frontend Embutido)

* **No Windows (mais fácil):**
  Dê um duplo clique no arquivo **`run_app.bat`** na raiz do projeto. Ele verificará o ambiente e iniciará o servidor na porta 8000.

* **Pelo Terminal (todas as plataformas):**
  ```bash
  uv run uvicorn chesstal.api:app --reload
  ```

Acesse a aplicação em: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**
*(A documentação interativa dos endpoints da API está em `http://127.0.0.1:8000/docs`.)*

---

### Passo 3 (Opcional): Rodar o Frontend em Modo de Desenvolvimento

Para trabalhar no frontend com hot-reload (atualização automática ao editar o código):

1. Em um novo terminal, entre na pasta `frontend/`:
   ```bash
   cd frontend
   ```
2. Instale as dependências JavaScript:
   ```bash
   npm install
   ```
3. Inicie o servidor de desenvolvimento do Vite:
   ```bash
   npm run dev
   ```
4. Abra o navegador no endereço exibido (geralmente `http://localhost:5173`).

---

## 🧠 Como Funciona — Arquitetura em Módulos

```mermaid
graph TD
    A[Imagem de Entrada] --> B{Nível 1: BoardSlicer\najuste por gradiente}
    B --> CS{checker_score\nalternância de cores}
    CS -->|score ≥ limiar| D[64 Casas Recortadas]
    CS -->|score baixo| BF[Nível 2: BoardFinder\nfiltro casado + FFT]
    BF --> D
    D --> E[PieceRecognizer\nCNN no ONNX Runtime]
    E --> F[Dicionário de Peças]
    F --> G[FenGenerator]
    G --> H[String FEN]
```

A biblioteca é dividida em quatro módulos com responsabilidades bem definidas:

### 1. BoardFinder (`src/chesstal/board_finder.py`)
**"Onde está o tabuleiro?"** — Localiza o tabuleiro em cenas compostas (ex: um print de rede social onde o tabuleiro aparece cercado de banner, coordenadas ou texto). Usa uma abordagem em dois passos:
- **Localização grosseira:** identifica as duas cores dominantes das casas via k-means (algoritmo de agrupamento por cores), cria um mapa de classes de cor (+1 / -1 / 0) e correlaciona com um "kernel de checkerboard" (filtro casado) usando FFT (transformada rápida de Fourier) para achar o tamanho aproximado da casa e o centro do tabuleiro.
- **Ajuste fino:** maximiza um proxy de alternância (reduz a região candidata a 8×8 e compara as paridades) para fixar a origem e o tamanho exatos da grade.

Tudo roda numa imagem reduzida (~220 px) para ser rápido (< 1,5 s mesmo nos casos mais difíceis). Expõe também o **`checker_score`** — a métrica de qualidade de alternância de cores — usada como árbitro compartilhado pelo `BoardSlicer`.

### 2. BoardSlicer (`src/chesstal/slicer.py`)
**"Como dividir em 64 casas?"** — Ajusta o grid 8×8 e recorta as casas. Usa estratégia em dois níveis:
- **Nível 1 (rápido, ~0,01–0,05 s):** ajusta um "pente" de 9 linhas equidistantes ao perfil de gradiente de cor da imagem, restringindo a busca às bordas. Cobre qualquer tabuleiro recortado (com ou sem moldura, qualquer cor).
- **Nível 2 (fallback, < 1,5 s):** disparado quando o `checker_score` indica que o Nível 1 falhou. Delega ao `BoardFinder.locate()` para localizar o tabuleiro na cena. Só aceita o resultado se o score canônico melhorar — garantia anti-regressão.

### 3. PieceRecognizer (`src/chesstal/recognizer.py`)
Carrega a CNN no formato ONNX (formato padrão de modelos, que roda em qualquer linguagem) e a executa com o **ONNX Runtime** (motor de inferência leve — sem TensorFlow na hora de usar). As 64 casas são redimensionadas para 64×64, convertidas para escala de cinza, normalizadas e classificadas em **uma única chamada em lote** (não 64 chamadas separadas), devolvendo probabilidades para 13 classes (12 peças + casa vazia). A classe de maior probabilidade (calculada pela função **Softmax**) é a resposta.

O modelo distribuído foi treinado em um amplo **dataset sintético multiestilo** (dezenas de temas de tabuleiro e conjuntos de peças, incluindo diagramas impressos em preto-e-branco com casas hachuradas e tiles de baixa resolução), tornando-o robusto a estilos muito além dos tabuleiros digitais coloridos.

### 4. FenGenerator (`src/chesstal/fen_generator.py`)
Recebe o dicionário de coordenadas e peças (ex: `{'e4': 'P', 'e5': 'p', ...}`) e gera a string FEN completa, incluindo turno ativo, direitos de roque, en passant e contadores de lances.

---

## 📈 Treinando a IA com seus próprios Diagramas

Se você encontrar estilos de diagramas que o modelo atual não reconhece bem, pode retreinar a CNN.

### Organização do dataset
O treinador espera o dataset **já dividido** em treino e validação, com uma pasta por classe:
```
local/dataset/
├── train/   ├── val/
│   ├── wp/  │   ├── wp/      Classes (minúsculas): wp wn wb wr wq wk
│   ├── bk/  │   ├── bk/                           bp bn bb br bq bk
│   └── ...  │   └── ...                           empty
```

### 1. Capturar novas amostras
Coloque os novos diagramas em `local/input/` e execute:
```bash
uv run train/populate_dataset.py
```
* **Modo Automático (`a`):** Lê diagramas na posição inicial de `local/input/Fonte Dataset-white/` (brancas embaixo) e `Fonte Dataset-black/` (pretas embaixo). Detecta a perspectiva pela pasta, fatia cada tabuleiro (ampliando imagens pequenas antes) e rotula cada casa automaticamente nas pastas de classe.
* **Modo Manual (`m`):** Recorta todas as casas em `local/output/` para você classificar manualmente, movendo-as para as subpastas corretas.

> O modelo distribuído por padrão foi treinado em um dataset sintético gerado por uma ferramenta complementar que combina temas de tabuleiro e conjuntos de peças reais — cobrindo diagramas impressos hachurados, tiles de baixa resolução, coordenadas e marcações de lance.

### 2. Retreinar o modelo
O treino precisa das dependências extras `train` (TensorFlow, scikit-learn e tf2onnx):
```bash
uv sync --extra train
uv run train/train_cnn.py
```
Lê os conjuntos `train/` e `val/` já prontos e treina uma CNN de 3 blocos (com BatchNormalization e um pipeline de *data augmentation* aplicado só ao treino). O treino roda até 60 épocas com **EarlyStopping**, **ReduceLROnPlateau** e **ModelCheckpoint**, e então substitui os arquivos em `src/chesstal/models/` e roda sozinho o `train/export_onnx.py`, que converte o modelo Keras para `modelo_cnn.onnx` e confere que os dois dão as mesmas respostas. Reinicie o servidor para carregar os novos pesos.

### 3. Validar ponta-a-ponta (opcional)
```bash
uv run train/validate_scan.py
```
Escaneia as imagens de tabuleiro em `local/input/` e imprime o FEN e a contagem de peças — forma rápida de confirmar que não há alucinação após o retreino.

---

## 📄 Licença

Este projeto é disponibilizado sob a licença **MIT**, permitindo o uso, modificação e distribuição comercial ou privada de forma gratuita. Consulte o arquivo `LICENSE` para mais informações.
