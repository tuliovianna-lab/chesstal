# ChessTal

An intelligent computer vision and machine learning (CNN) Python library that detects chess boards in images (screenshots, diagrams, social media posts, etc.) and extracts their current position as a standard FEN (Forsyth-Edwards Notation) string.

> **Homage to Mikhail Tal (Michail Tal):** The name of the library pays tribute to the eighth world chess champion, nicknamed *"The Magician from Riga"*. Tal was legendary for his aggressive, sharp tactical play and brilliant, intuitive sacrifices that seemed like pure magic to his opponents. Similarly, the goal of **ChessTal** is to perform the "magic" of analyzing static board images and instantly translating them into a living digital chess position.

Designed to be packageable, portable, and easily integrable, this repository separates the core production library from the training pipeline and includes a sleek, modern Light Mode web testing interface.

> 🤗 **The trained model is also on Hugging Face:** [tuliovianna/chess-diagram-to-fen](https://huggingface.co/tuliovianna/chess-diagram-to-fen) — the ONNX file, the class list and a detailed model card (architecture, training data, per-class accuracy).

---

## 🗂️ Project Structure

```
chesstal/
├── .gitignore                  # Git ignore rules for clean repository state
├── LICENSE                     # MIT License
├── README.md                   # International documentation (this file)
├── LEIAME.md                   # Brazilian Portuguese documentation
├── pyproject.toml              # Modern Python package configuration (PEP 517/621)
├── run_app.bat                 # Windows one-click launcher
│
├── local/                      # 100% private developer storage (ignored by Git)
│   ├── input/                  # Place your input board images here for local testing
│   ├── output/                 # Temporary directory for sliced tiles and debug overlays
│   └── dataset/                # Training dataset, pre-split into train/ and val/ (one folder per class)
│
├── train/                      # Training & dataset population tools
│   ├── populate_dataset.py     # Interactive tool to slice inputs and expand the dataset
│   ├── train_cnn.py            # Script to train the Keras CNN model on the dataset
│   ├── export_onnx.py          # Converts the trained Keras model to ONNX (run automatically by train_cnn.py)
│   └── validate_scan.py        # End-to-end sanity check: scans test boards and prints their FEN
│
├── src/                        # Main library source code
│   └── chesstal/               # The installable Python package
│       ├── __init__.py         # Entrypoint exposing high-level scan API
│       ├── board_finder.py     # Locates the board in composite scenes (social posts, screenshots)
│       ├── slicer.py           # Fits the 8x8 grid and slices the board into 64 square tiles
│       ├── recognizer.py       # CNN classifier for each square (13 classes), run with ONNX Runtime
│       ├── fen_generator.py    # Converts the classified board state into a FEN string
│       ├── api.py              # FastAPI server serving the endpoints & frontend app
│       └── models/             # Pre-trained model binaries shipped with the package
│           ├── modelo_cnn.onnx        # Model used by the library (ONNX Runtime)
│           ├── classes_cnn.json       # Class names, in the model's output order
│           ├── modelo_cnn.keras       # Training-side source model (not shipped in the package)
│           └── label_encoder_cnn.pkl  # Training-side class encoder (not shipped in the package)
│
└── frontend/                   # Interactive TypeScript + Vite web test client
    ├── index.html              # Main HTML structure (Light Mode)
    ├── package.json            # NPM dependencies (chess.js, cm-chessboard, etc.)
    ├── vite.config.ts          # Vite configuration with API proxy redirection
    └── src/
        ├── main.ts             # Reactive drag-and-drop, API queries, and board updates
        └── style.css           # Premium Light Mode styling
```

---

## 📦 Installation

The library is configured using a standard `pyproject.toml`. It is recommended to manage environments using the modern **`uv`** package manager.

### 1. Set Up the Python Virtual Environment
Clone the repository and create an isolated virtual environment:
```bash
uv venv
```
Activate it:
* **Windows (PowerShell):** `.venv\Scripts\activate`
* **Linux/macOS:** `source .venv/bin/activate`

### 2. Install the Package
Install in editable mode, including the API dependencies:
```bash
uv pip install -e ".[api]"
```
*(This installs ONNX Runtime, OpenCV, NumPy, SciPy, FastAPI, and Uvicorn. TensorFlow is **not** needed to use the library — only to retrain it; see below.)*

---

## 🚀 Running the Web Sandbox

We provide a built-in interactive web UI to upload images, configure game state (active turn, castling rights, en passant), and copy the generated FEN string rendered on a high-fidelity chess board.

### Option A: Windows Double-Click (Easiest)
Double-click **`run_app.bat`** in the project root. It verifies your environment, starts the FastAPI server, and hosts the web application on port 8000.

### Option B: From the Terminal
1. Start the FastAPI server:
   ```bash
   uv run uvicorn chesstal.api:app --reload
   ```
2. Open your browser at **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

*(Interactive API docs are available at `http://127.0.0.1:8000/docs`.)*

---

## ⚙️ Library Architecture

```mermaid
graph TD
    A[Input Image] --> B{Level 1: BoardSlicer\ncomb-fit by gradient}
    B --> CS{checker_score\nalternation metric}
    CS -->|score ≥ threshold| D[64 Square Tiles]
    CS -->|score too low| BF[Level 2: BoardFinder\ncheckerboard filter + FFT]
    BF --> D
    D --> E[PieceRecognizer\nCNN on ONNX Runtime]
    E --> F[Board Dictionary]
    F --> G[FenGenerator]
    G --> H[FEN String]
```

The pipeline operates through four modules:

### 1. BoardFinder (`src/chesstal/board_finder.py`)
Responsible for **locating the board** within a composite scene (e.g., a social media screenshot where the board is surrounded by banners, coordinates, or UI chrome). It uses a two-step approach:
- **Coarse localization:** identifies the two dominant square colors via k-means, builds a color-class map (+1 / -1 / 0), then correlates it with a checkerboard-shaped kernel (matched filter) via FFT to find the approximate cell size and board center.
- **Fine adjustment:** maximizes an alternation proxy score (fast resize to 8×8) to pin down the exact grid origin and cell size.

Everything runs on a downscaled (~220 px) image for speed. It also exposes the **`checker_score`** metric — the alternation quality of a candidate grid — which is the shared arbiter used by `BoardSlicer` to decide whether a detection is trustworthy.

### 2. BoardSlicer (`src/chesstal/slicer.py`)
Fits the 8×8 grid onto the image and cuts it into 64 square tiles. Uses a two-level strategy:
- **Level 1 (fast, ~0.01–0.05 s):** fits a comb of 9 equidistant lines to the color gradient profile, constraining the search to the image borders. Handles any cropped board image (with or without a border frame, any color).
- **Level 2 (fallback, <1.5 s):** triggered when `checker_score` is below a trust threshold. Delegates to `BoardFinder.locate()` to find the board in the scene. Only adopted if the canonical score improves — so Level 2 never regresses a case that Level 1 already solved.

### 3. PieceRecognizer (`src/chesstal/recognizer.py`)
Loads the pre-trained CNN in ONNX format and runs it with **ONNX Runtime** (a lightweight inference engine — no TensorFlow at runtime). The 64 tiles are resized to 64×64, converted to grayscale, normalized, and classified in a **single batched inference call** (not 64 separate calls), yielding probabilities for 13 classes (12 chess pieces + empty). The class with the highest Softmax probability is selected.

The shipped model was trained on a large **multi-style synthetic dataset** (dozens of board themes and piece sets, including hatched black-and-white print diagrams and low-resolution tiles), making it robust to rendering styles far beyond the colorful digital boards.

### 4. FenGenerator (`src/chesstal/fen_generator.py`)
Takes the dictionary of coordinates and piece codes (e.g., `{'e4': 'P', 'e5': 'p', ...}`) and outputs a complete FEN string encoding position, active color, castling rights, en passant, and move counters.

---

## 📈 Training Custom Datasets & Models

If you encounter diagram styles that the default model struggles with, you can train a new CNN.

### Dataset layout
The trainer expects the dataset **pre-split** into training and validation sets, with one folder per class:
```
local/dataset/
├── train/   ├── val/
│   ├── wp/  │   ├── wp/      Classes (lowercase): wp wn wb wr wq wk
│   ├── bk/  │   ├── bk/                          bp bn bb br bq bk
│   └── ...  │   └── ...                          empty
```

### 1. Populate the Dataset
Place new diagram images inside `local/input/`, then run:
```bash
uv run train/populate_dataset.py
```
* **Automatic mode (`a`):** Reads starting-position diagrams from `local/input/Fonte Dataset-white/` (white at the bottom) and `Fonte Dataset-black/` (black at the bottom). It detects the perspective from the folder, slices each board (upscaling small images first), and labels every square automatically into the class folders.
* **Manual mode (`m`):** Slices all squares into `local/output/` for you to classify by moving them into the class subfolders.

> The default shipped model was trained on a synthetic dataset produced by a companion generator that composites real board themes and piece sets — covering hatched print diagrams, low-resolution tiles, coordinates, and move-marking overlays.

### 2. Train the CNN Model
Training needs the extra `train` dependencies (TensorFlow, scikit-learn, tf2onnx):
```bash
uv sync --extra train
uv run train/train_cnn.py
```
Reads the pre-split `train/` and `val/` sets and trains a 3-block CNN (with BatchNormalization and a built-in data-augmentation pipeline applied to training only). Training runs up to 60 epochs with **EarlyStopping**, **ReduceLROnPlateau**, and **ModelCheckpoint**, then overwrites the model binaries in `src/chesstal/models/` and automatically runs `train/export_onnx.py`, which converts the Keras model to `modelo_cnn.onnx` and checks that both give the same predictions. Restart the server to load the new weights.

### 3. Validate End-to-End (optional)
```bash
uv run train/validate_scan.py
```
Scans the board images under `local/input/` and prints the resulting FEN and piece counts — a quick way to confirm there is no hallucination after retraining.

---

## 📄 License

This project is open-source software licensed under the **MIT License**. Feel free to use, modify, and distribute it for personal, commercial, or academic purposes.
