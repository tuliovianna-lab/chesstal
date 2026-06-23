# ChessTal

An intelligent computer vision and machine learning (CNN) Python library that detects chess boards in images (screenshots, diagrams, social media posts, etc.) and extracts their current position as a standard FEN (Forsyth-Edwards Notation) string.

> **Homage to Mikhail Tal (Michail Tal):** The name of the library pays tribute to the eighth world chess champion, nicknamed *"The Magician from Riga"*. Tal was legendary for his aggressive, sharp tactical play and brilliant, intuitive sacrifices that seemed like pure magic to his opponents. Similarly, the goal of **ChessTal** is to perform the "magic" of analyzing static board images and instantly translating them into a living digital chess position.

Designed to be packageable, portable, and easily integrable, this repository separates the core production library from the training pipeline and includes a sleek, modern Light Mode web testing interface.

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
│   └── dataset/                # Dataset folder containing classified piece samples
│
├── train/                      # Training & dataset population tools
│   ├── populate_dataset.py     # Interactive tool to slice inputs and expand the dataset
│   └── train_cnn.py            # Script to train the Keras CNN model on the dataset
│
├── src/                        # Main library source code
│   └── chesstal/               # The installable Python package
│       ├── __init__.py         # Entrypoint exposing high-level scan API
│       ├── board_finder.py     # Locates the board in composite scenes (social posts, screenshots)
│       ├── slicer.py           # Fits the 8x8 grid and slices the board into 64 square tiles
│       ├── recognizer.py       # Keras CNN classifier for each square (13 classes)
│       ├── fen_generator.py    # Converts the classified board state into a FEN string
│       ├── api.py              # FastAPI server serving the endpoints & frontend app
│       └── models/             # Pre-trained model binaries shipped with the package
│           ├── modelo_cnn.keras
│           └── label_encoder_cnn.pkl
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
*(This automatically installs TensorFlow, OpenCV, NumPy, scikit-learn, SciPy, FastAPI, and Uvicorn.)*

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
    D --> E[PieceRecognizer\nKeras CNN]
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
Loads the pre-trained Keras CNN. Each of the 64 tiles is resized to 64×64, converted to grayscale, normalized, and fed to the model, which outputs probabilities for 13 classes (12 chess pieces + empty). The class with the highest Softmax probability is selected.

### 4. FenGenerator (`src/chesstal/fen_generator.py`)
Takes the dictionary of coordinates and piece codes (e.g., `{'e4': 'P', 'e5': 'p', ...}`) and outputs a complete FEN string encoding position, active color, castling rights, en passant, and move counters.

---

## 📈 Training Custom Datasets & Models

If you encounter diagram styles that the default model struggles with, you can train a new CNN:

### 1. Populate the Dataset
Place new diagram images inside `local/input/`, then run:
```bash
uv run train/populate_dataset.py
```
* **Automatic mode (`w` or `b`):** For diagrams in the standard starting position (white or black on bottom). Slices and sorts pieces into class folders under `local/dataset/` automatically.
* **Manual mode (`m`):** Slices all squares into `local/output/` for you to classify by moving them into the class subfolders under `local/dataset/` (e.g. `w_R`, `b_p`, `empty`).

### 2. Train the CNN Model
```bash
uv run train/train_cnn.py
```
Reads the dataset, trains a 3-layer CNN for 20 epochs (80/20 split), and overwrites the model binaries in `src/chesstal/models/`. Restart the server to load the new weights.

---

## 📄 License

This project is open-source software licensed under the **MIT License**. Feel free to use, modify, and distribute it for personal, commercial, or academic purposes.
