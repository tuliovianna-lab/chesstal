# ChessTal

An intelligent computer vision and machine learning (CNN) Python library that detects chess boards in images (screenshots, diagrams, etc.) and extracts their current position as a standard FEN (Forsyth-Edwards Notation) string.

> **Homage to Mikhail Tal (Michail Tal):** The name of the library pays tribute to the eighth world chess champion, nicknamed *"The Magician from Riga"*. Tal was legendary for his aggressive, sharp tactical play and brilliant, intuitive sacrifices that seemed like pure magic to his opponents. Similarly, the goal of **ChessTal** is to perform the "magic" of analyzing static board images and instantly translating them into a living digital chess position.

Designed to be packageable, portable, and easily integrable, this repository separates the core production library from the training pipeline and includes a sleek, modern Light Mode web testing interface.

---

## 🗂️ Project Structure

To make it easy for the developer community to contribute and integrate, the project is structured as follows:

```
chess-scanner/
├── .gitignore                  # Git ignore rules for clean repository state
├── LICENSE                     # MIT License
├── README.md                   # International documentation (this file)
├── LEIAME.md                   # Brazilian Portuguese documentation
├── pyproject.toml              # Modern Python package configuration (PEP 517/621)
│
├── local/                      # 100% private developer storage (ignored by Git)
│   ├── input/                  # Place your input board images here for local testing
│   ├── output/                 # Temporary directory for sliced board coordinates
│   └── dataset/                # Dataset folder containing classified piece samples
│
├── train/                      # Training & dataset population tools
│   ├── populate_dataset.py     # Interactive tool to slice inputs and expand the dataset
│   └── train_cnn.py            # Script to train the Keras CNN model on the dataset
│
├── src/                        # Main library source code
│   └── chesstal/               # The installable Python package
│       ├── __init__.py         # Entrypoint exposing high-level scan API
│       ├── slicer.py           # Computer vision logic to detect and slice the grid
│       ├── recognizer.py       # Keras CNN model classifier for board squares
│       ├── fen_generator.py    # Class to convert classified board states into FEN
│       ├── api.py              # FastAPI server serving the endpoints & frontend app
│       └── models/             # Pre-trained model binaries shipped with the package
│           ├── modelo_cnn.keras
│           └── label_encoder_cnn.pkl
│
└── frontend/                   # Interactive TypeScript + Vite web test client
    ├── index.html              # Main HTML structures (styled in high-quality Light Mode)
    ├── package.json            # NPM dependencies (chess.js, cm-chessboard, etc.)
    ├── vite.config.ts          # Vite configuration with API proxy redirection
    └── src/
        ├── main.ts             # Reactive drag-and-drop, API queries, and board updates
        └── style.css           # Premium Light Mode styling sheets
```

---

## 📦 Core Library Installation

The `chess-scanner` library is configured using a standard `pyproject.toml` file. It is recommended to manage environments using the modern **`uv`** package manager.

### 1. Setup the Python Virtual Environment
Clone the repository and create an isolated virtual environment:
```bash
uv venv
```
Activate the environment:
* **Windows (PowerShell):** `.venv\Scripts\activate`
* **Linux/macOS:** `source .venv/bin/activate`

### 2. Install the Package
Install the library in editable mode (`-e`), including the development API dependencies:
```bash
uv pip install -e ".[api]"
```
*(This automatically installs TensorFlow, OpenCV, NumPy, scikit-learn, SciPy, FastAPI, and Uvicorn inside your local virtual environment).*

---

## 🚀 Running the Web Sandbox Client

We provide a built-in interactive web UI to upload images, tweak game states (active turn, castling rights, etc.), and copy the generated FEN strings visually on a high-fidelity chess board.

### Option A: The Windows Double-Click (Easiest)
If you are on Windows, simply double-click the **`run_app.bat`** file in the root of the project. It will verify your environment, start the FastAPI server, and host the web application on port 8000.

### Option B: From the Command Line
1. Activate your virtual environment and start the FastAPI web server:
   ```bash
   uv run uvicorn chesstal.api:app --reload
   ```
2. Open your web browser and navigate to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

*(You can inspect the interactive OpenAPI endpoints documentation by visiting `http://127.0.0.1:8000/docs`).*

---

## ⚙️ Library Architecture

```mermaid
graph TD
    A[Input Image] --> B[BoardSlicer]
    B -->|Grayscale Gradient Alternation| C[64 Square Tiles]
    C --> D[PieceRecognizer]
    D -->|Keras CNN Model & LabelEncoder| E[Board Dictionary]
    E --> F[FenGenerator]
    F --> G[Generated FEN String]
```

### 1. Slicer (`src/chesstal/slicer.py`)
Processes the image using OpenCV. It computes color gradient changes vertically and horizontally, looking for color alternations (the signature checkerboard pattern). It identifies the grid edges and cuts the board mathematically into 64 square tiles.

### 2. Recognizer (`src/chesstal/recognizer.py`)
Loads the pre-trained Convolutional Neural Network (CNN) model in Keras format. It resizes each square tile to 64x64, converts it to grayscale, normalizes it, and feeds it to the CNN to output probabilities for 13 classes (12 chess pieces + 1 empty space).

### 3. FEN Generator (`src/chesstal/fen_generator.py`)
Takes the dictionary of coordinates and pieces (e.g., `{'e4': 'P', ...}`) and outputs a standard FEN string representing the position, turn, castling rights, and en-passant state.

---

## 📈 Training Custom Datasets & Models

If you encounter chess diagram styles that the default model struggles to recognize, you can easily train a new CNN model:

### 1. Populate the Dataset
1. Place new diagram screenshots/images inside the `local/input/` folder.
2. Run the interactive populating assistant:
   ```bash
   uv run train/populate_dataset.py
   ```
   * **Automatic Mode (`w` or `b`):** Best for diagram screenshots in their initial starting positions (white on bottom or black on bottom). The script maps coordinates to standard starting squares and automatically sorts pieces into class folders under `local/dataset/`.
   * **Manual Mode (`m`):** Simply slices all coordinates and dumps the raw images inside `local/output/[diagram]/`. You must manually review and move them to their corresponding category folders under `local/dataset/` (e.g. `w_R`, `b_p`, `empty`).

### 2. Train the CNN Model
1. Once your custom training data is sorted inside `local/dataset/`, run the training script:
   ```bash
   uv run train/train_cnn.py
   ```
2. The trainer will read the dataset, resize/normalize all samples, split them (80% train, 20% validation), train a 3-layer Convolutional Neural Network for 20 epochs, and automatically overwrite the model binaries inside `src/chesstal/models/`.
3. Restart your API server to load the new weights instantly!

---

## 📄 License

This project is open-source software licensed under the **MIT License**. Feel free to use, modify, and distribute it for personal, commercial, or academic purposes.
