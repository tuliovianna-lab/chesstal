"""
FastAPI Backend - Chess Scanner API
Fornece uma interface de rede local (API) para receber imagens e retornar o FEN correspondente.
"""

import os
import shutil
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Importa a função principal da nossa biblioteca chess_scanner
# Importa a função principal e o reconhecedor para instanciar globalmente na inicialização
from chess_scanner import scan_board_image
from chess_scanner.recognizer import PieceRecognizer
recognizer_instance = PieceRecognizer()

app = FastAPI(
    title="Chess Scanner API",
    description="API para reconhecimento de posições de diagramas de xadrez a partir de imagens.",
    version="1.0.0"
)

# Configura CORS para permitir chamadas do frontend em desenvolvimento (geralmente rodando em localhost:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite qualquer origem para facilitar testes locais
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Caminho para armazenar temporariamente os uploads locais
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMP_DIR = os.path.join(ROOT_DIR, "local", "output")

if not os.path.exists(TEMP_DIR):
    os.makedirs(TEMP_DIR)

@app.get("/api/status")
def get_status():
    """
    Retorna o status da API para fins de verificação.
    """
    return {
        "status": "online",
        "message": "Chess Scanner API está pronta para receber imagens."
    }

@app.post("/api/scan")
async def scan_board(
    file: UploadFile = File(...),
    active_color: str = Form("w"),
    castling: str = Form("-"),
    en_passant: str = Form("-")
):
    """
    Endpoint principal para fazer upload de um diagrama e retornar a string FEN correspondente.
    """
    # Validação da extensão do arquivo
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".png", ".jpg", ".jpeg", ".webp"]:
        raise HTTPException(status_code=400, detail="Formato de imagem inválido. Use PNG, JPG, JPEG ou WEBP.")
    
    # Gera um nome de arquivo temporário único
    temp_filename = f"scan_{uuid.uuid4().hex}{ext}"
    temp_filepath = os.path.join(TEMP_DIR, temp_filename)
    
    try:
        # Salva o arquivo temporariamente no disco
        with open(temp_filepath, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Executa o scanner da biblioteca usando a instância pré-carregada
        fen = scan_board_image(
            image_path=temp_filepath,
            active_color=active_color,
            castling=castling,
            en_passant=en_passant,
            recognizer=recognizer_instance
        )
        
        return {
            "success": True,
            "filename": file.filename,
            "fen": fen
        }
        
    except Exception as e:
        # Em caso de erro, retorna erro 500 com a mensagem detalhada
        raise HTTPException(status_code=500, detail=f"Erro ao processar imagem: {str(e)}")
        
    finally:
        # Garante a limpeza do arquivo temporário mesmo em caso de erro
        if os.path.exists(temp_filepath):
            try:
                os.remove(temp_filepath)
            except Exception:
                pass

# Serve os arquivos estáticos do frontend caso eles já tenham sido compilados
FRONTEND_DIST = os.path.join(ROOT_DIR, "frontend", "dist")
if os.path.exists(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
