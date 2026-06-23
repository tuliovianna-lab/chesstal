"""
ChessTal - Biblioteca Python para Reconhecimento de Tabuleiros de Xadrez a partir de imagens
Disponibilizado sob licença MIT.
Homenagem ao campeão mundial Mikhail Tal.
"""

from .slicer import BoardSlicer
from .board_finder import BoardFinder
from .recognizer import PieceRecognizer
from .fen_generator import FenGenerator

__version__ = "0.1.0-alpha"
__all__ = ["BoardSlicer", "BoardFinder", "PieceRecognizer", "FenGenerator", "scan_board_image"]

def scan_board_image(
    image_path: str,
    active_color: str = "w",
    castling: str = "-",
    en_passant: str = "-",
    halfmove: str = "0",
    fullmove: str = "1",
    recognizer: PieceRecognizer = None
) -> str:
    """
    Função utilitária de alto nível que recebe o caminho de uma imagem de tabuleiro de xadrez,
    processa o fatiamento, reconhece as peças usando a CNN e retorna o FEN completo.

    Parâmetros:
      - image_path: Caminho do arquivo de imagem (PNG, JPG, etc.).
      - active_color: De quem é a vez de jogar ('w' para brancas, 'b' para pretas).
      - castling: Direitos de roque ('KQkq', 'Kq', etc., ou '-' para nenhum).
      - en_passant: Casa en passant (ex: 'e3', ou '-' para nenhuma).
      - halfmove: Quantidade de meio-lances desde a última captura ou avanço de peão (padrão '0').
      - fullmove: Número total de lances do jogo (padrão '1').
      - recognizer: Instância pré-carregada de PieceRecognizer (opcional, para otimizar velocidade).

    Retorna:
      String com a notação FEN completa.
    """
    import os
    # Define o diretório de depuração para salvar as casas recortadas
    package_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(os.path.dirname(package_dir))
    debug_dir = os.path.join(root_dir, "local", "output")

    slicer = BoardSlicer(output_dir=debug_dir, debug=True)
    
    if recognizer is None:
        recognizer = PieceRecognizer()
        
    fen_gen = FenGenerator()

    # 1. Fatiar o tabuleiro em 64 casas (salva debug em local/output)
    squares = slicer.slice_board(image_path)

    # 2. Reconhecer as peças nas casas usando o classificador CNN
    board_dict = recognizer.classify_board(squares)

    # 3. Gerar a notação FEN completa
    full_fen = fen_gen.generate_full_fen(
        board_dict,
        active_color=active_color,
        castling=castling,
        en_passant=en_passant,
        halfmove=halfmove,
        fullmove=fullmove
    )

    return full_fen
