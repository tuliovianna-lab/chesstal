"""
MÓDULO 3: Gerador de FEN (Forsyth-Edwards Notation)
Converte uma matriz de peças em uma string FEN padrão.
"""

class FenGenerator:
    """
    Converte o resultado da classificação em uma string FEN.
    """
    
    def generate(self, board_dict):
        """
        Gera a string FEN a partir de um dicionário de peças.
        
        Entrada: {"a8": "r", "b8": "n", ..., "h1": "R"}
        Saída: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        
        Nota: Esta função gera apenas a parte da posição do FEN.
        O FEN completo tem mais campos (turno, roque, en passant, etc),
        mas para reconhecimento de diagrama, só precisamos da posição.
        """
        fen_rows = []
        
        # Percorre as 8 fileiras (de cima para baixo: 8, 7, 6, ..., 1)
        for rank in "87654321":
            row_str = ""
            empty_count = 0
            
            # Percorre as 8 colunas (da esquerda para direita: a, b, c, ..., h)
            for file in "abcdefgh":
                coord = f"{file}{rank}"
                piece = board_dict.get(coord, "")
                
                if piece == "":
                    # Casa vazia: incrementa contador
                    empty_count += 1
                else:
                    # Peça encontrada: primeiro "descarrega" os vazios acumulados
                    if empty_count > 0:
                        row_str += str(empty_count)
                        empty_count = 0
                    row_str += piece
            
            # Ao final da fileira, descarrega vazios restantes
            if empty_count > 0:
                row_str += str(empty_count)
            
            fen_rows.append(row_str)
        
        # Junta as fileiras com "/"
        fen_position = "/".join(fen_rows)
        
        return fen_position

    def generate_full_fen(self, board_dict, active_color="w", castling="-", en_passant="-", halfmove="0", fullmove="1"):
        """
        Gera um FEN completo com todos os campos.
        Por padrão, assume turno das brancas e sem informações especiais.
        """
        position = self.generate(board_dict)
        return f"{position} {active_color} {castling} {en_passant} {halfmove} {fullmove}"
