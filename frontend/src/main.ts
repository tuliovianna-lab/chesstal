import { Chessboard } from 'cm-chessboard';
import 'cm-chessboard/assets/chessboard.css';
import './style.css';

// === ELEMENTOS DO DOM ===
const dropzone = document.getElementById('dropzone') as HTMLDivElement;
const fileInput = document.getElementById('file-input') as HTMLInputElement;
const previewContainer = document.getElementById('preview-container') as HTMLDivElement;
const imagePreview = document.getElementById('image-preview') as HTMLImageElement;
const btnRemoveImage = document.getElementById('btn-remove-image') as HTMLButtonElement;

const optionsCard = document.getElementById('options-card') as HTMLDivElement;
const radioActiveColor = document.getElementsByName('active_color') as NodeListOf<HTMLInputElement>;
const checkboxesCastling = document.getElementsByName('castling') as NodeListOf<HTMLInputElement>;
const inputEnPassant = document.getElementById('en-passant') as HTMLInputElement;
const btnScan = document.getElementById('btn-scan') as HTMLButtonElement;

const btnFlipBoard = document.getElementById('btn-flip-board') as HTMLButtonElement;
const loaderOverlay = document.getElementById('loader-overlay') as HTMLDivElement;
const fenStringInput = document.getElementById('fen-string') as HTMLInputElement;
const btnCopyFen = document.getElementById('btn-copy-fen') as HTMLButtonElement;
const toastMessage = document.getElementById('toast-message') as HTMLParagraphElement;

const errorContainer = document.getElementById('error-container') as HTMLDivElement;
const errorMessage = document.getElementById('error-message') as HTMLParagraphElement;

// === ESTADO GLOBAL ===
let selectedFile: File | null = null;
let board: Chessboard | null = null;

// === INICIALIZAÇÃO DO TABULEIRO ===
function initBoard() {
  board = new Chessboard(document.getElementById('board'), {
    position: '8/8/8/8/8/8/8/8 w - - 0 1', // Tabuleiro vazio padrão
    sprite: {
      url: '/assets/pieces/standard.svg' // SVGs copiados para a pasta public
    }
  });
}

// === CONTROLES DO DRAG & DROP ===

// Abre seletor de arquivos ao clicar na dropzone
dropzone.addEventListener('click', (e) => {
  if (e.target !== btnRemoveImage && !previewContainer.contains(e.target as Node)) {
    fileInput.click();
  }
});

// Manipula seleção de arquivos via explorador
fileInput.addEventListener('change', () => {
  if (fileInput.files && fileInput.files.length > 0) {
    handleFileSelection(fileInput.files[0]);
  }
});

// Eventos de arrastar arquivo
['dragenter', 'dragover'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  }, false);
});

['dragleave', 'drop'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
  }, false);
});

dropzone.addEventListener('drop', (e) => {
  const dt = e.dataTransfer;
  if (dt && dt.files && dt.files.length > 0) {
    handleFileSelection(dt.files[0]);
  }
});

// Processa o arquivo selecionado
function handleFileSelection(file: File) {
  // Valida o tipo do arquivo
  const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'];
  if (!validTypes.includes(file.type)) {
    showError('Tipo de arquivo inválido. Escolha uma imagem PNG, JPG, JPEG ou WEBP.');
    return;
  }

  selectedFile = file;
  hideError();

  // Exibe a imagem de preview
  const reader = new FileReader();
  reader.onload = (e) => {
    if (e.target && e.target.result) {
      imagePreview.src = e.target.result as string;
      
      // Alterna exibição do prompt pela imagem
      const prompt = dropzone.querySelector('.dropzone-prompt') as HTMLDivElement;
      prompt.style.display = 'none';
      previewContainer.style.display = 'flex';
      
      // Habilita as opções e botão de scanner
      optionsCard.classList.add('active');
      btnScan.removeAttribute('disabled');
    }
  };
  reader.readAsDataURL(file);
}

// Remove imagem e limpa estado
btnRemoveImage.addEventListener('click', (e) => {
  e.stopPropagation(); // Evita reabrir o seletor de arquivos
  resetUploadState();
});

function resetUploadState() {
  selectedFile = null;
  fileInput.value = '';
  imagePreview.src = '#';
  previewContainer.style.display = 'none';
  
  const prompt = dropzone.querySelector('.dropzone-prompt') as HTMLDivElement;
  prompt.style.display = 'flex';
  
  optionsCard.classList.remove('active');
  btnScan.setAttribute('disabled', 'true');
  hideError();
}

// === INTEGRAÇÃO COM A API DO BACKEND ===

btnScan.addEventListener('click', async () => {
  if (!selectedFile) return;

  // Mostra o loader
  loaderOverlay.style.display = 'flex';
  hideError();

  const formData = new FormData();
  formData.append('file', selectedFile);
  
  // Pega parâmetros das configurações adicionais
  const activeColor = getSelectedActiveColor();
  const castling = getSelectedCastling();
  const enPassant = inputEnPassant.value.trim().toLowerCase() || '-';
  
  formData.append('active_color', activeColor);
  formData.append('castling', castling);
  formData.append('en_passant', enPassant);

  try {
    const response = await fetch('/api/scan', {
      method: 'POST',
      body: formData
    });

    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.detail || 'Ocorreu um erro no processamento da imagem.');
    }

    if (result.success && result.fen) {
      // Atualiza o FEN no input text
      fenStringInput.value = result.fen;
      
      // Atualiza os controles do formulário baseando-se no FEN deduzido pela API
      applyFenToControls(result.fen);
      
      // Carrega no tabuleiro gráfico
      if (board) {
        await board.setPosition(result.fen, true);
      }
    } else {
      throw new Error('Formato de resposta inesperado do servidor.');
    }

  } catch (error: any) {
    showError(error.message || 'Erro de conexão com o servidor.');
  } finally {
    loaderOverlay.style.display = 'none';
  }
});

// === SINCRONIZAÇÃO DE CONTROLES E FEN ===

function getSelectedActiveColor(): string {
  let color = 'w';
  radioActiveColor.forEach((radio) => {
    if (radio.checked) {
      color = radio.value;
    }
  });
  return color;
}

function getSelectedCastling(): string {
  let castling = '';
  checkboxesCastling.forEach((cb) => {
    if (cb.checked) {
      castling += cb.value;
    }
  });
  return castling || '-';
}

// Atualiza o FEN reativamente a partir de modificações manuais do usuário nos controles
function updateFenFromControls() {
  const currentFen = fenStringInput.value;
  const parts = currentFen.split(' ');
  if (parts.length < 4) return;

  const position = parts[0];
  const activeColor = getSelectedActiveColor();
  const castling = getSelectedCastling();
  
  let enPassant = inputEnPassant.value.trim().toLowerCase();
  if (enPassant !== '') {
    const epRegex = /^[a-h][36]$/; // en passant básico só ocorre nas fileiras 3 e 6
    if (!epRegex.test(enPassant)) {
      enPassant = '-';
    }
  } else {
    enPassant = '-';
  }

  const halfmove = parts[4] || '0';
  const fullmove = parts[5] || '1';

  const newFen = `${position} ${activeColor} ${castling} ${enPassant} ${halfmove} ${fullmove}`;
  fenStringInput.value = newFen;

  if (board) {
    try {
      board.setPosition(newFen, true);
    } catch (e) {
      console.error('FEN inválido gerado a partir dos controles', e);
    }
  }
}

// Adiciona ouvintes de evento para mudanças nos controles
radioActiveColor.forEach((radio) => {
  radio.addEventListener('change', updateFenFromControls);
});

checkboxesCastling.forEach((cb) => {
  cb.addEventListener('change', updateFenFromControls);
});

inputEnPassant.addEventListener('input', () => {
  // Limita a entrada a caracteres de coordenadas (a-h e 1-8)
  let val = inputEnPassant.value.toLowerCase().replace(/[^a-h1-8]/g, '');
  if (val.length > 2) val = val.slice(0, 2);
  inputEnPassant.value = val;
  updateFenFromControls();
});

// Decodifica a string FEN e aplica o estado aos checkboxes e radios
function applyFenToControls(fen: string) {
  const parts = fen.split(' ');
  if (parts.length < 4) return;

  const activeColor = parts[1];
  const castling = parts[2];
  const enPassant = parts[3];

  // Lance das
  radioActiveColor.forEach((radio) => {
    radio.checked = radio.value === activeColor;
  });

  // Roque
  checkboxesCastling.forEach((cb) => {
    cb.checked = castling.includes(cb.value);
  });

  // En Passant
  inputEnPassant.value = enPassant === '-' ? '' : enPassant;
}

// === INTERAÇÕES DO TABULEIRO ===

// Rotaciona a perspectiva do tabuleiro (Girar Tabuleiro)
btnFlipBoard.addEventListener('click', () => {
  if (board) {
    const nextOrientation = board.getOrientation() === 'w' ? 'b' : 'w';
    board.setOrientation(nextOrientation);
  }
});

// Copiar FEN
btnCopyFen.addEventListener('click', () => {
  const fen = fenStringInput.value;
  navigator.clipboard.writeText(fen).then(() => {
    toastMessage.style.display = 'block';
    setTimeout(() => {
      toastMessage.style.display = 'none';
    }, 2500);
  });
});

// === MANIPULAÇÃO DE ERROS ===
function showError(msg: string) {
  errorMessage.textContent = msg;
  errorContainer.style.display = 'flex';
}

function hideError() {
  errorContainer.style.display = 'none';
}

// === INICIALIZAÇÃO ===
document.addEventListener('DOMContentLoaded', () => {
  initBoard();
});
