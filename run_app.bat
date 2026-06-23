@echo off
title Chess Scanner - Servidor API e Web
cd /d "%~dp0"

echo =====================================================================
echo           CHESS SCANNER - INICIALIZADOR SIMPLES DO SERVIDOR
echo =====================================================================
echo.
echo [1/2] Verificando ambiente virtual local (.venv)...

:: Evita parênteses para impedir erros de parser no CMD do Windows
if exist ".venv\Scripts\python.exe" goto VENV_OK

echo [ERRO] Ambiente virtual (.venv) nao detectado na pasta do projeto!
echo Certifique-se de configurar a biblioteca no ambiente.
echo.
pause
exit /b 1

:VENV_OK
echo [2/2] Iniciando o servidor Uvicorn (FastAPI + Frontend)...
echo.
echo ---------------------------------------------------------------------
echo   APLICATIVO ONLINE! Acesse no navegador:
echo   --^> http://127.0.0.1:8000
echo ---------------------------------------------------------------------
echo.
echo Para encerrar o servidor, feche esta janela ou aperte Ctrl+C no terminal.
echo.

:: Executa o uvicorn usando o interpretador do ambiente virtual isolado
.venv\Scripts\python.exe -m uvicorn chess_scanner.api:app --host 127.0.0.1 --port 8000

if not errorlevel 1 goto EOF
echo.
echo [ERRO] O servidor encerrou de forma inesperada.
pause

:EOF
