@echo off
rem UASEP - Prevision automatica. Doble clic para abrir la aplicacion.
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo Preparando el programa ^(solo la primera vez, puede tardar unos minutos^)...
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
echo.
echo Abriendo UASEP en tu navegador...
echo La primera vez se descargan los componentes necesarios (unos minutos).
echo Para cerrar la aplicacion, cierra esta ventana.
echo.
uv run streamlit run app.py
pause
