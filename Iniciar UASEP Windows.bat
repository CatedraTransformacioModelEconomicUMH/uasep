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
rem Evita la pregunta de Streamlit por un correo electronico en el primer arranque
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  echo [general]> "%USERPROFILE%\.streamlit\credentials.toml"
  echo email = "">> "%USERPROFILE%\.streamlit\credentials.toml"
)
uv run streamlit run app.py
pause
