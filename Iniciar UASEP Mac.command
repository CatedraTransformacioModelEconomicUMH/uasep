#!/bin/bash
# UASEP - Previsión automática. Doble clic para abrir la aplicación.
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "Preparando el programa (solo la primera vez, puede tardar unos minutos)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo ""
echo "Abriendo UASEP en tu navegador..."
echo "La primera vez se descargan los componentes necesarios (unos minutos)."
echo "Para cerrar la aplicación, cierra esta ventana."
echo ""
# Evita la pregunta de Streamlit por un correo electrónico en el primer arranque
mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
uv run streamlit run app.py
