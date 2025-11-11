#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
MODEL_NAME="llama3.2:3b-instruct"

print_step() {
  printf '\n\033[1;34m[setup]\033[0m %s\n' "$1"
}

command_exists() {
  command -v "$1" >/dev/null 2>&1
}

ensure_ollama() {
  if command_exists ollama; then
    print_step "Ollama already installed."
    return
  fi

  print_step "Installing Ollama..."
  case "$(uname -s)" in
    Darwin)
      if command_exists brew; then
        brew install ollama
      else
        curl -fsSL https://ollama.com/install.sh | sh
      fi
      ;;
    Linux)
      curl -fsSL https://ollama.com/install.sh | sh
      ;;
    *)
      echo "Unsupported operating system for automatic Ollama installation." >&2
      exit 1
      ;;
  esac
}

start_ollama() {
  if pgrep -x ollama >/dev/null 2>&1; then
    print_step "Ollama service already running."
    return
  fi

  print_step "Starting Ollama service..."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  sleep 2
}

pull_model() {
  if ollama list | grep -q "$MODEL_NAME"; then
    print_step "Model $MODEL_NAME already available."
  else
    print_step "Pulling model $MODEL_NAME..."
    ollama pull "$MODEL_NAME"
  fi
}

create_venv() {
  if [ -d "$VENV_DIR" ]; then
    print_step "Virtual environment already exists."
  else
    print_step "Creating Python virtual environment..."
    python3 -m venv "$VENV_DIR"
  fi
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
  print_step "Installing Python dependencies..."
  pip install --upgrade pip
  pip install -r "$PROJECT_ROOT/requirements.txt"
}

launch_app() {
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
  print_step "Launching FastAPI/ADK runtime on http://localhost:8080 ..."
  exec uvicorn app:app --host 0.0.0.0 --port 8080
}

print_step "Ensuring Ollama is installed"
ensure_ollama
start_ollama
pull_model
create_venv
launch_app
