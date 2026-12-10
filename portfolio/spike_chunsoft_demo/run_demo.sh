#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "[ERROR] Python 3.10+ が見つかりません。Python をインストールしてください。" >&2
  exit 1
fi

if ! "$PY_BIN" -c "import torch, numpy" >/dev/null 2>&1; then
  echo "[ERROR] torch または numpy が未インストールです。" >&2
  echo "  CPU版導入例: $PY_BIN -m pip install torch --index-url https://download.pytorch.org/whl/cpu" >&2
  echo "               $PY_BIN -m pip install numpy" >&2
  exit 1
fi

exec "$PY_BIN" "$SCRIPT_DIR/demo.py" "$@"
