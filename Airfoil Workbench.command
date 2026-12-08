#!/bin/zsh
cd -- "${0:a:h}" || exit 1
if [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python -m src.workbench "$@"
fi
exec python3 -m src.workbench "$@"
