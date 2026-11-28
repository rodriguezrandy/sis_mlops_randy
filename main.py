"""Punto de entrada: `python main.py <comando>` (ver `python main.py --help`)."""

import sys
from pathlib import Path

# Permite ejecutar sin instalar el paquete (src layout).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sis_mlops.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
