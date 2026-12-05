import sys
from pathlib import Path

# Permite importar api.py y predecir.py sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
