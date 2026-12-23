"""Reproducible synthetic low-light demonstration, NOT a LOL experiment."""
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from skimage import data

root = Path(__file__).resolve().parent
folder = root / 'data' / 'demo'
folder.mkdir(parents=True, exist_ok=True)
reference = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
# Artificial darkening; this does not reproduce real low-light sensor noise.
dark = np.rint(255 * (reference.astype(float) / 255) ** 2.5).astype(np.uint8)
cv2.imwrite(str(folder / 'input.png'), dark)
subprocess.run([sys.executable, str(root / 'main.py'), '--input', str(folder / 'input.png'), '--output', str(root / 'results' / 'demo')], check=True)
