"""Shared test import setup; no simulations or training are started."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import clarity
