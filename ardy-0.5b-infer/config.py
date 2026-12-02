"""Shared paths for the ARDY-0.5B inference stack (override with environment variables)."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent

STUDENT_DIR = Path(os.environ.get("STUDENT_DIR", REPO.parent / "ardy-0.5b-model" / "student-final"))
ARDY_REPO = Path(os.environ.get("ARDY_REPO", r"D:\ProgramProject\ARDY"))
CHECKPOINTS_DIR = Path(os.environ.get("CHECKPOINTS_DIR", ARDY_REPO / "checkpoints"))
MODEL_NAME = os.environ.get("ARDY_MODEL", "ARDY-SOMA-RP-30FPS-Horizon60")

LLM2VEC_PY = os.environ.get(
    "LLM2VEC_PY", str(REPO.parent.parent / "envs" / "llm2vec311" / "Scripts" / "python.exe")
)
LLM2VEC_PYTHONPATH = os.environ.get(
    "LLM2VEC_PYTHONPATH", str(REPO.parent / "_vendor" / "llm2vec-0.2.3")
)
BASE_PY = os.environ.get("BASE_PY", r"D:\ProgramSystem\Python\python.exe")

WORK_DIR = Path(os.environ.get("WORK_DIR", REPO / "outputs"))
ASSETS = REPO / "assets"
ENCODER_URL = os.environ.get("ENCODER_URL", "http://127.0.0.1:7871")
