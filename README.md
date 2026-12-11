# Mamba-2 MQAR — DNN Phase 3

This project compares random and evenly log-spaced time-step initialization
in a PyTorch reference implementation of Mamba-2.

## Run on Windows with an NVIDIA GPU

From the repository folder in PowerShell, using Python 3.10:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -u .\mqar_final.py
```

The script trains both variants for 2,000 steps per seed across three seeds.
It reports overall, nearby, and distant MQAR accuracy.
