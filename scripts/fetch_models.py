"""Pull the one model Vector needs.

    .venv/bin/python scripts/fetch_models.py
"""

import subprocess

subprocess.run(["ollama", "pull", "lfm3-omni"], check=True)
print("done")
