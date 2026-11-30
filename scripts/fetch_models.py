"""Pull the one model Vector needs.

    python scripts/fetch_models.py   (on the host; or just: ollama pull lfm3-omni)
"""

import subprocess

subprocess.run(["ollama", "pull", "lfm3-omni"], check=True)
print("done")
