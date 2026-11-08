"""Launch the STRATA inference server on localhost:1234.

    cd /home/user/FSAI
    source .venv/bin/activate   (or /home/user/.venv/bin/activate)
    python demo/run_server.py

Then point Hermes (or any OpenAI-compatible client) at:
    http://localhost:1234/v1
    (or the live-preview proxy URL if Hermes runs outside this sandbox)

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions  (streaming)
  POST /v1/completions
"""

import sys
from pathlib import Path
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    print("=" * 60)
    print("STRATA Inference Server — http://0.0.0.0:1234")
    print("OpenAI-compatible API at http://localhost:1234/v1")
    print("Point Hermes at: http://localhost:1234/v1")
    print("=" * 60)
    uvicorn.run("strata.server:app", host="0.0.0.0", port=1234, reload=False, log_level="info")
