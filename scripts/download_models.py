"""Download the trained models from Hugging Face into data/ (what the UI, the examples and the video scripts load).

usage: python scripts/download_models.py [repo]      (default tchauffi/chimera-tts; Env HF_REPO)
The files keep their data/ paths (data/planner_stageC_zB2.pt, data/enh/zmean_damped.npz, ...). Models: CC BY-NC 4.0.
"""
import os
import sys

from huggingface_hub import snapshot_download

REPO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HF_REPO", "tchauffi/chimera-tts")

if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = snapshot_download(REPO, local_dir=root, allow_patterns=["data/*", "data/**/*"])
    print(f"models from {REPO} -> {os.path.join(root, 'data')}")
