"""Upload the released models to Hugging Face (maintainers; needs `hf auth login`).

usage: python scripts/upload_models.py [repo]      (default tchauffi/chimera-tts)
Uploads the files in MODELS (their data/ paths kept) and hub/README.md as the model card.
"""
import os
import sys

from huggingface_hub import HfApi

MODELS = [
    # physics
    "data/geomnet_body.pt", "data/geomnet.pt", "data/body_scaling.json",
    "data/renderer_losses.pt", "data/renderer_calib_v7.pt", "data/renderer_calib_v4.pt", "data/renderer_breathy.pt",
    # text to speech
    "data/planner_stageC_zB2.pt", "data/planner_stageC_sB.pt", "data/planner_stageC_prosody.pt", "data/planner_stageC_k2s.pt",
    "data/style-mean.npz",
    # voice autoencoders (speech to speech, voice codes)
    "data/voice_ae_real_z64all.pt", "data/voice_ae_real_knobs2sing.pt", "data/voice_ae_real_vae64.pt",
    # enhancers and their average voice codes
    "data/enhancer_damped.pt", "data/enhancer_k2s.pt", "data/enhancer_sing.pt",
    "data/enh/zmean_damped.npz", "data/enh/zmean_k2s.npz",
    # the Fit mode (vowel fitting) and the tests' reference data
    "data/encoder.pt", "data/correction.pt", "data/ref.json",
]

if __name__ == "__main__":
    repo = sys.argv[1] if len(sys.argv) > 1 else "tchauffi/chimera-tts"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    missing = [m for m in MODELS if not os.path.exists(os.path.join(root, m))]
    assert not missing, missing
    api = HfApi()
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=os.path.join(root, "hub/README.md"), path_in_repo="README.md", repo_id=repo)
    for m in MODELS:
        api.upload_file(path_or_fileobj=os.path.join(root, m), path_in_repo=m, repo_id=repo)
        print("uploaded", m, flush=True)
    print(f"-> https://huggingface.co/{repo}")
