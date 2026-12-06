"""Deploy the Docker API image to a Hugging Face Docker Space (v1.1, Phase 4).

    HF_TOKEN=... python deploy/hf_space/deploy.py sajilck/kerala-helpdesk-api

Uploads Dockerfile, helpdesk/, data/, requirements-api.txt and the Space README; Hugging Face builds the
image. Differences from the local image: the model folder is world-writable (Spaces run the container as
uid 1000) and there is no volume, so the GGUF is downloaded again on each cold start.
"""
import shutil, sys, tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
repo = sys.argv[1] if len(sys.argv) > 1 else "sajilck/kerala-helpdesk-api"
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    for p in ("helpdesk", "data"):
        shutil.copytree(ROOT / p, d / p, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(ROOT / "requirements-api.txt", d)
    df = (ROOT / "Dockerfile").read_text()
    df = df.replace("mkdir -p /models && chown helpdesk:helpdesk /models", "mkdir -p /models && chmod 777 /models")
    (d / "Dockerfile").write_text(df)
    shutil.copy(ROOT / "deploy/hf_space/README_space.md", d / "README.md")
    api = HfApi()
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(d), repo_id=repo, repo_type="space", commit_message="deploy from GitHub")
    print(f"https://huggingface.co/spaces/{repo}")
