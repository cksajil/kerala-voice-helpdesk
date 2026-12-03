"""v1.1 Phase 1: BM25 vs BM25 + cross-encoder re-ranking on the DEV set (held-out v1 + answer_eval). Kaggle CPU.

Input: dataset sajilck/kvh-code (repo.tar.gz + REVISION). No LLM, no user data; public models only.
torch is limited to 2 threads (the Space's share). Outputs: /kaggle/working/out (tables, per-question JSON, logs).
The blind set (held-out v2) is NOT run here: it runs once, on the chosen candidate, in a separate kernel run.
"""
import glob, os, subprocess, sys, tarfile, time
from pathlib import Path

OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/kaggle/working/repo")
import shutil
shutil.rmtree(REPO, ignore_errors=True)
tgz = glob.glob("/kaggle/input/**/repo.tar.gz", recursive=True)
if tgz:                       # Kaggle sometimes keeps the archive, sometimes unpacks it
    REPO.mkdir(); tarfile.open(tgz[0]).extractall(REPO)
else:
    shutil.copytree(Path(sorted(glob.glob("/kaggle/input/**/helpdesk/rerank.py", recursive=True), key=len)[0]).parents[1], REPO)
(OUT / "REVISION").write_text((REPO / "REVISION").read_text())
LOG = open(OUT / "run.log", "a")


def sh(cmd, env=None, timeout=None):
    t = time.time()
    p = subprocess.run(cmd, shell=True, cwd=REPO, capture_output=True, text=True, env={**os.environ, **(env or {})}, timeout=timeout)
    LOG.write(f"\n$ {cmd} [{time.time()-t:.0f}s exit {p.returncode}]\n{(p.stdout+p.stderr)[-20000:]}\n"); LOG.flush()
    print(f"$ {cmd} -> {p.returncode} ({time.time()-t:.0f}s)", flush=True)
    return p.returncode


sh(f"{sys.executable} -m pip install -q rank_bm25 langgraph feedparser requests", timeout=1800)
sh(f"{sys.executable} -m pip freeze | grep -iE '^(torch|transformers|langgraph|rank)' > {OUT}/versions.txt; lscpu | head -15 > {OUT}/cpu.txt; free -g >> {OUT}/cpu.txt")
env = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "HELPDESK_RERANK_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
models = ["none", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "Alibaba-NLP/gte-multilingual-reranker-base", "BAAI/bge-reranker-v2-m3"]
for m in models:     # one process per model, so the RAM numbers do not stack
    sh(f"{sys.executable} -m eval.run_rerank --models {m} --k 5,10 --sets dev --out {OUT}/{m.replace('/', '__')}", env=env, timeout=3 * 3600)
print("done")
