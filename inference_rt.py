"""
pip install relbench
pip install "relbench[schema]
pip install -q relational-transformer
"""

import torch
from rt import RelationalTransformer
from rt.data import get_tasks, read_meta
from rt.eval import build_evaluator, run_and_report

from rt.examples.preprocess.plan import jobs
from rt.examples.launch import run_sequential

run_sequential(jobs(
    raw_dir=f"./colecao",
    out_dir=f"./colecao-preprocessed",
    source_repo=f"./colecao",
    embedder="all-MiniLM-L12-v2",
    batch_size=1024,
))

model = RelationalTransformer.from_pretrained(
    "stanford-star/rt-j", device="gpu").to(torch.bfloat16)
cfg = model.config

pre_dir = f"./colecao-preprocessed"
pairs = [("transactions", t["name"]) for t in read_meta(pre_dir, "transactions")["tasks"]]
tasks = get_tasks(pre_dir, pairs, ("test",))

ev = build_evaluator(
    tasks, pre_dir,
    embedder=cfg["embedder"], d_text=cfg["d_text"], device="gpu",
    ctx_size_list=[8192], local_ctx_size=256, bfs_width=32, prefer_latest=True,
    num_walks=10_000, walk_length=20, tokens_per_gpu=2**16,
    items_per_task=10_000_000, num_workers=2, prefetch_factor=2,
    shuffle_seed=0, context_seed=0, mmap_populate=True,
    vector_db_path=None, db_cutoff=None,
)

run_and_report(model, tasks, pre_dir, ctx_size=8192, csv_out_dir=f"./preds",
               evaluator=ev, embedder=cfg["embedder"])