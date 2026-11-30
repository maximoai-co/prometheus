"""Run the PROMETHEUS v2 training grid on Modal GPUs.

One-time data upload (the processed directory from scripts/build_data.py):

    modal volume create prometheus-data
    modal volume put prometheus-data <processed_dir> /processed

Time every size and representation on a GPU before spending on the grid:

    modal run scripts/modal_grid.py::bench --gpu H100

Run the grid (detached, so it survives the laptop closing). Each run writes its
JSON and checkpoint to the prometheus-runs volume, and finished runs are skipped
when the grid is started again:

    modal run --detach scripts/modal_grid.py::grid --sizes S,M,L --seeds 0,1,2

The MOIRAI-U ablation (no chunk starts inside a character), on its own:

    modal run --detach scripts/modal_grid.py::grid --sizes "" --local-sizes "" --utf8-sizes S,M,L

Fetch the results into results/runs/:

    modal volume get prometheus-runs /results results/runs --force
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("prometheus-v2")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "numpy==2.4.6", "tokenizers==0.23.3")
    .add_local_dir(ROOT / "prometheus", "/root/prometheus")
)
data_vol = modal.Volume.from_name("prometheus-data")
runs_vol = modal.Volume.from_name("prometheus-runs", create_if_missing=True)
VOLUMES = {"/data": data_vol, "/runs": runs_vol}
DATA = Path("/data/processed")


def run_name(size: str, rep: str, seed: int, variant: str = "") -> str:
    return f"{size}-{rep}{'-' + variant if variant else ''}-s{seed}"


@app.function(image=image, gpu="H100", volumes=VOLUMES, timeout=4 * 3600, retries=1)
def train_one(size: str, rep: str, seed: int, variant: str = "") -> dict:
    sys.path.insert(0, "/root")
    import torch
    from prometheus.train import run

    name = run_name(size, rep, seed, variant)
    out = Path(f"/runs/results/{name}.json")
    if out.exists():
        return json.loads(out.read_text())
    rec = run(DATA, size, rep, seed, variant, out, "cuda", Path(f"/runs/ckpt/{name}.pt"))
    rec["gpu"] = torch.cuda.get_device_name()
    rec["torch"] = torch.__version__
    out.write_text(json.dumps(rec, ensure_ascii=False))
    runs_vol.commit()
    return rec


@app.function(image=image, gpu="H100", volumes=VOLUMES, timeout=3600)
def bench_one(sizes: list[str], reps: list[str], steps: int = 150) -> list[dict]:
    """Seconds per training step and seconds for one final evaluation."""
    sys.path.insert(0, "/root")
    import torch
    from prometheus.data import Corpus, TrainSampler
    from prometheus.langs import TRAIN_MIX
    from prometheus.train import BATCH, PAD, SIZES, WINDOW, build, eval_sets, evaluate, model_config
    import torch.nn.functional as F

    torch.backends.cuda.matmul.allow_tf32 = True
    corpus = Corpus(DATA)
    _, final_sets, _ = eval_sets(corpus)
    out = []
    for size in sizes:
        for rep in reps:
            cfg = model_config(size, rep, "", corpus.vocab)
            model = build(cfg).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
            sampler = TrainSampler(corpus, rep, TRAIN_MIX, BATCH, WINDOW, 0, "cuda")
            for i in range(steps + 20):
                if i == 20:
                    torch.cuda.synchronize()
                    t0 = time.time()
                b = next(sampler)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, aux = model(b.x, b.valid) if rep == "moirai" else model(b.x)
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), b.y.reshape(-1),
                                           ignore_index=PAD)
                    if rep == "moirai":
                        loss = loss + cfg.alpha * aux["l_ratio"]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            step_s = (time.time() - t0) / steps
            t1 = time.time()
            evaluate(model, cfg, corpus, final_sets, "cuda", final=True)
            torch.cuda.synchronize()
            eval_s = time.time() - t1
            n_steps = max(20, SIZES[size][3] // (BATCH * WINDOW))
            r = {"gpu": torch.cuda.get_device_name(), "size": size, "rep": rep, "step_s": step_s,
                 "final_eval_s": eval_s, "steps": n_steps,
                 "est_run_s": n_steps * step_s + 10 * eval_s * 0.25 + eval_s}
            print(json.dumps(r), flush=True)
            out.append(r)
            del model, opt
            torch.cuda.empty_cache()
    return out


@app.function(image=image, gpu="L4", volumes=VOLUMES, timeout=1800)
def boundaries_full(names: list[str]) -> dict:
    """Boundary statistics of saved MOIRAI checkpoints on all kept FLORES sentences
    (the training run itself measured them on 6 sentences per language)."""
    sys.path.insert(0, "/root")
    import torch
    from prometheus.data import Corpus
    from prometheus.models import ModelConfig, build
    from prometheus.train import boundary_analysis, eval_sets

    corpus = Corpus(DATA)
    _, final_sets, _ = eval_sets(corpus)
    out = {}
    for name in names:
        ck = torch.load(f"/runs/ckpt/{name}.pt", map_location="cuda")
        model = build(ModelConfig(**ck["config"])).cuda().eval()
        model.load_state_dict(ck["state_dict"])
        res = boundary_analysis(model, corpus, final_sets["flores"], "cuda")
        out[name] = {l: {k: v for k, v in r.items() if k != "examples"} for l, r in res.items()}
        out[name]["n_sentences"] = len(next(iter(final_sets["flores"].values())))
        print(name, {l: round(r["cuts_inside_utf8_char"], 3) for l, r in res.items()}, flush=True)
        del model
    return out


@app.local_entrypoint()
def boundaries(sizes: str = "S,M,L", variants: str = ",local,utf8", seeds: str = "0,1,2"):
    names = [run_name(z, "moirai", int(k), v) for z in sizes.split(",") for v in variants.split(",")
             for k in seeds.split(",")]
    names = [n for n in names if not (n.startswith("L-") and "-local-" in n)]
    res = boundaries_full.remote(names)
    out = ROOT / "results" / "boundaries_full.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out, len(res), "checkpoints")


@app.local_entrypoint()
def bench(gpu: str = "H100", sizes: str = "S,M,L", reps: str = "byte,bpe,moirai", steps: int = 150):
    res = bench_one.with_options(gpu=gpu).remote(sizes.split(","), reps.split(","), steps)
    out = ROOT / "results" / f"bench_{gpu}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


@app.local_entrypoint()
def grid(sizes: str = "S,M,L", reps: str = "byte,bpe,moirai", seeds: str = "0,1,2",
         local_sizes: str = "S,M", utf8_sizes: str = "", gpu: str = "H100"):
    seed_list = [int(s) for s in seeds.split(",")]
    jobs = [(s, r, k, "") for s in sizes.split(",") if s for r in reps.split(",") if r for k in seed_list]
    jobs += [(s, "moirai", k, "local") for s in local_sizes.split(",") if s for k in seed_list]
    jobs += [(s, "moirai", k, "utf8") for s in utf8_sizes.split(",") if s for k in seed_list]
    print(f"{len(jobs)} runs on {gpu}")
    outdir = ROOT / "results" / "runs"
    outdir.mkdir(parents=True, exist_ok=True)
    fn = train_one.with_options(gpu=gpu)
    for rec in fn.starmap(jobs, return_exceptions=True, order_outputs=False):
        if isinstance(rec, BaseException):
            print("FAILED", repr(rec), flush=True)
            continue
        name = run_name(rec["size"], rec["rep"], rec["seed"], rec["variant"])
        (outdir / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False))
        fin = rec["final"]["flores"]
        print(f"done {name} en={fin['en']['bpb']:.3f} yo={fin['yo']['bpb']:.3f}", flush=True)
