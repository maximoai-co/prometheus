"""Assemble (and optionally push) the Hugging Face repositories for PROMETHEUS v2.

    python scripts/build_hf.py --out <dir> --bpe-dir <processed>/bpe                  # build only
    python scripts/build_hf.py --out <dir> --bpe-dir <processed>/bpe --push           # build and push datasets + org card
    python scripts/build_hf.py --out <dir> --ckpt <dir of *.pt> --push --models       # convert and push the checkpoints

Repositories (organisation maximoai-co):
    datasets/delphi-0      DELPHI-0 counts, premiums, orthography, round trips, Unicode prevalence
    datasets/prometheus    the 42 run records, aggregates, figures and paper; v1 kept under v1/
    prometheus-v2-models   all 42 checkpoints as safetensors + config.json
    spaces/README          the organisation card
Cards live in cards/. Nothing here contains source text: only counts, scores and weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
ORG = "maximoai-co"


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build_delphi(out: Path, bpe_dir: Path | None) -> Path:
    d = out / "delphi-0"
    shutil.rmtree(d, ignore_errors=True)
    (d / "figures").mkdir(parents=True)
    D = json.loads((R / "delphi0.json").read_text())
    U = json.loads((R / "unicode_forms.json").read_text())
    prem, ortho, rt = [], [], []
    for name, t in D["tokenizers"].items():
        for code, v in t["langs"].items():
            prem.append({"tokenizer": name, "family": t["family"], "source": t["origin"], "language_code": code,
                         "language": D["languages"][code], "script": code.split("_")[1], "tokens": v["tokens"],
                         "bytes": v["bytes"], "chars": v["chars"], "bytes_per_token": round(v["bytes_per_token"], 4),
                         "chars_per_token": round(v["chars_per_token"], 4), "premium": round(v["premium"], 4),
                         "split_char_rate": round(v["split_char_rate"], 4), "split_nonascii": round(v["split_nonascii"], 4),
                         "effective_context": round(v["effective_context"], 1)})
        for code, forms in t.get("ortho", {}).items():
            for form, v in forms.items():
                ortho.append({"tokenizer": name, "language_code": code, "form": form, "tokens": v["tokens"],
                              "vs_nfc": round(v["vs_nfc"], 4), "premium": round(v["premium"], 4)})
        for code, forms in t.get("roundtrip", {}).items():
            for form, v in forms.items():
                rt.append({"tokenizer": name, "language_code": code, "input_form": form, "tone_marks": v["tone_marks"],
                           "tone_marks_kept": round(v["tone_marks_kept"], 4), "dots_below": v.get("dots_below"),
                           "dots_below_kept": None if v.get("dots_below_kept") is None else round(v["dots_below_kept"], 4),
                           "exact_roundtrip": round(v["exact_roundtrip"], 4)})
    prev = [{"source": k, **{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}}
            for k, v in U["prevalence"].items()]
    write_csv(d / "premiums.csv", prem)
    write_csv(d / "orthography.csv", ortho)
    write_csv(d / "roundtrip.csv", rt)
    write_csv(d / "unicode_prevalence.csv", prev)
    shutil.copy(R / "delphi0.json", d / "delphi0.json")
    shutil.copy(R / "unicode_forms.json", d / "unicode_forms.json")
    for f in ("fig9_delphi_heatmap", "fig5_delphi_premium", "fig6_delphi_tokenizers", "fig4_orthography", "fig11_unicode_forms"):
        for ext in ("png", "pdf"):
            shutil.copy(ROOT / "figures" / f"{f}.{ext}", d / "figures" / f"{f}.{ext}")
    if bpe_dir:
        (d / "tokenizers").mkdir()
        for v in (8192, 32768):
            shutil.copy(bpe_dir / f"bpe_{v}.json", d / "tokenizers" / f"prometheus_bpe_{v}.json")
    shutil.copy(ROOT / "cards" / "delphi-0.md", d / "README.md")
    assert len(prem) == len(D["tokenizers"]) * len(D["languages"]), len(prem)
    return d


def build_prometheus(out: Path) -> Path:
    d = out / "prometheus"
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("runs", "figures", "paper"):
        (d / sub).mkdir(parents=True)
    rows = []
    for f in sorted((R / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        assert "wall_s" not in r and "elapsed_s" not in r["final"], f"timing field left in {f.name}"
        shutil.copy(f, d / "runs" / f.name)
        fin = r["final"]
        row = {"run": f.stem, "size": r["size"], "rep": r["rep"], "variant": r["variant"] or "", "seed": r["seed"],
               "params": r["params"], "params_non_embedding": r["params_non_embedding"],
               "train_flops": f"{fin['train_flops']:.4e}", "bytes_seen": int(fin["bytes_seen"])}
        for lang, v in fin["flores"].items():
            row[f"flores_bpb_{lang}"] = round(v["bpb"], 4)
        for lang, v in fin["flores"].items():
            row[f"bytes_per_pos_{lang}"] = round(v["bytes_per_pos"], 4)
        for lang, v in fin["indomain"].items():
            row[f"indomain_bpb_{lang}"] = round(v["bpb"], 4)
        rows.append(row)
    write_csv(d / "runs.csv", rows)
    for name in ("summary.json", "tables.md", "boundaries_full.json"):
        shutil.copy(R / name, d / name)
    for f in (ROOT / "figures").iterdir():
        if f.suffix in (".png", ".pdf"):
            shutil.copy(f, d / "figures" / f.name)
    shutil.copy(ROOT / "paper" / "prometheus_v2.pdf", d / "paper" / "prometheus_v2.pdf")
    # v1, unchanged, for the record
    for sub in ("data", "figures", "results"):
        src = ROOT / "v1" / sub
        for f in src.rglob("*"):
            if f.is_file() and f.name != ".DS_Store" and f.name != "main.log":
                dst = d / "v1" / f.relative_to(ROOT / "v1")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dst)
    shutil.copy(ROOT / "ERRATA.md", d / "v1" / "ERRATA.md")
    shutil.copy(ROOT / "cards" / "prometheus.md", d / "README.md")
    assert len(rows) == 42, len(rows)
    return d


def build_models(out: Path, ckpt: Path, bpe_dir: Path | None) -> Path:
    import torch
    from safetensors.torch import save_file

    d = out / "prometheus-v2-models"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    runs = {f.stem: json.loads(f.read_text()) for f in (R / "runs").glob("*.json")}
    n = 0
    for f in sorted(ckpt.glob("*.pt")):
        rec = runs[f.stem]
        ck = torch.load(f, map_location="cpu", weights_only=False)
        model = rec["rep"] + (f"-{rec['variant']}" if rec["variant"] else "")
        dst = d / rec["size"] / model / f"seed{rec['seed']}"
        dst.mkdir(parents=True)
        state = {k: v.detach().contiguous().clone() for k, v in ck["state_dict"].items()}
        save_file(state, dst / "model.safetensors", metadata={"run": f.stem, "format": "pt"})
        cfg = dict(ck["config"])
        (dst / "config.json").write_text(json.dumps(cfg, indent=1))
        n += 1
    if bpe_dir:
        (d / "tokenizer").mkdir()
        shutil.copy(bpe_dir / "bpe_8192.json", d / "tokenizer" / "bpe_8192.json")
    shutil.copy(ROOT / "cards" / "prometheus-v2-models.md", d / "README.md")
    assert n == 42, n
    return d


def push_delphi(api, d: Path) -> None:
    api.create_repo(f"{ORG}/delphi-0", repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(repo_id=f"{ORG}/delphi-0", repo_type="dataset", folder_path=d,
                      commit_message="DELPHI-0: 17 tokenizers x 56 African languages + English (PROMETHEUS v2)")


def push_prometheus(api, d: Path) -> None:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    repo = f"{ORG}/prometheus"
    local = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}
    remote = set(api.list_repo_files(repo, repo_type="dataset")) - {".gitattributes"}
    ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(d / p)) for p in sorted(local)]
    ops += [CommitOperationDelete(path_in_repo=p) for p in sorted(remote - local)]
    api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                      commit_message="PROMETHEUS v2: 42 run records, results, figures and paper; v1 moved to v1/ with errata")


def push_models(api, d: Path) -> None:
    repo = f"{ORG}/prometheus-v2-models"
    api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=d,
                      commit_message="PROMETHEUS v2: all 42 checkpoints (safetensors) and the BPE-8k tokenizer")


def push_org_card(api) -> None:
    api.upload_file(path_or_fileobj=str(ROOT / "cards" / "org-README.md"), path_in_repo="README.md",
                    repo_id=f"{ORG}/README", repo_type="space", commit_message="Organisation card: PROMETHEUS v2")
    # Rounded banner with transparent corners, rendered by the launch kit (social/prometheus-launch, card=banner).
    banner = ROOT / "cards" / "banner.webp"
    if banner.exists():
        api.upload_file(path_or_fileobj=str(banner), path_in_repo="banner.webp", repo_id=f"{ORG}/README",
                        repo_type="space", commit_message="Organisation card banner")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bpe-dir", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--models", action="store_true", help="build/push the checkpoints instead of the datasets")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi() if a.push else None
    if a.models:
        d = build_models(a.out, a.ckpt, a.bpe_dir)
        print("built", d)
        if a.push:
            push_models(api, d)
            print("pushed", f"{ORG}/prometheus-v2-models")
        return
    dd, dp = build_delphi(a.out, a.bpe_dir), build_prometheus(a.out)
    print("built", dd, dp)
    if a.push:
        push_delphi(api, dd)
        push_prometheus(api, dp)
        push_org_card(api)
        print("pushed", f"{ORG}/delphi-0", f"{ORG}/prometheus", f"{ORG}/README")


if __name__ == "__main__":
    main()
