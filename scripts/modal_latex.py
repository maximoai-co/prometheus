"""Compile the arXiv source on Modal with TeX Live (CPU only), as a check that
arXiv's own pdfLaTeX build will succeed, and fetch the PDF.

    python scripts/build_latex.py
    modal run scripts/modal_latex.py          # writes paper/prometheus_v2.pdf
"""
from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
app = modal.App("prometheus-latex")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("texlive-latex-base", "texlive-latex-recommended", "texlive-latex-extra",
                 "texlive-fonts-recommended", "lmodern", "latexmk")
    .add_local_dir(ROOT / "paper" / "arxiv", "/src")
)


@app.function(image=image, timeout=900, cpu=2.0)
def compile_pdf() -> dict:
    import shutil
    import subprocess
    work = Path("/tmp/build")
    shutil.copytree("/src", work)
    p = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=work, capture_output=True, text=True)
    log = (work / "main.log").read_text(errors="replace") if (work / "main.log").exists() else p.stdout
    warn = [ln for ln in log.splitlines() if "Warning" in ln or ln.startswith("!") or "Overfull" in ln]
    pdf = (work / "main.pdf").read_bytes() if (work / "main.pdf").exists() else b""
    return {"ok": p.returncode == 0 and bool(pdf), "pdf": pdf, "warnings": warn[:80], "tail": log[-3000:]}


@app.local_entrypoint()
def main():
    r = compile_pdf.remote()
    print("ok:", r["ok"])
    for w in r["warnings"]:
        print("  ", w)
    if r["pdf"]:
        out = ROOT / "paper" / "prometheus_v2.pdf"
        out.write_bytes(r["pdf"])
        print("wrote", out, len(r["pdf"]) // 1024, "KB")
    else:
        print(r["tail"])
