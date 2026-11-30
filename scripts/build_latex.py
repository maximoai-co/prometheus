"""Build the arXiv source (paper/arxiv/) from paper/prometheus_v2.md.

    python scripts/build_latex.py            # writes paper/arxiv/main.tex and copies figure PDFs

The Markdown paper is the single source; this converts it to plain pdfLaTeX
(arXiv's default engine). Yorùbá and other accented letters become LaTeX accent
commands (ọ́ -> \\'{\\d{o}}), so no Unicode engine is needed. Tables and figures keep
the paper's own labels (Table A, Figure 1).
"""
from __future__ import annotations

import re
import shutil
import unicodedata as ud
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "paper" / "prometheus_v2.md"
OUT = ROOT / "paper" / "arxiv"

ACCENT = {"̀": "`", "́": "'", "̂": "^", "̃": "~", "̄": "=", "̣": "d", "̌": "v",
          "̈": '"'}
SYMBOL = {"×": r"$\times$", "−": r"$-$", "±": r"$\pm$", "→": r"$\rightarrow$", "≥": r"$\geq$", "≤": r"$\leq$",
          "–": "--", "—": "---", "‘": "`", "’": "'", "“": "``", "”": "''", "½": r"$\frac{1}{2}$", "…": r"\ldots{}",
          "·": r"$\cdot$", "§": r"\S{}", "é": r"\'{e}", "ā": r"\={a}", "ₒ": r"$_o$", "ₜ": r"$_t$", "ᵢ": r"$_i$",
          "≈": r"$\approx$", "α": r"$\alpha$", "β": r"$\beta$", "°": r"$^\circ$", " ": "~"}
SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
           "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}

# Passages whose notation reads better as real mathematics in print.
MATH = {
    "*p*ₜ = ½ (1 − cos(*W*_q *h*ₜ, *W*_k *h*ₜ₋₁))": r"$p_t = \tfrac{1}{2}\bigl(1 - \cos(W_q h_t,\, W_k h_{t-1})\bigr)$",
    "*W*_q and *W*_k": r"$W_q$ and $W_k$",
    "*p*ₜ ≥ 0.5": r"$p_t \geq 0.5$",
    "*z̄*_c = *p*_c *z*_c + (1 − *p*_c) *z̄*_{c−1}": r"$\bar z_c = p_c z_c + (1 - p_c)\,\bar z_{c-1}$",
    "*p*ₜ at boundaries": r"$p_t$ at boundaries",
    "1 − *p*ₜ elsewhere": r"$1 - p_t$ elsewhere",
    "*N* = 4": r"$N = 4$",
    "*d*ₒ": r"$d_o$",
    "*d*": r"$d$",
    "*L*": r"$L$",
    "*p*": r"$p$",
}


def accents(text: str) -> str:
    """Base letter + combining marks -> nested LaTeX accent commands."""
    out, s, i = [], ud.normalize("NFD", text), 0
    while i < len(s):
        c = s[i]
        j = i + 1
        marks = []
        while j < len(s) and ud.combining(s[j]):
            marks.append(s[j])
            j += 1
        if marks and all(m in ACCENT for m in marks):
            base = r"\i" if c == "i" and any(m != "̣" for m in marks) else c
            # dot below goes on first (innermost), then the others in order
            marks.sort(key=lambda m: 0 if m == "̣" else 1)
            for m in marks:
                base = rf"\{ACCENT[m]}{{{base}}}"
            out.append(base)
        else:
            out.append(c + "".join(marks))
        i = j
    return "".join(out)


def esc(text: str) -> str:
    """Escape plain text (no Markdown) for LaTeX."""
    text = "".join(SPECIAL.get(ch, ch) for ch in text)
    text = "".join(SYMBOL.get(ch, ch) for ch in text)
    return accents(text)


def inline(md: str) -> str:
    """Convert inline Markdown (code, links, bold, italics) and escape the rest."""
    for k, v in MATH.items():
        md = md.replace(k, "\x00M" + str(list(MATH).index(k)) + "\x00")
    tokens = re.split(r"(`[^`]+`|\[[^\]]+\]\([^)]+\)|<https?://[^>]+>|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\x00M\d+\x00)", md)
    out = []
    for n, t in enumerate(tokens):
        if not t:
            continue
        if n % 2 == 0:                               # text between matches
            out.append(esc(t))
        elif t.startswith("\x00M"):
            out.append(list(MATH.values())[int(t[2:-1])])
        elif t.startswith("`"):
            # file paths may break after a slash or underscore rather than run into the margin
            code = esc(t[1:-1]).replace("/", r"/\allowbreak{}").replace(r"\_", r"\_\allowbreak{}")
            out.append(r"\texttt{" + code + "}")
        elif t.startswith("[") and "](" in t:
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", t).groups()
            url = url if url.startswith("http") else "https://github.com/maximoai-co/prometheus/blob/main/" + url.replace("../", "")
            out.append(r"\href{" + url.replace("%", r"\%").replace("#", r"\#") + "}{" + inline(label) + "}")
        elif t.startswith("<http"):
            out.append(r"\url{" + t[1:-1] + "}")
        elif t.startswith("**"):
            out.append(r"\textbf{" + inline(t[2:-2]) + "}")
        elif t.startswith("*") and t.endswith("*") and len(t) > 2:
            out.append(r"\emph{" + inline(t[1:-1]) + "}")
        else:
            out.append(esc(t))
    return "".join(out)


def table(lines: list[str], title: str | None) -> str:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    head, body = rows[0], [r for r in rows[2:]]
    n = len(head)
    spec = "l" + "r" * (n - 1)
    size = r"\small" if n <= 5 else (r"\footnotesize" if n <= 7 else r"\scriptsize")
    t = [r"\begin{table}[H]", r"\centering", size]
    if title:
        t.append(r"\caption*{" + inline(title) + "}")
    t += [r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%", r"\begin{tabular}{" + spec + "}", r"\toprule",
          " & ".join(r"\textbf{" + inline(h) + "}" for h in head) + r" \\", r"\midrule"]
    for r in body:
        r = (r + [""] * n)[:n]
        t.append(" & ".join(inline(c) for c in r) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(t)


def lists(block: list[str]) -> str:
    """Nested '-' and '1.' lists by indentation. An item's wrapped lines are joined
    before inline conversion, so bold or code spanning a line break survives."""
    items = []                                      # (indent, kind, text)
    for ln in block:
        m = re.match(r"(\s*)(-|\d+\.)\s+(.*)", ln)
        if not m:                                   # continuation line
            items[-1][2] += " " + ln.strip()
            continue
        items.append([len(m.group(1)), "itemize" if m.group(2) == "-" else "enumerate", m.group(3)])
    out, stack = [], []
    for indent, kind, text in items:
        while stack and stack[-1][0] > indent:
            out.append(r"\end{" + stack.pop()[1] + "}")
        if not stack or stack[-1][0] < indent:
            stack.append((indent, kind))
            out.append(r"\begin{" + kind + "}")
        out.append(r"\item " + inline(text))
    while stack:
        out.append(r"\end{" + stack.pop()[1] + "}")
    return "\n".join(out)


def body(md: str) -> str:
    lines = md.split("\n")
    out, i = [], 0
    pending_title = None
    while i < len(lines):
        ln = lines[i]
        if not ln.strip() or ln.strip() == "---":
            i += 1
            continue
        if ln.startswith("## "):
            title = re.sub(r"^\d+\.\s*", "", ln[3:].strip())
            out.append((r"\section*{" if title in ("References",) else r"\section{") + inline(title) + "}")
            i += 1
            continue
        if ln.startswith("### "):
            out.append(r"\subsection{" + inline(re.sub(r"^\d+\.\d+\s*", "", ln[4:].strip())) + "}")
            i += 1
            continue
        if ln.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            # may break between lines (an unbreakable block leaves a gap at the foot of the page)
            out.append(r"\begin{footnotesize}\begin{verbatim}" + "\n" + "\n".join(lines[i + 1:j]) + "\n"
                       + r"\end{verbatim}\end{footnotesize}\vspace{0.3em}")
            i = j + 1
            continue
        if ln.startswith("!["):
            src = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln).group(1)
            name = Path(src).stem
            cap = lines[i + 1].strip().strip("*") if i + 1 < len(lines) and lines[i + 1].startswith("*Figure") else ""
            j = i + 2
            while cap and j < len(lines) and lines[j].strip() and not lines[j - 1].strip().endswith("*"):
                cap += " " + lines[j].strip().strip("*")
                j += 1
            # caption may wrap over several lines ending with '*'
            k = i + 1
            caplines = []
            while k < len(lines) and lines[k].strip():
                caplines.append(lines[k].strip())
                k += 1
            cap = " ".join(caplines).strip("*")
            m = re.match(r"(Figure \d+\.)\s*(.*)", cap)
            width = r"0.62\linewidth" if name == "fig5_delphi_premium" else (r"0.8\linewidth" if name == "fig9_delphi_heatmap" else r"\linewidth")
            out.append("\n".join([r"\begin{figure}[htbp]", r"\centering", rf"\includegraphics[width={width}]{{figures/{name}.pdf}}",
                                  r"\caption*{\textbf{" + esc(m.group(1)) + "} " + inline(m.group(2)) + "}", r"\end{figure}"]))
            i = k
            continue
        if ln.lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            out.append(table(lines[i:j], pending_title))
            pending_title = None
            i = j
            continue
        if re.match(r"\s*(-|\d+\.)\s+", ln):
            j = i
            while j < len(lines) and lines[j].strip() and (re.match(r"\s*(-|\d+\.)\s+", lines[j]) or lines[j].startswith("  ")):
                j += 1
            out.append(lists(lines[i:j]))
            i = j
            continue
        # paragraph
        j = i
        while j < len(lines) and lines[j].strip() and not lines[j].startswith(("#", "|", "![", "```")) \
                and not re.match(r"\s*(-|\d+\.)\s+", lines[j]):
            j += 1
        para = " ".join(x.strip() for x in lines[i:j])
        k = j
        while k < len(lines) and not lines[k].strip():
            k += 1
        if re.match(r"\*\*Table [A-Z]\.", para) and k < len(lines) and lines[k].lstrip().startswith("|"):
            pending_title = para
        else:
            out.append(inline(para))
        i = j
    return "\n\n".join(out)


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=1in]{geometry}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{caption}
\usepackage{float}
\usepackage{enumitem}
\usepackage{amsmath}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{url}
\setlist{nosep,leftmargin=1.4em}
\captionsetup{font=small,labelformat=empty}
\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}
\setlength{\emergencystretch}{2.5em}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.8}
\title{\textbf{PROMETHEUS: What African Languages Pay for Tokenization,\\ and What Learning to Cut Bytes Changes}}
\author{Daniel Jonah Johnson\\[2pt]
\small Lead AI Engineer, Maximo AI Research, Maximo AI Ltd, Lagos, Nigeria\\
\small \url{https://github.com/maximoai-co/prometheus}}
\date{3 December 2026}
\begin{document}
\maketitle
"""


def build() -> str:
    md = SRC.read_text()
    md = md.split("\n---\n", 1)[1]                          # drop the Markdown title block
    m = re.search(r"## Abstract\n(.*?)\n---\n", md, flags=re.S)
    abstract = m.group(1).strip()
    rest = md[m.end():]
    ab = "\n\n".join(inline(" ".join(p.split("\n"))) for p in abstract.split("\n\n"))
    return PREAMBLE + r"\begin{abstract}" + "\n" + ab + "\n" + r"\end{abstract}" + "\n\n" + body(rest) + "\n\n" + r"\end{document}" + "\n"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    tex = build()
    (OUT / "main.tex").write_text(tex)
    used = set(re.findall(r"figures/(fig[\w]+)\.pdf", tex))
    for f in used:
        shutil.copy(ROOT / "figures" / f"{f}.pdf", OUT / "figures" / f"{f}.pdf")
    for f in (OUT / "figures").glob("*.pdf"):
        if f.stem not in used:
            f.unlink()
    print("wrote", OUT / "main.tex", "with", len(used), "figures")
    bad = sorted({c for c in tex if ord(c) > 127})
    print("non-ASCII left in main.tex:", bad)
