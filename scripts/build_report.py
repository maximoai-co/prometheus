"""Build report.html: the PROMETHEUS v2 paper as a styled web report.

    python scripts/build_report.py

The text is paper/prometheus_v2.md, converted as is; the hero chart and the key
figures are computed here from results/*.json, so the report and the paper cannot
disagree. Figures are loaded from figures/ by relative path.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "results" / "delphi0.json").read_text())
S = json.loads((ROOT / "results" / "summary.json").read_text())
U = json.loads((ROOT / "results" / "unicode_forms.json").read_text())

O200K = "GPT-4o / o-series (o200k)"


def key_figures() -> list[tuple[str, str]]:
    T = D["tokenizers"]
    o = T[O200K]
    s = o["summary"]
    kept = [T[k]["summary"]["yoruba_tone_marks_kept_nfd"] for k in ("XLM-R", "NLLB-200")]
    m = S["models"]
    sw_m = m["L/moirai"]["lethe"]["sw"]["bytes_per_pos"][0]
    sw_b = m["L/bpe"]["lethe"]["sw"]["bytes_per_pos"][0]
    am_u = m["L/moirai-utf8"]["lethe"]["am"]["positions_vs_en"][0]
    am_b = m["L/bpe"]["lethe"]["am"]["positions_vs_en"][0]
    yo = U["prevalence"]["flores_yor_Latn_devtest"]["not_nfc"]
    worst = D["languages"][s["max_premium_lang"]]
    return [
        (f"{s['median_premium']:.2f}×", f"Median token cost of an African language relative to English under GPT-4o's tokenizer, across all 56 in FLORES-200. {s['langs_over_2x']} cost more than 2×."),
        (f"{s['max_premium']:.1f}×", f"The most expensive: {worst}. Script coverage, not the language, sets the worst cases."),
        (f"{100 * yo:.1f}%", "of the Yorùbá sentences in the FLORES-200 test set are not in composed Unicode, the form most tokenizers expect."),
        (f"{100 * (1 - min(kept)):.0f}%", "of Yorùbá tone marks deleted by XLM-R and NLLB-200 when the text is decomposed. The tokens get cheaper because the meaning is gone."),
        (f"{sw_m:.2f}", f"bytes per position that MOIRAI's learned chunking keeps on Swahili, a language it never saw. The BPE tokenizer trained on the same data manages {sw_b:.2f}."),
        (f"{am_u:.2f}×", f"main-network positions for an Amharic sentence relative to its English translation with MOIRAI-U, against {am_b:.2f}× for BPE."),
    ]


def hero_data() -> list[dict]:
    o = D["tokenizers"][O200K]["langs"]
    return sorted(({"n": D["languages"][c], "p": round(o[c]["premium"], 3)} for c in D["languages"] if c != "eng_Latn"),
                  key=lambda r: r["p"])


def paper_html() -> tuple[str, list[tuple[str, str]]]:
    text = (ROOT / "paper" / "prometheus_v2.md").read_text()
    body = text.split("\n---\n", 1)[1]                       # drop title block; the hero carries it
    body = body.replace("](../figures/", "](figures/").replace("](../ERRATA.md)", "](ERRATA.md)")
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"],
                           extension_configs={"toc": {"permalink": False}})
    out = md.convert(body)
    out = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>\s*<p><em>(.*?)</em></p>',
                 lambda mm: (f'<figure><a href="{mm.group(2)}"><img src="{mm.group(2)}" alt="{mm.group(1)}" loading="lazy"></a>'
                             f'<figcaption>{mm.group(3)}</figcaption></figure>'), out, flags=re.S)
    out = re.sub(r"<table>", '<div class="scroll"><table>', out).replace("</table>", "</table></div>")
    out = out.replace("<hr />", "")
    toc = [(t["id"], re.sub(r"^\d+\.\s*", "", t["name"])) for t in md.toc_tokens if t["level"] == 2]
    return out, toc


def build() -> str:
    body, toc = paper_html()
    figs = "".join(f'<div class="kf"><b>{html.escape(n)}</b><p>{html.escape(t)}</p></div>' for n, t in key_figures())
    nav = "".join(f'<a href="#{i}">{html.escape(t)}</a>' for i, t in toc)
    data = json.dumps(hero_data(), ensure_ascii=False)
    bib = ("@techreport{johnson2026prometheus,\n  title  = {PROMETHEUS: What African Languages Pay for Tokenization,\n"
           "            and What Learning to Cut Bytes Changes},\n  author = {Johnson, Daniel Jonah},\n"
           "  institution = {Maximo AI Research, Maximo AI Ltd},\n  address = {Lagos, Nigeria},\n  year   = {2026},\n"
           "  month  = dec,\n  note   = {Version 2},\n  url    = {https://github.com/maximoai-co/prometheus}\n}")
    return TEMPLATE.replace("{{FIGS}}", figs).replace("{{NAV}}", nav).replace("{{BODY}}", body) \
        .replace("{{DATA}}", data).replace("{{BIB}}", html.escape(bib))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PROMETHEUS v2 · Maximo AI Research</title>
<meta name="description" content="What African languages pay for tokenization, and what learning to cut bytes changes. Maximo AI Research, Lagos.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Instrument+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* VOICE: a research lab's publication; formal, exact, unhurried.
   IDEA: a journal offprint whose cover is the measurement itself.
   PICTURE: the cost of one sentence in 56 African languages, drawn from DELPHI-0.
   COLOUR and TYPE: white paper, near-black ink, the figures' blue with one orange accent; Newsreader titles, Instrument Sans text.
   LAYOUT: masthead, title and deck, full-width hero chart, six key figures, section links, a reading column with wide figures. */
:root{color-scheme:light dark;
--bg:light-dark(#fcfcfb,#121316);--ink:light-dark(#14161b,#ecebe7);--ink2:light-dark(#52514e,#b9b8b1);
--rule:light-dark(#e6e5e1,#2b2c30);--blue:light-dark(#2a78d6,#5a9be8);--orange:light-dark(#eb6834,#f08356);
--plate:#fcfcfb;--soft:light-dark(#f3f2ee,#1b1c20)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.62 "Instrument Sans",system-ui,sans-serif;overflow-x:clip}
a{color:var(--blue);text-underline-offset:2px}
.wrap{max-width:1180px;margin:0 auto;padding:0 max(5vw,18px)}
.mast{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;padding:18px 0;border-bottom:1px solid var(--rule)}
.mast .lab{font:600 17px/1 "Newsreader",Georgia,serif;letter-spacing:.01em;color:var(--ink);text-decoration:none}
.mast nav{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}
.mast nav a{color:var(--ink2);text-decoration:none}.mast nav a:hover{color:var(--ink)}
header.hero{padding:clamp(32px,5vw,64px) 0 8px}
h1{font:600 clamp(32px,4.6vw,52px)/1.05 "Newsreader",Georgia,serif;margin:0 0 18px;max-width:22ch;text-wrap:balance}
.deck{font-size:clamp(17px,1.6vw,19.5px);line-height:1.5;color:var(--ink2);max-width:62ch;margin:0 0 18px}
.byline{font-size:14.5px;color:var(--ink2);margin:0}
.byline b{color:var(--ink);font-weight:600}
.fig{position:relative;height:clamp(230px,24vw,290px);margin:24px 0 6px}
.fig>svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
.cap{font-size:13.5px;color:var(--ink2);margin:0 0 8px;max-width:80ch}
.kfs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0 clamp(18px,3vw,40px);margin:34px 0 10px}
.kf{border-top:1px solid var(--rule);padding:16px 0 18px}
.kf b{display:block;font:600 clamp(30px,3.4vw,40px)/1 "Newsreader",Georgia,serif;font-variant-numeric:tabular-nums;color:var(--ink);margin-bottom:8px}
.kf:nth-child(n+5) b{color:var(--blue)}
.kf p{margin:0;font-size:14.5px;line-height:1.5;color:var(--ink2)}
.toc{position:sticky;top:0;z-index:5;background:var(--bg);border-block:1px solid var(--rule);margin-top:26px}
.toc .scroll{display:flex;gap:22px;padding:12px 0;white-space:nowrap;font-size:14px}
.toc a{color:var(--ink2);text-decoration:none}.toc a:hover{color:var(--ink)}
article{max-width:780px;margin:0 auto;padding:28px 0 40px}
article h2{font:600 clamp(26px,2.6vw,32px)/1.12 "Newsreader",Georgia,serif;margin:56px 0 14px;text-wrap:balance}
article h3{font:600 20px/1.25 "Newsreader",Georgia,serif;margin:34px 0 10px}
article p,article li{max-width:70ch}
article strong{font-weight:600}
article code{font-size:.9em;background:var(--soft);padding:1px 5px;border-radius:4px}
pre{background:var(--soft);padding:14px 16px;border-radius:8px;font-size:13px;line-height:1.5}
pre code{background:none;padding:0}
pre,.scroll{overflow-x:auto}.scroll a{flex:none}code{overflow-wrap:anywhere}
figure{margin:28px 0;width:min(1060px,92vw);position:relative;left:50%;transform:translateX(-50%)}
figure img{display:block;width:100%;height:auto;background:var(--plate);border-radius:10px;padding:clamp(6px,1vw,14px);border:1px solid var(--rule)}
figcaption{max-width:780px;margin:10px auto 0;font-size:13.5px;line-height:1.5;color:var(--ink2)}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;margin:14px 0 6px}
th,td{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--ink);border-bottom-color:var(--ink2)}
td:not(:first-child),th:not(:first-child){text-align:right;white-space:nowrap}
.cite{border-top:1px solid var(--rule);padding:26px 0 8px}
.cite h2{font:600 22px/1.2 "Newsreader",Georgia,serif;margin:0 0 10px}
.cite button{font:500 14px/1 "Instrument Sans",sans-serif;min-height:44px;padding:0 16px;border-radius:8px;border:1px solid var(--rule);background:var(--soft);color:var(--ink);cursor:pointer}
.cite button:focus-visible,a:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
footer{border-top:1px solid var(--rule);padding:22px 0 40px;font-size:13.5px;color:var(--ink2)}
@media(max-width:820px){.kfs{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:600px){.kfs{grid-template-columns:minmax(0,1fr)}table{font-size:13px}figure{width:100%;left:0;transform:none}}
@media(prefers-reduced-motion:no-preference){.dot{transition:r .15s}}
</style>
</head>
<body>
<div class="wrap">
  <div class="mast">
    <a class="lab" href="#top">Maximo AI Research</a>
    <nav><a href="https://github.com/maximoai-co/prometheus">Code and data</a><a href="#reproducing-this-work">Reproduce</a><a href="ERRATA.md">Errata to v1</a><a href="#cite">Cite</a></nav>
  </div>
  <header class="hero" id="top">
    <h1>What African languages pay for tokenization, and what learning to cut bytes changes</h1>
    <p class="deck">PROMETHEUS measures the hidden cost a tokenizer puts on every sentence in 56 African languages. It then trains byte, subword and learned-chunking models on Yorùbá, Hausa, Igbo and English to test whether a model that learns its own segmentation pays less.</p>
    <p class="byline"><b>Daniel Jonah Johnson</b>, Lead AI Engineer · Maximo AI Research, Maximo AI Ltd, Lagos · Version 2, 3 December 2026</p>
    <div class="fig" id="hero" role="img" aria-label="Token cost relative to English of 56 African languages under the GPT-4o tokenizer, from 1.4 times to 10.2 times"><svg id="heroSvg"></svg></div>
    <p class="cap">Tokens needed for the same 1,012 FLORES-200 sentences, relative to English, under the GPT-4o tokenizer (o200k). Each dot is one of the 56 African languages in FLORES-200; orange dots cost more than twice as much as English. Log scale. Hover a dot for its name and value.</p>
  </header>
  <section class="kfs">{{FIGS}}</section>
</div>
<div class="toc"><div class="wrap"><div class="scroll">{{NAV}}<a href="#cite">Cite</a></div></div></div>
<div class="wrap">
  <article>{{BODY}}</article>
  <section class="cite" id="cite">
    <h2>Cite this work</h2>
    <pre><code id="bib">{{BIB}}</code></pre>
    <button type="button" id="copy">Copy BibTeX</button> <span id="copied" class="cap" aria-live="polite"></span>
  </section>
  <footer><b>Maximo AI</b> is Africa's frontier AI lab, built in Lagos, Nigeria: the Maximo Atlas, Pandora, Cyber and Decisions models, the <a href="https://maximoai.co/platform">Maximo API</a> and the <a href="https://maximoai.co/syntax">Syntax</a> coding agent, <a href="https://kydanet.com">Kydanet</a> and the <a href="https://mytabulon.com">MyTabulon</a> Coding Plan. This report is from Maximo AI Research. Every number on this page is computed from the run records and audit files in the public repository; <code>CHECKS.md</code> maps each claim to its source.</footer>
</div>
<script>
{
const DATA = {{DATA}};
const svg = document.getElementById('heroSvg');
const css = getComputedStyle(document.documentElement);
const col = n => css.getPropertyValue(n).trim();
const NS = 'http://www.w3.org/2000/svg';
const esc = t => String(t).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function draw(){
  const W = svg.clientWidth, H = svg.clientHeight, narrow = W < 520;
  const L = narrow ? 8 : 16, R = narrow ? 14 : 28, base = H - 34;
  const lo = Math.log(0.95), hi = Math.log(11);
  const x = v => L + (Math.log(v) - lo) / (hi - lo) * (W - L - R);
  const ticks = narrow ? [1,2,5,10] : [1,1.5,3,5,10];
  const placed = [];
  const r = narrow ? 4.5 : 7.5;
  let out = '';
  for (const t of ticks){ out += `<line x1="${x(t)}" x2="${x(t)}" y1="18" y2="${base}" stroke="${col('--rule')}"/>` +
    `<text x="${x(t)}" y="${base+22}" text-anchor="middle" font-size="12.5" fill="${col('--ink2')}">${t}×</text>`; }
  const med = DATA[Math.floor(DATA.length/2)].p;
  out += `<line x1="${x(1)}" x2="${x(1)}" y1="18" y2="${base}" stroke="${col('--ink')}" stroke-width="1.5"/>`;
  out += `<text x="${x(1)+6}" y="${base - 6}" font-size="13" fill="${col('--ink')}">English</text>`;
  for (const d of DATA){
    const cx = x(d.p); let cy = base - r - 4;
    while (placed.some(q => Math.abs(q[0]-cx) < 2*r+1 && Math.abs(q[1]-cy) < 2*r+1)) cy -= 2*r + 1;
    placed.push([cx, cy]); d.cx = cx; d.cy = cy;
    const fill = d.p >= 2 ? col('--orange') : col('--blue');
    out += `<circle class="dot" cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${col('--bg')}" stroke-width="1.5"><title>${esc(d.n)}: ${d.p.toFixed(2)}×</title></circle>`;
  }
  const want = narrow ? ['Swahili','Yorùbá','Amharic','Tamasheq (Tifinagh)'] : ['Swahili','Igbo','Yorùbá','Fon','Amharic','Tigrinya','Tamasheq (Tifinagh)'];
  const lab = DATA.filter(d => want.includes(d.n)).sort((a, b) => a.cx - b.cx);
  const rows = [];                       // right edge of the last label in each row
  for (const d of lab){
    const text = `${d.n} ${d.p.toFixed(1)}×`, w = text.length * 7 + 8;
    const right = d.cx + w < W - 4;
    const x0 = right ? d.cx - 3 : d.cx - w + 3, x1 = x0 + w;
    let row = 0; while (rows[row] !== undefined && rows[row] > x0) row++;
    rows[row] = x1;
    const ty = 22 + row * 18;
    out += `<line x1="${d.cx}" x2="${d.cx}" y1="${d.cy - r - 1}" y2="${ty + 5}" stroke="${col('--ink2')}" stroke-width="0.8"/>` +
      `<text x="${right ? d.cx + 3 : d.cx - 3}" y="${ty}" text-anchor="${right ? 'start' : 'end'}" font-size="12.5" fill="${col('--ink')}">${esc(text)}</text>`;
  }
  out += `<line x1="${x(med)}" x2="${x(med)}" y1="${base}" y2="${base + 7}" stroke="${col('--ink')}" stroke-width="2"/>` +
    (narrow ? '' : `<text x="${x(med)}" y="${base + 22}" text-anchor="middle" font-size="12.5" font-weight="600" fill="${col('--ink')}">median ${med.toFixed(2)}×</text>`);
  svg.innerHTML = out;
}
const heroObserver = new ResizeObserver(draw); heroObserver.observe(svg);
new MutationObserver(draw).observe(document.documentElement, {attributes:true, attributeFilter:['data-theme']});
document.getElementById('copy').addEventListener('click', async () => {
  const msg = document.getElementById('copied');
  try { await navigator.clipboard.writeText(document.getElementById('bib').textContent); msg.textContent = 'Copied.'; }
  catch (e) { msg.textContent = 'Select the text above to copy it.'; }
});
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    out = ROOT / "report.html"
    out.write_text(build())
    print("wrote", out)
