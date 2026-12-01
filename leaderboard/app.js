import { iconSvg } from "./icons.js";

// Single constant for the paper link (switches to arXiv on Thursday 3 December)
const PAPER_URL = "https://github.com/maximoai-co/prometheus/blob/main/paper/prometheus_v2.pdf";

const fmtInt = new Intl.NumberFormat("en-US");
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

const TOK_SLUGS = {
  "GPT-4o / o-series (o200k)": "o200k",
  "GPT-4 (cl100k)": "cl100k",
  "Llama 3": "llama3",
  "Llama 4": "llama4",
  "Gemma 3": "gemma3",
  "Gemma 4": "gemma4",
  "Qwen3": "qwen3",
  "Qwen3.5": "qwen35",
  "DeepSeek-V3": "deepseek-v3",
  "Mistral Nemo (Tekken)": "tekken",
  "GLM-4.5": "glm45",
  "SmolLM3": "smollm3",
  "BLOOM": "bloom",
  "XLM-R": "xlmr",
  "NLLB-200": "nllb200",
  "PROMETHEUS-BPE 8k (ours)": "prometheus-bpe-8k",
  "PROMETHEUS-BPE 32k (ours)": "prometheus-bpe-32k",
};

const NAV_LANG_MAP = {
  yo: "yor_Latn",
  ha: "hau_Latn",
  ig: "ibo_Latn",
  sw: "swh_Latn",
  am: "amh_Ethi",
  zu: "zul_Latn",
  so: "som_Latn",
  af: "afr_Latn",
  xh: "xho_Latn",
  sn: "sna_Latn",
  wo: "wol_Latn",
  tw: "twi_Latn",
  ak: "aka_Latn",
  rw: "kin_Latn",
  ti: "tir_Ethi",
  mg: "plt_Latn",
  ny: "nya_Latn",
  lg: "lug_Latn",
  ln: "lin_Latn",
  om: "gaz_Latn",
  st: "sot_Latn",
  tn: "tsn_Latn",
  ts: "tso_Latn",
  ss: "ssw_Latn",
  ff: "fuv_Latn",
  ee: "ewe_Latn",
  bm: "bam_Latn",
  "ar-eg": "arz_Arab",
  "ar-ma": "ary_Arab",
  "ar-tn": "aeb_Arab",
};

const PREVALENCE_LABELS = {
  flores_yor_Latn_devtest: "FLORES-200 Yorùbá devtest",
  flores_ibo_Latn_devtest: "FLORES-200 Igbo devtest",
  flores_hau_Latn_devtest: "FLORES-200 Hausa devtest",
  afriberta_yoruba_train: "AfriBERTa Yorùbá train",
  afriberta_yoruba_eval: "AfriBERTa Yorùbá eval",
  afriberta_igbo_train: "AfriBERTa Igbo train",
  afriberta_igbo_eval: "AfriBERTa Igbo eval",
  afriberta_hausa_train: "AfriBERTa Hausa train",
  afriberta_hausa_eval: "AfriBERTa Hausa eval",
};

const QUICK_PICKS = [
  { code: "yor_Latn", note: "Nigeria" },
  { code: "hau_Latn", note: "Nigeria" },
  { code: "ibo_Latn", note: "Nigeria" },
  { code: "fuv_Latn", note: "Nigeria" },
  { code: "knc_Latn", note: "Nigeria" },
  { code: "knc_Arab", note: "Nigeria" },
  { code: "swh_Latn", note: "" },
  { code: "amh_Ethi", note: "" },
  { code: "taq_Tfng", note: "" },
];

const SORT_ACCESSORS = {
  median: { label: "Median premium", defaultDir: "asc", fn: (t) => t.summary.median_premium },
  mean: { label: "Mean premium", defaultDir: "asc", fn: (t) => t.summary.mean_premium },
  worst: { label: "Worst language", defaultDir: "asc", fn: (t) => t.summary.max_premium },
  over2x: { label: "Languages above 2×", defaultDir: "asc", fn: (t) => t.summary.langs_over_2x },
  tone: { label: "Yorùbá tone tax", defaultDir: "asc", fn: (t) => t.summary.yoruba_tone_tax },
  nfd: { label: "Yorùbá NFD tax", defaultDir: "asc", fn: (t) => t.summary.yoruba_nfd_vs_nfc ?? 99 },
  kept: { label: "NFD tones kept", defaultDir: "desc", fn: (t) => t.summary.yoruba_tone_marks_kept_nfd },
  en: { label: "English tokens", defaultDir: "asc", fn: (t) => t.summary.en_tokens },
};

let DATA = null;
const slugToTok = new Map();
const tokToSlug = new Map();
const langByCode = new Map();

const state = {
  view: "leaderboard",
  tokSlug: "o200k",
  lang: "yor_Latn",
  group: "all",
  sort: "median",
  dir: "asc",
  q: "",
  allCols: false,
  script: "all",
  price: 2.5,
  toneForm: "nfc",
  heroTable: false,
  langTable: false,
  toneTable: false,
  theme: "system",
};

const renderedViews = new Set();

// --- DOM helpers ---
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k === "html") {
      node.innerHTML = v;
    } else if (k === "on") {
      for (const [ev, handler] of Object.entries(v)) node.addEventListener(ev, handler);
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const ch of children) {
    if (ch === null || ch === undefined || ch === false) continue;
    node.append(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
  }
  return node;
}

function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  for (const ch of children) {
    if (ch !== null && ch !== undefined) node.append(typeof ch === "string" ? document.createTextNode(ch) : ch);
  }
  return node;
}

function announce(text) {
  const live = document.getElementById("live-status");
  if (!live) return;
  live.textContent = "";
  requestAnimationFrame(() => {
    live.textContent = text;
  });
}

function withTransition(fn) {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!reduced && typeof document.startViewTransition === "function") {
    return document.startViewTransition(fn);
  }
  fn();
  return null;
}

function slugifyTok(name) {
  return TOK_SLUGS[name] || name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

function shortTokLabel(name) {
  if (name === "GPT-4o / o-series (o200k)") return "GPT-4o (o200k)";
  if (name === "PROMETHEUS-BPE 8k (ours)") return "PROMETHEUS-BPE 8k";
  if (name === "PROMETHEUS-BPE 32k (ours)") return "PROMETHEUS-BPE 32k";
  return name;
}

function catShortLabel(cat) {
  if (cat === "recent_llm") return "LLM";
  if (cat === "multilingual") return "multilingual";
  return "control";
}

function catMarkClass(cat) {
  if (cat === "recent_llm") return "cat-mark is-llm";
  if (cat === "multilingual") return "cat-mark is-multi";
  return "cat-mark is-ctrl";
}

function ratioStr(val) {
  return `${Number(val).toFixed(2)}×`;
}

// Log10 position helper: always spans [minVal, maxVal] cleanly
function logFraction(val, minVal = 1.0, maxVal = 11.0) {
  const clamped = Math.max(minVal, Math.min(maxVal, val));
  return (Math.log10(clamped) - Math.log10(minVal)) / (Math.log10(maxVal) - Math.log10(minVal));
}

// Sequential single-hue magnitude fill (cool sky-slate ramp, zero red/amber/green)
function seqColor(premium) {
  if (premium < 1.55) return "var(--seq-1)";
  if (premium < 2.15) return "var(--seq-2)";
  if (premium < 4.0) return "var(--seq-3)";
  return "var(--seq-4)";
}

// --- Roving tabindex for tabs & segmented controls (no experimental focusgroup) ---
function wireRovingGroup(container, selector, onActivate) {
  const items = () => [...container.querySelectorAll(selector)];

  container.addEventListener("keydown", (e) => {
    const list = items();
    const idx = list.indexOf(document.activeElement);
    if (idx < 0) return;
    let next = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % list.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx - 1 + list.length) % list.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = list.length - 1;
    if (next < 0) return;
    e.preventDefault();
    list.forEach((btn, i) => {
      btn.tabIndex = i === next ? 0 : -1;
    });
    list[next].focus();
    onActivate(list[next]);
  });

  container.addEventListener("click", (e) => {
    const btn = e.target.closest(selector);
    if (!btn || !container.contains(btn)) return;
    const list = items();
    list.forEach((b) => {
      b.tabIndex = b === btn ? 0 : -1;
    });
    onActivate(btn);
  });
}

// --- Theme (3-state: system, light, dark; honors __theme, prefers-color-scheme, localStorage) ---
function buildThemeToggle(host) {
  const modes = [
    { id: "system", label: "System theme", icon: "system" },
    { id: "light", label: "Light theme", icon: "sun" },
    { id: "dark", label: "Dark theme", icon: "moon" },
  ];
  host.replaceChildren(
    ...modes.map((m) =>
      el("button", {
        type: "button",
        className: "theme-btn",
        role: "radio",
        dataset: { themeMode: m.id },
        "aria-label": m.label,
        "aria-checked": String(state.theme === m.id),
        tabindex: state.theme === m.id ? "0" : "-1",
        title: m.label,
        html: iconSvg(m.icon, 15),
      })
    )
  );
  wireRovingGroup(host, ".theme-btn", (btn) => setTheme(btn.dataset.themeMode, true));
}

function initTheme() {
  const p = new URLSearchParams(location.search);
  const q = p.get("__theme") || p.get("theme");
  let saved = null;
  try {
    saved = localStorage.getItem("delphi0-theme");
  } catch {}
  if (saved === "light" || saved === "dark" || saved === "system") {
    state.theme = saved;
  } else if (q === "light" || q === "dark") {
    state.theme = q;
  } else {
    state.theme = "system";
  }

  buildThemeToggle(document.getElementById("desktop-theme-toggle"));
  buildThemeToggle(document.getElementById("mobile-theme-toggle"));
  applyTheme(state.theme);
}

function setTheme(mode, persist) {
  state.theme = mode;
  applyTheme(mode);
  if (persist) {
    try {
      localStorage.setItem("delphi0-theme", mode);
    } catch {}
  }
  for (const btn of document.querySelectorAll(".theme-btn")) {
    const active = btn.dataset.themeMode === mode;
    btn.setAttribute("aria-checked", String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  announce(`Theme set to ${mode}`);
}

function applyTheme(mode) {
  if (mode === "light" || mode === "dark") {
    document.documentElement.dataset.theme = mode;
  } else {
    delete document.documentElement.dataset.theme;
  }
}

// --- URL state (shareable deep links + Back/Forward support) ---
function detectBrowserLang() {
  const langs = navigator.languages || [navigator.language || ""];
  for (const raw of langs) {
    const lc = String(raw).toLowerCase();
    if (NAV_LANG_MAP[lc] && langByCode.has(NAV_LANG_MAP[lc])) return NAV_LANG_MAP[lc];
    const base = lc.split("-")[0];
    if (NAV_LANG_MAP[base] && langByCode.has(NAV_LANG_MAP[base])) return NAV_LANG_MAP[base];
  }
  return "yor_Latn";
}

function readStateFromURL() {
  const p = new URLSearchParams(location.search);
  const v = p.get("view");
  state.view = ["leaderboard", "languages", "tone", "method"].includes(v) ? v : "leaderboard";

  const tokParam = p.get("tok");
  if (tokParam && slugToTok.has(tokParam)) {
    state.tokSlug = tokParam;
  } else if (tokParam) {
    const byName = DATA.tokenizers.find((t) => t.name.toLowerCase() === tokParam.toLowerCase());
    state.tokSlug = byName ? tokToSlug.get(byName.name) : "o200k";
  } else {
    state.tokSlug = "o200k";
  }

  const langParam = p.get("lang");
  if (langParam && langByCode.has(langParam) && langByCode.get(langParam).is_african) {
    state.lang = langParam;
  } else {
    state.lang = detectBrowserLang();
  }

  const grp = p.get("group");
  state.group = ["all", "recent_llm", "multilingual", "control"].includes(grp) ? grp : "all";

  const srt = p.get("sort");
  state.sort = SORT_ACCESSORS[srt] ? srt : "median";

  const dir = p.get("dir");
  state.dir = dir === "asc" || dir === "desc" ? dir : SORT_ACCESSORS[state.sort].defaultDir;

  state.q = p.get("q") || "";
  state.allCols = p.get("cols") === "all";

  const sc = p.get("script");
  state.script = ["all", "Latn", "Arab", "Ethi", "Tfng"].includes(sc) ? sc : "all";

  const tf = p.get("form");
  state.toneForm = tf === "nfd" ? "nfd" : "nfc";

  const pr = Number(p.get("price"));
  if (!Number.isNaN(pr) && pr >= 0 && pr <= 1000 && p.has("price")) state.price = pr;
}

function buildShareURL() {
  const url = new URL(location.href);
  const p = new URLSearchParams();
  // Preserve __theme if HF passed one
  const cur = new URLSearchParams(location.search);
  if (cur.get("__theme")) p.set("__theme", cur.get("__theme"));
  p.set("view", state.view);
  p.set("tok", state.tokSlug);
  p.set("lang", state.lang);
  if (state.group !== "all") p.set("group", state.group);
  if (state.sort !== "median") p.set("sort", state.sort);
  if (state.dir !== SORT_ACCESSORS[state.sort].defaultDir) p.set("dir", state.dir);
  if (state.q.trim()) p.set("q", state.q.trim());
  if (state.allCols) p.set("cols", "all");
  if (state.script !== "all") p.set("script", state.script);
  if (state.toneForm !== "nfc") p.set("form", state.toneForm);
  url.search = p.toString();
  url.hash = "";
  return url.toString();
}

function syncURL(push = false) {
  const next = buildShareURL();
  if (next === location.href) return;
  try {
    if (push) history.pushState(null, "", next);
    else history.replaceState(null, "", next);
  } catch {
    // ignore in restricted sandboxed contexts
  }
}

async function copyText(text, triggerBtn, doneLabel = "Copied") {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = el("textarea", { style: "position:fixed;opacity:0" }, text);
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  announce(doneLabel);
  if (triggerBtn) {
    const orig = triggerBtn.innerHTML;
    triggerBtn.innerHTML = `${iconSvg("check", 14)}<span>${doneLabel}</span>`;
    setTimeout(() => {
      triggerBtn.innerHTML = orig;
    }, 1500);
  }
}

// --- Floating chart tooltip ---
const tooltipEl = document.getElementById("chart-tooltip");
function showTooltip(targetEl, title, lines) {
  tooltipEl.replaceChildren(
    el("div", { className: "tt-title" }, title),
    ...lines.map((l) => el("div", { className: l.cls || "tt-sub" }, l.text))
  );
  tooltipEl.hidden = false;
  const r = targetEl.getBoundingClientRect();
  const tw = tooltipEl.offsetWidth;
  const th = tooltipEl.offsetHeight;
  let left = r.left + r.width / 2 - tw / 2;
  let top = r.top - th - 10;
  left = Math.max(10, Math.min(window.innerWidth - tw - 10, left));
  if (top < 10) top = r.bottom + 10;
  tooltipEl.style.left = `${Math.round(left)}px`;
  tooltipEl.style.top = `${Math.round(top)}px`;
}

function hideTooltip() {
  tooltipEl.hidden = true;
}

// --- Searchable Combobox (Hero Tokenizer, Hero Language, Languages View Picker) ---
const comboPop = document.getElementById("combo-popover");
const comboInput = document.getElementById("combo-input");
const comboList = document.getElementById("combo-listbox");
let comboSession = null;

function openCombobox({ trigger, items, selectedValue, placeholder, onSelect }) {
  if (comboSession && comboSession.trigger === trigger && !comboPop.hidden) {
    closeCombobox(true);
    return;
  }
  closeCombobox(false);
  comboSession = { trigger, items, filtered: items, selectedValue, activeIdx: 0, onSelect };
  trigger.setAttribute("aria-expanded", "true");
  comboInput.placeholder = placeholder || "Type to filter";
  comboInput.value = "";
  comboInput.setAttribute("aria-expanded", "true");

  renderComboOptions("");
  comboPop.hidden = false;
  positionCombo(trigger);
  comboInput.focus();
}

function positionCombo(trigger) {
  const r = trigger.getBoundingClientRect();
  const pw = comboPop.offsetWidth || 300;
  const ph = comboPop.offsetHeight || 300;
  let left = r.left;
  if (left + pw > window.innerWidth - 12) left = window.innerWidth - pw - 12;
  left = Math.max(12, left);
  let top = r.bottom + 6;
  if (top + ph > window.innerHeight - 12 && r.top - ph - 6 > 12) {
    top = r.top - ph - 6;
  }
  comboPop.style.left = `${Math.round(left)}px`;
  comboPop.style.top = `${Math.round(top)}px`;
}

function renderComboOptions(query) {
  if (!comboSession) return;
  const q = query.trim().toLowerCase();
  const list = q
    ? comboSession.items.filter((it) => it.search.includes(q))
    : comboSession.items;
  comboSession.filtered = list;
  const selIdx = list.findIndex((it) => it.value === comboSession.selectedValue);
  comboSession.activeIdx = selIdx >= 0 ? selIdx : 0;

  comboList.replaceChildren();
  if (!list.length) {
    comboList.append(el("li", { className: "combo-empty" }, "No matching option"));
    comboInput.removeAttribute("aria-activedescendant");
    return;
  }
  list.forEach((it, idx) => {
    const id = `combo-opt-${idx}`;
    const li = el(
      "li",
      {
        id,
        role: "option",
        className: `combo-option${idx === comboSession.activeIdx ? " is-active" : ""}`,
        "aria-selected": String(it.value === comboSession.selectedValue),
        on: {
          mousedown: (e) => {
            e.preventDefault();
            chooseComboItem(it);
          },
        },
      },
      el("span", {}, it.label),
      it.meta ? el("span", { className: "combo-opt-sub" }, it.meta) : null
    );
    comboList.append(li);
  });
  updateActiveComboOption();
}

function updateActiveComboOption() {
  if (!comboSession || !comboSession.filtered.length) return;
  const opts = [...comboList.querySelectorAll('[role="option"]')];
  opts.forEach((opt, i) => opt.classList.toggle("is-active", i === comboSession.activeIdx));
  const active = opts[comboSession.activeIdx];
  if (active) {
    comboInput.setAttribute("aria-activedescendant", active.id);
    active.scrollIntoView({ block: "nearest" });
  }
}

function chooseComboItem(item) {
  if (!comboSession) return;
  const { onSelect, trigger } = comboSession;
  closeCombobox(false);
  onSelect(item.value);
  requestAnimationFrame(() => trigger.focus());
}

function closeCombobox(returnFocus) {
  if (!comboSession) return;
  const { trigger } = comboSession;
  trigger.setAttribute("aria-expanded", "false");
  comboInput.setAttribute("aria-expanded", "false");
  comboPop.hidden = true;
  comboSession = null;
  if (returnFocus) trigger.focus();
}

function initComboboxEvents() {
  document.getElementById("combo-search-icon").innerHTML = iconSvg("search", 15);
  comboInput.addEventListener("input", () => renderComboOptions(comboInput.value));
  comboInput.addEventListener("keydown", (e) => {
    if (!comboSession) return;
    const len = comboSession.filtered.length;
    if (e.key === "Escape") {
      e.preventDefault();
      closeCombobox(true);
    } else if (e.key === "ArrowDown" && len) {
      e.preventDefault();
      comboSession.activeIdx = (comboSession.activeIdx + 1) % len;
      updateActiveComboOption();
    } else if (e.key === "ArrowUp" && len) {
      e.preventDefault();
      comboSession.activeIdx = (comboSession.activeIdx - 1 + len) % len;
      updateActiveComboOption();
    } else if (e.key === "Enter" && len) {
      e.preventDefault();
      chooseComboItem(comboSession.filtered[comboSession.activeIdx]);
    } else if (e.key === "Tab") {
      closeCombobox(false);
    }
  });

  document.addEventListener("pointerdown", (e) => {
    if (!comboSession || comboPop.hidden) return;
    if (!comboPop.contains(e.target) && !comboSession.trigger.contains(e.target)) {
      closeCombobox(false);
    }
  });
  window.addEventListener("resize", () => {
    if (comboSession && !comboPop.hidden) positionCombo(comboSession.trigger);
  });
}

// --- Active objects ---
function currentTok() {
  return slugToTok.get(state.tokSlug) || slugToTok.get("o200k") || DATA.tokenizers[0];
}

function currentLang() {
  return langByCode.get(state.lang) || langByCode.get("yor_Latn");
}

function tokComboItems() {
  return DATA.tokenizers.map((t) => ({
    value: tokToSlug.get(t.name),
    label: shortTokLabel(t.name),
    meta: `${t.family} · ${ratioStr(t.summary.median_premium)}`,
    search: `${t.name} ${t.family} ${tokToSlug.get(t.name)} ${t.category_label}`.toLowerCase(),
  }));
}

function langComboItems(scriptFilter = "all") {
  const tok = currentTok();
  return DATA.languages
    .filter((l) => l.is_african && (scriptFilter === "all" || l.script === scriptFilter))
    .sort((a, b) => collator.compare(a.name, b.name))
    .map((l) => ({
      value: l.code,
      label: l.name,
      meta: `${l.script_name} · ${ratioStr(tok.langs[l.code].premium)}`,
      search: `${l.name} ${l.code} ${l.script_name} ${l.is_nigerian ? "nigeria nigerian" : ""}`.toLowerCase(),
    }));
}

// --- HERO: data-driven sentence + log-scale beeswarm dot strip ---
function renderHero() {
  const tok = currentTok();
  const lang = currentLang();
  const langStat = tok.langs[lang.code];
  const m = DATA.meta;

  const tokBtn = el(
    "button",
    {
      type: "button",
      id: "hero-tok-trigger",
      className: "combo-trigger",
      "aria-haspopup": "listbox",
      "aria-expanded": "false",
      "aria-label": `Choose tokenizer: currently ${shortTokLabel(tok.name)}`,
      on: {
        click: (e) =>
          openCombobox({
            trigger: e.currentTarget,
            items: tokComboItems(),
            selectedValue: state.tokSlug,
            placeholder: "Search 17 tokenizers",
            onSelect: (slug) => {
              state.tokSlug = slug;
              syncURL(true);
              withTransition(() => {
                renderHero();
                renderActiveView();
              });
            },
          }),
      },
    },
    el("span", { className: "combo-trigger-text" }, shortTokLabel(tok.name)),
    el("span", { html: iconSvg("chevronDown", 15) })
  );

  const langBtn = el(
    "button",
    {
      type: "button",
      id: "hero-lang-trigger",
      className: "combo-trigger",
      "aria-haspopup": "listbox",
      "aria-expanded": "false",
      "aria-label": `Choose language: currently ${lang.name}`,
      on: {
        click: (e) =>
          openCombobox({
            trigger: e.currentTarget,
            items: langComboItems("all"),
            selectedValue: state.lang,
            placeholder: "Search 56 African languages",
            onSelect: (code) => {
              state.lang = code;
              syncURL(true);
              withTransition(() => {
                renderHero();
                if (state.view === "languages") renderLanguagesView();
              });
            },
          }),
      },
    },
    el("span", { className: "combo-trigger-text" }, lang.name),
    el("span", { html: iconSvg("chevronDown", 15) })
  );

  const h1 = document.getElementById("hero-sentence");
  h1.replaceChildren(
    "Under ",
    tokBtn,
    ", ",
    langBtn,
    " ",
    el("span", { className: "hero-em" }, "costs"),
    " ",
    el("span", { className: "hero-ratio", id: "hero-lang-ratio" }, ratioStr(langStat.premium)),
    " the tokens of English. ",
    el(
      "span",
      { className: "hero-median" },
      "The median African language costs ",
      el("span", { className: "hero-ratio", id: "hero-median-ratio" }, ratioStr(tok.summary.median_premium)),
      "."
    )
  );

  // Chart caption
  document.getElementById("hero-chart-caption").textContent =
    `All ${m.african_languages} African languages under ${shortTokLabel(tok.name)} (log scale, English = 1.00×)`;

  renderBeeswarm(tok, lang);
  renderHeroAltTable(tok, lang);

  // Scope line (all numbers from data.json)
  const scope = document.getElementById("scope-line");
  scope.replaceChildren(
    `${fmtInt.format(m.sentences)} FLORES-200 ${m.split} sentences per language, NFC. `,
    el("a", { href: m.links.checks, target: "_blank", rel: "noopener noreferrer" }, "113/113 claims checked"),
    ". ",
    el(
      "button",
      {
        type: "button",
        className: "inline-link",
        on: { click: () => switchView("method", true) },
      },
      "Method"
    ),
    " · ",
    el("a", { href: m.links.dataset, target: "_blank", rel: "noopener noreferrer" }, "Data"),
    " · ",
    el("a", { href: m.links.errata, target: "_blank", rel: "noopener noreferrer" }, "Errata")
  );

  // Three compact headline finding links computed strictly from data.json
  const o200k = slugToTok.get("o200k") || tok;
  const xlmr = DATA.tokenizers.find((t) => t.name === "XLM-R");
  const nllb = DATA.tokenizers.find((t) => t.name === "NLLB-200");
  const avgDeletedPct = xlmr && nllb
    ? Math.round((1 - (xlmr.summary.yoruba_tone_marks_kept_nfd + nllb.summary.yoruba_tone_marks_kept_nfd) / 2) * 100)
    : 17;

  const findings = document.getElementById("finding-links");
  findings.replaceChildren(
    el(
      "button",
      {
        type: "button",
        className: "finding-link",
        on: {
          click: () => {
            state.lang = o200k.summary.max_premium_lang;
            state.tokSlug = "o200k";
            switchView("languages", true);
          },
        },
      },
      el("strong", {}, ratioStr(o200k.summary.max_premium)),
      " Tifinagh"
    ),
    el(
      "button",
      {
        type: "button",
        className: "finding-link",
        on: { click: () => switchView("tone", true) },
      },
      el("strong", {}, `${m.yoruba_tone_tax_min.toFixed(2)}–${m.yoruba_tone_tax_max.toFixed(2)}×`),
      " tone-mark tax"
    ),
    el(
      "button",
      {
        type: "button",
        className: "finding-link",
        on: { click: () => switchView("tone", true) },
      },
      "about ",
      el("strong", {}, `${avgDeletedPct}%`),
      " tone marks deleted"
    )
  );
}

function renderBeeswarm(tok, selectedLang) {
  const wrap = document.getElementById("beeswarm-wrap");
  const isNarrow = wrap.clientWidth > 0 && wrap.clientWidth < 520;
  const W = isNarrow ? 360 : 960;
  const H = isNarrow ? 128 : 138;
  const padL = isNarrow ? 16 : 24;
  const padR = isNarrow ? 16 : 24;
  const plotW = W - padL - padR;
  const baselineY = H - 28;
  const centerY = isNarrow ? 64 : 68;
  const dotR = isNarrow ? 4.2 : 4.6;
  const minDist = dotR * 2 + 2; // 2px gap + canvas ring

  const xOf = (v) => padL + logFraction(v, 1.0, 11.0) * plotW;

  // Prepare 56 African languages sorted by premium
  const points = DATA.languages
    .filter((l) => l.is_african && tok.langs[l.code])
    .map((l) => ({
      lang: l,
      stat: tok.langs[l.code],
      x: xOf(tok.langs[l.code].premium),
      y: centerY,
    }))
    .sort((a, b) => a.x - b.x);

  // Deterministic beeswarm vertical packing
  const placed = [];
  for (const pt of points) {
    let bestY = centerY;
    const candidates = [0];
    for (let step = 1; step <= 14; step++) {
      candidates.push(step * (minDist * 0.55), -step * (minDist * 0.55));
    }
    for (const dy of candidates) {
      const cy = centerY + dy;
      if (cy < 28 || cy > baselineY - 10) continue;
      let ok = true;
      for (const other of placed) {
        if (Math.abs(other.x - pt.x) > minDist) continue;
        const dist = Math.hypot(other.x - pt.x, other.y - cy);
        if (dist < minDist) {
          ok = false;
          break;
        }
      }
      if (ok) {
        bestY = cy;
        break;
      }
    }
    pt.y = bestY;
    placed.push(pt);
  }

  const ticks = W < 460 ? [1, 2, 3, 5, 10] : [1, 1.5, 2, 3, 5, 10];
  const svg = svgEl("svg", {
    class: "beeswarm-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": `Log-scale dot strip of all ${points.length} African languages under ${shortTokLabel(tok.name)}, from 1× English parity to 11×. ${selectedLang.name} is at ${ratioStr(tok.langs[selectedLang.code].premium)}.`,
  });

  // Grid & ticks
  for (const tk of ticks) {
    const x = xOf(tk);
    svg.append(
      svgEl("line", {
        x1: x.toFixed(1),
        y1: 22,
        x2: x.toFixed(1),
        y2: baselineY,
        class: tk === 1 ? "parity-line" : "grid-line",
      })
    );
    const label = tk === 1 ? "English = 1×" : `${tk}×`;
    svg.append(
      svgEl(
        "text",
        {
          x: tk === 1 ? (x + 2).toFixed(1) : x.toFixed(1),
          y: H - 8,
          "text-anchor": tk === 1 ? "start" : "middle",
          class: tk === 1 ? "parity-label" : "axis-tick-text",
        },
        label
      )
    );
  }

  // Axis baseline
  svg.append(svgEl("line", { x1: padL, y1: baselineY, x2: W - padR, y2: baselineY, class: "axis-line" }));

  // Median marker subtle tick
  const medX = xOf(tok.summary.median_premium);
  svg.append(
    svgEl("line", {
      x1: medX.toFixed(1),
      y1: baselineY - 6,
      x2: medX.toFixed(1),
      y2: baselineY + 4,
      stroke: "var(--ink-2)",
      "stroke-width": 1.5,
    })
  );

  // Render non-selected points first, then selected point on top
  const ordered = [
    ...placed.filter((p) => p.lang.code !== selectedLang.code),
    ...placed.filter((p) => p.lang.code === selectedLang.code),
  ];

  let selectedPt = null;
  for (const pt of ordered) {
    const isSel = pt.lang.code === selectedLang.code;
    if (isSel) selectedPt = pt;
    const g = svgEl("g", {
      class: `bee-point${isSel ? " is-selected" : ""}`,
      tabindex: "0",
      role: "button",
      "aria-label": `${pt.lang.name} (${pt.lang.script_name}): ${ratioStr(pt.stat.premium)} English`,
    });

    const hit = svgEl("circle", {
      cx: pt.x.toFixed(1),
      cy: pt.y.toFixed(1),
      r: 13,
      fill: "transparent",
    });
    const dot = svgEl("circle", {
      cx: pt.x.toFixed(1),
      cy: pt.y.toFixed(1),
      r: isSel ? dotR + 1.4 : dotR,
      fill: isSel ? "var(--accent)" : seqColor(pt.stat.premium),
      class: "bee-dot",
    });
    g.append(hit, dot);

    const openTip = () =>
      showTooltip(dot, pt.lang.name, [
        { text: `${ratioStr(pt.stat.premium)} English`, cls: "tt-val" },
        { text: `${pt.lang.script_name} · ${fmtInt.format(pt.stat.tokens)} tokens · 128K -> ${Math.round(pt.stat.effective_context / 1000)}K` },
      ]);

    g.addEventListener("pointerenter", openTip);
    g.addEventListener("focus", openTip);
    g.addEventListener("pointerleave", hideTooltip);
    g.addEventListener("blur", hideTooltip);
    g.addEventListener("click", () => {
      hideTooltip();
      state.lang = pt.lang.code;
      syncURL(true);
      withTransition(() => {
        renderHero();
        if (state.view === "languages") renderLanguagesView();
      });
    });
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        g.click();
      }
    });
    svg.append(g);
  }

  // Direct label for selected language (clamped inside viewBox so it never clips)
  if (selectedPt) {
    const labelText = `${selectedPt.lang.name} ${ratioStr(selectedPt.stat.premium)}`;
    const estWidth = labelText.length * 6.8 + 8;
    let lx = selectedPt.x;
    let anchor = "middle";
    if (lx - estWidth / 2 < padL) {
      lx = Math.max(padL, selectedPt.x - 4);
      anchor = "start";
    } else if (lx + estWidth / 2 > W - padR) {
      lx = Math.min(W - padR, selectedPt.x + 4);
      anchor = "end";
    }
    svg.append(
      svgEl("line", {
        x1: selectedPt.x.toFixed(1),
        y1: (selectedPt.y - dotR - 2).toFixed(1),
        x2: selectedPt.x.toFixed(1),
        y2: "18",
        class: "bee-callout-line",
      })
    );
    svg.append(
      svgEl(
        "text",
        {
          x: lx.toFixed(1),
          y: "13",
          "text-anchor": anchor,
          class: "bee-direct-label",
        },
        `${selectedPt.lang.name} `,
        svgEl("tspan", { class: "bee-direct-val" }, ratioStr(selectedPt.stat.premium))
      )
    );
  }

  wrap.replaceChildren(svg);
}

function renderHeroAltTable(tok, selectedLang) {
  const wrap = document.getElementById("hero-alt-table-wrap");
  wrap.hidden = !state.heroTable;
  document.getElementById("hero-table-toggle").setAttribute("aria-pressed", String(state.heroTable));
  document.getElementById("beeswarm-wrap").hidden = state.heroTable;
  if (!state.heroTable) return;

  const rows = DATA.languages
    .filter((l) => l.is_african && tok.langs[l.code])
    .sort((a, b) => tok.langs[b.code].premium - tok.langs[a.code].premium);

  const table = el(
    "table",
    { className: "data-table" },
    el("caption", {}, `All ${rows.length} African languages under ${shortTokLabel(tok.name)}, sorted by premium vs English.`),
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", { scope: "col" }, "Language"),
        el("th", { scope: "col" }, "Script"),
        el("th", { scope: "col", className: "num" }, "Premium vs EN"),
        el("th", { scope: "col", className: "num" }, "Effective 128K"),
        el("th", { scope: "col", className: "num" }, "Tokens")
      )
    ),
    el(
      "tbody",
      {},
      ...rows.map((l) => {
        const st = tok.langs[l.code];
        return el(
          "tr",
          {
            className: l.code === selectedLang.code ? "is-selected" : "",
            on: {
              click: () => {
                state.lang = l.code;
                syncURL(true);
                renderHero();
              },
            },
          },
          el("th", { scope: "row" }, l.name),
          el("td", {}, l.script_name),
          el("td", { className: "num" }, ratioStr(st.premium)),
          el("td", { className: "num" }, fmtInt.format(Math.round(st.effective_context))),
          el("td", { className: "num" }, fmtInt.format(st.tokens))
        );
      })
    )
  );
  wrap.replaceChildren(el("div", { className: "table-scroll", tabindex: "0", role: "region", "aria-label": "Hero chart data table" }, table));
}

// --- VIEW 1: LEADERBOARD ---
function getFilteredSortedTokenizers() {
  const q = state.q.trim().toLowerCase();
  const list = DATA.tokenizers.filter((t) => {
    const grpOk = state.group === "all" || t.category === state.group;
    const qOk = !q || `${t.name} ${t.family} ${t.category_label} ${t.origin}`.toLowerCase().includes(q);
    return grpOk && qOk;
  });
  const acc = SORT_ACCESSORS[state.sort] || SORT_ACCESSORS.median;
  const factor = state.dir === "asc" ? 1 : -1;
  return list.sort((a, b) => {
    const diff = acc.fn(a) - acc.fn(b);
    if (diff !== 0) return factor * diff;
    return collator.compare(a.name, b.name);
  });
}

function renderLeaderboardView() {
  // Sync controls
  for (const btn of document.querySelectorAll("#group-filter [role='radio']")) {
    const active = btn.dataset.group === state.group;
    btn.setAttribute("aria-checked", String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  const searchInput = document.getElementById("lb-search");
  if (searchInput.value !== state.q) searchInput.value = state.q;
  document.getElementById("lb-search-clear").hidden = !state.q;

  const sortSel = document.getElementById("lb-sort");
  sortSel.value = state.sort;
  const dirBtn = document.getElementById("lb-dir-btn");
  dirBtn.innerHTML = iconSvg(state.dir === "asc" ? "chevronUp" : "chevronDown", 16);
  dirBtn.setAttribute("aria-label", `Sort direction: ${state.dir === "asc" ? "ascending" : "descending"}`);

  const colBtn = document.getElementById("lb-columns-toggle");
  colBtn.setAttribute("aria-pressed", String(state.allCols));
  document.getElementById("lb-columns-icon").innerHTML = iconSvg(state.allCols ? "chart" : "table", 15);
  colBtn.querySelector("span:last-child").textContent = state.allCols ? "Ranked list" : "All columns";

  const rows = getFilteredSortedTokenizers();
  const emptyEl = document.getElementById("lb-empty");
  const listEl = document.getElementById("lb-ranked-list");
  const axisEl = document.getElementById("lb-axis-header");
  const fullWrap = document.getElementById("lb-full-table-wrap");

  if (!rows.length) {
    emptyEl.hidden = false;
    document.getElementById("lb-empty-desc").textContent = state.q.trim()
      ? `No tokenizers matched "${state.q.trim()}" in the current group filter.`
      : "No tokenizers match the selected group.";
    listEl.hidden = true;
    axisEl.hidden = true;
    fullWrap.hidden = true;
    return;
  }

  emptyEl.hidden = true;

  if (state.allCols) {
    listEl.hidden = true;
    axisEl.hidden = true;
    fullWrap.hidden = false;
    renderFullDesktopTable(rows);
  } else {
    fullWrap.hidden = true;
    listEl.hidden = false;
    axisEl.hidden = false;
    renderRankedList(rows);
  }

  // Notes block (tinted rounded block, zero left border!)
  const notes = document.getElementById("lb-notes");
  notes.replaceChildren(
    el(
      "p",
      {},
      el("strong", {}, "Shared vocabularies and controls: "),
      "Llama 3 and SmolLM3 give identical counts across all 57 languages, and Gemma 3 and Gemma 4 differ by 1 token on Zulu. ",
      "PROMETHEUS-BPE 8k and 32k are research controls trained on English, Yorùbá, Hausa, and Igbo, not commercial products. ",
      "XLM-R and NLLB-200 show NFD ratios below 1.00× only because they drop Yorùbá tone marks."
    )
  );
}

function renderRankedList(rows) {
  // Shared log axis from 1.0x to 3.0x for median bar readability (clamped if a future tokenizer exceeds 3x)
  const maxAxis = Math.max(3.0, ...DATA.tokenizers.map((t) => t.summary.median_premium * 1.08));
  const parityPct = logFraction(1.0, 1.0, maxAxis) * 100;
  const ticks = [1, 1.5, 2, 2.5];
  if (maxAxis >= 3) ticks.push(3);

  const axisEl = document.getElementById("lb-axis-header");
  const scale = el("div", { className: "axis-scale" });
  for (const tk of ticks) {
    const p = logFraction(tk, 1.0, maxAxis) * 100;
    scale.append(
      el(
        "span",
        {
          className: `axis-scale-tick${tk === 1 ? " is-parity" : ""}`,
          style: `inset-inline-start: ${p.toFixed(1)}%`,
        },
        tk === 1 ? "English = 1×" : `${tk}×`
      )
    );
  }
  axisEl.replaceChildren(
    el("span", {}, "#"),
    el("span", {}, "Tokenizer"),
    scale,
    el("span", { style: "text-align:end" }, "Median"),
    el("span", {}, "Worst language"),
    el("span", { style: "text-align:end" }, "Above 2×")
  );

  const listEl = document.getElementById("lb-ranked-list");
  listEl.replaceChildren(
    ...rows.map((tok, i) => {
      const s = tok.summary;
      const slug = tokToSlug.get(tok.name);
      const isSelected = slug === state.tokSlug;
      const barPct = logFraction(s.median_premium, 1.0, maxAxis) * 100;

      const metaChildren = [
        el("span", {}, tok.family),
        el(
          "span",
          { className: "cat-tag" },
          el("span", { className: catMarkClass(tok.category), "aria-hidden": "true" }),
          catShortLabel(tok.category)
        ),
      ];

      const idCol = el(
        "div",
        { className: "rank-id" },
        el("div", { className: "rank-name" }, shortTokLabel(tok.name)),
        el("div", { className: "rank-meta" }, ...metaChildren),
        s.nfd_cheaper_because_drops_tones
          ? el(
              "div",
              { className: "row-flag" },
              el("span", { html: iconSvg("alert", 13) }),
              `NFD ${ratioStr(s.yoruba_nfd_vs_nfc)}, cheaper because it drops tone marks (${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}% kept)`
            )
          : null
      );

      const barCol = el(
        "div",
        { className: "log-bar-cell", "aria-hidden": "true" },
        el("span", { className: "log-parity-rule", style: `inset-inline-start:${parityPct.toFixed(1)}%` }),
        el("span", {
          className: "log-bar",
          style: `inline-size:${Math.max(2, barPct).toFixed(1)}%; background:${isSelected ? "var(--accent)" : seqColor(s.median_premium)}`,
        })
      );

      return el(
        "button",
        {
          type: "button",
          className: `rank-row${isSelected ? " is-selected" : ""}`,
          dataset: { tok: slug },
          on: { click: (e) => openDetailSheet(tok, e.currentTarget) },
        },
        el("span", { className: "rank-num" }, i + 1),
        idCol,
        barCol,
        el("span", { className: "rank-val" }, ratioStr(s.median_premium)),
        el(
          "span",
          { className: "rank-worst", title: `${s.max_premium_lang_name}: ${ratioStr(s.max_premium)}` },
          el("strong", {}, ratioStr(s.max_premium)),
          ` ${s.max_premium_lang_name}`
        ),
        el("span", { className: "rank-over2" }, `${s.langs_over_2x} of ${DATA.meta.african_languages} >2×`)
      );
    })
  );
}

function renderFullDesktopTable(rows) {
  const wrap = document.getElementById("lb-full-table-wrap");
  const cols = [
    { key: "name", label: "Tokenizer", type: "string", num: false },
    { key: "median", label: "Median vs EN", type: "number", num: true },
    { key: "mean", label: "Mean vs EN", type: "number", num: true },
    { key: "worst", label: "Worst language", type: "number", num: true },
    { key: "over2x", label: "Above 2×", type: "number", num: true },
    { key: "tone", label: "Yorùbá tone tax", type: "number", num: true },
    { key: "nfd", label: "Yorùbá NFD vs NFC", type: "number", num: true },
    { key: "kept", label: "NFD tones kept", type: "number", num: true },
    { key: "en", label: "EN tokens", type: "number", num: true },
  ];

  const theadRow = el("tr");
  for (const col of cols) {
    const isSorted = state.sort === col.key;
    const th = el("th", {
      scope: "col",
      className: col.num ? "num" : "",
      dataset: { type: col.type, sortKey: col.key },
      "aria-sort": isSorted ? (state.dir === "asc" ? "ascending" : "descending") : null,
    });
    if (SORT_ACCESSORS[col.key]) {
      th.append(
        el(
          "button",
          {
            type: "button",
            commandfor: "full-lb-table",
            command: "--sort",
            "aria-description": "Sortable",
            dataset: { sortKey: col.key },
          },
          col.label,
          el("span", { html: iconSvg(isSorted && state.dir === "desc" ? "chevronDown" : "chevronUp", 13) })
        )
      );
    } else {
      th.textContent = col.label;
    }
    theadRow.append(th);
  }

  const tbody = el(
    "tbody",
    {},
    ...rows.map((tok) => {
      const s = tok.summary;
      const nfdCell = el(
        "td",
        { className: "num", dataset: { value: s.yoruba_nfd_vs_nfc ?? 99 } },
        s.yoruba_nfd_vs_nfc === null ? "n/a" : ratioStr(s.yoruba_nfd_vs_nfc),
        s.nfd_cheaper_because_drops_tones
          ? el("span", { className: "status-note-inline" }, "cheaper because it drops tone marks")
          : null
      );

      const keptCell = el(
        "td",
        { className: `num${s.nfd_drops_tones ? " status-danger-text" : ""}`, dataset: { value: s.yoruba_tone_marks_kept_nfd } },
        `${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}%`
      );

      return el(
        "tr",
        {
          dataset: { tok: tokToSlug.get(tok.name) },
          on: { click: (e) => openDetailSheet(tok, e.currentTarget) },
        },
        el(
          "th",
          { scope: "row", dataset: { value: tok.name } },
          el("span", {}, shortTokLabel(tok.name)),
          el(
            "span",
            { className: "table-sub" },
            `${tok.family} · ${catShortLabel(tok.category)}`
          )
        ),
        el("td", { className: "num", dataset: { value: s.median_premium } }, ratioStr(s.median_premium)),
        el("td", { className: "num", dataset: { value: s.mean_premium } }, ratioStr(s.mean_premium)),
        el(
          "td",
          { className: "num", dataset: { value: s.max_premium } },
          ratioStr(s.max_premium),
          el("span", { className: "table-sub" }, s.max_premium_lang_name)
        ),
        el("td", { className: "num", dataset: { value: s.langs_over_2x } }, `${s.langs_over_2x} / ${DATA.meta.african_languages}`),
        el("td", { className: "num", dataset: { value: s.yoruba_tone_tax } }, ratioStr(s.yoruba_tone_tax)),
        nfdCell,
        keptCell,
        el("td", { className: "num", dataset: { value: s.en_tokens } }, fmtInt.format(s.en_tokens))
      );
    })
  );

  const table = el(
    "table",
    { id: "full-lb-table", className: "data-table" },
    el("caption", {}, `All columns (${rows.length} tokenizers). Click any row for its 56-language breakdown and origin ID.`),
    el("thead", {}, theadRow),
    tbody
  );

  function handleTableSort(btn) {
    const key = btn.dataset.sortKey;
    if (!SORT_ACCESSORS[key]) return;
    if (state.sort === key) {
      state.dir = state.dir === "asc" ? "desc" : "asc";
    } else {
      state.sort = key;
      state.dir = SORT_ACCESSORS[key].defaultDir;
    }
    syncURL(true);
    withTransition(() => {
      // Reorder existing <tr> nodes in place via moveBefore / appendChild
      const acc = SORT_ACCESSORS[state.sort];
      const factor = state.dir === "asc" ? 1 : -1;
      const rowNodes = [...tbody.rows];
      rowNodes.sort((a, b) => {
        const ta = slugToTok.get(a.dataset.tok);
        const tb = slugToTok.get(b.dataset.tok);
        const diff = acc.fn(ta) - acc.fn(tb);
        return diff !== 0 ? factor * diff : collator.compare(ta.name, tb.name);
      });
      for (const r of rowNodes) {
        if (typeof tbody.moveBefore === "function") tbody.moveBefore(r, null);
        else tbody.appendChild(r);
      }
      for (const th of table.tHead.rows[0].cells) {
        if (th.dataset.sortKey === state.sort) {
          th.setAttribute("aria-sort", state.dir === "asc" ? "ascending" : "descending");
        } else {
          th.removeAttribute("aria-sort");
        }
      }
      document.getElementById("lb-sort").value = state.sort;
      document.getElementById("lb-dir-btn").innerHTML = iconSvg(state.dir === "asc" ? "chevronUp" : "chevronDown", 16);
    });
    announce(`Sorted by ${SORT_ACCESSORS[state.sort].label}, ${state.dir === "asc" ? "ascending" : "descending"}`);
  }

  table.addEventListener("command", (event) => {
    if (event.command === "--sort") handleTableSort(event.source);
  });
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
      btn.addEventListener("click", () => handleTableSort(btn));
    }
  }

  wrap.replaceChildren(
    el("div", { className: "table-scroll", tabindex: "0", role: "region", "aria-label": "Full tokenizer comparison table" }, table)
  );
}

// --- DETAIL SHEET (native <dialog>: bottom sheet on phone, side panel on desktop) ---
const detailDialog = document.getElementById("detail-sheet");

function openDetailSheet(tok, invoker) {
  const s = tok.summary;
  const m = DATA.meta;
  document.getElementById("sheet-title").textContent = shortTokLabel(tok.name);
  document.getElementById("sheet-subtitle").textContent =
    `${tok.family} · ${catShortLabel(tok.category)} · added ${tok.added_date}`;

  const body = document.getElementById("sheet-body");
  body.replaceChildren();

  // Origin ID with copy button
  const copyOriginBtn = el("button", {
    type: "button",
    className: "quiet-btn btn-xs",
    html: `${iconSvg("copy", 13)}<span>Copy ID</span>`,
    on: { click: (e) => copyText(tok.origin, e.currentTarget, "Copied") },
  });
  body.append(el("div", { className: "sheet-origin" }, el("code", {}, tok.origin), copyOriginBtn));

  // Equivalence note if any
  if (tok.equivalence_note) {
    body.append(el("div", { className: "note-block" }, el("p", {}, tok.equivalence_note)));
  }

  // Tone-drop warning if applicable
  if (s.nfd_cheaper_because_drops_tones) {
    body.append(
      el(
        "div",
        { className: "row-flag", style: "margin:0; padding:0.55rem 0.7rem; font-size:0.8rem;" },
        el("span", { html: iconSvg("alert", 15) }),
        `Yorùbá NFD ratio (${ratioStr(s.yoruba_nfd_vs_nfc)}) is cheaper only because this tokenizer drops tone marks (${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}% kept).`
      )
    );
  }

  // Key facts grid
  const facts = [
    ["Median African premium", ratioStr(s.median_premium)],
    ["Languages above 2×", `${s.langs_over_2x} of ${m.african_languages}`],
    ["English baseline", `${fmtInt.format(s.en_tokens)} tok (${s.en_bytes_per_token.toFixed(2)} B/tok)`],
    ["Worst language", `${ratioStr(s.max_premium)} (${s.max_premium_lang_name})`],
    ["Yorùbá tone tax", ratioStr(s.yoruba_tone_tax)],
    ["Yorùbá NFD vs NFC", s.yoruba_nfd_vs_nfc === null ? "n/a" : ratioStr(s.yoruba_nfd_vs_nfc)],
    ["Igbo NFD vs NFC", s.igbo_nfd_vs_nfc === null ? "n/a" : ratioStr(s.igbo_nfd_vs_nfc)],
    ["Hausa NFD vs NFC", s.hausa_nfd_vs_nfc === null ? "n/a" : ratioStr(s.hausa_nfd_vs_nfc)],
    ["Yorùbá tones kept (NFC)", `${(s.yoruba_tone_marks_kept_nfc * 100).toFixed(1)}%`],
    ["Yorùbá tones kept (NFD)", `${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}%`],
  ];
  body.append(
    el(
      "div",
      { className: "sheet-facts" },
      ...facts.map(([k, v]) =>
        el("div", { className: "sheet-fact" }, el("div", { className: "sheet-fact-k" }, k), el("div", { className: "sheet-fact-v" }, v))
      )
    )
  );

  // Lazy-rendered 56-language sorted bar list for this tokenizer
  const langSection = el("div", {});
  langSection.append(
    el("div", { className: "sheet-section-title" }, `All ${m.african_languages} African languages (log scale, 1× to 11×)`)
  );
  const filterInput = el("input", {
    type: "search",
    placeholder: "Filter languages in this tokenizer",
    style:
      "inline-size:100%; min-block-size:34px; padding:0.35rem 0.65rem; margin-block-end:0.55rem; border-radius:6px; border:1px solid var(--line-2); background:var(--surface); color:var(--ink); font-size:0.83rem;",
  });
  const langList = el("div", { className: "sheet-lang-list" });
  const sortedLangs = DATA.languages
    .filter((l) => l.is_african && tok.langs[l.code])
    .sort((a, b) => tok.langs[b.code].premium - tok.langs[a.code].premium);

  function drawSheetLangs(q) {
    const term = q.trim().toLowerCase();
    const subset = term
      ? sortedLangs.filter((l) => `${l.name} ${l.code} ${l.script_name}`.toLowerCase().includes(term))
      : sortedLangs;
    langList.replaceChildren(
      ...subset.map((l) => {
        const st = tok.langs[l.code];
        const pct = logFraction(st.premium, 1.0, 11.0) * 100;
        const isCurrent = l.code === state.lang;
        return el(
          "button",
          {
            type: "button",
            className: "sheet-lang-row",
            on: {
              click: () => {
                detailDialog.close();
                state.tokSlug = tokToSlug.get(tok.name);
                state.lang = l.code;
                switchView("languages", true);
              },
            },
          },
          el("span", { className: "sheet-lang-name" }, l.name),
          el(
            "span",
            { className: "log-bar-cell", style: "block-size:14px", "aria-hidden": "true" },
            el("span", { className: "log-parity-rule", style: "inset-inline-start:0%" }),
            el("span", {
              className: "log-bar",
              style: `inline-size:${Math.max(2, pct).toFixed(1)}%; background:${isCurrent ? "var(--accent)" : seqColor(st.premium)}`,
            })
          ),
          el("span", { className: "mono", style: "text-align:end; color:var(--ink); font-weight:600" }, ratioStr(st.premium))
        );
      })
    );
  }
  filterInput.addEventListener("input", () => drawSheetLangs(filterInput.value));
  drawSheetLangs("");
  langSection.append(filterInput, langList);
  body.append(langSection);

  detailDialog._invoker = invoker;
  detailDialog.showModal();
  document.getElementById("sheet-close").focus();
}

function initDetailSheet() {
  const closeBtn = document.getElementById("sheet-close");
  closeBtn.innerHTML = iconSvg("close", 18);
  closeBtn.addEventListener("click", () => detailDialog.close());

  detailDialog.addEventListener("close", () => {
    detailDialog.returnValue = "";
    if (detailDialog._invoker && typeof detailDialog._invoker.focus === "function") {
      detailDialog._invoker.focus();
    }
  });

  // Light-dismiss pointer fallback where dialog closedBy is not natively supported
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = detailDialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    detailDialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e);
    });
    detailDialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e)) detailDialog.close();
    });
  }
}

// --- VIEW 2: LANGUAGES ---
function renderLanguagesView() {
  const lang = currentLang();
  const tok = currentTok();

  // Sync script select
  const scriptSel = document.getElementById("lang-script-filter");
  scriptSel.value = state.script;

  // Searchable language combobox trigger inside Languages view
  const comboHost = document.getElementById("lang-view-combo-host");
  comboHost.replaceChildren(
    el(
      "button",
      {
        type: "button",
        className: "combo-trigger",
        style: "min-block-size:34px; font-size:0.88rem; padding:0.25rem 0.65rem;",
        "aria-haspopup": "listbox",
        "aria-expanded": "false",
        on: {
          click: (e) =>
            openCombobox({
              trigger: e.currentTarget,
              items: langComboItems(state.script),
              selectedValue: state.lang,
              placeholder: "Search African languages",
              onSelect: (code) => {
                state.lang = code;
                syncURL(true);
                withTransition(() => {
                  renderHero();
                  renderLanguagesView();
                });
              },
            }),
        },
      },
      el("span", { html: iconSvg("language", 15) }),
      el("span", { className: "combo-trigger-text" }, lang.name.includes("(") ? lang.name : `${lang.name} (${lang.script_name})`),
      el("span", { html: iconSvg("chevronDown", 14) })
    )
  );

  // Quick picks (Nigerian languages + Swahili, Amharic, Tamasheq Tifinagh)
  const picksEl = document.getElementById("lang-quick-picks");
  picksEl.replaceChildren(
    el("span", {}, "Quick picks (Nigeria & key scripts):"),
    ...QUICK_PICKS.map((q) => {
      const l = langByCode.get(q.code);
      if (!l) return null;
      return el(
        "button",
        {
          type: "button",
          className: "quick-pick-btn",
          "aria-pressed": String(l.code === state.lang),
          on: {
            click: () => {
              state.lang = l.code;
              state.script = "all";
              syncURL(true);
              withTransition(() => {
                renderHero();
                renderLanguagesView();
              });
            },
          },
        },
        l.name
      );
    })
  );

  // Plain-English cost estimator (computed from real FLORES chars/token + measured language premium)
  updateCostSentence();

  // Caption & sorted bar chart across all 17 tokenizers
  document.getElementById("lang-chart-caption").textContent =
    `${lang.name} (${lang.code}, ${lang.script_name}) across all ${DATA.tokenizers.length} tokenizers (log scale 1× to 11×, English = 1.00×)`;

  const sorted = [...DATA.tokenizers]
    .filter((t) => t.langs[lang.code])
    .sort((a, b) => a.langs[lang.code].premium - b.langs[lang.code].premium);

  const chartHost = document.getElementById("lang-bar-chart");
  const tableHost = document.getElementById("lang-alt-table-wrap");
  const tableBtn = document.getElementById("lang-table-toggle");
  tableBtn.setAttribute("aria-pressed", String(state.langTable));

  if (state.langTable) {
    chartHost.hidden = true;
    tableHost.hidden = false;
    const tbl = el(
      "table",
      { className: "data-table" },
      el("caption", {}, `${lang.name} (${lang.code}) under all ${sorted.length} tokenizers, 1,012 FLORES-200 devtest sentences (NFC).`),
      el(
        "thead",
        {},
        el(
          "tr",
          {},
          el("th", { scope: "col" }, "Tokenizer"),
          el("th", { scope: "col" }, "Group"),
          el("th", { scope: "col", className: "num" }, "Premium vs EN"),
          el("th", { scope: "col", className: "num" }, "Effective 128K"),
          el("th", { scope: "col", className: "num" }, "Bytes / tok"),
          el("th", { scope: "col", className: "num" }, "Non-ASCII split"),
          el("th", { scope: "col", className: "num" }, "Tokens")
        )
      ),
      el(
        "tbody",
        {},
        ...sorted.map((t) => {
          const st = t.langs[lang.code];
          return el(
            "tr",
            { on: { click: (e) => openDetailSheet(t, e.currentTarget) } },
            el("th", { scope: "row" }, shortTokLabel(t.name)),
            el("td", {}, catShortLabel(t.category)),
            el("td", { className: "num" }, ratioStr(st.premium)),
            el("td", { className: "num" }, fmtInt.format(Math.round(st.effective_context))),
            el("td", { className: "num" }, st.bytes_per_token.toFixed(2)),
            el("td", { className: "num" }, `${(st.split_nonascii * 100).toFixed(1)}%`),
            el("td", { className: "num" }, fmtInt.format(st.tokens))
          );
        })
      )
    );
    tableHost.replaceChildren(el("div", { className: "table-scroll", tabindex: "0", role: "region", "aria-label": `${lang.name} tokenizer comparison table` }, tbl));
    return;
  }

  chartHost.hidden = false;
  tableHost.hidden = true;

  // Shared log scale axis header (1x to 11x)
  const ticks = [1, 1.5, 2, 3, 5, 10];
  const axisRow = el("div", { className: "lang-bar-row lang-axis-row", style: "cursor:default; padding-block-end:0.4rem; border-block-end:1px solid var(--line-1);" });
  axisRow.append(el("span", { className: "lang-axis-label", style: "font-size:0.74rem; color:var(--ink-3)" }, "Tokenizer"));
  const axisScale = el("div", { className: "axis-scale" });
  for (const tk of ticks) {
    const p = logFraction(tk, 1.0, 11.0) * 100;
    axisScale.append(
      el(
        "span",
        {
          className: `axis-scale-tick${tk === 1 ? " is-parity" : ""}${tk === 1.5 ? " axis-tick-mid" : ""}`,
          style: `inset-inline-start:${p.toFixed(1)}%`,
        },
        tk === 1 ? "English = 1×" : `${tk}×`
      )
    );
  }
  axisRow.append(axisScale, el("span", { className: "lang-axis-label", style: "font-size:0.74rem; color:var(--ink-3); text-align:end" }, "Premium"));

  const list = el("div", { className: "lang-bar-list" }, axisRow);
  for (const t of sorted) {
    const st = t.langs[lang.code];
    const pct = logFraction(st.premium, 1.0, 11.0) * 100;
    const isSel = tokToSlug.get(t.name) === state.tokSlug;
    const rowBtn = el(
      "button",
      {
        type: "button",
        className: `lang-bar-row${isSel ? " is-selected" : ""}`,
        on: {
          click: (e) => openDetailSheet(t, e.currentTarget),
          pointerenter: (e) =>
            showTooltip(e.currentTarget, `${shortTokLabel(t.name)} on ${lang.name}`, [
              { text: `${ratioStr(st.premium)} English`, cls: "tt-val" },
              { text: `128K window holds ${fmtInt.format(Math.round(st.effective_context))} EN-eq tokens` },
              { text: `${st.bytes_per_token.toFixed(2)} bytes/tok · ${(st.split_nonascii * 100).toFixed(1)}% non-ASCII split` },
            ]),
          pointerleave: hideTooltip,
          blur: hideTooltip,
        },
      },
      el("span", { className: "lang-bar-name" }, shortTokLabel(t.name)),
      el(
        "span",
        { className: "log-bar-cell", style: "block-size:18px", "aria-hidden": "true" },
        el("span", { className: "log-parity-rule", style: "inset-inline-start:0%" }),
        el("span", {
          className: "log-bar",
          style: `inline-size:${Math.max(2, pct).toFixed(1)}%; background:${isSel ? "var(--accent)" : seqColor(st.premium)}`,
        })
      ),
      el("span", { className: "lang-bar-val" }, ratioStr(st.premium))
    );
    list.append(rowBtn);
  }
  chartHost.replaceChildren(list);
}

function updateCostSentence() {
  const lang = currentLang();
  const tok = currentTok();
  const en = tok.langs.eng_Latn;
  const st = tok.langs[lang.code];
  const priceInput = document.getElementById("example-price");
  if (document.activeElement !== priceInput) {
    priceInput.value = state.price.toFixed(2);
  }
  // 1,000 English words ≈ 6,000 chars -> tokens derived from real FLORES chars_per_token
  const enTokensPer1kWords = 6000 / en.chars_per_token;
  const enDollars = (enTokensPer1kWords / 1_000_000) * state.price;
  const langDollars = enDollars * st.premium;
  const fmtMoney = (v) => (v < 0.01 ? `$${v.toFixed(4)}` : `$${v.toFixed(3)}`);

  const out = document.getElementById("cost-sentence");
  out.replaceChildren(
    "1,000 English words ≈ ",
    el("strong", {}, fmtMoney(enDollars)),
    `; the same text in ${lang.name} ≈ `,
    el("strong", {}, fmtMoney(langDollars)),
    ` under ${shortTokLabel(tok.name)} (${ratioStr(st.premium)}).`
  );
}

// --- VIEW 3: TONE & UNICODE ---
function renderToneView() {
  for (const btn of document.querySelectorAll("#tone-form-toggle [role='radio']")) {
    const active = btn.dataset.form === state.toneForm;
    btn.setAttribute("aria-checked", String(active));
    btn.tabIndex = active ? 0 : -1;
  }

  // 1. Real Yorùbá minimal-triplet splits from data.json.tone_examples
  const grid = document.getElementById("triplet-grid");
  const ex = DATA.tone_examples;
  if (ex && ex.tokenizers) {
    const words = ex.words;
    grid.replaceChildren(
      ...ex.tokenizers.map((t) => {
        const bucket = t[state.toneForm];
        const hoe = bucket.hoe;
        const veh = bucket.vehicle;
        const hus = bucket.husband;
        const collapsed =
          hoe.decoded.normalize("NFC") === hus.decoded.normalize("NFC") ||
          veh.decoded.normalize("NFC") === hus.decoded.normalize("NFC");

        return el(
          "article",
          { className: `triplet-card${collapsed ? " is-lossy" : ""}` },
          el(
            "div",
            { className: "triplet-card-head" },
            el("span", { className: "triplet-card-title" }, shortTokLabel(t.name)),
            collapsed
              ? el("span", { className: "triplet-card-note" }, "drops tones: all 3 decode as ọkọ (husband)")
              : null
          ),
          ...words.map((w) => {
            const r = bucket[w.id];
            const lostTone = w.id !== "stripped" && r.decoded.normalize("NFC") !== w.word.normalize("NFC");
            return el(
              "div",
              { className: "triplet-word-row" },
              el(
                "div",
                { className: "triplet-word-meta" },
                el("span", { className: "triplet-word-form" }, w.word),
                el("span", { className: "triplet-word-gloss" }, w.gloss)
              ),
              el(
                "div",
                { className: "tok-pieces" },
                ...r.pieces.map((pc) => {
                  const isByte = Boolean(pc.byte_split || pc.hex);
                  let txt;
                  let title = null;
                  if (isByte) {
                    if (pc.hex) {
                      txt = `0x${pc.hex}`;
                    } else if (pc.raw && pc.raw.length === 1 && pc.raw.charCodeAt(0) <= 255) {
                      txt = `0x${pc.raw.charCodeAt(0).toString(16).toUpperCase().padStart(2, "0")}`;
                    } else {
                      txt = pc.raw || "?";
                    }
                    title = "Raw UTF-8 byte token";
                  } else {
                    const rawText = pc.text || "";
                    // Prefix standalone Unicode combining marks with dotted circle for legible rendering
                    txt = /^[\u0300-\u036f]+$/.test(rawText) ? `\u25CC${rawText}` : rawText;
                  }
                  return el("span", { className: `tok-piece${isByte ? " is-byte" : ""}`, title }, txt);
                }),
                lostTone ? el("span", { className: "triplet-decoded-loss" }, `-> ${r.decoded}`) : null
              ),
              el("span", { className: "triplet-count" }, `${r.count} tok`)
            );
          })
        );
      })
    );
  }

  // 2. Per-tokenizer Tone tax + NFD tax dot plot (with "Show as table" toggle)
  const m = DATA.meta;
  const bloomTok = DATA.tokenizers.find((t) => t.name === "BLOOM");
  const bloomClause = bloomTok ? ` (all tokenizers except BLOOM at ${ratioStr(bloomTok.summary.yoruba_tone_tax)})` : "";
  document.getElementById("tone-dot-lede").textContent =
    `Yorùbá tone tax runs from ${m.yoruba_tone_tax_min.toFixed(2)}× to ${m.yoruba_tone_tax_max.toFixed(2)}×${bloomClause}, and NFD Unicode adds up to ${m.yoruba_nfd_tax_max.toFixed(2)}×. Any NFD ratio below 1.00× is flagged when it drops tone marks.`;

  const dotWrap = document.getElementById("tone-dot-wrap");
  const altWrap = document.getElementById("tone-alt-table-wrap");
  const toggleBtn = document.getElementById("tone-table-toggle");
  toggleBtn.setAttribute("aria-pressed", String(state.toneTable));

  const sortedTone = [...DATA.tokenizers].sort((a, b) => b.summary.yoruba_tone_tax - a.summary.yoruba_tone_tax);

  if (state.toneTable) {
    dotWrap.hidden = true;
    altWrap.hidden = false;
    const tbl = el(
      "table",
      { className: "data-table" },
      el("caption", {}, `Yorùbá tone-mark tax, NFD vs NFC ratio, and tone marks preserved across ${fmtInt.format(m.sentences)} FLORES-200 ${m.split} sentences.`),
      el(
        "thead",
        {},
        el(
          "tr",
          {},
          el("th", { scope: "col" }, "Tokenizer"),
          el("th", { scope: "col", className: "num" }, "Tone tax (NFC / stripped)"),
          el("th", { scope: "col", className: "num" }, "NFD / NFC"),
          el("th", { scope: "col", className: "num" }, "Tones kept (NFC)"),
          el("th", { scope: "col", className: "num" }, "Tones kept (NFD)")
        )
      ),
      el(
        "tbody",
        {},
        ...sortedTone.map((t) => {
          const s = t.summary;
          return el(
            "tr",
            { on: { click: (e) => openDetailSheet(t, e.currentTarget) } },
            el("th", { scope: "row" }, shortTokLabel(t.name)),
            el("td", { className: "num" }, ratioStr(s.yoruba_tone_tax)),
            el(
              "td",
              { className: "num" },
              s.yoruba_nfd_vs_nfc === null ? "n/a" : ratioStr(s.yoruba_nfd_vs_nfc),
              s.nfd_cheaper_because_drops_tones
                ? el("span", { className: "status-note-inline" }, "cheaper because it drops tone marks")
                : null
            ),
            el("td", { className: "num" }, `${(s.yoruba_tone_marks_kept_nfc * 100).toFixed(1)}%`),
            el(
              "td",
              { className: `num${s.nfd_drops_tones ? " status-danger-text" : ""}` },
              `${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}%`
            )
          );
        })
      )
    );
    altWrap.replaceChildren(el("div", { className: "table-scroll", tabindex: "0", role: "region", "aria-label": "Tone and Unicode table" }, tbl));
  } else {
    dotWrap.hidden = false;
    altWrap.hidden = true;
    const minX = 0.82;
    const maxX = 2.25;
    const xPct = (v) => logFraction(v, minX, maxX) * 100;
    const parityP = xPct(1.0);

    const legend = el(
      "div",
      { className: "dot-legend" },
      el("span", { className: "dot-legend-item" }, el("span", { className: "legend-swatch", style: "background:var(--seq-3)" }), "Yorùbá tone tax (NFC vs stripped)"),
      el("span", { className: "dot-legend-item" }, el("span", { className: "legend-swatch is-hollow" }), "Yorùbá NFD vs NFC ratio"),
      el("span", { className: "dot-legend-item" }, el("span", { className: "legend-swatch", style: "background:var(--status-danger)" }), "NFD ratio drops tone marks")
    );

    const axis = el("div", { className: "tone-dot-row", style: "border-block-end:1px solid var(--line-1); padding-block-end:0.4rem;" });
    axis.append(el("span", { style: "font-size:0.74rem; color:var(--ink-3)" }, "Tokenizer"));
    const sc = el("div", { className: "axis-scale" });
    for (const tk of [0.9, 1.0, 1.25, 1.5, 2.0]) {
      sc.append(
        el(
          "span",
          {
            className: `axis-scale-tick${tk === 1 ? " is-parity" : ""}`,
            style: `inset-inline-start:${xPct(tk).toFixed(1)}%`,
          },
          tk === 1 ? "1.0×" : `${tk}×`
        )
      );
    }
    axis.append(sc, el("span", { style: "font-size:0.74rem; color:var(--ink-3); text-align:end" }, "Tone / NFD"));

    const plotRows = sortedTone.map((t) => {
      const s = t.summary;
      const toneP = xPct(s.yoruba_tone_tax);
      const nfdVal = s.yoruba_nfd_vs_nfc;
      const nfdP = nfdVal !== null ? xPct(nfdVal) : null;

      const track = el("div", { style: "position:relative; block-size:20px; display:flex; align-items:center;" });
      track.append(el("span", { className: "log-parity-rule", style: `inset-inline-start:${parityP.toFixed(1)}%` }));

      // Connector line between tone tax and NFD tax
      if (nfdP !== null) {
        const lo = Math.min(toneP, nfdP);
        const hi = Math.max(toneP, nfdP);
        track.append(
          el("span", {
            style: `position:absolute; inset-inline-start:${lo.toFixed(1)}%; inline-size:${(hi - lo).toFixed(1)}%; block-size:1.5px; background:var(--line-2);`,
          })
        );
      }

      const openToneTip = (target) =>
        showTooltip(target, shortTokLabel(t.name), [
          { text: `Tone tax: ${ratioStr(s.yoruba_tone_tax)}`, cls: "tt-val" },
          { text: `NFD vs NFC: ${nfdVal !== null ? ratioStr(nfdVal) : "n/a"} · NFD tones kept: ${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}%` },
        ]);

      const toneDot = el(
        "button",
        {
          type: "button",
          className: "tone-dot-hit",
          "aria-label": `${shortTokLabel(t.name)} Yorùbá tone tax: ${ratioStr(s.yoruba_tone_tax)}`,
          style: `inset-inline-start:${toneP.toFixed(1)}%;`,
          on: {
            pointerenter: (e) => openToneTip(e.currentTarget),
            focus: (e) => openToneTip(e.currentTarget),
            pointerleave: hideTooltip,
            blur: hideTooltip,
            click: (e) => openDetailSheet(t, e.currentTarget),
          },
        },
        el("span", { className: "tone-dot-vis", style: "border:2px solid var(--surface); background:var(--seq-3);" })
      );
      track.append(toneDot);

      if (nfdP !== null) {
        const openNfdTip = (target) =>
          showTooltip(target, `${shortTokLabel(t.name)} (NFD)`, [
            { text: `NFD vs NFC: ${ratioStr(nfdVal)}`, cls: "tt-val" },
            {
              text: s.nfd_cheaper_because_drops_tones
                ? `Cheaper because it drops tone marks (${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}% kept)`
                : `Tones kept on NFD: ${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}%`,
            },
          ]);

        const nfdDot = el(
          "button",
          {
            type: "button",
            className: "tone-dot-hit",
            "aria-label": `${shortTokLabel(t.name)} Yorùbá NFD vs NFC: ${ratioStr(nfdVal)}${s.nfd_cheaper_because_drops_tones ? ", cheaper because it drops tone marks" : ""}`,
            style: `inset-inline-start:${nfdP.toFixed(1)}%;`,
            on: {
              pointerenter: (e) => openNfdTip(e.currentTarget),
              focus: (e) => openNfdTip(e.currentTarget),
              pointerleave: hideTooltip,
              blur: hideTooltip,
              click: (e) => openDetailSheet(t, e.currentTarget),
            },
          },
          el("span", {
            className: "tone-dot-vis",
            style: `border:2px solid ${s.nfd_drops_tones ? "var(--status-danger)" : "var(--seq-3)"}; background:${s.nfd_drops_tones ? "var(--status-danger)" : "var(--surface)"};`,
          })
        );
        track.append(nfdDot);
      }

      const nameBlock = el(
        "div",
        { style: "min-inline-size:0;" },
        el("div", { className: "tone-dot-name" }, shortTokLabel(t.name)),
        s.nfd_cheaper_because_drops_tones
          ? el("span", { className: "status-note-inline" }, `cheaper because it drops tone marks (${(s.yoruba_tone_marks_kept_nfd * 100).toFixed(1)}% kept)`)
          : null
      );

      return el(
        "div",
        { className: "tone-dot-row" },
        nameBlock,
        track,
        el("span", { className: "tone-dot-nums" }, `${ratioStr(s.yoruba_tone_tax)} / ${nfdVal !== null ? ratioStr(nfdVal) : "n/a"}`)
      );
    });

    dotWrap.replaceChildren(legend, axis, ...plotRows);
  }

  // 3. Real-world non-NFC prevalence table
  const prevWrap = document.getElementById("prevalence-wrap");
  const prev = DATA.unicode_forms?.prevalence || {};
  const prevTbl = el(
    "table",
    { className: "data-table" },
    el("caption", {}, "Share of lines not in composed Unicode NFC in FLORES-200 devtest and AfriBERTa corpora."),
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", { scope: "col" }, "Corpus split"),
        el("th", { scope: "col", className: "num" }, "Lines"),
        el("th", { scope: "col", className: "num" }, "Not in NFC"),
        el("th", { scope: "col", className: "num" }, "With tone marks"),
        el("th", { scope: "col", className: "num" }, "Toned lines not in NFC")
      )
    ),
    el(
      "tbody",
      {},
      ...Object.entries(PREVALENCE_LABELS)
        .filter(([k]) => prev[k])
        .map(([k, label]) => {
          const r = prev[k];
          return el(
            "tr",
            {},
            el("th", { scope: "row" }, label),
            el("td", { className: "num" }, fmtInt.format(r.lines)),
            el("td", { className: "num" }, `${(r.not_nfc * 100).toFixed(1)}%`),
            el("td", { className: "num" }, `${(r.lines_with_tone_marks * 100).toFixed(1)}%`),
            el("td", { className: "num" }, `${(r.toned_lines_not_nfc * 100).toFixed(1)}%`)
          );
        })
    )
  );
  prevWrap.replaceChildren(el("div", { className: "table-scroll", tabindex: "0", role: "region", "aria-label": "Non-NFC prevalence table" }, prevTbl));
}

// --- VIEW 4: METHOD ---
function renderMethodView() {
  const m = DATA.meta;
  document.getElementById("method-measured-copy").textContent =
    `DELPHI-0 currently tracks ${m.tokenizer_count} tokenizers across all ${m.african_languages} African languages in FLORES-200 plus English (${fmtInt.format(m.sentences)} parallel ${m.split} sentences, NFC). Last updated ${m.updated_utc}.`;
  const protoCorpus = document.getElementById("method-protocol-corpus");
  if (protoCorpus) {
    protoCorpus.textContent = `FLORES-200 ${m.split} (CC BY-SA 4.0), ${fmtInt.format(m.sentences)} sentences translated from the same English source into all ${m.african_languages} African languages in FLORES-200.`;
  }

  const links = [
    ["PROMETHEUS v2 paper (PDF)", PAPER_URL],
    ["CHECKS.md (113/113 claims recomputed from results)", m.links.checks],
    ["ERRATA.md (public corrections to PROMETHEUS v1)", m.links.errata],
    ["DELPHI-0 dataset on Hugging Face (CSVs + JSON)", m.links.dataset],
    ["PROMETHEUS v2 checkpoints (42 models on Hugging Face)", m.links.models],
    ["Code repository on GitHub", m.links.github],
  ];
  const ul = document.getElementById("artifact-links");
  ul.replaceChildren(
    ...links.map(([label, href]) =>
      el(
        "li",
        {},
        el("a", { href, target: "_blank", rel: "noopener noreferrer" }, el("span", {}, label), el("span", { html: iconSvg("external", 14) }))
      )
    )
  );
}

// --- View switcher (View Transitions + lazy view render + URL sync) ---
function switchView(nextView, pushHistory) {
  if (!["leaderboard", "languages", "tone", "method"].includes(nextView)) nextView = "leaderboard";
  state.view = nextView;
  syncURL(pushHistory);
  withTransition(() => {
    for (const tab of document.querySelectorAll("#view-tabs [role='tab']")) {
      const active = tab.dataset.view === state.view;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    for (const panel of document.querySelectorAll(".view-panel")) {
      panel.hidden = panel.id !== `panel-${state.view}`;
    }
    renderActiveView();
  });
}

function renderActiveView() {
  renderedViews.add(state.view);
  if (state.view === "leaderboard") renderLeaderboardView();
  else if (state.view === "languages") renderLanguagesView();
  else if (state.view === "tone") renderToneView();
  else if (state.view === "method") renderMethodView();
}

// --- Static icon injection & event wiring ---
function wireUI() {
  // Single PAPER_URL applied everywhere
  document.getElementById("nav-paper").href = PAPER_URL;
  document.getElementById("mobile-paper-link").href = PAPER_URL;

  // Inject Hugeicons into chrome
  document.getElementById("nav-submit").insertAdjacentHTML("beforeend", iconSvg("external", 14));
  document.getElementById("mobile-submit").insertAdjacentHTML("beforeend", iconSvg("external", 14));
  document.getElementById("method-submit-btn").insertAdjacentHTML("beforeend", iconSvg("external", 15));
  document.getElementById("mobile-menu-trigger").innerHTML = iconSvg("more", 18);
  document.getElementById("search-icon-slot").innerHTML = iconSvg("search", 15);
  document.getElementById("lb-search-clear").innerHTML = iconSvg("close", 14);
  document.getElementById("price-dec").innerHTML = iconSvg("minus", 14);
  document.getElementById("price-inc").innerHTML = iconSvg("plus", 14);
  const copyViewBtn = document.getElementById("copy-view-link");
  copyViewBtn.insertAdjacentHTML("afterbegin", iconSvg("link", 14));

  // Scroll glass state on topbar
  const topbar = document.getElementById("topbar");
  const onScroll = () => topbar.classList.toggle("is-scrolled", window.scrollY > 8);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Mobile popover menu fallback when Invoker Commands or native popover are absent
  const menuTrigger = document.getElementById("mobile-menu-trigger");
  const menuPop = document.getElementById("mobile-menu");
  menuPop.addEventListener("toggle", (e) => {
    menuTrigger.setAttribute("aria-expanded", String(e.newState === "open"));
  });
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    menuTrigger.addEventListener("click", () => {
      if (typeof menuPop.togglePopover === "function") menuPop.togglePopover();
      else menuPop.hidden = !menuPop.hidden;
    });
  }

  // Copy link to current view
  copyViewBtn.addEventListener("click", () => copyText(buildShareURL(), copyViewBtn, "Link copied"));
  document.getElementById("mobile-copy-link").addEventListener("click", (e) => {
    copyText(buildShareURL(), e.currentTarget, "Link copied");
    if (typeof menuPop.hidePopover === "function") menuPop.hidePopover();
  });

  // Main view tabs (roving tabindex)
  wireRovingGroup(document.getElementById("view-tabs"), "[role='tab']", (tab) => {
    switchView(tab.dataset.view, true);
  });

  // Hero "Show as table" toggle
  document.getElementById("hero-table-toggle").addEventListener("click", () => {
    state.heroTable = !state.heroTable;
    renderHeroAltTable(currentTok(), currentLang());
  });

  // Leaderboard group filter (roving tabindex)
  wireRovingGroup(document.getElementById("group-filter"), "[role='radio']", (btn) => {
    state.group = btn.dataset.group;
    syncURL(true);
    withTransition(() => renderLeaderboardView());
  });

  // Leaderboard search
  const lbSearch = document.getElementById("lb-search");
  lbSearch.addEventListener("input", () => {
    state.q = lbSearch.value;
    syncURL(false);
    renderLeaderboardView();
  });
  document.getElementById("lb-search-clear").addEventListener("click", () => {
    state.q = "";
    syncURL(false);
    renderLeaderboardView();
    lbSearch.focus();
  });
  document.getElementById("lb-reset-filters").addEventListener("click", () => {
    state.q = "";
    state.group = "all";
    syncURL(true);
    withTransition(() => renderLeaderboardView());
    lbSearch.focus();
  });

  // Leaderboard sort & direction
  document.getElementById("lb-sort").addEventListener("change", (e) => {
    state.sort = e.target.value;
    state.dir = SORT_ACCESSORS[state.sort].defaultDir;
    syncURL(true);
    withTransition(() => renderLeaderboardView());
    announce(`Sorted by ${SORT_ACCESSORS[state.sort].label}`);
  });
  document.getElementById("lb-dir-btn").addEventListener("click", () => {
    state.dir = state.dir === "asc" ? "desc" : "asc";
    syncURL(true);
    withTransition(() => renderLeaderboardView());
    announce(`Sort direction ${state.dir === "asc" ? "ascending" : "descending"}`);
  });

  // Leaderboard "All columns" toggle
  document.getElementById("lb-columns-toggle").addEventListener("click", () => {
    state.allCols = !state.allCols;
    syncURL(true);
    withTransition(() => renderLeaderboardView());
  });

  // Languages view script filter, table toggle, & cost stepper
  document.getElementById("lang-script-filter").addEventListener("change", (e) => {
    state.script = e.target.value;
    const allowed = DATA.languages.filter((l) => l.is_african && (state.script === "all" || l.script === state.script));
    if (allowed.length && !allowed.some((l) => l.code === state.lang)) {
      state.lang = allowed[0].code;
    }
    syncURL(true);
    withTransition(() => {
      renderHero();
      renderLanguagesView();
    });
  });

  document.getElementById("lang-table-toggle").addEventListener("click", () => {
    state.langTable = !state.langTable;
    renderLanguagesView();
  });

  const priceInput = document.getElementById("example-price");
  const adjustPrice = (delta) => {
    state.price = Math.max(0, Math.round((state.price + delta) * 100) / 100);
    priceInput.value = state.price.toFixed(2);
    updateCostSentence();
  };
  document.getElementById("price-dec").addEventListener("click", () => adjustPrice(-0.5));
  document.getElementById("price-inc").addEventListener("click", () => adjustPrice(0.5));
  priceInput.addEventListener("input", () => {
    const v = parseFloat(priceInput.value);
    if (!Number.isNaN(v) && v >= 0 && v <= 10000) {
      state.price = v;
      updateCostSentence();
    }
  });

  // Tone view NFC/NFD toggle & table toggle
  wireRovingGroup(document.getElementById("tone-form-toggle"), "[role='radio']", (btn) => {
    state.toneForm = btn.dataset.form;
    syncURL(false);
    withTransition(() => renderToneView());
  });
  document.getElementById("tone-table-toggle").addEventListener("click", () => {
    state.toneTable = !state.toneTable;
    renderToneView();
  });

  // Method copy buttons
  document.getElementById("copy-cli-btn").addEventListener("click", (e) => {
    copyText(document.getElementById("cli-snippet").textContent, e.currentTarget, "Copied");
  });
  document.getElementById("copy-bib-btn").addEventListener("click", (e) => {
    copyText(document.getElementById("bib-snippet").textContent, e.currentTarget, "Copied");
  });

  // Re-layout beeswarm on viewport resize (debounced)
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (DATA && !state.heroTable) renderBeeswarm(currentTok(), currentLang());
    }, 120);
  });

  // Browser Back / Forward navigation
  window.addEventListener("popstate", () => {
    if (!DATA) return;
    readStateFromURL();
    renderHero();
    switchView(state.view, false);
  });

  initComboboxEvents();
  initDetailSheet();
}

async function boot() {
  initTheme();
  wireUI();
  try {
    const res = await fetch("data.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    DATA = await res.json();
    for (const l of DATA.languages) langByCode.set(l.code, l);
    for (const t of DATA.tokenizers) {
      const slug = slugifyTok(t.name);
      slugToTok.set(slug, t);
      tokToSlug.set(t.name, slug);
    }
    readStateFromURL();
    syncURL(false);
    renderHero();
    // Apply initial active view cleanly (no transition on first paint)
    for (const tab of document.querySelectorAll("#view-tabs [role='tab']")) {
      const active = tab.dataset.view === state.view;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    for (const panel of document.querySelectorAll(".view-panel")) {
      panel.hidden = panel.id !== `panel-${state.view}`;
    }
    renderActiveView();
  } catch (err) {
    document.getElementById("hero-sentence").textContent = `Could not load DELPHI-0 benchmark data (${err.message}).`;
  }
}

boot();
