(() => {
  "use strict";

  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
  const fmtInt = new Intl.NumberFormat("en-US");
  const statusEl = document.getElementById("sort-status");

  const QUICK_LANGS = [
    "yor_Latn",
    "hau_Latn",
    "ibo_Latn",
    "swh_Latn",
    "amh_Ethi",
    "zul_Latn",
    "som_Latn",
    "taq_Tfng",
    "tzm_Tfng",
    "tir_Ethi",
    "arz_Arab",
    "wol_Latn",
  ];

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

  let DATA = null;
  let activeCategory = "all";
  let activeSearch = "";
  let activeLang = "yor_Latn";
  let activeOrthoLang = "yor_Latn";

  // --- Theme handling (respects ?theme=dark|light for iframe embeds + optional switcher) ---
  function initTheme() {
    const select = document.getElementById("theme-select");
    const params = new URLSearchParams(window.location.search);
    const paramTheme = params.get("theme");
    let saved = null;
    try {
      saved = localStorage.getItem("delphi-theme");
    } catch {
      // ignore storage errors in sandboxed iframes
    }
    const initial =
      paramTheme === "dark" || paramTheme === "light"
        ? paramTheme
        : saved === "dark" || saved === "light"
          ? saved
          : "system";
    applyTheme(initial, false);
    select.value = initial;
    select.addEventListener("change", () => applyTheme(select.value, true));
  }

  function applyTheme(mode, persist) {
    if (mode === "light" || mode === "dark") {
      document.documentElement.dataset.theme = mode;
    } else {
      delete document.documentElement.dataset.theme;
    }
    if (persist) {
      try {
        localStorage.setItem("delphi-theme", mode);
      } catch {
        // ignore storage errors
      }
    }
  }

  // --- Accessible Tabs (focusgroup + beforematch + keyboard fallback + scroll-fade fallback) ---
  function initTabs() {
    const tablist = document.getElementById("main-tablist");
    const tabs = [...tablist.querySelectorAll('[role="tab"]')];
    const panels = tabs.map((t) => document.querySelector(`[role="tabpanel"][aria-labelledby="${t.id}"]`));

    function selectTab(selected, moveFocus) {
      for (let i = 0; i < tabs.length; i++) {
        const isCurrent = tabs[i] === selected;
        tabs[i].setAttribute("aria-selected", String(isCurrent));
        tabs[i].toggleAttribute("focusgroupstart", isCurrent);
        if (!Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
          tabs[i].tabIndex = isCurrent ? 0 : -1;
        }
        if (panels[i]) {
          if (isCurrent) {
            panels[i].removeAttribute("hidden");
          } else {
            panels[i].setAttribute("hidden", "until-found");
          }
        }
      }
      if (moveFocus) selected.focus();
      selected.scrollIntoView({ block: "nearest", inline: "nearest" });
    }

    for (const tab of tabs) {
      tab.addEventListener("click", () => selectTab(tab, false));
      tab.addEventListener("focus", () => {
        if (tab.getAttribute("aria-selected") !== "true") {
          selectTab(tab, false);
        }
      });
    }

    // Keyboard arrow navigation fallback when native focusgroup is unsupported
    if (!Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
      tabs.forEach((t, i) => {
        t.tabIndex = i === 0 ? 0 : -1;
      });
      tablist.addEventListener("keydown", (e) => {
        const idx = tabs.indexOf(document.activeElement);
        if (idx < 0) return;
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = tabs.length - 1;
        if (next >= 0) {
          e.preventDefault();
          selectTab(tabs[next], true);
        }
      });
    }

    // Find-in-page sync for hidden="until-found"
    panels.forEach((panel, i) => {
      if (!panel) return;
      panel.addEventListener("beforematch", () => selectTab(tabs[i], false));
    });

    // Edge-fade fallback when scroll-driven animations are unsupported
    if (!CSS.supports("animation-timeline", "scroll()")) {
      const first = tablist.firstElementChild;
      const last = tablist.lastElementChild;
      if (first && last && "IntersectionObserver" in window) {
        const obs = new IntersectionObserver(
          (entries) => {
            for (const { target, intersectionRatio } of entries) {
              tablist.classList.toggle(target === first ? "more-start" : "more-end", intersectionRatio < 1);
            }
          },
          { root: tablist, threshold: 1, rootMargin: "1px" }
        );
        obs.observe(first);
        obs.observe(last);
      }
    }
  }

  // --- Sortable Table helper (Invoker commands + moveBefore/appendChild + feature-detected click fallback) ---
  function wireSortableTable(table) {
    const tbody = table.tBodies[0];

    function reorder(orderedRows) {
      for (const row of orderedRows) {
        if (typeof tbody.moveBefore === "function") {
          tbody.moveBefore(row, null);
        } else {
          tbody.appendChild(row);
        }
      }
    }

    function sortBy(button) {
      const th = button.closest("th");
      if (!th) return;
      const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
      for (const header of table.tHead.rows[0].cells) {
        header.removeAttribute("aria-sort");
      }
      th.setAttribute("aria-sort", direction);

      const index = th.cellIndex;
      const type = th.dataset.type || "string";
      const factor = direction === "ascending" ? 1 : -1;
      const rows = [...tbody.rows];
      const keyed = rows.map((row) => {
        const cell = row.cells[index];
        const raw = cell?.dataset.value ?? cell?.textContent.trim() ?? "";
        const parsed = type === "number" ? Number(raw) : raw;
        return { row, val: parsed };
      });

      keyed.sort((a, b) => {
        if (type === "number") {
          const an = Number.isNaN(a.val) ? Infinity : a.val;
          const bn = Number.isNaN(b.val) ? Infinity : b.val;
          return factor * (an - bn);
        }
        return factor * collator.compare(String(a.val), String(b.val));
      });

      const ordered = keyed.map((k) => k.row);
      if (typeof table.startViewTransition === "function") {
        table.startViewTransition(() => reorder(ordered));
      } else {
        reorder(ordered);
      }

      const visibleCount = ordered.filter((r) => !r.classList.contains("is-hidden")).length;
      if (statusEl) {
        statusEl.textContent = `Sorted by ${button.textContent.trim()}, ${direction}, ${visibleCount} rows`;
      }
    }

    table.addEventListener("command", (event) => {
      if (event.command === "--sort") sortBy(event.source);
    });

    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const button of table.tHead.querySelectorAll('button[command="--sort"]')) {
        button.addEventListener("click", () => sortBy(button));
      }
    }
  }

  // --- Formatting helpers ---
  function severityClass(ratio, warnAt = 2.0, dangerAt = 4.0) {
    if (ratio >= dangerAt) return "sev-danger";
    if (ratio >= warnAt) return "sev-warn";
    return "sev-ok";
  }

  function barToneClass(ratio, warnAt = 2.0, dangerAt = 4.0) {
    if (ratio >= dangerAt) return "is-danger";
    if (ratio >= warnAt) return "is-warn";
    return "";
  }

  function badgeClass(cat) {
    if (cat === "recent_llm") return "badge badge-llm";
    if (cat === "control") return "badge badge-ctrl";
    return "badge badge-multi";
  }

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === "className") node.className = v;
      else if (k === "dataset") {
        for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
      } else {
        node.setAttribute(k, String(v));
      }
    }
    for (const ch of children) {
      if (ch === null || ch === undefined) continue;
      node.append(typeof ch === "string" ? document.createTextNode(ch) : ch);
    }
    return node;
  }

  // --- Render Tab 1: Tokenizer Leaderboard ---
  function renderLeaderboard() {
    const tbody = document.getElementById("lb-tbody");
    tbody.replaceChildren();
    const maxMed = Math.max(...DATA.tokenizers.map((t) => t.summary.median_premium), 2.5);

    for (const tok of DATA.tokenizers) {
      const s = tok.summary;
      const tr = el("tr", { dataset: { category: tok.category, search: `${tok.name} ${tok.family} ${tok.origin}`.toLowerCase() } });

      // Sticky row header
      const th = el(
        "th",
        { scope: "row", dataset: { value: tok.name } },
        el("span", { className: "tok-title" }, tok.name),
        el("span", { className: "tok-sub" }, tok.equivalence_note ? `${tok.family} · ${tok.equivalence_note}` : `${tok.family} · ${tok.origin}`)
      );

      const tdCat = el("td", { dataset: { value: tok.category_label } }, el("span", { className: badgeClass(tok.category) }, tok.category_label));

      const medPct = Math.min(100, (s.median_premium / maxMed) * 100);
      const tdMed = el(
        "td",
        { className: "num", dataset: { value: s.median_premium } },
        el(
          "div",
          { className: "bar-cell" },
          el("span", { className: "bar-track", "aria-hidden": "true" }, el("span", { className: `bar-fill ${barToneClass(s.median_premium, 2.0, 2.5)}`, style: `inline-size:${medPct.toFixed(1)}%` })),
          el("span", { className: severityClass(s.median_premium, 2.0, 2.5) }, `${s.median_premium.toFixed(2)}×`)
        )
      );

      const tdMean = el("td", { className: "num", dataset: { value: s.mean_premium } }, `${s.mean_premium.toFixed(2)}×`);

      const tdWorst = el(
        "td",
        { className: "num", dataset: { value: s.max_premium } },
        el("span", { className: severityClass(s.max_premium, 3.0, 7.0) }, `${s.max_premium.toFixed(2)}×`),
        el("span", { className: "tok-sub" }, s.max_premium_lang_name)
      );

      const tdOver2 = el("td", { className: "num", dataset: { value: s.langs_over_2x } }, `${s.langs_over_2x} / ${DATA.meta.african_languages}`);

      const tdTone = el(
        "td",
        { className: "num", dataset: { value: s.yoruba_tone_tax } },
        el("span", { className: severityClass(s.yoruba_tone_tax, 1.2, 1.4) }, `${s.yoruba_tone_tax.toFixed(2)}×`)
      );

      const nfdVal = s.yoruba_nfd_vs_nfc;
      const tdNfd = el(
        "td",
        { className: "num", dataset: { value: nfdVal ?? -1 } },
        nfdVal === null ? "—" : el("span", { className: severityClass(nfdVal, 1.25, 1.6) }, `${nfdVal.toFixed(2)}×`)
      );

      const kept = s.yoruba_tone_marks_kept_nfd;
      const keptClass = kept < 0.9 ? "sev-danger" : kept < 0.99 ? "sev-warn" : "sev-ok";
      const tdKept = el(
        "td",
        { className: "num", dataset: { value: kept } },
        el("span", { className: keptClass }, `${(kept * 100).toFixed(1)}%`)
      );

      const tdEn = el("td", { className: "num", dataset: { value: s.en_tokens } }, fmtInt.format(s.en_tokens));

      tr.append(th, tdCat, tdMed, tdMean, tdWorst, tdOver2, tdTone, tdNfd, tdKept, tdEn);
      tbody.append(tr);
    }

    applyLeaderboardFilters();
  }

  function applyLeaderboardFilters() {
    const tbody = document.getElementById("lb-tbody");
    const q = activeSearch.trim().toLowerCase();
    for (const row of tbody.rows) {
      const catOk = activeCategory === "all" || row.dataset.category === activeCategory;
      const qOk = !q || row.dataset.search.includes(q);
      row.classList.toggle("is-hidden", !(catOk && qOk));
    }
  }

  // --- Render Tab 2: Explore by Language ---
  function initLanguageControls() {
    const scriptSel = document.getElementById("script-filter");
    const langSel = document.getElementById("lang-select");
    const priceInput = document.getElementById("api-price");
    const quickWrap = document.getElementById("quick-langs");

    const africanLangs = DATA.languages.filter((l) => l.is_african).sort((a, b) => collator.compare(a.name, b.name));

    function populateLangSelect(scriptCode) {
      const list = scriptCode === "all" ? africanLangs : africanLangs.filter((l) => l.script === scriptCode);
      langSel.replaceChildren();
      for (const l of list) {
        const label = `${l.name} (${l.code}) · ${l.script_name}${l.is_nigerian ? " ★" : ""}`;
        langSel.append(el("option", { value: l.code }, label));
      }
      if (list.some((l) => l.code === activeLang)) {
        langSel.value = activeLang;
      } else if (list.length) {
        activeLang = list[0].code;
        langSel.value = activeLang;
      }
      renderLanguageView();
    }

    quickWrap.replaceChildren();
    const byCode = Object.fromEntries(DATA.languages.map((l) => [l.code, l]));
    for (const code of QUICK_LANGS) {
      const l = byCode[code];
      if (!l) continue;
      const chip = el("button", { type: "button", className: "chip", dataset: { lang: code }, "aria-pressed": String(code === activeLang) }, l.name);
      chip.addEventListener("click", () => {
        activeLang = code;
        scriptSel.value = "all";
        populateLangSelect("all");
        updateQuickLangChips();
      });
      quickWrap.append(chip);
    }

    scriptSel.addEventListener("change", () => {
      populateLangSelect(scriptSel.value);
      updateQuickLangChips();
    });
    langSel.addEventListener("change", () => {
      activeLang = langSel.value;
      updateQuickLangChips();
      renderLanguageView();
    });
    priceInput.addEventListener("input", () => renderLanguageView());

    populateLangSelect("all");
  }

  function updateQuickLangChips() {
    for (const chip of document.querySelectorAll("#quick-langs .chip")) {
      chip.setAttribute("aria-pressed", String(chip.dataset.lang === activeLang));
    }
  }

  function renderLanguageView() {
    const langObj = DATA.languages.find((l) => l.code === activeLang);
    if (!langObj) return;
    const refPrice = Math.max(0, Number(document.getElementById("api-price").value) || 0);

    const caption = document.getElementById("lang-caption");
    caption.textContent = `${langObj.name} (${langObj.code}, ${langObj.script_name} script) across ${DATA.tokenizers.length} tokenizers — 1,012 parallel FLORES-200 sentences.`;

    const rows = DATA.tokenizers
      .map((t) => ({ tok: t, st: t.langs[activeLang] }))
      .filter((x) => x.st)
      .sort((a, b) => a.st.premium - b.st.premium);

    const recentRows = rows.filter((x) => x.tok.category === "recent_llm");
    const bestOverall = rows[0];
    const bestLLM = recentRows[0];
    const worstLLM = recentRows[recentRows.length - 1];
    const o200k = rows.find((x) => x.tok.name.includes("o200k"));

    const summary = document.getElementById("lang-summary");
    summary.replaceChildren(
      el(
        "div",
        { className: "mini-stat" },
        el("div", { className: "mini-stat-label" }, "Best recent LLM"),
        el("div", { className: `mini-stat-val ${severityClass(bestLLM.st.premium, 2.0, 4.0)}` }, `${bestLLM.st.premium.toFixed(2)}×`),
        el("div", { className: "mini-stat-note" }, bestLLM.tok.name)
      ),
      el(
        "div",
        { className: "mini-stat" },
        el("div", { className: "mini-stat-label" }, "Most expensive LLM"),
        el("div", { className: `mini-stat-val ${severityClass(worstLLM.st.premium, 2.0, 4.0)}` }, `${worstLLM.st.premium.toFixed(2)}×`),
        el("div", { className: "mini-stat-note" }, worstLLM.tok.name)
      ),
      el(
        "div",
        { className: "mini-stat" },
        el("div", { className: "mini-stat-label" }, "Best overall tokenizer"),
        el("div", { className: `mini-stat-val ${severityClass(bestOverall.st.premium, 2.0, 4.0)}` }, `${bestOverall.st.premium.toFixed(2)}×`),
        el("div", { className: "mini-stat-note" }, bestOverall.tok.name)
      ),
      el(
        "div",
        { className: "mini-stat" },
        el("div", { className: "mini-stat-label" }, "GPT-4o effective 128K ctx"),
        el("div", { className: "mini-stat-val" }, o200k ? `${Math.round(o200k.st.effective_context / 1000)}K` : "—"),
        el("div", { className: "mini-stat-note" }, o200k ? `English-eq tokens (${o200k.st.premium.toFixed(2)}× premium)` : "")
      )
    );

    const maxPrem = Math.max(...rows.map((r) => r.st.premium), 2.5);
    const tbody = document.getElementById("lang-tbody");
    tbody.replaceChildren();

    // Reset sort indicator back to Premium ascending when switching language
    const table = document.getElementById("lang-table");
    for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
    table.tHead.rows[0].cells[2].setAttribute("aria-sort", "ascending");

    for (const { tok, st } of rows) {
      const tr = el("tr");
      const th = el(
        "th",
        { scope: "row", dataset: { value: tok.name } },
        el("span", { className: "tok-title" }, tok.name),
        el("span", { className: "tok-sub" }, tok.family)
      );
      const tdCat = el("td", { dataset: { value: tok.category_label } }, el("span", { className: badgeClass(tok.category) }, tok.category_label));
      const pct = Math.min(100, (st.premium / maxPrem) * 100);
      const tdPrem = el(
        "td",
        { className: "num", dataset: { value: st.premium } },
        el(
          "div",
          { className: "bar-cell" },
          el("span", { className: "bar-track", "aria-hidden": "true" }, el("span", { className: `bar-fill ${barToneClass(st.premium, 2.0, 4.0)}`, style: `inline-size:${pct.toFixed(1)}%` })),
          el("span", { className: severityClass(st.premium, 2.0, 4.0) }, `${st.premium.toFixed(2)}×`)
        )
      );
      const tdCtx = el("td", { className: "num", dataset: { value: st.effective_context } }, fmtInt.format(Math.round(st.effective_context)));
      const effCost = refPrice * st.premium;
      const tdCost = el("td", { className: "num", dataset: { value: effCost } }, `$${effCost.toFixed(2)}`);
      const tdBpt = el("td", { className: "num", dataset: { value: st.bytes_per_token } }, st.bytes_per_token.toFixed(2));
      const tdSplit = el("td", { className: "num", dataset: { value: st.split_nonascii } }, `${(st.split_nonascii * 100).toFixed(1)}%`);
      const tdTok = el("td", { className: "num", dataset: { value: st.tokens } }, fmtInt.format(st.tokens));

      tr.append(th, tdCat, tdPrem, tdCtx, tdCost, tdBpt, tdSplit, tdTok);
      tbody.append(tr);
    }
  }

  // --- Render Tab 3: Tone Marks & Unicode Tax ---
  function renderOrthoTable() {
    const langNames = { yor_Latn: "Yorùbá", ibo_Latn: "Igbo", hau_Latn: "Hausa" };
    const caption = document.getElementById("ortho-caption");
    caption.textContent = `Orthography & Unicode normalization audit on ${langNames[activeOrthoLang]} (${activeOrthoLang}, 1,012 FLORES-200 sentences).`;

    const rows = DATA.tokenizers
      .map((t) => {
        const o = t.ortho?.[activeOrthoLang] || {};
        const rt = t.roundtrip?.[activeOrthoLang];
        const nfcTok = o.nfc?.tokens ?? null;
        const notoneTok = o.notone?.tokens ?? null;
        const toneTax = nfcTok && notoneTok ? nfcTok / notoneTok : null;
        return {
          tok: t,
          nfcTok,
          toneTax,
          nfdVsNfc: o.nfd?.vs_nfc ?? null,
          asciiVsNfc: o.ascii?.vs_nfc ?? null,
          keptNfc: rt?.nfc?.tone_marks_kept ?? null,
          keptNfd: rt?.nfd?.tone_marks_kept ?? null,
        };
      })
      .sort((a, b) => (b.toneTax ?? b.nfdVsNfc ?? 0) - (a.toneTax ?? a.nfdVsNfc ?? 0));

    const table = document.getElementById("ortho-table");
    for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
    table.tHead.rows[0].cells[2].setAttribute("aria-sort", "descending");

    const tbody = document.getElementById("ortho-tbody");
    tbody.replaceChildren();
    for (const r of rows) {
      const tr = el("tr");
      const th = el(
        "th",
        { scope: "row", dataset: { value: r.tok.name } },
        el("span", { className: "tok-title" }, r.tok.name),
        el("span", { className: "tok-sub" }, r.tok.family)
      );
      const tdNfc = el("td", { className: "num", dataset: { value: r.nfcTok ?? -1 } }, r.nfcTok ? fmtInt.format(r.nfcTok) : "—");
      const tdTone = el(
        "td",
        { className: "num", dataset: { value: r.toneTax ?? -1 } },
        r.toneTax === null ? "n/a" : el("span", { className: severityClass(r.toneTax, 1.15, 1.35) }, `${r.toneTax.toFixed(2)}×`)
      );
      const tdNfd = el(
        "td",
        { className: "num", dataset: { value: r.nfdVsNfc ?? -1 } },
        r.nfdVsNfc === null ? "—" : el("span", { className: severityClass(r.nfdVsNfc, 1.2, 1.6) }, `${r.nfdVsNfc.toFixed(2)}×`)
      );
      const tdAsc = el("td", { className: "num", dataset: { value: r.asciiVsNfc ?? -1 } }, r.asciiVsNfc === null ? "—" : `${r.asciiVsNfc.toFixed(2)}×`);
      const tdKnfc = el(
        "td",
        { className: "num", dataset: { value: r.keptNfc ?? -1 } },
        r.keptNfc === null ? "n/a" : `${(r.keptNfc * 100).toFixed(1)}%`
      );
      const tdKnfd = el(
        "td",
        { className: "num", dataset: { value: r.keptNfd ?? -1 } },
        r.keptNfd === null
          ? "n/a"
          : el("span", { className: r.keptNfd < 0.9 ? "sev-danger" : r.keptNfd < 0.99 ? "sev-warn" : "sev-ok" }, `${(r.keptNfd * 100).toFixed(1)}%`)
      );
      tr.append(th, tdNfc, tdTone, tdNfd, tdAsc, tdKnfc, tdKnfd);
      tbody.append(tr);
    }
  }

  function renderPrevalenceTable() {
    const prev = DATA.unicode_forms?.prevalence || {};
    const tbody = document.getElementById("prev-tbody");
    tbody.replaceChildren();
    for (const [key, label] of Object.entries(PREVALENCE_LABELS)) {
      const row = prev[key];
      if (!row) continue;
      const tr = el("tr");
      const notNfcPct = row.not_nfc * 100;
      const tonedNotNfcPct = row.toned_lines_not_nfc * 100;
      tr.append(
        el("th", { scope: "row" }, label),
        el("td", { className: "num" }, fmtInt.format(row.lines)),
        el("td", { className: "num" }, el("span", { className: notNfcPct >= 10 ? "sev-danger" : notNfcPct >= 5 ? "sev-warn" : "" }, `${notNfcPct.toFixed(1)}%`)),
        el("td", { className: "num" }, `${(row.lines_with_tone_marks * 100).toFixed(1)}%`),
        el("td", { className: "num" }, el("span", { className: tonedNotNfcPct >= 20 ? "sev-danger" : tonedNotNfcPct >= 10 ? "sev-warn" : "" }, `${tonedNotNfcPct.toFixed(1)}%`))
      );
      tbody.append(tr);
    }
  }

  function hydrateHeroMeta() {
    const m = DATA.meta;
    document.getElementById("meta-tok-count").textContent = String(m.tokenizer_count);
    document.getElementById("meta-updated").textContent = m.updated_utc;
    const o200k = DATA.tokenizers.find((t) => t.name.includes("o200k"));
    if (o200k) {
      document.getElementById("kpi-o200k").textContent = `${o200k.summary.median_premium.toFixed(2)}×`;
      document.getElementById("kpi-worst").textContent = `${o200k.summary.max_premium.toFixed(2)}×`;
      document.getElementById("kpi-over2x").textContent = `${o200k.summary.langs_over_2x} of ${m.african_languages} African languages exceed 2× under o200k`;
    }
    if (m.recent_llm_median_min && m.recent_llm_median_max) {
      document.getElementById("kpi-llm-range").textContent = `Best of ${m.recent_llm_count} recent LLMs (others up to ${m.recent_llm_median_max.toFixed(2)}×)`;
    }
    document.getElementById("kpi-tone").textContent = `${m.yoruba_tone_tax_min.toFixed(2)}–${m.yoruba_tone_tax_max.toFixed(2)}×`;
    document.getElementById("kpi-nfd").textContent = `Writing tones costs extra; NFD Unicode up to ${m.yoruba_nfd_tax_max.toFixed(2)}×`;

    // Update category filter chip counts dynamically
    const counts = {
      all: DATA.tokenizers.length,
      recent_llm: DATA.tokenizers.filter((t) => t.category === "recent_llm").length,
      multilingual: DATA.tokenizers.filter((t) => t.category === "multilingual").length,
      control: DATA.tokenizers.filter((t) => t.category === "control").length,
    };
    const labels = {
      all: "All",
      recent_llm: "Recent LLMs",
      multilingual: "Multilingual",
      control: "Trained Controls",
    };
    for (const btn of document.querySelectorAll("[data-cat]")) {
      const c = btn.dataset.cat;
      btn.textContent = `${labels[c]} (${counts[c]})`;
    }
  }

  function wireControls() {
    for (const btn of document.querySelectorAll("[data-cat]")) {
      btn.addEventListener("click", () => {
        activeCategory = btn.dataset.cat;
        for (const b of document.querySelectorAll("[data-cat]")) {
          b.setAttribute("aria-pressed", String(b === btn));
        }
        applyLeaderboardFilters();
      });
    }

    document.getElementById("tok-search").addEventListener("input", (e) => {
      activeSearch = e.target.value;
      applyLeaderboardFilters();
    });

    for (const btn of document.querySelectorAll("[data-ortho]")) {
      btn.addEventListener("click", () => {
        activeOrthoLang = btn.dataset.ortho;
        for (const b of document.querySelectorAll("[data-ortho]")) {
          b.setAttribute("aria-pressed", String(b === btn));
        }
        renderOrthoTable();
      });
    }

    wireSortableTable(document.getElementById("lb-table"));
    wireSortableTable(document.getElementById("lang-table"));
    wireSortableTable(document.getElementById("ortho-table"));
  }

  async function boot() {
    initTheme();
    initTabs();
    try {
      const res = await fetch("data.json");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      DATA = await res.json();
      hydrateHeroMeta();
      renderLeaderboard();
      initLanguageControls();
      renderOrthoTable();
      renderPrevalenceTable();
      wireControls();
    } catch (err) {
      const tbody = document.getElementById("lb-tbody");
      tbody.replaceChildren(
        el("tr", {}, el("td", { colspan: "10" }, `Failed to load DELPHI-0 benchmark data (${err.message}).`))
      );
    }
  }

  boot();
})();
