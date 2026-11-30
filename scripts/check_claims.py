"""Recompute every headline number in the PROMETHEUS v2 paper from the result files.

    python scripts/check_claims.py            # prints PASS/FAIL per claim, exits 1 on any FAIL
    python scripts/check_claims.py --write    # also regenerates CHECKS.md

Each claim names where it appears in the paper, the file and key it comes from,
and the value the paper prints. A claim passes when the value recomputed from
the results, rounded the way the paper rounds it, equals the printed value.
Nothing here retrains a model: the result files themselves come from the
commands in the paper's §8 (README.md, "Reproduce").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
S = json.loads((R / "summary.json").read_text())
D = json.loads((R / "delphi0.json").read_text())
U = json.loads((R / "unicode_forms.json").read_text())
B = json.loads((R / "boundaries_full.json").read_text())
T = D["tokenizers"]
M = S["models"]
O200K, CL100K = "GPT-4o / o-series (o200k)", "GPT-4 (cl100k)"
GENERAL = [O200K, CL100K, "Llama 3", "Llama 4", "Gemma 3", "Gemma 4", "Qwen3", "Qwen3.5", "DeepSeek-V3",
           "Mistral Nemo (Tekken)", "GLM-4.5", "SmolLM3"]
AFRICAN = [c for c in D["languages"] if c != "eng_Latn"]


def m(x):
    """Mean of a [mean, sd] pair, or the value itself."""
    return x[0] if isinstance(x, list) else x


def sd(x):
    return x[1]


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pct1(x):
    return f"{100 * x:.1f}%"


def pct0(x):
    return f"{100 * x:.0f}%"


def signed3(x):
    return f"{x:+.3f}".replace("-", "−")


def pm3(pair):
    return f"{signed3(pair[0])} ± {abs(pair[1]):.3f}"


def lethe(key, lang, field):
    return m(M[key]["lethe"][lang][field])


def bnd(key, lang, field):
    return m(M[key]["boundaries"][lang][field])


def prem(tok, lang):
    return T[tok]["langs"][lang]["premium"]


def iso(name, split, size):
    return S["iso_flops"][name][split][size]["gap"]


CLAIMS = [
    # (section, claim, source, recompute, format, printed value)
    ("§3.1", "Tokenizers audited", "delphi0.json tokenizers", lambda: len(T), str, "17"),
    ("§3.1", "African languages in FLORES-200 (plus English)", "delphi0.json languages", lambda: len(AFRICAN), str, "56"),
    ("§3.1", "FLORES-200 devtest sentences", "delphi0.json sentences", lambda: D["sentences"], lambda v: f"{v:,}", "1,012"),
    ("Abstract, §3.2", "o200k median premium", "summary.json delphi0.<o200k>.median_premium",
     lambda: S["delphi0"][O200K]["median_premium"], f2, "1.82"),
    ("§3.2", "o200k mean premium", "summary.json delphi0.<o200k>.mean_premium",
     lambda: S["delphi0"][O200K]["mean_premium"], f2, "2.35"),
    ("Abstract, §3.2", "Languages above 2× under o200k", "summary.json delphi0.<o200k>.langs_over_2x",
     lambda: S["delphi0"][O200K]["langs_over_2x"], str, "18"),
    ("§3.2", "Languages above 3× under o200k", "summary.json delphi0.<o200k>.langs_over_3x",
     lambda: S["delphi0"][O200K]["langs_over_3x"], str, "6"),
    ("Abstract, §3.2", "Tamasheq (Tifinagh) under o200k", "delphi0.json <o200k>.langs.taq_Tfng.premium",
     lambda: prem(O200K, "taq_Tfng"), f2, "10.21"),
    ("§3.2", "Central Atlas Tamazight under o200k", "delphi0.json <o200k>.langs.tzm_Tfng.premium",
     lambda: prem(O200K, "tzm_Tfng"), f2, "10.15"),
    ("§3.2", "Tigrinya under o200k", "delphi0.json <o200k>.langs.tir_Ethi.premium",
     lambda: prem(O200K, "tir_Ethi"), f2, "5.97"),
    ("§3.2", "Amharic under o200k", "delphi0.json <o200k>.langs.amh_Ethi.premium",
     lambda: prem(O200K, "amh_Ethi"), f2, "5.78"),
    ("Abstract, §3.2", "Lowest median among the 12 general-purpose LLM tokenizers", "summary.json delphi0.*.median_premium",
     lambda: min(S["delphi0"][k]["median_premium"] for k in GENERAL), f2, "1.82"),
    ("Abstract, §3.2", "Highest median among the 12 general-purpose LLM tokenizers", "summary.json delphi0.*.median_premium",
     lambda: max(S["delphi0"][k]["median_premium"] for k in GENERAL), f2, "2.21"),
    ("§3.2", "Languages on which o200k is the cheapest of the 12", "delphi0.json langs.*.premium",
     lambda: sum(min(GENERAL, key=lambda k: prem(k, c)) == O200K for c in AFRICAN), str, "38"),
    ("§3.2", "NLLB-200 median premium", "summary.json delphi0.NLLB-200.median_premium",
     lambda: S["delphi0"]["NLLB-200"]["median_premium"], f2, "1.34"),
    ("§3.2", "Languages on which NLLB-200 is the cheapest of the 15 public tokenizers", "summary.json delphi0_extras.best_tokenizer_count",
     lambda: S["delphi0_extras"]["best_tokenizer_count"]["NLLB-200"], str, "49"),
    ("§3.2", "Our 8k control: median premium", "delphi0.json <8k>.summary.median_premium",
     lambda: T["PROMETHEUS-BPE 8k (ours)"]["summary"]["median_premium"], f2, "1.85"),
    ("§3.2", "Our 8k control: tokens on the Yorùbá devtest", "delphi0.json <8k>.langs.yor_Latn.tokens",
     lambda: T["PROMETHEUS-BPE 8k (ours)"]["langs"]["yor_Latn"]["tokens"], lambda v: f"{v:,}", "51,282"),
    ("§3.2", "o200k: tokens on the Yorùbá devtest", "delphi0.json <o200k>.langs.yor_Latn.tokens",
     lambda: T[O200K]["langs"]["yor_Latn"]["tokens"], lambda v: f"{v:,}", "57,182"),
    ("§3.2", "o200k splits non-ASCII Amharic characters", "delphi0.json <o200k>.langs.amh_Ethi.split_nonascii",
     lambda: T[O200K]["langs"]["amh_Ethi"]["split_nonascii"], pct1, "99.8%"),
    ("§3.2", "Gemma 4 splits non-ASCII Amharic characters", "delphi0.json Gemma 4.langs.amh_Ethi.split_nonascii",
     lambda: T["Gemma 4"]["langs"]["amh_Ethi"]["split_nonascii"], pct0, "0%"),
    ("§3.2", "Gemma 4 Amharic premium", "delphi0.json Gemma 4.langs.amh_Ethi.premium",
     lambda: prem("Gemma 4", "amh_Ethi"), f2, "1.94"),
    ("§3.2", "Llama 3 and SmolLM3 give identical counts on all 57 languages", "summary.json delphi0_extras.identical_token_counts",
     lambda: ["Llama 3", "SmolLM3"] in S["delphi0_extras"]["identical_token_counts"], str, "True"),
    ("§3.2", "Languages where Gemma 3 and Gemma 4 counts differ", "delphi0.json langs.*.tokens",
     lambda: sum(T["Gemma 3"]["langs"][c]["tokens"] != T["Gemma 4"]["langs"][c]["tokens"] for c in D["languages"]), str, "1"),
    ("Abstract, §3.3", "Smallest Yorùbá tone tax (all tokenizers but BLOOM)", "delphi0.json *.summary.yoruba_tone_tax",
     lambda: min(v["summary"]["yoruba_tone_tax"] for k, v in T.items() if k != "BLOOM"), f2, "1.22"),
    ("Abstract, §3.3", "Largest Yorùbá tone tax", "delphi0.json *.summary.yoruba_tone_tax",
     lambda: max(v["summary"]["yoruba_tone_tax"] for v in T.values()), f2, "1.45"),
    ("§3.3", "BLOOM Yorùbá tone tax", "delphi0.json BLOOM.summary.yoruba_tone_tax",
     lambda: T["BLOOM"]["summary"]["yoruba_tone_tax"], f2, "1.04"),
    ("Abstract, §3.3", "Largest Yorùbá NFD/NFC token ratio (our 32k control)", "delphi0.json *.ortho.yor_Latn.nfd.vs_nfc",
     lambda: max(v["ortho"]["yor_Latn"]["nfd"]["vs_nfc"] for v in T.values()), f2, "2.10"),
    ("§3.3", "o200k Yorùbá NFD/NFC", "delphi0.json <o200k>.ortho.yor_Latn.nfd.vs_nfc",
     lambda: T[O200K]["ortho"]["yor_Latn"]["nfd"]["vs_nfc"], f2, "1.41"),
    ("§3.3", "Tekken Yorùbá NFD/NFC", "delphi0.json Mistral Nemo.ortho.yor_Latn.nfd.vs_nfc",
     lambda: T["Mistral Nemo (Tekken)"]["ortho"]["yor_Latn"]["nfd"]["vs_nfc"], f2, "1.57"),
    ("§3.3", "XLM-R Yorùbá NFD/NFC", "delphi0.json XLM-R.ortho.yor_Latn.nfd.vs_nfc",
     lambda: T["XLM-R"]["ortho"]["yor_Latn"]["nfd"]["vs_nfc"], f2, "0.94"),
    ("§3.3", "NLLB-200 Yorùbá NFD/NFC", "delphi0.json NLLB-200.ortho.yor_Latn.nfd.vs_nfc",
     lambda: T["NLLB-200"]["ortho"]["yor_Latn"]["nfd"]["vs_nfc"], f2, "0.89"),
    ("Abstract, §3.4", "XLM-R keeps Yorùbá tone marks, NFD input", "unicode_forms.json roundtrip XLM-R/yor_Latn/nfd",
     lambda: U["roundtrip_as_distributed"]["XLM-R/yor_Latn/nfd"]["tone_marks_kept"], pct1, "82.6%"),
    ("Abstract, §3.4", "NLLB-200 keeps Yorùbá tone marks, NFD input", "unicode_forms.json roundtrip NLLB-200/yor_Latn/nfd",
     lambda: U["roundtrip_as_distributed"]["NLLB-200/yor_Latn/nfd"]["tone_marks_kept"], pct1, "83.0%"),
    ("§3.4", "XLM-R: Yorùbá sentences losing a tone mark, NFD input", "unicode_forms.json roundtrip XLM-R/yor_Latn/nfd",
     lambda: U["roundtrip_as_distributed"]["XLM-R/yor_Latn/nfd"]["sentences_losing_a_tone_mark"], str, "813"),
    ("§3.4", "NLLB-200: Yorùbá sentences losing a tone mark, NFD input", "unicode_forms.json roundtrip NLLB-200/yor_Latn/nfd",
     lambda: U["roundtrip_as_distributed"]["NLLB-200/yor_Latn/nfd"]["sentences_losing_a_tone_mark"], str, "812"),
    ("§3.4", "XLM-R: sentences losing a tone mark, as distributed", "unicode_forms.json roundtrip XLM-R/yor_Latn/as_distributed",
     lambda: U["roundtrip_as_distributed"]["XLM-R/yor_Latn/as_distributed"]["sentences_losing_a_tone_mark"], str, "74"),
    ("§3.4", "NLLB-200: sentences losing a tone mark, as distributed", "unicode_forms.json roundtrip NLLB-200/yor_Latn/as_distributed",
     lambda: U["roundtrip_as_distributed"]["NLLB-200/yor_Latn/as_distributed"]["sentences_losing_a_tone_mark"], str, "1"),
    ("Abstract, §3.4", "FLORES-200 Yorùbá devtest lines not in NFC", "unicode_forms.json prevalence.flores_yor_Latn_devtest.not_nfc",
     lambda: U["prevalence"]["flores_yor_Latn_devtest"]["not_nfc"], pct1, "27.6%"),
    ("§3.4", "FLORES-200 Igbo devtest lines not in NFC", "unicode_forms.json prevalence.flores_ibo_Latn_devtest.not_nfc",
     lambda: U["prevalence"]["flores_ibo_Latn_devtest"]["not_nfc"], pct1, "5.0%"),
    ("§3.4", "FLORES-200 Hausa devtest lines not in NFC", "unicode_forms.json prevalence.flores_hau_Latn_devtest.not_nfc",
     lambda: U["prevalence"]["flores_hau_Latn_devtest"]["not_nfc"], pct1, "0.0%"),
    ("§3.4", "AfriBERTa Yorùbá training lines not in NFC", "unicode_forms.json prevalence.afriberta_yoruba_train.not_nfc",
     lambda: U["prevalence"]["afriberta_yoruba_train"]["not_nfc"], pct1, "7.3%"),
    # models
    ("§5", "Training runs", "results/runs/*.json", lambda: len(list((R / "runs").glob("*.json"))), str, "42"),
    ("Abstract, §5", "Smallest model (parameters)", "summary.json models.*.params",
     lambda: min(v["params"] for v in M.values()) / 1e6, lambda v: f"{v:.0f}M", "3M"),
    ("Abstract, §5", "Largest model (parameters)", "summary.json models.*.params",
     lambda: max(v["params"] for v in M.values()) / 1e6, lambda v: f"{v:.0f}M", "33M"),
    ("Abstract, §5", "Bytes seen at size S", "summary.json models.S/byte.bytes_seen",
     lambda: M["S/byte"]["bytes_seen"] / 1e6, lambda v: f"{v:.0f}M", "100M"),
    ("Abstract, §5", "Bytes seen at size L", "summary.json models.L/byte.bytes_seen",
     lambda: M["L/byte"]["bytes_seen"] / 1e6, lambda v: f"{v:.0f}M", "400M"),
    ("§6.1 Table B", "BYTE, seen languages, size L (bits/byte)", "summary.json models.L/byte.flores_seen",
     lambda: m(M["L/byte"]["flores_seen"]), f3, "1.767"),
    ("§6.1 Table B", "BPE-8k, seen languages, size L", "summary.json models.L/bpe.flores_seen",
     lambda: m(M["L/bpe"]["flores_seen"]), f3, "1.772"),
    ("§6.1 Table B", "MOIRAI, seen languages, size L", "summary.json models.L/moirai.flores_seen",
     lambda: m(M["L/moirai"]["flores_seen"]), f3, "1.821"),
    ("§6.8 Table H", "MOIRAI-U, seen languages, size L", "summary.json models.L/moirai-utf8.flores_seen",
     lambda: m(M["L/moirai-utf8"]["flores_seen"]), f3, "1.822"),
    ("§6.1 Table B", "BYTE, unseen Latin, size L", "summary.json models.L/byte.flores_unseen",
     lambda: m(M["L/byte"]["flores_unseen"]), f3, "4.086"),
    ("§6.1 Table B", "BPE-8k, unseen Latin, size L", "summary.json models.L/bpe.flores_unseen",
     lambda: m(M["L/bpe"]["flores_unseen"]), f3, "4.279"),
    ("§6.1 Table B", "MOIRAI, unseen Latin, size L", "summary.json models.L/moirai.flores_unseen",
     lambda: m(M["L/moirai"]["flores_unseen"]), f3, "4.183"),
    ("§6.1 Table B", "BYTE, Amharic, size L", "summary.json models.L/byte.flores_far",
     lambda: m(M["L/byte"]["flores_far"]), f2, "7.13"),
    ("§6.1 Table B", "BPE-8k, Amharic, size L", "summary.json models.L/bpe.flores_far",
     lambda: m(M["L/bpe"]["flores_far"]), f2, "4.15"),
    ("§6.1 Table B", "MOIRAI, Amharic, size L", "summary.json models.L/moirai.flores_far",
     lambda: m(M["L/moirai"]["flores_far"]), f2, "8.20"),
    ("§6.1 Table B", "BYTE training FLOPs, size L", "summary.json models.L/byte.train_flops",
     lambda: M["L/byte"]["train_flops"], lambda v: f"{v:.2e}".replace("e+", "e"), "6.57e16"),
    ("§6.1 Table B", "BPE-8k training FLOPs, size L", "summary.json models.L/bpe.train_flops",
     lambda: M["L/bpe"]["train_flops"], lambda v: f"{v:.2e}".replace("e+", "e"), "2.04e16"),
    ("§6.1 Table B", "MOIRAI training FLOPs, size L", "summary.json models.L/moirai.train_flops",
     lambda: M["L/moirai"]["train_flops"], lambda v: f"{v:.2e}".replace("e+", "e"), "3.66e16"),
    ("Abstract, §6.1 Table C", "MOIRAI above the BYTE frontier, seen, size M", "summary.json iso_flops.moirai_vs_byte.flores_seen.M.gap",
     lambda: iso("moirai_vs_byte", "flores_seen", "M"), signed3, "+0.033"),
    ("Abstract, §6.1 Table C", "MOIRAI above the BYTE frontier, seen, size L", "summary.json iso_flops.moirai_vs_byte.flores_seen.L.gap",
     lambda: iso("moirai_vs_byte", "flores_seen", "L"), signed3, "+0.019"),
    ("§6.1 Table C", "MOIRAI above the BYTE frontier, unseen Latin, size M", "summary.json iso_flops.moirai_vs_byte.flores_unseen.M.gap",
     lambda: iso("moirai_vs_byte", "flores_unseen", "M"), signed3, "+0.091"),
    ("§6.1 Table C", "MOIRAI above the BYTE frontier, unseen Latin, size L", "summary.json iso_flops.moirai_vs_byte.flores_unseen.L.gap",
     lambda: iso("moirai_vs_byte", "flores_unseen", "L"), signed3, "+0.037"),
    ("Abstract, §6.1 Table C", "BPE-8k behind the BYTE frontier, unseen Latin, size L", "summary.json iso_flops.bpe_vs_byte.flores_unseen.L.gap",
     lambda: iso("bpe_vs_byte", "flores_unseen", "L"), signed3, "+0.074"),
    ("§6.1 Table C", "BPE-8k vs the BYTE frontier, seen, size L", "summary.json iso_flops.bpe_vs_byte.flores_seen.L.gap",
     lambda: iso("bpe_vs_byte", "flores_seen", "L"), signed3, "−0.064"),
    ("§6.2 Table D", "MOIRAI − BYTE, paired by seed, seen, size L", "summary.json paired.moirai_minus_byte.L.flores_seen",
     lambda: S["paired"]["moirai_minus_byte"]["L"]["flores_seen"], pm3, "+0.054 ± 0.003"),
    ("§6.1, §6.2", "MOIRAI / BYTE training FLOPs, size L", "summary.json paired.moirai_minus_byte.L.train_flops_ratio",
     lambda: S["paired"]["moirai_minus_byte"]["L"]["train_flops_ratio"], f2, "0.56"),
    ("Abstract, §6.8", "MOIRAI-U − MOIRAI, paired, seen, size L", "summary.json paired.moirai-utf8_minus_moirai.L.flores_seen",
     lambda: S["paired"]["moirai-utf8_minus_moirai"]["L"]["flores_seen"], pm3, "+0.001 ± 0.000"),
    ("§6.8", "MOIRAI-U − MOIRAI, paired, unseen Latin, size L", "summary.json paired.moirai-utf8_minus_moirai.L.flores_unseen",
     lambda: S["paired"]["moirai-utf8_minus_moirai"]["L"]["flores_unseen"], pm3, "+0.001 ± 0.025"),
    # LETHE GAP, size L
    ("Abstract, §6.3 Table E", "MOIRAI bytes per position, English", "summary.json models.L/moirai.lethe.en.bytes_per_pos",
     lambda: lethe("L/moirai", "en", "bytes_per_pos"), f2, "3.81"),
    ("Abstract, §6.3 Table E", "BPE-8k bytes per position, English", "summary.json models.L/bpe.lethe.en.bytes_per_pos",
     lambda: lethe("L/bpe", "en", "bytes_per_pos"), f2, "3.61"),
    ("Abstract, §6.3 Table E", "MOIRAI bytes per position, Swahili (unseen)", "summary.json models.L/moirai.lethe.sw.bytes_per_pos",
     lambda: lethe("L/moirai", "sw", "bytes_per_pos"), f2, "3.53"),
    ("Abstract, §6.3 Table E", "BPE-8k bytes per position, Swahili", "summary.json models.L/bpe.lethe.sw.bytes_per_pos",
     lambda: lethe("L/bpe", "sw", "bytes_per_pos"), f2, "2.39"),
    ("§6.3 Table E", "BPE-8k bytes per position, Amharic", "summary.json models.L/bpe.lethe.am.bytes_per_pos",
     lambda: lethe("L/bpe", "am", "bytes_per_pos"), f2, "1.01"),
    ("§6.3 Table E", "MOIRAI bytes per position, Amharic", "summary.json models.L/moirai.lethe.am.bytes_per_pos",
     lambda: lethe("L/moirai", "am", "bytes_per_pos"), f2, "2.45"),
    ("Abstract, §6.3 Table E", "MOIRAI compute per Swahili sentence vs English", "summary.json models.L/moirai.lethe.sw.flops_vs_en",
     lambda: lethe("L/moirai", "sw", "flops_vs_en"), f2, "1.09"),
    ("Abstract, §6.3 Table E", "BPE-8k compute per Swahili sentence vs English", "summary.json models.L/bpe.lethe.sw.flops_vs_en",
     lambda: lethe("L/bpe", "sw", "flops_vs_en"), f2, "1.59"),
    ("§6.3 Table E", "MOIRAI compute per Zulu sentence vs English", "summary.json models.L/moirai.lethe.zu.flops_vs_en",
     lambda: lethe("L/moirai", "zu", "flops_vs_en"), f2, "1.18"),
    ("§6.3 Table E", "BPE-8k compute per Zulu sentence vs English", "summary.json models.L/bpe.lethe.zu.flops_vs_en",
     lambda: lethe("L/bpe", "zu", "flops_vs_en"), f2, "1.89"),
    ("Abstract, §6.3 Table E", "MOIRAI compute per Amharic sentence vs English", "summary.json models.L/moirai.lethe.am.flops_vs_en",
     lambda: lethe("L/moirai", "am", "flops_vs_en"), f2, "2.20"),
    ("Abstract, §6.3 Table E", "BPE-8k compute per Amharic sentence vs English", "summary.json models.L/bpe.lethe.am.flops_vs_en",
     lambda: lethe("L/bpe", "am", "flops_vs_en"), f2, "6.32"),
    ("§6.8", "BYTE compute per Amharic sentence vs English", "summary.json models.L/byte.lethe.am.flops_vs_en",
     lambda: lethe("L/byte", "am", "flops_vs_en"), f2, "1.74"),
    ("§6.8", "MOIRAI-U compute per Amharic sentence vs English", "summary.json models.L/moirai-utf8.lethe.am.flops_vs_en",
     lambda: lethe("L/moirai-utf8", "am", "flops_vs_en"), f2, "1.32"),
    ("Abstract, §6.8 Table H", "MOIRAI-U positions per Amharic sentence vs English (lowest)", "summary.json models.L/moirai-utf8.lethe.*.positions_vs_en",
     lambda: min(lethe("L/moirai-utf8", l, "positions_vs_en") for l in ("yo", "ha", "ig", "sw", "zu", "so", "am")), f2, "0.87"),
    ("Abstract, §6.8 Table H", "MOIRAI-U positions vs English (highest, Somali)", "summary.json models.L/moirai-utf8.lethe.*.positions_vs_en",
     lambda: max(lethe("L/moirai-utf8", l, "positions_vs_en") for l in ("yo", "ha", "ig", "sw", "zu", "so", "am")), f2, "1.18"),
    ("Abstract, §6.8", "BPE-8k positions per Amharic sentence vs English", "summary.json models.L/bpe.lethe.am.positions_vs_en",
     lambda: lethe("L/bpe", "am", "positions_vs_en"), f2, "6.14"),
    ("§6.8 Table H", "MOIRAI-U bytes per position, English", "summary.json models.L/moirai-utf8.lethe.en.bytes_per_pos",
     lambda: lethe("L/moirai-utf8", "en", "bytes_per_pos"), f2, "3.56"),
    ("§6.8 Table H", "MOIRAI-U bytes per position, Yorùbá", "summary.json models.L/moirai-utf8.lethe.yo.bytes_per_pos",
     lambda: lethe("L/moirai-utf8", "yo", "bytes_per_pos"), f2, "4.70"),
    ("§6.8 Table H", "MOIRAI-U bytes per position, Amharic", "summary.json models.L/moirai-utf8.lethe.am.bytes_per_pos",
     lambda: lethe("L/moirai-utf8", "am", "bytes_per_pos"), f2, "7.13"),
    ("§6.8", "Amharic positions per sentence, MOIRAI", "summary.json models.L/moirai.lethe.am.pos_per_sentence",
     lambda: lethe("L/moirai", "am", "pos_per_sentence"), lambda v: f"{v:.1f}", "91.4"),
    ("§6.8", "Amharic positions per sentence, MOIRAI-U", "summary.json models.L/moirai-utf8.lethe.am.pos_per_sentence",
     lambda: lethe("L/moirai-utf8", "am", "pos_per_sentence"), lambda v: f"{v:.1f}", "31.6"),
    ("§6.8", "Amharic positions per sentence, BPE-8k", "summary.json models.L/bpe.lethe.am.pos_per_sentence",
     lambda: lethe("L/bpe", "am", "pos_per_sentence"), lambda v: f"{v:.1f}", "220.3"),
    ("§6.8", "English positions per sentence, MOIRAI-U", "summary.json models.L/moirai-utf8.lethe.en.pos_per_sentence",
     lambda: lethe("L/moirai-utf8", "en", "pos_per_sentence"), lambda v: f"{v:.1f}", "36.5"),
    # boundaries, size L, all 1,008 kept sentences
    ("Abstract, §6.4 Table F", "MOIRAI chunks starting inside a character, Amharic", "summary.json models.L/moirai.boundaries.am.cuts_inside_utf8_char",
     lambda: bnd("L/moirai", "am", "cuts_inside_utf8_char"), pct1, "68.3%"),
    ("§6.4 Table F", "MOIRAI chunks starting inside a character, Yorùbá", "summary.json models.L/moirai.boundaries.yo.cuts_inside_utf8_char",
     lambda: bnd("L/moirai", "yo", "cuts_inside_utf8_char"), pct1, "11.7%"),
    ("§6.4", "Combining tone marks in the Yorùbá text", "boundaries_full.json L-moirai-s0.yo.combining_mark_chars",
     lambda: B["L-moirai-s0"]["yo"]["combining_mark_chars"], lambda v: f"{v:,}", "4,351"),
    ("§6.4", "Share of those marks that start a chunk", "summary.json models.L/moirai.boundaries.yo.combining_marks_starting_chunk",
     lambda: bnd("L/moirai", "yo", "combining_marks_starting_chunk"), pct1, "4.1%"),
    ("§6.4 Table F", "MOIRAI word-edge chunk starts, English", "summary.json models.L/moirai.boundaries.en.cuts_at_word_boundary",
     lambda: bnd("L/moirai", "en", "cuts_at_word_boundary"), pct1, "70.3%"),
    ("§6.4 Table F", "MOIRAI word-edge chunk starts, Hausa", "summary.json models.L/moirai.boundaries.ha.cuts_at_word_boundary",
     lambda: bnd("L/moirai", "ha", "cuts_at_word_boundary"), pct1, "77.6%"),
    ("§6.8", "MOIRAI word-edge chunk starts, Amharic", "summary.json models.L/moirai.boundaries.am.cuts_at_word_boundary",
     lambda: bnd("L/moirai", "am", "cuts_at_word_boundary"), pct1, "12.0%"),
    ("Abstract, §6.8", "MOIRAI-U word-edge chunk starts, Amharic", "summary.json models.L/moirai-utf8.boundaries.am.cuts_at_word_boundary",
     lambda: bnd("L/moirai-utf8", "am", "cuts_at_word_boundary"), pct1, "65.5%"),
    ("§6.8", "MOIRAI word-edge chunk starts, Yorùbá", "summary.json models.L/moirai.boundaries.yo.cuts_at_word_boundary",
     lambda: bnd("L/moirai", "yo", "cuts_at_word_boundary"), pct1, "56.1%"),
    ("§6.8", "MOIRAI-U word-edge chunk starts, Yorùbá", "summary.json models.L/moirai-utf8.boundaries.yo.cuts_at_word_boundary",
     lambda: bnd("L/moirai-utf8", "yo", "cuts_at_word_boundary"), pct1, "71.7%"),
    ("§6.8", "MOIRAI-U chunks starting inside a character (any language)", "summary.json models.L/moirai-utf8.boundaries.*.cuts_inside_utf8_char",
     lambda: max(bnd("L/moirai-utf8", l, "cuts_inside_utf8_char") for l in M["L/moirai-utf8"]["boundaries"]), pct1, "0.0%"),
    ("Abstract, §6.8", "MOIRAI-U Amharic bytes per chunk, size L", "summary.json models.L/moirai-utf8.boundaries.am.bytes_per_chunk",
     lambda: bnd("L/moirai-utf8", "am", "bytes_per_chunk"), f2, "7.12"),
    ("§6.8", "MOIRAI-U Amharic bytes per chunk, size M", "summary.json models.M/moirai-utf8.boundaries.am.bytes_per_chunk",
     lambda: bnd("M/moirai-utf8", "am", "bytes_per_chunk"), f2, "5.84"),
    # ANAMNESIS
    ("§6.5", "Common seen-language loss for the loss-to-loss comparison", "summary.json anamnesis.common_seen_bpb",
     lambda: S["anamnesis"]["common_seen_bpb"], f3, "1.845"),
    ("§6.5", "Predicted unseen loss there, BYTE", "summary.json anamnesis.byte.flores_unseen.at_common_seen",
     lambda: S["anamnesis"]["byte"]["flores_unseen"]["at_common_seen"], f3, "4.476"),
    ("§6.5", "Predicted unseen loss there, BPE-8k", "summary.json anamnesis.bpe.flores_unseen.at_common_seen",
     lambda: S["anamnesis"]["bpe"]["flores_unseen"]["at_common_seen"], f3, "4.541"),
    ("§6.5", "Predicted unseen loss there, MOIRAI", "summary.json anamnesis.moirai.flores_unseen.at_common_seen",
     lambda: S["anamnesis"]["moirai"]["flores_unseen"]["at_common_seen"], f3, "4.571"),
    ("§6.5", "Loss-to-loss slope, BYTE", "summary.json anamnesis.byte.flores_unseen.slope",
     lambda: S["anamnesis"]["byte"]["flores_unseen"]["slope"], f2, "0.65"),
    ("§6.5", "Loss-to-loss slope, MOIRAI", "summary.json anamnesis.moirai.flores_unseen.slope",
     lambda: S["anamnesis"]["moirai"]["flores_unseen"]["slope"], f2, "0.36"),
]


def main() -> int:
    rows, failed = [], 0
    for where, claim, src, fn, fmt, printed in CLAIMS:
        try:
            got = fmt(fn())
        except Exception as e:                       # a missing key is a failure, not a crash
            got = f"error: {type(e).__name__}: {e}"
        ok = got == printed
        failed += not ok
        rows.append((where, claim, printed, got, src, ok))
        print(f"{'PASS' if ok else 'FAIL'}  {claim}: paper {printed}, results {got}")
    print(f"\n{len(rows) - failed} of {len(rows)} claims match the result files.")
    if "--write" in sys.argv:
        out = ["# CHECKS: every headline number in PROMETHEUS v2, and where it comes from", "",
               "Generated by `python scripts/check_claims.py --write`. Each row recomputes a number printed in",
               "the paper (`paper/prometheus_v2.md`, `paper/prometheus_v2.pdf`) from the result files,",
               "rounds it as the paper does and compares the two. Run the script yourself: it reads only the",
               "files in `results/` and needs nothing but Python.", "",
               "To check the result files themselves, rerun the commands in the paper's §8 (also in",
               "`README.md`): `scripts/delphi_audit.py` and `scripts/unicode_forms.py` rebuild the DELPHI-0",
               "files on a laptop, and `scripts/modal_grid.py` retrains the 42 runs. Every run record in",
               "`results/runs/` carries its configuration, parameter counts, training FLOPs, learning curve and",
               "final evaluations, and `scripts/analyze.py` rebuilds `summary.json` and every table and figure",
               "from them.", "",
               f"**{len(rows) - failed} of {len(rows)} claims match.**", "",
               "| where in the paper | claim | paper | recomputed | source | |", "|---|---|---|---|---|---|"]
        for where, claim, printed, got, src, ok in rows:
            out.append(f"| {where} | {claim} | {printed} | {got} | `{src}` | {'✓' if ok else '✗'} |")
        out += ["", "## Conventions", "",
                "- Bits per byte are means over 3 seeds; ± is the standard deviation over seeds.",
                "- *Seen* is the mean over English, Yorùbá, Hausa and Igbo; *unseen Latin* over Swahili, Zulu",
                "  and Somali; *Amharic* is the unseen-script language.",
                "- Iso-FLOPs gaps interpolate the reference model's loss log-linearly in training FLOPs",
                "  between sizes (`scripts/analyze.py`, `iso_flops`).",
                "- Paired differences take MOIRAI and BYTE runs with the same seed, which saw identical",
                "  batches, and report the mean and standard deviation of the per-seed differences.",
                "- Boundary statistics use all 1,008 FLORES sentences per language that fit the evaluation",
                "  window, recomputed from the saved checkpoints (`results/boundaries_full.json`).",
                "- Premiums are tokens for a language over tokens for the English translation of the same",
                "  1,012 sentences, with special tokens excluded."]
        (ROOT / "CHECKS.md").write_text("\n".join(out) + "\n")
        print("wrote", ROOT / "CHECKS.md")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
