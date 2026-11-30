"""Language registry for PROMETHEUS v2."""
from __future__ import annotations

# Languages the models are trained on, with sampling weights by *bytes*.
# English-majority on purpose: it mirrors the mix every frontier model is
# trained on, which is what creates the token tax in the first place.
TRAIN_MIX = {"en": 0.50, "yo": 1 / 6, "ha": 1 / 6, "ig": 1 / 6}

# In-domain held-out text (same publishers/genre as training).
#   seen:   en (C4), yo / ha / ig (AfriBERTa: BBC + Common Crawl)
#   unseen: pcm (Nigerian Pidgin, English-lexified: near transfer)
#           sw  (Swahili, Latin-script Bantu: mid transfer)
#           am  (Amharic, Ge'ez script never seen in training: far transfer)
EVAL_SEEN = ["en", "yo", "ha", "ig"]
EVAL_UNSEEN = ["pcm", "sw", "am"]

# FLORES-200 codes for the parallel evaluation of the trained models.
FLORES_MODEL_EVAL = {
    "en": "eng_Latn", "yo": "yor_Latn", "ha": "hau_Latn", "ig": "ibo_Latn",
    "sw": "swh_Latn", "am": "amh_Ethi", "zu": "zul_Latn", "so": "som_Latn",
}

# Every African language in FLORES-200 (DELPHI-0 audit), by ISO 639-3 + script.
FLORES_AFRICAN = [
    "afr_Latn", "aka_Latn", "amh_Ethi", "arz_Arab", "ary_Arab", "aeb_Arab",
    "bam_Latn", "bem_Latn", "cjk_Latn", "dik_Latn", "dyu_Latn", "ewe_Latn",
    "fon_Latn", "fuv_Latn", "gaz_Latn", "hau_Latn", "ibo_Latn", "kab_Latn",
    "kam_Latn", "kbp_Latn", "kea_Latn", "kik_Latn", "kin_Latn", "kmb_Latn",
    "knc_Arab", "knc_Latn", "kon_Latn", "lin_Latn", "lua_Latn", "lug_Latn",
    "luo_Latn", "mos_Latn", "nso_Latn", "nus_Latn", "nya_Latn", "plt_Latn",
    "run_Latn", "sag_Latn", "sna_Latn", "som_Latn", "sot_Latn", "ssw_Latn",
    "swh_Latn", "taq_Latn", "taq_Tfng", "tir_Ethi", "tsn_Latn", "tso_Latn",
    "tum_Latn", "twi_Latn", "tzm_Tfng", "umb_Latn", "wol_Latn", "xho_Latn",
    "yor_Latn", "zul_Latn",
]

# Nigerian languages present in FLORES-200 (Nigerian Pidgin is not in FLORES).
FLORES_NIGERIAN = ["yor_Latn", "ibo_Latn", "hau_Latn", "fuv_Latn", "knc_Latn", "knc_Arab"]

NAMES = {
    "en": "English", "yo": "Yorùbá", "ha": "Hausa", "ig": "Igbo",
    "pcm": "Nigerian Pidgin", "sw": "Swahili", "am": "Amharic",
    "zu": "Zulu", "so": "Somali",
}
