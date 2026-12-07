"""Arabic text cleaning and tokenization.

Two pipelines:
- "paper":  the cleaning steps described in the paper (no stemming, no normalization).
- "custom": paper steps + Arabic letter normalization + repeated-letter squashing + ISRI stemming.
- "norm":   paper steps + normalization only (no stemming). Stopwords are removed BEFORE normalizing,
            so the NLTK list (written with أ/ة/ى) still matches; in "custom" they are compared after.

Fixes compared with the original src/process_data.py:
1. Negation / contrast words (لا، لم، لن، ليس، غير، ما، ولا، لكن ...) are KEPT.
   NLTK's Arabic stopword list contains them, and removing them flips the meaning
   ("لا أنصح بالكتاب" -> "أنصح بالكتاب").
2. Diacritics (tashkeel) are deleted, not replaced by a space, so words are not split in half.
3. The lower() result is actually used (the old paper pipeline overwrote it).
"""

import re
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.stem.isri import ISRIStemmer

# Words that carry sentiment polarity and must never be dropped as "stopwords".
NEGATION_WORDS: frozenset[str] = frozenset({
    "لا", "لم", "لن", "ليس", "ليست", "لست", "لسنا", "ليسوا",
    "غير", "ما", "ولا", "ولم", "ولن", "وليس", "بدون", "دون",
    "لكن", "ولكن", "لكنه", "لكنها", "بل", "مش", "مو", "ماهو",
})

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
IP_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMOJI_PATTERN = re.compile(
    "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF\u2700-\u27BF\u200D\uFE0F]"
)
PUNCT_PATTERN = re.compile(
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~\u060C\u061B\u061F\u00AB\u00BB]"
)
SYMBOL_PATTERN = re.compile(r"[\u00A2-\u00BF\u20A0-\u20CF\u2190-\u21FF\u2200-\u22FF]")
# Tashkeel + superscript alef + tatweel: removed WITHOUT leaving a space.
DIACRITICS_PATTERN = re.compile(r"[\u064B-\u065F\u0670\u0640]")
REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
ALEF_PATTERN = re.compile(r"[إأآٱ]")
TOKEN_PATTERN = re.compile(r"\S+")

_STEMMER = ISRIStemmer()
# The Arabic stopword list ships with the project (data/nltk_data), so no download is needed (Kaggle offline).
nltk.data.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "nltk_data"))


@lru_cache(maxsize=2)
def arabic_stopwords(keep_negations: bool = True) -> frozenset[str]:
    """NLTK Arabic stopwords, optionally without the negation/contrast words."""
    try:
        words = nltk.corpus.stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = nltk.corpus.stopwords.words("arabic")
    stop = frozenset(words)
    return stop - NEGATION_WORDS if keep_negations else stop


def normalize_arabic(text: str) -> str:
    text = ALEF_PATTERN.sub("ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return REPEAT_CHAR_PATTERN.sub(r"\1\1", text)


def clean(text: str) -> str:
    """Steps shared by both pipelines (the paper's cleaning)."""
    text = str(text).lower()
    text = URL_PATTERN.sub(" رابط ", text)
    text = IP_PATTERN.sub(" عنوان ", text)
    text = DIACRITICS_PATTERN.sub("", text)
    text = EMOJI_PATTERN.sub(" ", text)
    text = PUNCT_PATTERN.sub(" ", text)
    text = SYMBOL_PATTERN.sub(" ", text)
    return text


def preprocess(text: str, mode: str = "paper", keep_negations: bool = True) -> list[str]:
    """Clean one review and return its tokens.

    mode: "paper" or "custom".
    keep_negations: True = our fix; False = the original behaviour (drops لا/لم/ليس...).
    """
    if mode not in {"paper", "custom", "norm"}:
        raise ValueError(f"unknown mode: {mode}")

    text = clean(text)
    if mode == "custom":
        text = normalize_arabic(text)

    stop = arabic_stopwords(keep_negations)
    tokens = [t for t in TOKEN_PATTERN.findall(text) if t not in stop]

    if mode == "norm":
        return [normalize_arabic(t) for t in tokens]

    if mode == "custom":
        # Negations are short; keep them as-is instead of stemming them away.
        tokens = [t if t in NEGATION_WORDS else _STEMMER.stem(t) for t in tokens if len(t) > 1 or t in NEGATION_WORDS]
    return tokens
