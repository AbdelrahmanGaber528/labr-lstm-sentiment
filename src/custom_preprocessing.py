import re
import nltk
from nltk.stem.isri import ISRIStemmer
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

nltk.download("stopwords", quiet=True)

TOKENIZER = RegexpTokenizer(pattern=r"\S+")

STEMMER  = ISRIStemmer()

ARABIC_STOPWORDS: set[str] = set[str](stopwords.words("arabic"))



# Patterns to remove from comment
URL_PATTERN  = re.compile(r"https?://\S+|www\.\S+")
IP_PATTERN  = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMOJI_PATTERN  = re.compile(r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\u2600-\u26FF\u2700-\u27BF\u200D\uFE0F]")
PUNCT_PATTERN  = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~\u060C\u061B\u061F\u0640\u00AB\u00BB]")
SYMBOL_PATTERN  = re.compile(r"[\u00A2-\u00BF\u20A0-\u20CF\u2190-\u21FF\u2200-\u22FF\u064B-\u065F\u0670]")
REPEAT_CHAR_PATTERN  = re.compile(r"(.)\1{2,}")

# Arabic normalization
ALEF_PATTERN  = re.compile(r"[إأآاٱ]")
TEH_MARBURY_PATTERN  = re.compile(r"ة")
ALEF_MAKSURA_PATTERN = re.compile(r"ى")


# normalization method to apply arabic normalization
def normalize_arabic(text: str) -> str:
    text = ALEF_PATTERN.sub("ا", text)
    text = TEH_MARBURY_PATTERN.sub("ه", text)
    text = ALEF_MAKSURA_PATTERN.sub("ي", text)
    text = REPEAT_CHAR_PATTERN.sub(r"\1\1", text)
    return text



def custom_process_comment(comment: str) -> list[str]:

    text: str = comment.lower()

    text = URL_PATTERN.sub(" رابط ", text)
    text = IP_PATTERN.sub(" عنوان ", text)
    text = EMOJI_PATTERN.sub(" ", text)
    text = PUNCT_PATTERN.sub(" ", text)
    text = SYMBOL_PATTERN.sub(" ", text)

    text = normalize_arabic(text)

    tokens: list[str] = TOKENIZER.tokenize(text)

    filtered_tokens: list[str] = [
        token for token in tokens if token not in ARABIC_STOPWORDS and len(token) > 1
    ]

    return [STEMMER.stem(token) for token in filtered_tokens]
