import re
from re import Pattern
import nltk
from nltk.stem.isri import ISRIStemmer
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

nltk.download("stopwords", quiet=True)

TOKENIZER : RegexpTokenizer = RegexpTokenizer(pattern=r"\S+")

STEMMER: ISRIStemmer = ISRIStemmer()

ARABIC_STOPWORDS: set[str] = set[str](stopwords.words("arabic"))

# Patterns
URL_PATTERN: Pattern[str] = re.compile(r"https?://\S+|www\.\S+")
IP_PATTERN: Pattern[str] = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMOJI_PATTERN: Pattern[str] = re.compile(r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\u2600-\u26FF\u2700-\u27BF\u200D\uFE0F]")
PUNCT_PATTERN: Pattern[str] = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~\u060C\u061B\u061F\u0640\u00AB\u00BB]")
SYMBOL_PATTERN: Pattern[str] = re.compile(r"[\u00A2-\u00BF\u20A0-\u20CF\u2190-\u21FF\u2200-\u22FF\u064B-\u065F\u0670]")
REPEAT_CHAR_PATTERN: Pattern[str] = re.compile(r"(.)\1{2,}")

# Arabic normalization map
ALEF_PATTERN: Pattern[str] = re.compile(r"[إأآاٱ]")
TEH_MARBURY_PATTERN: Pattern[str] = re.compile(r"ة")
ALEF_MAKSURA_PATTERN: Pattern[str] = re.compile(r"ى")
# normalization method to apply in custom method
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


def paper_process_comment(comment: str) -> list[str]:

    text : str = comment.lower()
    
    text = URL_PATTERN.sub(" رابط ", comment)
    text = IP_PATTERN.sub(" عنوان ", text)
    text = EMOJI_PATTERN.sub(" ", text)
    text = PUNCT_PATTERN.sub(" ", text)
    text = SYMBOL_PATTERN.sub(" ", text)
    
    tokens: list[str] = TOKENIZER.tokenize(text)

    return [token for token in tokens if token not in ARABIC_STOPWORDS]


def process_comment(comment : str , source="paper")-> list[str]:

    if source == "paper":
        return paper_process_comment(comment)
    else :
        return custom_process_comment(comment)


def build_vocab(tokenized_reviews : list[list[str]])-> dict[str , int]:
    
    vocab : dict[str , int] = {
        "PAD" : 0,
        "UNK" : 1
    }
    
    for tokens in tokenized_reviews :
        for token in tokens :
            if token not in vocab :
                vocab[token] = len(vocab)
    
    return vocab



# following methods for one review comment : list[str] tokens(words) , list[int] -> ids for one list

def tokens_to_ids(tokens : list[str], vocab : dict[str , int])-> list[int]: 
    return [vocab.get(token , vocab["UNK"]) for token in tokens]


def pad_or_truncate(ids : list[int], max_length : int, pad_id : int = 0 ) -> list[int]:
    
    if len(ids) > max_length:
        return ids[:max_length]

    return ids + [pad_id] * (max_length - len(ids))