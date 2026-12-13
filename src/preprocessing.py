import nltk
from src.custom_preprocessing import custom_process_comment
from src.paper_preprocessing import paper_process_comment


nltk.download("stopwords", quiet=True)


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