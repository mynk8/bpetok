import textwrap
from collections import Counter
from typing import Dict


def get_pair_counts(ids):
    counts = Counter()
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1

    return counts


INITIAL_VOCAB_SIZE = 256


class BasicTokenizer:
    merge: Dict
    num_merges: int
    vocab: Dict
    vocab_size: int

    def __init__(self):
        self.merges = {}
        self.vocab = {}
        self.vocab_size = INITIAL_VOCAB_SIZE

        for i in range(INITIAL_VOCAB_SIZE):
            self.vocab[i] = bytes([i])


def train(tokenizer: BasicTokenizer, str: str, target_vocab_size: int):
    ids = list(str.encode("utf-8"))
    next_token = INITIAL_VOCAB_SIZE
    num_merges = target_vocab_size - INITIAL_VOCAB_SIZE
    for merge_num in range(num_merges):
        pair_counts = get_pair_counts(ids)
        if not pair_counts:
            print("Halting no more pairs to merge")
            break
        best_pair = max(pair_counts, key=pair_counts.get)

        # don't learn single frequency pairs
        if pair_counts[best_pair] < 2:
            break
        frequency = pair_counts[best_pair]
        tokenizer.vocab[next_token] = (
            tokenizer.vocab[best_pair[0]] + tokenizer.vocab[best_pair[1]]
        )
        tokenizer.merges[best_pair] = next_token
        ids = merge(ids, best_pair, next_token)
        tokenizer.vocab_size += 1
        print(
            f"merge {merge_num + 1}: "
            f"{best_pair} -> {next_token} "
            f"freq={frequency} "
            f"bytes={tokenizer.vocab[next_token]}"
        )
        next_token += 1
    return ids


def merge(ids, pair, new_token):
    result = []
    i = 0

    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            result.append(new_token)
            i += 2
        else:
            result.append(ids[i])
            i += 1

    return result


def decode(tokenizer, ids):
    return b"".join(tokenizer.vocab[t] for t in ids).decode("utf-8")


def encode(tokenizer: BasicTokenizer, str: str) -> list[int]:
    pass


def cleanup():
    pass


def main():
    tokenizer = BasicTokenizer()
    text = textwrap.dedent("""
    The quick brown fox jumps over the lazy dog.
    The quick brown fox runs through the forest.
    The dog runs through the field.
    The fox and the dog are animals.
    The forest is full of animals.
    """)

    final_ids = train(tokenizer, str=text, target_vocab_size=270)

    print("\n Final Token Ids: ")
    print(final_ids)

    print("\n Learned Merges: ")
    for pair, token in tokenizer.merges.items():
        print(f"{pair} -> {token}")

    decoded = decode(tokenizer, final_ids)
    print(decoded == text)


if __name__ == "__main__":
    main()
