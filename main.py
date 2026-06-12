from __future__ import annotations

import heapq
import textwrap
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

INITIAL_VOCAB_SIZE = 256

Pair = Tuple[int, int]
MergeRule = Tuple[Pair, int]


@dataclass(slots=True)
class BasicTokenizer:
    merges: List[MergeRule] = field(default_factory=list)
    merge_lookup: Dict[Pair, int] = field(default_factory=dict)
    vocab: Dict[int, bytes] = field(default_factory=dict)
    vocab_size: int = INITIAL_VOCAB_SIZE

    def __post_init__(self) -> None:
        if not self.vocab:
            self.vocab = {i: bytes([i]) for i in range(INITIAL_VOCAB_SIZE)}


def _inc(
    counts: Dict[Pair, int],
    positions: Dict[Pair, Set[int]],
    pair: Pair,
    pos: int,
) -> None:
    counts[pair] += 1
    positions[pair].add(pos)


def _dec(
    counts: Dict[Pair, int],
    positions: Dict[Pair, Set[int]],
    pair: Pair,
    pos: int,
) -> None:
    c = counts.get(pair, 0) - 1
    if c <= 0:
        counts.pop(pair, None)
        positions.pop(pair, None)
    else:
        counts[pair] = c
        positions[pair].discard(pos)


def train(
    tokenizer: BasicTokenizer,
    text: str,
    target_vocab_size: int,
) -> List[int]:
    ids = list(text.encode("utf-8"))
    n = len(ids)

    if target_vocab_size <= INITIAL_VOCAB_SIZE or n < 2:
        return ids

    prv = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))
    alive = bytearray(b"\x01" * n)

    pair_counts: Dict[Pair, int] = defaultdict(int)
    pair_positions: Dict[Pair, Set[int]] = defaultdict(set)

    for i in range(n - 1):
        pair = (ids[i], ids[i + 1])
        pair_counts[pair] += 1
        pair_positions[pair].add(i)

    next_token = INITIAL_VOCAB_SIZE
    max_merges = target_vocab_size - INITIAL_VOCAB_SIZE

    for _ in range(max_merges):
        if not pair_counts:
            break

        best_pair = max(pair_counts, key=pair_counts.__getitem__)
        freq = pair_counts[best_pair]
        if freq < 2:
            break

        a, b = best_pair
        tokenizer.vocab[next_token] = tokenizer.vocab[a] + tokenizer.vocab[b]
        tokenizer.merges.append((best_pair, next_token))
        tokenizer.merge_lookup[best_pair] = next_token
        tokenizer.vocab_size += 1

        positions = list(pair_positions.pop(best_pair))
        pair_counts.pop(best_pair, None)

        for p in positions:
            if not alive[p]:
                continue

            r = nxt[p]
            if r >= n or not alive[r] or ids[r] != b:
                continue

            rr = nxt[r]
            lp = prv[p]

            if lp >= 0:
                _dec(pair_counts, pair_positions, (ids[lp], ids[p]), lp)
                _inc(pair_counts, pair_positions, (ids[lp], next_token), lp)

            if rr < n and alive[rr]:
                _dec(pair_counts, pair_positions, (ids[r], ids[rr]), r)
                _inc(pair_counts, pair_positions, (next_token, ids[rr]), p)

            ids[p] = next_token
            alive[r] = 0
            nxt[p] = rr
            if rr < n:
                prv[rr] = p

        next_token += 1

    return [ids[i] for i in range(n) if alive[i]]


def encode(tokenizer: BasicTokenizer, text: str) -> List[int]:
    ids = list(text.encode("utf-8"))
    n = len(ids)
    if n < 2 or not tokenizer.merges:
        return ids

    priority: Dict[Pair, int] = {
        pair: idx for idx, (pair, _) in enumerate(tokenizer.merges)
    }

    prv = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))
    alive = bytearray(b"\x01" * n)

    heap: List[Tuple[int, int]] = []
    for i in range(n - 1):
        pair = (ids[i], ids[i + 1])
        pri = priority.get(pair)
        if pri is not None:
            heapq.heappush(heap, (pri, i))

    while heap:
        pri, p = heapq.heappop(heap)

        if not alive[p]:
            continue

        r = nxt[p]
        if r >= n or not alive[r]:
            continue

        if priority.get((ids[p], ids[r])) != pri:
            continue

        _, new_token = tokenizer.merges[pri]
        rr = nxt[r]
        lp = prv[p]

        ids[p] = new_token
        alive[r] = 0
        nxt[p] = rr
        if rr < n:
            prv[rr] = p

        if lp >= 0:
            left_pair = (ids[lp], new_token)
            left_pri = priority.get(left_pair)
            if left_pri is not None:
                heapq.heappush(heap, (left_pri, lp))

        if rr < n and alive[rr]:
            right_pair = (new_token, ids[rr])
            right_pri = priority.get(right_pair)
            if right_pri is not None:
                heapq.heappush(heap, (right_pri, p))

    return [ids[i] for i in range(n) if alive[i]]


def decode(tokenizer: BasicTokenizer, ids: List[int]) -> str:
    return b"".join(tokenizer.vocab[t] for t in ids).decode("utf-8")


def main() -> None:
    tokenizer = BasicTokenizer()
    parser = ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("--vocab_size", default=270, type=int)
    args = parser.parse_args()
    corpus = Path(args.corpus).read_text("utf-8")
    final_ids = train(tokenizer, text=corpus, target_vocab_size=args.vocab_size)

    print("Final Token IDs:")
    print(final_ids)

    print("\nLearned Merges:")
    for pair, token in tokenizer.merges:
        print(f"{pair} -> {token} {tokenizer.vocab[token]!r}")

    decoded = decode(tokenizer, final_ids)
    print(f"\nRound-trip decode matches original: {decoded == corpus}")

    re_encoded = encode(tokenizer, corpus)
    print(f"encode() matches train() output:    {re_encoded == final_ids}")


if __name__ == "__main__":
    main()
