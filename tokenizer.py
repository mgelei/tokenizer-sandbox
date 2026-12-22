"""A byte-level BPE (byte pair encoding) tokenizer using only the standard library.

Token ids are laid out as: 0-255 raw bytes, then one id per learned merge,
then special tokens. Any valid Unicode string round-trips exactly.
"""

from __future__ import annotations

import argparse
import heapq
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

Pair = tuple[int, int]

# Text is cut into chunks first and merges never cross a chunk boundary, so
# tokens stay within one word, number, punctuation run or whitespace run.
# Every character matches some branch, so no input is dropped.
_CHUNKS = re.compile(
    r"'(?:[sdmt]|ll|ve|re)"  # English contractions
    r"| ?[^\W\d_]+"  # letters, with an optional leading space
    r"| ?\d{1,3}"  # digits, in groups of up to three
    r"| ?(?:[^\s\w]|_)+"  # punctuation and symbols
    r"|\s+(?!\S)"  # whitespace, leaving one space for the next word
    r"|\s+"
)
_CACHE_LIMIT = 100_000
_FORMAT_VERSION = 1


def _merge(ids: Sequence[int], pair: Pair, new_id: int) -> list[int]:
    """Replace each non-overlapping occurrence of `pair`, left to right."""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _special_splitter(special_tokens: Iterable[str]) -> re.Pattern[str] | None:
    # Longest first, so a token that is a prefix of another doesn't shadow it.
    ordered = sorted(special_tokens, key=len, reverse=True)
    return re.compile("(" + "|".join(map(re.escape, ordered)) + ")") if ordered else None


class Tokenizer:
    def __init__(self, merges: Iterable[Pair] = (), special_tokens: Iterable[str] = ()):
        self.merges: list[Pair] = [(a, b) for a, b in merges]
        self._ranks: dict[Pair, int] = {}
        self._vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            new_id = len(self._vocab)
            if not (0 <= a < new_id and 0 <= b < new_id):
                raise ValueError(f"merge {(a, b)} refers to a token that does not exist yet")
            if (a, b) in self._ranks:
                raise ValueError(f"duplicate merge {(a, b)}")
            self._ranks[a, b] = new_id
            self._vocab.append(self._vocab[a] + self._vocab[b])

        self.special_tokens: dict[str, int] = {}
        for token in special_tokens:
            if not token or token in self.special_tokens:
                raise ValueError(f"special tokens must be non-empty and unique: {token!r}")
            self.special_tokens[token] = len(self._vocab)
            self._vocab.append(token.encode("utf-8"))
        self._splitter = _special_splitter(self.special_tokens)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @classmethod
    def train(
        cls,
        texts: str | Iterable[str],
        vocab_size: int,
        special_tokens: Iterable[str] = (),
    ) -> Tokenizer:
        """Learn merges from `texts`.

        `vocab_size` is the total, including the 256 bytes and special tokens.
        The result is smaller if the text runs out of repeated pairs. Special
        tokens occurring in the text are skipped rather than learned from.
        """
        special_tokens = list(special_tokens)
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")
        if isinstance(texts, str):
            texts = [texts]

        splitter = _special_splitter(special_tokens)
        chunk_counts: Counter[str] = Counter()
        for text in texts:
            # Odd-numbered parts are the special tokens themselves.
            for part in splitter.split(text)[::2] if splitter else [text]:
                chunk_counts.update(_CHUNKS.findall(part))

        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())
        pair_counts: Counter[Pair] = Counter()
        words_with: defaultdict[Pair, set[int]] = defaultdict(set)
        for w, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[w]
                words_with[pair].add(w)

        # Max-heap of (-count, pair). Counts change as merges are made, so an
        # entry is only trusted if it still matches pair_counts when popped.
        # Ties go to the lowest pair, which makes training deterministic.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[Pair] = []
        while heap and len(merges) < num_merges:
            neg_count, pair = heapq.heappop(heap)
            if pair_counts[pair] != -neg_count:
                continue
            if -neg_count < 2:
                break
            new_id = 256 + len(merges)
            merges.append(pair)

            # Only the words containing this pair need recounting.
            changed: set[Pair] = set()
            for w in words_with.pop(pair):
                old = words[w]
                new = _merge(old, pair, new_id)
                for p in zip(old, old[1:]):
                    pair_counts[p] -= freqs[w]
                    changed.add(p)
                for p in zip(new, new[1:]):
                    pair_counts[p] += freqs[w]
                    words_with[p].add(w)
                    changed.add(p)
                words[w] = new
            for p in changed:
                if pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
                else:
                    del pair_counts[p]
                    words_with.pop(p, None)
        return cls(merges, special_tokens)

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Convert text to token ids.

        By default special tokens in `text` are encoded as ordinary text, so
        untrusted input cannot inject them. Pass allow_special=True to map
        them to their ids.
        """
        if not (allow_special and self._splitter):
            return self._encode_ordinary(text)
        ids: list[int] = []
        for i, part in enumerate(self._splitter.split(text)):
            if i % 2:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in _CHUNKS.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        # Apply merges in the order they were learned.
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self._ranks.get(p, self.vocab_size))
            if pair not in self._ranks:
                break
            ids = _merge(ids, pair, self._ranks[pair])
        if len(self._cache) < _CACHE_LIMIT:
            self._cache[chunk] = ids
        return ids

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(map(self.token_bytes, ids))

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        """Convert token ids to text.

        A token may hold only part of a multi-byte character, so decoding an
        arbitrary slice of ids can give U+FFFD; use decode_bytes to avoid that.
        """
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    def token_bytes(self, token_id: int) -> bytes:
        if not 0 <= token_id < self.vocab_size:
            raise ValueError(f"unknown token id {token_id}")
        return self._vocab[token_id]

    def save(self, path: str | Path) -> None:
        data = {
            "version": _FORMAT_VERSION,
            "merges": self.merges,
            "special_tokens": list(self.special_tokens),
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer file version: {data.get('version')!r}")
        return cls(data["merges"], data["special_tokens"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Byte-level BPE tokenizer")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="learn a vocabulary from UTF-8 text files")
    train.add_argument("files", nargs="+", type=Path)
    train.add_argument("-o", "--output", default="tokenizer.json", type=Path)
    train.add_argument("--vocab-size", type=int, default=4096)
    train.add_argument("--special", action="append", default=[], metavar="TOKEN")

    encode = commands.add_parser("encode", help="text on stdin to ids on stdout")
    encode.add_argument("model", type=Path)
    encode.add_argument("--allow-special", action="store_true")

    decode = commands.add_parser("decode", help="ids on stdin to text on stdout")
    decode.add_argument("model", type=Path)

    args = parser.parse_args(argv)
    # Files and pipes are handled as bytes so newlines are never translated.
    try:
        if args.command == "train":
            texts = (path.read_bytes().decode("utf-8") for path in args.files)
            tokenizer = Tokenizer.train(texts, args.vocab_size, args.special)
            tokenizer.save(args.output)
            print(f"wrote {args.output} ({tokenizer.vocab_size} tokens)", file=sys.stderr)
        elif args.command == "encode":
            text = sys.stdin.buffer.read().decode("utf-8")
            print(*Tokenizer.load(args.model).encode(text, args.allow_special))
        else:
            ids = map(int, sys.stdin.read().split())
            sys.stdout.buffer.write(Tokenizer.load(args.model).decode_bytes(ids))
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
