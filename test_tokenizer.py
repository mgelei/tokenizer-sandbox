import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tokenizer import _CHUNKS, Tokenizer, _merge

CORPUS = (
    "The quick brown fox jumps over the lazy dog. The dog doesn't mind; the fox does.\n"
    "Árvíztűrő tükörfúrógép, 日本語のテキスト, 1234567 aaaaaaa 🎉🎉\n"
) * 5


def naive_merges(text, count):
    """Textbook BPE that recounts everything each step, as a reference."""
    words = [(list(c.encode()), n) for c, n in Counter(_CHUNKS.findall(text)).items()]
    merges = []
    while len(merges) < count:
        pairs = Counter()
        for word, n in words:
            for pair in zip(word, word[1:]):
                pairs[pair] += n
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        if pairs[best] < 2:
            break
        words = [(_merge(word, best, 256 + len(merges)), n) for word, n in words]
        merges.append(best)
    return merges


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.train(CORPUS, 400, ["<|end|>", "<|end|>!"])

    def test_known_merges(self):
        tok = Tokenizer.train("aaabdaaabac", 258)
        self.assertEqual(tok.merges, [(97, 97), (97, 98)])
        self.assertEqual(tok.encode("aaab"), [256, 257])

    def test_training_matches_naive_reference(self):
        self.assertEqual(Tokenizer.train(CORPUS, 456).merges, naive_merges(CORPUS, 200))
        rng = random.Random(0)
        for _ in range(100):
            text = "".join(rng.choices("aabc ", k=300))
            self.assertEqual(Tokenizer.train(text, 316).merges, naive_merges(text, 60))

    def test_round_trip(self):
        samples = ["", " ", "\r\n\t  x  ", "snake_case __init__", "x²½", "e\u0301", "नमस्ते",
                   "👩‍👩‍👧", "\0\x1c\u2028\U0010ffff", "<|end|>", CORPUS]
        rng = random.Random(1)
        valid = [*range(0xD800), *range(0xE000, 0x110000)]
        samples += ["".join(map(chr, rng.choices(valid, k=50))) for _ in range(200)]
        for text in samples:
            for special in (False, True):
                with self.subTest(text=text, special=special):
                    self.assertEqual(self.tok.decode(self.tok.encode(text, special)), text)

    def test_compresses(self):
        self.assertLess(len(self.tok.encode(CORPUS)), len(CORPUS.encode()) / 2)

    def test_special_tokens(self):
        end, end2 = self.tok.special_tokens.values()
        self.assertEqual(self.tok.encode("<|end|><|end|>!", allow_special=True), [end, end2])
        self.assertNotIn(end, self.tok.encode("<|end|>"))

    def test_special_tokens_are_not_trained_on(self):
        self.assertEqual(Tokenizer.train("<|end|>" * 50, 300, ["<|end|>"]).merges, [])

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tok.json"
            self.tok.save(path)
            loaded = Tokenizer.load(path)
        self.assertEqual(loaded.merges, self.tok.merges)
        self.assertEqual(loaded.special_tokens, self.tok.special_tokens)
        self.assertEqual(loaded.encode(CORPUS), self.tok.encode(CORPUS))

    def test_partial_character(self):
        self.assertEqual(Tokenizer().decode([0xF0, 0x9F]), "\ufffd")

    def test_invalid_input(self):
        for bad_id in (-1, self.tok.vocab_size):
            with self.assertRaises(ValueError):
                self.tok.decode([bad_id])
        for make in (
            lambda: Tokenizer.train("x", 255),
            lambda: Tokenizer([(97, 256)]),
            lambda: Tokenizer([(97, 97), (97, 97)]),
            lambda: Tokenizer(special_tokens=[""]),
        ):
            with self.assertRaises(ValueError):
                make()


if __name__ == "__main__":
    unittest.main()
