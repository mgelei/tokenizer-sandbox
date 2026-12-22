# tokenizer-sandbox

A trainable byte-level BPE tokenizer in a single Python file, with no dependencies.

```python
from tokenizer import Tokenizer

tok = Tokenizer.train(open("corpus.txt", encoding="utf-8").read(),
                      vocab_size=4096, special_tokens=["<|end|>"])
ids = tok.encode("Hello, world!")
assert tok.decode(ids) == "Hello, world!"

tok.save("tokenizer.json")
tok = Tokenizer.load("tokenizer.json")
```

Special tokens in the input are treated as plain text unless you pass
`encode(text, allow_special=True)`.

## Command line

```sh
python tokenizer.py train corpus.txt -o tokenizer.json --vocab-size 4096 --special '<|end|>'
echo "Hello" | python tokenizer.py encode tokenizer.json
echo "72 105" | python tokenizer.py decode tokenizer.json
```

## Tests

```sh
python -m unittest
```
