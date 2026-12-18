# rust-tokenizer
is a byte-pair encoding tokenizer. It basically reads a text file and learns which pairs of bytes to merge into new tokens. It encodes text into token IDs and decodes the IDs back into text.

#### Future improvements
Future improvements include:
- Reserved tokens such as <|endoftext|>
- Token counts across languages
- A faster encoder
- A vocabulary trained on a different language like Hindi or Spanish
- GPT-4's tokenizer, where you work out its merges from token ranks and split numbers into groups of up to 3 digits, so the space before `1999` becomes a token of its own, followed by `199` and `9`