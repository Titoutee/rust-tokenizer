# rust-tokenizer
is a byte-pair encoding tokenizer. It basically reads a text file and learns which pairs of bytes to merge into new tokens. It encodes text into token IDs and decodes the IDs back into text.

#### GPT-2-like training

GPT-2's tokenizer comes from repeating the steps of earlier stages: find the most frequent pair, merge it, and repeat. GPT-2 did this 50,000 times on its training text. Its first six merges were:

New ID 	Pair of byte values 	Token
256 	(32, 116) 	␠t
257 	(32, 97) 	␠a
258 	(104, 101) 	he
259 	(105, 110) 	in
260 	(114, 101) 	re
261 	(111, 110) 	on

␠ marks a space, byte 32. Later merges build on earlier ones. Merge 262 combines ␠t and he into ␠the. This loop is called byte-pair encoding, or BPE.

#### Future improvements
Future improvements include:
- Reserved tokens such as <|endoftext|>
- Token counts across languages
- A faster encoder
- A vocabulary trained on a different language like Hindi or Spanish
- GPT-4's tokenizer, where you work out its merges from token ranks and split numbers into groups of up to 3 digits, so the space before `1999` becomes a token of its own, followed by `199` and `9`