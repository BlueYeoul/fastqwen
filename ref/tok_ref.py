import sys, base64, tiktoken
d = sys.argv[1]
ranks = {}
for line in open(d + "/tiktoken.model", "rb"):
    if line.strip():
        t, r = line.split(); ranks[base64.b64decode(t)] = int(r)
pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
enc = tiktoken.Encoding(name="q", pat_str=pat, mergeable_ranks=ranks, special_tokens={})
text = open(sys.argv[2], encoding="utf-8", newline="").read()
print(",".join(map(str, enc.encode(text, disallowed_special=()))))
