#!/usr/bin/env python3
"""Write tests/data/tiny-gpt2: a GPT-2-shaped checkpoint of a few kilobytes (config.json, model.safetensors,
vocab.json, merges.txt), the files `import` reads, for the import checks of cli_smoke.sh. Byte-level tokens
(256 bytes and <|endoftext|>), one block of width 8, a context of 16; the weights are a fixed pseudo-random
sequence, so the files are the same every run. Run it by hand when the fixture should change:
    python3 tests/make_tiny_gpt2.py tests/data/tiny-gpt2
"""
import json, struct, sys, os

def bytes_to_unicode():  # GPT-2's byte-level alphabet
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

def main(out):
    os.makedirs(out, exist_ok=True)
    L, H, D, P, F = 1, 2, 8, 16, 32
    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    vocab["<|endoftext|>"] = 256
    V = len(vocab)
    with open(os.path.join(out, "vocab.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(vocab, f, ensure_ascii=False)
    with open(os.path.join(out, "merges.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("#version: 0.2\n")
    cfg = {"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2", "activation_function": "gelu_new",
           "layer_norm_epsilon": 1e-05, "n_ctx": P, "n_embd": D, "n_head": H, "n_layer": L, "n_positions": P,
           "vocab_size": V}
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=1)
        f.write("\n")
    seed = [12345]
    def rnd():  # a fixed linear congruential sequence in [-0.5, 0.5)
        seed[0] = (seed[0] * 1103515245 + 12345) % 2147483648
        return seed[0] / 2147483648.0 - 0.5
    tensors = [("wte.weight", [V, D]), ("wpe.weight", [P, D])]
    for i in range(L):
        h = "h.%d." % i
        tensors += [(h + "ln_1.weight", [D]), (h + "ln_1.bias", [D]), (h + "attn.c_attn.weight", [D, 3 * D]),
                    (h + "attn.c_attn.bias", [3 * D]), (h + "attn.c_proj.weight", [D, D]), (h + "attn.c_proj.bias", [D]),
                    (h + "ln_2.weight", [D]), (h + "ln_2.bias", [D]), (h + "mlp.c_fc.weight", [D, F]),
                    (h + "mlp.c_fc.bias", [F]), (h + "mlp.c_proj.weight", [F, D]), (h + "mlp.c_proj.bias", [D])]
    tensors += [("ln_f.weight", [D]), ("ln_f.bias", [D])]
    header, data, off = {"__metadata__": {"format": "pt"}}, b"", 0
    for name, shape in tensors:
        n = 1
        for s in shape:
            n *= s
        blob = struct.pack("<%df" % n, *[rnd() for _ in range(n)])
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + len(blob)]}
        data += blob
        off += len(blob)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(os.path.join(out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + data)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/data/tiny-gpt2")
