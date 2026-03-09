import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

ORIG_ID = "google/gemma-3-270m"
ORIG_DIR = os.path.join(MODELS_DIR, "gemma-3-270m")

TT_DIR = os.path.join(MODELS_DIR, "gemma-3-270m-ttauto-retuned")
TT_SD_PATH = os.path.join(TT_DIR, "pytorch_model.bin")

HF_TOKEN = (
    os.environ.get("HUGGINGFACE_HUB_TOKEN")
    or os.environ.get("HF_TOKEN")
    or None
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("using device:", device)


# ---------- tiny TT reconstructor (same logic as before) ----------
def auto_split_vocab_hidden(cores, vocab_size):
    vocab_shapes, hidden_shapes = [], []
    prod = 1
    vocab_done = False
    for c in cores:
        _, mid, _ = c.shape
        if not vocab_done:
            vocab_shapes.append(mid)
            prod *= mid
            if prod == vocab_size:
                vocab_done = True
        else:
            hidden_shapes.append(mid)
    if prod != vocab_size:
        raise RuntimeError(f"TT cores don't multiply to vocab: {prod} vs {vocab_size}")
    return vocab_shapes, hidden_shapes


def reconstruct_dense_from_tt(cores, vocab_size, vocab_shapes, hidden_shapes, chunk=4096, device="cpu"):
    # final hidden dim
    hdim = 1
    for h in hidden_shapes:
        hdim *= h

    all_rows = []
    ids = torch.arange(vocab_size, device=device)
    for start in range(0, vocab_size, chunk):
        batch_ids = ids[start:start+chunk]

        # --- turn ids into multi-index ---
        idxs = []
        rems = batch_ids.clone()
        for s in reversed(vocab_shapes):
            idxs.insert(0, rems % s)
            rems = rems // s

        # first core
        core0 = cores[0].to(device)
        state = core0[0, idxs[0], :]            # [B, r1]

        # vocab part
        for d in range(1, len(vocab_shapes)):
            core = cores[d].to(device)          # [r_d, v_d, r_{d+1}]
            sel = core[:, idxs[d], :]           # [r_d, B, r_{d+1}]
            sel = sel.permute(1, 0, 2)          # [B, r_d, r_{d+1}]
            state = torch.bmm(state.unsqueeze(1), sel).squeeze(1)   # [B, r_{d+1}]

        # hidden part
        h = state
        for j in range(len(vocab_shapes), len(cores)):
            core = cores[j].to(device)          # [r, h, q]
            h = torch.einsum("...r,rhq->...hq", h, core)

        h = h.reshape(batch_ids.shape[0], hdim)
        all_rows.append(h.cpu())

    return torch.cat(all_rows, dim=0)  # [vocab, hdim]


# ---------- loaders ----------
def load_original():
    print("▶ loading ORIGINAL from HF/cache...")
    tok = AutoTokenizer.from_pretrained(
        ORIG_ID,
        cache_dir=ORIG_DIR,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )
    model = AutoModelForCausalLM.from_pretrained(
        ORIG_ID,
        cache_dir=ORIG_DIR,
        torch_dtype=torch.float32,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    ).to(device)
    model.eval()
    return tok, model


def load_tt_as_dense():
    # 1) tokenizer from original
    tok = AutoTokenizer.from_pretrained(
        ORIG_ID,
        cache_dir=ORIG_DIR,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )
    # 2) base model
    base = AutoModelForCausalLM.from_pretrained(
        ORIG_ID,
        cache_dir=ORIG_DIR,
        torch_dtype=torch.float32,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )

    # 3) load TT sd
    sd = torch.load(TT_SD_PATH, map_location="cpu")

    # collect TT cores
    cores = []
    i = 0
    while True:
        k = f"model.embed_tokens.cores.{i}"
        if k not in sd:
            break
        cores.append(sd[k])
        i += 1
    if not cores:
        raise RuntimeError("no TT cores in TT checkpoint")

    vocab_size = base.model.embed_tokens.num_embeddings
    hidden_size = base.model.embed_tokens.embedding_dim

    vocab_shapes, hidden_shapes = auto_split_vocab_hidden(cores, vocab_size)

    print("▶ reconstructing dense emb from TT cores (one-time)...")
    dense = reconstruct_dense_from_tt(
        cores, vocab_size, vocab_shapes, hidden_shapes,
        chunk=2048,
        device=device,
    )  # [vocab, hidden]

    # replace embedding
    base.model.embed_tokens = torch.nn.Embedding.from_pretrained(
        dense.to(device),
        freeze=False,
    )

    # tie head
    base.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False).to(device)
    base.lm_head.weight.data.copy_(dense.to(device))

    base.to(device)
    base.eval()
    return tok, base


def run(name, tok, model):
    prompt = "You are a helpful AI. Tell me a short fun fact about space and why its cool.\n"
    inputs = tok(prompt, return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=48,
            do_sample=False,
        )
    dt = time.time() - t0
    text = tok.decode(out[0], skip_special_tokens=True)
    print(f"[{name}] time: {dt:.3f} s")
    print(f"[{name}] output:")
    print(text)
    print()
    return dt


def main():
    orig_tok, orig_model = load_original()
    tt_tok, tt_model = load_tt_as_dense()

    t1 = run("ORIGINAL", orig_tok, orig_model)
    t2 = run("TT-DENSE", tt_tok, tt_model)

    print("=== SUMMARY ===")
    print(f"original: {t1:.3f} s")
    print(f"TT-DENSE: {t2:.3f} s")


if __name__ == "__main__":
    main()
