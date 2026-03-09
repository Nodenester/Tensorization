import os
import torch
from transformers import AutoModelForCausalLM

# ------------------------------------------------
# CONFIG
# ------------------------------------------------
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

SAMPLE_IDS = [0, 1, 2, 42, 123, 999, 10_000, 50_000, 100_000, 200_000, 262_143]


def load_original():
    print("▶ loading original Gemma 3 to get real embedding and param count...")
    model = AutoModelForCausalLM.from_pretrained(
        ORIG_ID,
        cache_dir=ORIG_DIR,
        torch_dtype=torch.float32,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )
    return model


def count_params_model(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_params_state_dict(sd: dict) -> int:
    return sum(t.numel() for t in sd.values())


def collect_tt_cores(sd: dict):
    cores = []
    i = 0
    while True:
        key = f"model.embed_tokens.cores.{i}"
        if key not in sd:
            break
        cores.append(sd[key])
        i += 1
    if not cores:
        raise RuntimeError("No TT cores found in TT state dict")
    return cores


def detect_vocab_hidden_shapes(cores, vocab_size: int):
    """
    Walk TT cores and multiply 2nd dim until we reach vocab_size.
    After that, the cores belong to the hidden part.
    """
    vocab_shapes = []
    hidden_shapes = []
    prod = 1
    vocab_done = False
    for core in cores:
        r_in, mid, r_out = core.shape
        if not vocab_done:
            vocab_shapes.append(mid)
            prod *= mid
            if prod == vocab_size:
                vocab_done = True
        else:
            hidden_shapes.append(mid)
    if prod != vocab_size:
        raise RuntimeError(
            f"Could not match vocab_size={vocab_size} from TT cores, got product={prod}"
        )
    return vocab_shapes, hidden_shapes


def tt_lookup_single(cores, vocab_shapes, hidden_shapes, token_id: int, vocab_size: int):
    """
    Reconstruct ONE embedding vector from TT cores.
    Uses ellipsis einsum for the hidden part so arbitrary hidden chain works.
    """
    token_id = max(0, min(int(token_id), vocab_size - 1))

    # turn id into multi-index
    idxs = []
    rem = token_id
    for s in reversed(vocab_shapes):
        idxs.insert(0, rem % s)
        rem //= s

    # ----- vocab part -----
    core0 = cores[0]               # [1, v0, r1]
    h = core0[0, idxs[0], :]       # [r1]

    # remaining vocab cores: [r_d, v_d, r_{d+1}]
    for d in range(1, len(vocab_shapes)):
        core = cores[d]
        v_idx = idxs[d]
        # h: [r_d], core[:, v_idx, :]: [r_d, r_{d+1}]
        h = torch.matmul(h, core[:, v_idx, :])   # -> [r_{d+1}]

    # ----- hidden part -----
    # after this, h may become 2D, so use ellipsis in einsum
    for j in range(len(vocab_shapes), len(cores)):
        core = cores[j]  # [r_in, h_dim, r_out]
        h = torch.einsum("...r,rhq->...hq", h, core)  # works for 1D→2D, 2D→3D, etc.

    # flatten final hidden dims
    h = h.reshape(-1)
    return h


def main():
    # original model
    orig_model = load_original()
    orig_emb = orig_model.model.embed_tokens.weight.detach()
    vocab_size, hidden_size = orig_emb.shape
    orig_total_params = count_params_model(orig_model)

    # TT state dict
    print("▶ loading TT weights...")
    tt_sd = torch.load(TT_SD_PATH, map_location="cpu")
    tt_total_params = count_params_state_dict(tt_sd)

    # TT cores
    cores = collect_tt_cores(tt_sd)
    print("  TT cores:", [tuple(c.shape) for c in cores])

    vocab_shapes, hidden_shapes = detect_vocab_hidden_shapes(cores, vocab_size)
    tt_embed_params = sum(c.numel() for c in cores)
    orig_embed_params = orig_emb.numel()

    print()
    print("id".ljust(8), "mse".ljust(12), "cos")
    print("--------------------------------")
    mses, coss = [], []
    for tid in SAMPLE_IDS:
        real_vec = orig_emb[tid]
        tt_vec = tt_lookup_single(cores, vocab_shapes, hidden_shapes, tid, vocab_size)

        mse = torch.mean((real_vec - tt_vec) ** 2).item()

        rvn = real_vec / (real_vec.norm() + 1e-8)
        tvn = tt_vec / (tt_vec.norm() + 1e-8)
        cos = torch.dot(rvn, tvn).item()

        mses.append(mse)
        coss.append(cos)

        print(str(tid).ljust(8), f"{mse:.6f}".ljust(12), f"{cos:.4f}")

    avg_mse = sum(mses) / len(mses)
    avg_cos = sum(coss) / len(coss)

    print("\n▶ summary over sample:")
    print(f"  avg mse:  {avg_mse:.6f}")
    print(f"  avg cos:  {avg_cos:.4f}")
    print("  (higher cosine and lower MSE = better TT)")

    print("\n=== PARAM REPORT ===")
    print(f"original total params: {orig_total_params:,}")
    print(f"TT checkpoint params : {tt_total_params:,}")
    print(f"global ratio          : {tt_total_params / orig_total_params:.3f}")

    print()
    print(f"original embedding params: {orig_embed_params:,}")
    print(f"TT embedding params       : {tt_embed_params:,}")
    print(f"embedding ratio           : {tt_embed_params / orig_embed_params:.3f}")

    # show if head was also TT
    tt_head_cores = [v for k, v in tt_sd.items() if k.startswith("lm_head.tt_embed.cores.")]
    if tt_head_cores:
        head_params = sum(t.numel() for t in tt_head_cores)
        print(f"\nTT had tied lm_head cores too: {head_params:,} params")

    print("\n✅ done.")


if __name__ == "__main__":
    main()
