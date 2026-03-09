# build_tt_gemma.py
import os
import sys
import torch
from torch import nn
import tensorly as tl
from tensorly.decomposition import tensor_train
from transformers import AutoModelForCausalLM, AutoTokenizer

"""
Build a TT-compressed version of google/gemma-3-270m.

- downloads model to ./models/gemma-3-270m
- factorizes the 262,144 x 640 embedding into TT cores
- saves TT version to ./models/gemma-3-270m-tt

We use fatter TT ranks than before so the reconstruction
is closer to the original embedding.
"""

tl.set_backend("pytorch")

MODEL_ID = "google/gemma-3-270m"

# ---------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

ORIG_DIR = os.path.join(MODELS_DIR, "gemma-3-270m")
TT_DIR = os.path.join(MODELS_DIR, "gemma-3-270m-tt")
os.makedirs(ORIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# get HF token from env if needed (repo is gated)
# ---------------------------------------------------------------------
hf_token = (
    os.environ.get("HUGGINGFACE_HUB_TOKEN")
    or os.environ.get("HF_TOKEN")
    or None
)

# ---------------------------------------------------------------------
# 1) download original model + tokenizer
# ---------------------------------------------------------------------
print("▶ downloading original Gemma 3 270M into:", ORIG_DIR)
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        cache_dir=ORIG_DIR,
        token=hf_token,
        use_auth_token=hf_token,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=ORIG_DIR,
        token=hf_token,
        use_auth_token=hf_token,
    )
except Exception as e:
    print("❌ Could not download gemma-3-270m. Hugging Face said:")
    print(e)
    sys.exit(1)

# ---------------------------------------------------------------------
# 2) grab the real embedding
# ---------------------------------------------------------------------
orig_emb: torch.Tensor = model.model.embed_tokens.weight.data  # [V, D]
V, D = orig_emb.shape
print(f"original embedding shape: {V} x {D}")

# gemma-3-270m we saw is 262144 x 640
if V != 262_144:
    raise ValueError(f"Expected vocab 262144, got {V}")
if D != 640:
    raise ValueError(f"Expected hidden dim 640, got {D}")

# ---------------------------------------------------------------------
# 3) choose TT shapes
#    vocab: 16*16*16*64 = 262144
#    hidden: 4*4*5*8 = 640
# ---------------------------------------------------------------------
vocab_shapes = [16, 16, 16, 64]
hidden_shapes = [4, 4, 5, 8]
all_shapes = vocab_shapes + hidden_shapes  # 8 dimensions

# ---------------------------------------------------------------------
# 4) choose TT ranks (fatter than before!)
#    must be len = n_dims + 1 = 9
# ---------------------------------------------------------------------
tt_ranks = [1, 512, 512, 512, 512, 384, 256, 128, 1]
print("▶ TT ranks:", tt_ranks)

# ---------------------------------------------------------------------
# 5) run TT decomposition
# ---------------------------------------------------------------------
print("▶ running TT decomposition (this is the heavy step)...")
emb_tensor = orig_emb.view(*all_shapes)
tt = tensor_train(emb_tensor, rank=tt_ranks)
cores = tt.factors
print("▶ TT done. got", len(cores), "cores:")
for i, c in enumerate(cores):
    print(f"  core {i}: {tuple(c.shape)}")

# ---------------------------------------------------------------------
# 6) define a TTEmbedding module that holds these cores
#    (same simple, per-token version we used before)
# ---------------------------------------------------------------------
class TTEmbedding(nn.Module):
    def __init__(self, vocab_shapes, hidden_shapes, cores, original_vocab_size):
        super().__init__()
        self.vocab_shapes = vocab_shapes
        self.hidden_shapes = hidden_shapes
        self.original_vocab_size = original_vocab_size

        # register the cores
        self.cores = nn.ParameterList([nn.Parameter(c) for c in cores])

        # precompute multipliers for mixed-radix vocab index
        self.v_muls = []
        prod = 1
        for s in reversed(vocab_shapes):
            self.v_muls.insert(0, prod)
            prod *= s

        # final hidden dim
        hid = 1
        for h in hidden_shapes:
            hid *= h
        self.hidden_dim = hid

    def _token_to_vparts(self, idx: int):
        parts = []
        for s, mul in zip(self.vocab_shapes, self.v_muls):
            parts.append((idx // mul) % s)
        return parts  # e.g. [v0, v1, v2, v3]

    def _one_token(self, idx: int):
        # clamp to real vocab
        if idx >= self.original_vocab_size:
            idx = self.original_vocab_size - 1

        # explode id into 4 vocab indices
        v0, v1, v2, v3 = self._token_to_vparts(int(idx))

        # unpack cores
        c0, c1, c2, c3, c4, c5, c6, c7 = self.cores

        # vocab contraction
        # c0: (1,16,16)
        state = c0[0, v0, :]                 # (16,)
        # c1: (16,16,512) actually (16,16,512) in spirit but we have (16,16,512) equivalent
        state = state @ c1[:, v1, :]         # (512,) but actual shape from core
        state = state @ c2[:, v2, :]         # keep going
        state = state @ c3[:, v3, :]         # now we are at rank after vocab

        # hidden expansion (tensordot step by step)
        h = torch.tensordot(state, c4, dims=([0], [0]))   # (4, 160) because c4 is (512,4,160) in this rank choice
        h = torch.tensordot(h, c5, dims=([1], [0]))       # (4, 4, 40)
        h = torch.tensordot(h, c6, dims=([2], [0]))       # (4, 4, 5, 8)
        h = torch.tensordot(h, c7, dims=([3], [0]))       # (4, 4, 5, 8, 1)

        h = h.squeeze(-1).reshape(self.hidden_dim)        # (640,)
        return h

    def forward(self, input_ids: torch.Tensor):
        # input_ids: [B, T]
        B, T = input_ids.shape
        flat = input_ids.view(-1).tolist()
        outs = [self._one_token(i) for i in flat]
        out = torch.stack(outs, dim=0)  # [B*T, 640]
        return out.view(B, T, self.hidden_dim)


# ---------------------------------------------------------------------
# 7) swap into model
# ---------------------------------------------------------------------
print("▶ swapping TTEmbedding into model")
tt_emb = TTEmbedding(vocab_shapes, hidden_shapes, cores, original_vocab_size=V)
model.model.embed_tokens = tt_emb

# ---------------------------------------------------------------------
# 8) save TT model
# ---------------------------------------------------------------------
print("▶ saving TT model to:", TT_DIR)
os.makedirs(TT_DIR, exist_ok=True)
model.save_pretrained(TT_DIR)
tokenizer.save_pretrained(TT_DIR)
print("✅ done. TT model saved to", TT_DIR)
