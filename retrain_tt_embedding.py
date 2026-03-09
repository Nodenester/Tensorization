import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoModelForCausalLM

# ----------------- CONFIG -----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

ORIG_ID = "google/gemma-3-270m"
ORIG_CACHE = os.path.join(MODELS_DIR, "gemma-3-270m")

TT_SRC_DIR = os.path.join(MODELS_DIR, "gemma-3-270m-ttauto")  # <- the one we know exists
OUT_DIR_LAST = os.path.join(MODELS_DIR, "gemma-3-270m-ttauto-retuned-long")
OUT_DIR_BEST = os.path.join(MODELS_DIR, "gemma-3-270m-ttauto-retuned-best")
os.makedirs(OUT_DIR_LAST, exist_ok=True)
os.makedirs(OUT_DIR_BEST, exist_ok=True)

HF_TOKEN = (
    os.environ.get("HUGGINGFACE_HUB_TOKEN")
    or os.environ.get("HF_TOKEN")
    or None
)

EPOCHS = 5
PASSES_PER_EPOCH = 4    # <- more than 1 pass over vocab
BATCH_SIZE = 8192
GPU_CHUNK = 2048
LR = 5e-4
COS_WEIGHT = 0.1        # mse + 0.1*(1 - cos)


def pick_device():
    if torch.cuda.is_available():
        try:
            torch.cuda.get_device_properties(1)
            return torch.device("cuda:1")
        except Exception:
            return torch.device("cuda:0")
    return torch.device("cpu")


device = pick_device()
print("using device:", device)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True


def split_vocab_hidden_from_cores(cores, vocab_size: int):
    vocab_shapes = []
    hidden_shapes = []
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
        raise RuntimeError(f"TT cores do not multiply to vocab_size ({prod} vs {vocab_size})")
    return vocab_shapes, hidden_shapes


class TTEmbeddingTrainable(nn.Module):
    def __init__(self, cores, vocab_size, vocab_shapes, hidden_shapes, chunk_size=2048):
        super().__init__()
        self.vocab_size = vocab_size
        self.vocab_shapes = vocab_shapes
        self.hidden_shapes = hidden_shapes
        self.chunk_size = chunk_size
        self.num_vocab_dims = len(vocab_shapes)

        self.cores = nn.ParameterList([nn.Parameter(c.clone()) for c in cores])
        self.register_buffer("v_muls", self._make_v_muls(vocab_shapes), persistent=False)

        hdim = 1
        for h in hidden_shapes:
            hdim *= h
        self.hidden_dim = hdim

    def _make_v_muls(self, vocab_shapes):
        muls = []
        prod = 1
        for s in reversed(vocab_shapes):
            muls.insert(0, prod)
            prod *= s
        return torch.tensor(muls, dtype=torch.long)

    def _split_ids(self, ids: torch.Tensor):
        idxs = []
        for d, s in enumerate(self.vocab_shapes):
            m = self.v_muls[d]
            idxs.append((ids // m) % s)
        return idxs

    def _lookup_chunk(self, ids: torch.Tensor):
        ids = torch.clamp(ids, 0, self.vocab_size - 1)
        idxs = self._split_ids(ids)

        core0 = self.cores[0]               # [1, v0, r1]
        state = core0[0, idxs[0], :]        # [M, r1]

        for d in range(1, self.num_vocab_dims):
            core = self.cores[d]            # [r_d, v_d, r_{d+1}]
            sel = core[:, idxs[d], :]       # [r_d, M, r_{d+1}]
            sel = sel.permute(1, 0, 2)      # [M, r_d, r_{d+1}]
            state = torch.bmm(state.unsqueeze(1), sel).squeeze(1)

        h = state
        for j in range(self.num_vocab_dims, len(self.cores)):
            core = self.cores[j]
            h = torch.einsum("...r,rhq->...hq", h, core)

        return h.view(ids.shape[0], self.hidden_dim)

    def lookup_ids(self, ids: torch.Tensor):
        outs = []
        for s in range(0, ids.shape[0], self.chunk_size):
            outs.append(self._lookup_chunk(ids[s:s+self.chunk_size]))
        return torch.cat(outs, dim=0)


def main():
    # teacher
    print("▶ loading teacher (original gemma) ...")
    teacher = AutoModelForCausalLM.from_pretrained(
        ORIG_ID,
        cache_dir=ORIG_CACHE,
        torch_dtype=torch.float32,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )
    teacher_emb = teacher.model.embed_tokens.weight.detach().to(device)
    vocab_size, hidden_size = teacher_emb.shape
    print("  teacher embedding:", teacher_emb.shape)

    # base for student
    print("▶ loading base gemma to host TT ...")
    student = AutoModelForCausalLM.from_pretrained(
        ORIG_ID,
        cache_dir=ORIG_CACHE,
        torch_dtype=torch.float32,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )

    # TT checkpoint (auto)
    print("▶ reading TT state dict from:", TT_SRC_DIR)
    tt_path = os.path.join(TT_SRC_DIR, "pytorch_model.bin")
    tt_sd = torch.load(tt_path, map_location="cpu")

    # gather cores
    cores = []
    i = 0
    while True:
        k = f"model.embed_tokens.cores.{i}"
        if k not in tt_sd:
            break
        cores.append(tt_sd[k])
        i += 1
    if not cores:
        raise RuntimeError("No TT cores found in checkpoint")

    vocab_shapes, hidden_shapes = split_vocab_hidden_from_cores(cores, vocab_size)

    tt_embed = TTEmbeddingTrainable(
        cores=cores,
        vocab_size=vocab_size,
        vocab_shapes=vocab_shapes,
        hidden_shapes=hidden_shapes,
        chunk_size=GPU_CHUNK,
    )
    student.model.embed_tokens = tt_embed

    # load rest
    missing, unexpected = student.load_state_dict(tt_sd, strict=False)
    if missing:
        print("  (info) missing keys:", missing)
    if unexpected:
        print("  (info) unexpected keys:", unexpected)

    student.to(device)
    student.train()

    tt_params = [p for n, p in student.named_parameters() if n.startswith("model.embed_tokens.cores")]
    for p in tt_params:
        p.requires_grad = True
    print(f"▶ optimizing {len(tt_params)} TT core tensors")
    opt = optim.Adam(tt_params, lr=LR)

    steps_per_epoch = math.ceil(vocab_size / BATCH_SIZE)
    total_steps = steps_per_epoch * PASSES_PER_EPOCH * EPOCHS
    print(f"▶ epochs={EPOCHS}, passes/epoch={PASSES_PER_EPOCH}, steps/epoch={steps_per_epoch}, total steps={total_steps}")

    amp_enabled = (device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type) if amp_enabled else None

    best_loss = float("inf")
    step = 0

    for epoch in range(EPOCHS):
        for pass_id in range(PASSES_PER_EPOCH):
            # shuffle each pass
            perm = torch.randperm(vocab_size, device=device)
            for s in range(steps_per_epoch):
                step += 1
                start = s * BATCH_SIZE
                end = min((s + 1) * BATCH_SIZE, vocab_size)
                ids = perm[start:end]

                if amp_enabled:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        stud = student.model.embed_tokens.lookup_ids(ids)
                        teach = teacher_emb[ids]
                        mse = nn.functional.mse_loss(stud, teach)
                        # cosine: 1 - cos, averaged over batch
                        cos = 1 - nn.functional.cosine_similarity(stud, teach, dim=-1).mean()
                        loss = mse + COS_WEIGHT * cos
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    stud = student.model.embed_tokens.lookup_ids(ids)
                    teach = teacher_emb[ids]
                    mse = nn.functional.mse_loss(stud, teach)
                    cos = 1 - nn.functional.cosine_similarity(stud, teach, dim=-1).mean()
                    loss = mse + COS_WEIGHT * cos
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

                if loss.item() < best_loss:
                    best_loss = loss.item()
                    # save best immediately
                    student.save_pretrained(OUT_DIR_BEST, safe_serialization=False)

                if step % 10 == 0 or step == total_steps:
                    pct = 100.0 * step / total_steps
                    print(f"step {step}/{total_steps} ({pct:5.1f}%)  loss={loss.item():.6f}  mse={mse.item():.6f}")

    print("▶ saving last model to", OUT_DIR_LAST)
    student.save_pretrained(OUT_DIR_LAST, safe_serialization=False)
    print("✅ done. best loss:", best_loss)


if __name__ == "__main__":
    main()
