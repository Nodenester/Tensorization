# auto_tt_compress_gemma.py
import os
import math
import torch
import torch.nn as nn
import tensorly as tl
from tensorly.decomposition import tensor_train
from transformers import AutoModelForCausalLM, AutoTokenizer
from concurrent.futures import ThreadPoolExecutor, as_completed

tl.set_backend("pytorch")

MODEL_ID = "google/gemma-3-270m"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

ORIG_DIR = os.path.join(MODELS_DIR, "gemma-3-270m")
OUT_DIR = os.path.join(MODELS_DIR, "gemma-3-270m-ttauto")
os.makedirs(ORIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

HF_TOKEN = (
    os.environ.get("HUGGINGFACE_HUB_TOKEN")
    or os.environ.get("HF_TOKEN")
    or None
)

# tolerances
EMB_TOL = 0.01
LIN_TOL = 0.05

# generic rank candidates
RANK_CANDIDATES = [32, 64, 128, 256, 384, 512]


def rel_fro_error(x: torch.Tensor, y: torch.Tensor) -> float:
    return (x - y).norm().item() / (x.norm().item() + 1e-12)


def auto_factor_k(n: int, k: int):
    factors = []
    remain = n
    for i in range(k - 1):
        root = int(round(remain ** (1 / (k - i))))
        if root < 2:
            root = 2
        v = root
        while v > 1 and remain % v != 0:
            v -= 1
        if remain % v != 0:
            v = 1
        factors.append(v)
        remain //= v
    factors.append(remain)
    return factors


def tt_param_count(shapes, ranks):
    total = 0
    for i, s in enumerate(shapes):
        total += ranks[i] * s * ranks[i + 1]
    return total


class TTEmbeddingAuto(nn.Module):
    def __init__(self, vocab_shapes, hidden_shapes, cores, vocab_size):
        super().__init__()
        self.vocab_shapes = vocab_shapes
        self.hidden_shapes = hidden_shapes
        self.vocab_size = vocab_size
        self.cores = nn.ParameterList(
            [nn.Parameter(c.contiguous()) for c in cores]
        )

        self.v_muls = []
        prod = 1
        for s in reversed(vocab_shapes):
            self.v_muls.insert(0, prod)
            prod *= s

        self.hidden_dim = 1
        for h in hidden_shapes:
            self.hidden_dim *= h

    def _split_token(self, idx: int):
        parts = []
        for s, mul in zip(self.vocab_shapes, self.v_muls):
            parts.append((idx // mul) % s)
        return parts

    def _one_token(self, idx: int):
        if idx >= self.vocab_size:
            idx = self.vocab_size - 1

        parts = self._split_token(int(idx))
        c = self.cores

        state = c[0][0, parts[0], :]
        for i in range(1, len(self.vocab_shapes)):
            state = state @ c[i][:, parts[i], :]

        h = state
        for j in range(len(self.vocab_shapes), len(c)):
            core = c[j]
            h = torch.tensordot(h, core, dims=([h.dim() - 1], [0]))
        h = h.reshape(self.hidden_dim)
        return h

    def forward(self, input_ids):
        B, T = input_ids.shape
        flat = input_ids.view(-1).tolist()
        outs = [self._one_token(i) for i in flat]
        out = torch.stack(outs, dim=0).view(B, T, self.hidden_dim)
        return out

    def reconstruct_dense(self):
        rows = [self._one_token(i) for i in range(self.vocab_size)]
        return torch.stack(rows, dim=0)


class TiedTTLMHead(nn.Module):
    def __init__(self, tt_embed: TTEmbeddingAuto):
        super().__init__()
        self.tt_embed = tt_embed

    def forward(self, hidden_states):
        emb = self.tt_embed.reconstruct_dense().to(hidden_states.device)
        return hidden_states @ emb.t()


def auto_tt_decompose(tensor: torch.Tensor, shapes, tol: float):
    orig = tensor
    view = tensor.view(*shapes)

    for r in RANK_CANDIDATES:
        ranks = [1] + [r] * (len(shapes) - 1) + [1]
        tt = tensor_train(view, rank=ranks)
        recon = tl.tt_to_tensor(tt).reshape_as(orig)
        err = rel_fro_error(orig, recon)
        if err <= tol:
            return [c.contiguous() for c in tt.factors], ranks, err

    r = RANK_CANDIDATES[-1]
    ranks = [1] + [r] * (len(shapes) - 1) + [1]
    tt = tensor_train(view, rank=ranks)
    recon = tl.tt_to_tensor(tt).reshape_as(orig)
    err = rel_fro_error(orig, recon)
    return [c.contiguous() for c in tt.factors], ranks, err


def factor_linear(weight: torch.Tensor):
    out_f, in_f = weight.shape
    out_shapes = auto_factor_k(out_f, 2)
    in_shapes = auto_factor_k(in_f, 2)
    o1, o2 = out_shapes
    i1, i2 = in_shapes

    pad_o = o1 * o2 - out_f
    pad_i = i1 * i2 - in_f

    W = weight
    if pad_o > 0:
        W = torch.cat([W, W.new_zeros(pad_o, in_f)], dim=0)
    if pad_i > 0:
        W = torch.cat([W, W.new_zeros(W.shape[0], pad_i)], dim=1)

    W4 = W.view(o1, o2, i1, i2)
    return W4, out_shapes, in_shapes, pad_o, pad_i


def compress_linear_worker(args):
    name, W_cpu, b_cpu, tol = args
    W4, out_shapes, in_shapes, pad_o, pad_i = factor_linear(W_cpu)
    shapes = list(out_shapes) + list(in_shapes)

    cores, ranks, err = auto_tt_decompose(W4, shapes, tol)
    tt_params = tt_param_count(shapes, ranks)
    orig_params = W_cpu.numel() + (b_cpu.numel() if b_cpu is not None else 0)

    can_replace = (err <= tol) and (tt_params < orig_params)

    return {
        "name": name,
        "weight_shape": tuple(W_cpu.shape),
        "bias_shape": None if b_cpu is None else tuple(b_cpu.shape),
        "cores": cores if can_replace else None,
        "ranks": ranks if can_replace else None,
        "out_shapes": out_shapes if can_replace else None,
        "in_shapes": in_shapes if can_replace else None,
        "err": err if can_replace else 0.0,
        "tt_params": tt_params if can_replace else orig_params,
        "orig_params": orig_params,
        "replace": can_replace,
    }


def main():
    print("▶ loading original gemma...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        cache_dir=ORIG_DIR,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        cache_dir=ORIG_DIR,
        token=HF_TOKEN,
        use_auth_token=HF_TOKEN,
    )

    total_params_before = sum(p.numel() for p in model.parameters())
    report = []

    # 1) embedding
    print("▶ compressing embedding (auto shapes)...")
    emb_w = model.model.embed_tokens.weight.data
    vocab_size, hidden_dim = emb_w.shape

    vocab_shapes = auto_factor_k(vocab_size, 4)
    hidden_shapes = auto_factor_k(hidden_dim, 4)
    all_shapes = vocab_shapes + hidden_shapes

    emb_cores, emb_ranks, emb_err = auto_tt_decompose(emb_w, all_shapes, EMB_TOL)
    emb_tt_params = tt_param_count(all_shapes, emb_ranks)

    tt_emb = TTEmbeddingAuto(vocab_shapes, hidden_shapes, emb_cores, vocab_size)
    model.model.embed_tokens = tt_emb
    model.lm_head = TiedTTLMHead(tt_emb)

    report.append({
        "name": "model.embed_tokens + tied lm_head",
        "orig": emb_w.numel(),
        "tt": emb_tt_params,
        "err": emb_err,
        "ranks": emb_ranks,
        "kept": True,
    })

    # 2) linears in parallel
    print("▶ scanning linear layers...")
    linear_jobs = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name != "lm_head":
            W_cpu = mod.weight.detach().cpu().contiguous()
            b_cpu = mod.bias.detach().cpu().contiguous() if mod.bias is not None else None
            linear_jobs.append((name, W_cpu, b_cpu, LIN_TOL))

    print(f"▶ found {len(linear_jobs)} linear layers, compressing in parallel...")

    results = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        fut2name = {ex.submit(compress_linear_worker, job): job[0] for job in linear_jobs}
        for fut in as_completed(fut2name):
            res = fut.result()
            results.append(res)

    # 3) apply compression
    for res in results:
        name = res["name"]
        orig_params = res["orig_params"]
        if not res["replace"]:
            report.append({
                "name": name,
                "orig": orig_params,
                "tt": orig_params,
                "err": 0.0,
                "ranks": None,
                "kept": False,
            })
            continue

        out_features, in_features = res["weight_shape"]
        out_shapes = res["out_shapes"]
        in_shapes = res["in_shapes"]
        cores = [c.contiguous() for c in res["cores"]]
        tt_params = res["tt_params"]
        err = res["err"]
        ranks = res["ranks"]

        class TTLinearAuto(nn.Module):
            def __init__(self, in_features, out_features, out_shapes, in_shapes, cores, bias):
                super().__init__()
                self.in_features = in_features
                self.out_features = out_features
                self.out_shapes = out_shapes
                self.in_shapes = in_shapes
                self.cores = nn.ParameterList(
                    [nn.Parameter(c.contiguous()) for c in cores]
                )
                if bias is not None:
                    self.bias = nn.Parameter(bias)
                else:
                    self.bias = None

            def _dense_weight(self, device):
                tt_tensor = tl.tt_tensor.TTTensor(list(self.cores))
                dense = tl.tt_to_tensor(tt_tensor)
                dense = torch.tensor(dense, device=device)
                dense = dense.view(self.out_shapes[0] * self.out_shapes[1],
                                   self.in_shapes[0] * self.in_shapes[1])
                return dense[:self.out_features, :self.in_features]

            def forward(self, x):
                Wd = self._dense_weight(x.device)
                y = x @ Wd.t()
                if self.bias is not None:
                    y = y + self.bias
                return y

        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        attr = name.split(".")[-1]
        parent = model.get_submodule(parent_name) if parent_name else model

        orig_mod = model.get_submodule(name)
        bias = orig_mod.bias.data if orig_mod.bias is not None else None

        tt_lin = TTLinearAuto(
            in_features=in_features,
            out_features=out_features,
            out_shapes=out_shapes,
            in_shapes=in_shapes,
            cores=cores,
            bias=bias,
        )
        setattr(parent, attr, tt_lin)

        report.append({
            "name": name,
            "orig": orig_params,
            "tt": tt_params + (bias.numel() if bias is not None else 0),
            "err": err,
            "ranks": ranks,
            "kept": True,
        })

    # 4) save (IMPORTANT: disable safe serialization because we share TT cores)
    print("▶ saving compressed model to:", OUT_DIR)
    model.save_pretrained(OUT_DIR, safe_serialization=False)
    tokenizer.save_pretrained(OUT_DIR)

    total_params_after = sum(p.numel() for p in model.parameters())

    # 5) report
    print("\n=== COMPRESSION REPORT ===")
    for item in report:
        ratio = item["tt"] / item["orig"] if item["orig"] > 0 else 1.0
        flag = "TT" if item["kept"] else "KEPT_ORIG"
        print(
            f"{item['name']:50s} {flag:12s} "
            f"orig={item['orig']:>10d} "
            f"tt={item['tt']:>10d} "
            f"ratio={ratio:6.3f} "
            f"err={item['err']:.4f}"
        )

    print("\nTOTAL params before:", total_params_before)
    print("TOTAL params after: ", total_params_after)
    print("GLOBAL ratio:       ", total_params_after / total_params_before)


if __name__ == "__main__":
    main()
