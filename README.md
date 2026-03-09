# Tensorization

**November 2025** | Archived project

Tensor-train decomposition for LLM weight compression, applied to Google's Gemma 3 270M model. Decomposes the embedding matrix (262,144 x 640) and linear layers into compact tensor-train (TT) cores, significantly reducing parameter count while preserving model quality.

## What it does

1. **`build_tt_gemma.py`** -- Manual TT decomposition of the Gemma embedding layer with hand-picked ranks and shapes. Saves a compressed model variant.

2. **`auto_tt_compress_gemma.py`** -- Automated compression pipeline. Auto-factors both embedding and all linear layers, searches over TT rank candidates (32--512) to meet error tolerances, runs linear compression in parallel. Produces a full TT-compressed model.

3. **`retrain_tt_embedding.py`** -- Fine-tunes TT cores against the original (teacher) embedding using MSE + cosine similarity loss. Mixed-precision training with multi-pass shuffled batches.

4. **`check_tt_embedding.py`** -- Evaluates TT embedding quality: per-token MSE and cosine similarity against the original, plus parameter count comparison.

5. **`compare_inference.py`** -- End-to-end inference comparison between the original model and the TT-compressed version (reconstructed to dense for fair speed comparison).

6. **`TestGpu.py`** -- Quick CUDA availability check.

## Tech stack

- Python, PyTorch
- TensorLy (tensor decomposition)
- Hugging Face Transformers
- CUDA (tested on NVIDIA GPUs)

## Key ideas

- Embedding matrix is reshaped into an 8D tensor (4 vocab dims x 4 hidden dims) and decomposed into a tensor train
- Linear layers are reshaped into 4D tensors (2 output dims x 2 input dims) and similarly decomposed
- Auto rank search finds the smallest TT rank that stays within a relative Frobenius error tolerance (1% for embeddings, 5% for linears)
- Post-decomposition fine-tuning of TT cores recovers additional quality

## Author

NodeNestor

## License

MIT
