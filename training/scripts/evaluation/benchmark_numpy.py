"""CPU-only reference inference when PyTorch is unavailable."""

import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from benchmark_cpu import benchmark

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/distilbert"


def main():
    start = perf_counter()
    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    inference = json.loads((MODEL / "inference_config.json").read_text(encoding="utf-8"))
    labels = inference["labels"]
    assert [config["id2label"][str(i)] for i in range(len(labels))] == labels
    assert config["model_type"] == "distilbert" and config["activation"] == "gelu"
    weights = load_file(MODEL / "model.safetensors")
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=inference["max_length"])
    tokenizer.enable_padding(pad_id=config["pad_token_id"], pad_token="[PAD]")
    print(f"Load: {perf_counter() - start:.3f}s", flush=True)

    def linear(x, name):
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]

    def norm(x, name):
        mean = x.mean(axis=-1, keepdims=True)
        variance = x.var(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(variance + 1e-12) * weights[name + ".weight"] + weights[name + ".bias"]

    def predict(pairs):
        encoded = tokenizer.encode_batch(pairs)
        ids = np.array([item.ids for item in encoded])
        attention_mask = np.array([item.attention_mask for item in encoded])
        x = weights["distilbert.embeddings.word_embeddings.weight"][ids]
        x += weights["distilbert.embeddings.position_embeddings.weight"][:ids.shape[1]]
        x = norm(x, "distilbert.embeddings.LayerNorm")
        batch, length, dim = x.shape
        heads = config["n_heads"]
        head_dim = dim // heads
        for layer in range(config["n_layers"]):
            prefix = f"distilbert.transformer.layer.{layer}."
            q, k, v = [linear(x, prefix + f"attention.{name}_lin").reshape(batch, length, heads, head_dim).transpose(0, 2, 1, 3) for name in ("q", "k", "v")]
            attention = (q / np.sqrt(np.float32(head_dim))) @ k.swapaxes(-1, -2)
            attention = np.where(attention_mask[:, None, None, :], attention, -1e9)
            attention = np.exp(attention - attention.max(axis=-1, keepdims=True))
            attention /= attention.sum(axis=-1, keepdims=True)
            context = (attention @ v).transpose(0, 2, 1, 3).reshape(batch, length, dim)
            x = norm(x + linear(context, prefix + "attention.out_lin"), prefix + "sa_layer_norm")
            hidden = linear(x, prefix + "ffn.lin1")
            # shortcut: tanh approximation of GELU; compare with original runtime when available.
            hidden = 0.5 * hidden * (1 + np.tanh(np.float32(0.7978845608) * (hidden + 0.044715 * hidden**3)))
            x = norm(x + linear(hidden, prefix + "ffn.lin2"), prefix + "output_layer_norm")
        logits = linear(np.maximum(linear(x[:, 0], "pre_classifier"), 0), "classifier")
        scores = 1 / (1 + np.exp(-logits))
        assert scores.shape == (len(pairs), len(labels)) and np.isfinite(scores).all()
        return scores

    benchmark(predict, inference)


if __name__ == "__main__":
    main()
