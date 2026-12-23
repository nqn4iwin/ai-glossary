"""Benchmark a locally saved relation classifier on CPU."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/distilbert"
TEST_FILE = ROOT / "data/hierarchical/test.jsonl"
BATCH_SIZE = 16


def decode(scores, config):
    linked = scores[:, 0] >= config["link_threshold"]
    relations = scores[:, 1:] >= np.asarray(config["relation_thresholds"])
    associated = config["relation_labels"].index("associated")
    relations[:, associated] &= ~np.delete(relations, associated, axis=1).any(axis=1)
    return linked, relations


def benchmark(predict, config):
    assert config["schema"] == "hierarchical_v1"
    labels = config["relation_labels"]
    assert config["labels"] == ["link"] + labels and len(labels) == len(config["relation_thresholds"])

    examples = [
        ("Horizontal: 수평 방향으로 확장하는 방식", "Vertical: 수직 방향으로 확장하는 방식"),
        ("Scope: 고려 대상의 범위", "Horizon: 고려할 미래의 시간적 범위"),
        ("Recall: 실제 양성 중 정확히 양성으로 예측한 비율", "True positive rate: 실제 양성 중 양성으로 분류한 비율"),
        ("Temperature: 생성 모델의 확률 분포를 조절하는 값", "Softmax: 점수를 확률 분포로 변환하는 함수"),
    ]
    examples.append(("Tensor shape: 각 차원의 텐서 원소 수", "Demographic parity: 집단별 양성 예측 비율의 공정성 기준"))
    predict(examples[:1])  # Warm up the CPU kernels.
    for pair in examples:
        start = perf_counter()
        scores = predict([pair])
        elapsed = (perf_counter() - start) * 1000
        linked, relations = decode(scores, config)
        selected = [label for label, active in zip(labels, relations[0]) if active] if linked[0] else []
        print(f"{pair[0]} / {pair[1]}: linked={bool(linked[0])}, score={scores[0, 0]:.3f}, relations={selected} ({elapsed:.1f}ms)", flush=True)
        print("  " + ", ".join(f"{label}={score:.3f}" for label, score in sorted(zip(labels, scores[0, 1:]), key=lambda item: item[1], reverse=True)), flush=True)

    with TEST_FILE.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    assert rows
    start = perf_counter()
    outputs = []
    for offset in range(0, len(rows), BATCH_SIZE):
        batch = rows[offset:offset + BATCH_SIZE]
        outputs.append(predict([(row["source_text"], row["target_text"]) for row in batch]))
    scores = np.concatenate(outputs)
    elapsed = perf_counter() - start
    assert scores.shape == (len(rows), len(labels) + 1) and np.isfinite(scores).all()
    expected_link = np.array([row["linked"] for row in rows], dtype=bool)
    expected = np.array([[label in row["relations"] for label in labels] for row in rows], dtype=bool)
    assert np.array_equal(expected_link, expected.any(axis=1))
    linked, conditional = decode(scores, config)
    predicted = conditional & linked[:, None]

    def f1_counts(truth, result):
        tp = (truth & result).sum(axis=0)
        denom = truth.sum(axis=0) + result.sum(axis=0)
        return tp, denom, np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)

    _, _, link_f1 = f1_counts(np.column_stack((~expected_link, expected_link)), np.column_stack((~linked, linked)))
    tp, denom, relation_f1 = f1_counts(expected, predicted)
    _, _, conditional_f1 = f1_counts(expected[expected_link], conditional[expected_link])
    print(f"Test: {len(rows)} rows, {elapsed:.3f}s, {len(rows) / elapsed:.1f} pairs/s")
    print(f"Link Macro F1: {link_f1.mean():.4f}; Link accuracy: {(linked == expected_link).mean():.4f}")
    print(f"Relation Macro F1: {relation_f1.mean():.4f}; Conditional Macro F1: {conditional_f1.mean():.4f}")
    print(f"Relation Micro F1: {2*tp.sum()/max(1, denom.sum()):.4f}; Exact match: {((linked == expected_link) & (predicted == expected).all(axis=1)).mean():.4f}")
    print(f"Link confusion: TP={(linked & expected_link).sum()}, TN={(~linked & ~expected_link).sum()}, FP={(linked & ~expected_link).sum()}, FN={(~linked & expected_link).sum()}")
    for label, actual, count, score in zip(labels, expected.sum(axis=0), predicted.sum(axis=0), relation_f1):
        print(f"{label:15} expected={actual:3} predicted={count:3} f1={score:.4f}")


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    config = json.loads((MODEL_DIR / "inference_config.json").read_text(encoding="utf-8"))
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True
    ).to("cpu").eval()
    assert [model.config.id2label[i] for i in range(len(config["labels"]))] == config["labels"]
    print(f"Model load: {perf_counter() - start:.3f}s; CPU threads: {torch.get_num_threads()}", flush=True)

    @torch.inference_mode()
    def predict(pairs):
        sources, targets = zip(*pairs)
        tokens = tokenizer(list(sources), list(targets), padding=True, truncation=True,
                           max_length=config["max_length"], return_tensors="pt")
        return model(**tokens).logits.sigmoid().numpy()

    benchmark(predict, config)


if __name__ == "__main__":
    main()
