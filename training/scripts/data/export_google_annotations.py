"""Export explicitly annotated Google glossary pairs to the training format."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from extract_glossary import load_terms

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUT = DATA / "curated"
INVERSE = {
    "synonym": "synonym", "antonym": "antonym", "derived_from": "has_derivative",
    "has_derivative": "derived_from", "broader": "narrower", "narrower": "broader",
    "related": "related", "unrelated": "unrelated",
}


def build_splits(terms):
    pairs = defaultdict(dict)
    for line_number, line in enumerate((DATA / "annotations/google_annotations.txt").read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        relation, source, targets, reason = line.split("|", 3)
        assert relation in INVERSE and source in terms and reason.strip(), line_number
        for target in targets.split(","):
            assert target in terms and source != target, (line_number, target)
            pairs[source, target][relation] = reason
            pairs[target, source][INVERSE[relation]] = f"역관계: {reason}"

    assert {source for source, _ in pairs} == terms.keys(), "Some glossary terms have no annotation"
    splits = defaultdict(list)
    for (source, target), relations in sorted(pairs.items(), key=lambda item: "|".join(item[0])):
        assert "unrelated" not in relations or len(relations) == 1, (source, target, relations)
        assert not {"broader", "narrower"}.issubset(relations), (source, target, relations)
        group = "|".join(sorted((source, target)))
        bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        language = "ko" if bucket % 2 == 0 else "en"
        left, right = terms[source], terms[target]

        def description(entry):
            title = entry["en"]["title"]
            definition = entry[language]["definition"].splitlines()[0]
            return f"{title}: {definition}"

        splits[split].append({
            "source_id": left["id"], "target_id": right["id"],
            "source_text": description(left), "target_text": description(right),
            "relations": sorted(set(relations) - {"unrelated"}),
            "evidence": [{"relation": label, "reason": reason, "source_url": left["source_en"], "target_url": right["source_en"], "annotator": "llm_direct"} for label, reason in sorted(relations.items())],
            "review_required": True,
        })

    stats = {"terms": len(terms), "unordered_pairs": len(pairs) // 2, "splits": {}}
    for name in ("train", "validation", "test"):
        rows = splits[name]
        counts = Counter(label for row in rows for label in row["relations"] or ["unrelated"])
        assert set(counts) == set(INVERSE), (name, counts)
        stats["splits"][name] = {"rows": len(rows), "labels": dict(counts)}
    return splits, stats


def main():
    splits, stats = build_splits(load_terms())
    OUTPUT.mkdir(exist_ok=True)
    for name in ("train", "validation", "test"):
        with (OUTPUT / f"{name}.jsonl").open("x", encoding="utf-8") as file:
            for row in splits[name]:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUTPUT / "stats.json").open("x", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
