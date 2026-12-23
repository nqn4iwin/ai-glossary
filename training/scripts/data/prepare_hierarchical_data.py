"""Prepare a link-first relation dataset without synthesizing labels by sampling."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from export_google_annotations import build_splits
from extract_glossary import load_terms

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/hierarchical"
MAPPING = {"broader": "hypernym", "narrower": "hyponym", "related": "associated"}
INVERSE = {"synonym": "synonym", "antonym": "antonym", "hypernym": "hyponym", "hyponym": "hypernym",
           "derived_from": "has_derivative", "has_derivative": "derived_from", "associated": "associated"}


def group_key(source, target):
    return tuple(sorted((source, target)))


def bucket(pair):
    return int(hashlib.sha256("|".join(pair).encode()).hexdigest()[:8], 16) % 100


def build_dataset():
    terms = load_terms()
    original_splits, _ = build_splits(terms)
    pairs = defaultdict(dict)
    locations = {}
    for split in ("train", "validation", "test"):
        for row in original_splits[split]:
            source, target = (row[field].split(":", 1)[1] for field in ("source_id", "target_id"))
            key = group_key(source, target)
            assert locations.setdefault(key, split) == split
            assert (source, target) not in pairs[key]
            labels = {MAPPING.get(label, label) for label in row["relations"]}
            if labels - {"associated"}:
                labels.discard("associated")
            row["relations"] = sorted(labels)
            row["linked"] = bool(labels)
            for evidence in row["evidence"]:
                label = evidence["relation"]
                evidence["relation"] = MAPPING.get(label, label)
            row["evidence"] = [evidence for evidence in row["evidence"] if evidence["relation"] in (labels or {"unrelated"})]
            pairs[key][source, target] = row

    original_count = len(pairs)
    review_counts = Counter()
    for line in (ROOT / "data/annotations/hierarchical_review.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        action, source, targets, *details = line.split("|")
        for target in targets.split(","):
            assert source in terms and target in terms and source != target
            key = group_key(source, target)
            if action == "drop":
                assert key in pairs
                pairs.pop(key)
                review_counts["excluded"] += 1
                continue
            if action == "replace":
                assert key in pairs
                label, reason = details
                review_counts["corrected"] += 1
            else:
                assert action in ("antonym", "unrelated") and key not in pairs
                label, reason = action, details[0]
                review_counts[f"new_{action}"] += 1
            assert label in INVERSE or label == "unrelated"
            value = bucket(key)
            locations.setdefault(key, "train" if value < 80 else "validation" if value < 90 else "test")
            language = "ko" if value % 2 == 0 else "en"

            def description(term):
                entry = terms[term]
                return f"{entry['en']['title']}: {entry[language]['definition'].splitlines()[0]}"

            reverse = INVERSE.get(label, label)
            for left, right, relation in ((source, target, label), (target, source, reverse)):
                linked = relation != "unrelated"
                pairs[key][left, right] = {
                    "source_id": terms[left]["id"], "target_id": terms[right]["id"],
                    "source_text": description(left), "target_text": description(right),
                    "linked": linked, "relations": [relation] if linked else [],
                    "evidence": [{"relation": relation, "reason": reason, "source_url": terms[left]["source_en"],
                                  "target_url": terms[right]["source_en"], "annotator": "llm_direct_review"}],
                    "review_required": True,
                }

    # Retain all specific relations and explicit negatives. Cap generic positive training pairs
    # at the number of specific positive training pairs; prefer directly referenced pairs.
    specific = 0
    associated = []
    for key, directions in pairs.items():
        first = next(iter(directions.values()))
        if locations[key] == "train" and first["linked"]:
            if first["relations"] == ["associated"]:
                associated.append(key)
            else:
                specific += 1

    def reference_priority(key):
        a, b = key
        references = sum(any(link["target"] == other for link in terms[term]["en"]["links"])
                         for term, other in ((a, b), (b, a)))
        return (-references, hashlib.sha256("|".join(key).encode()).hexdigest())

    selected = set(sorted(associated, key=reference_priority)[:specific])
    removed = set(associated) - selected
    splits = defaultdict(list)
    for key, directions in sorted(pairs.items()):
        assert set(directions) == {key, key[::-1]}, key
        first, second = directions[key], directions[key[::-1]]
        assert first["linked"] == second["linked"] == bool(first["relations"])
        assert {INVERSE[label] for label in first["relations"]} == set(second["relations"]), key
        if key not in removed:
            splits[locations[key]].extend(directions.values())

    stats = {"original_pairs": original_count, "review": dict(review_counts),
             "associated_training_pairs_held_out": len(removed), "splits": {}}
    for split in ("train", "validation", "test"):
        rows = splits[split]
        counts = Counter(label for row in rows for label in row["relations"])
        assert set(counts) == set(INVERSE), (split, counts)
        stats["splits"][split] = {"rows": len(rows), "linked": sum(row["linked"] for row in rows),
                                  "unlinked": sum(not row["linked"] for row in rows), "relations": dict(counts)}
    stats["term_coverage"] = len({row["source_id"] for rows in splits.values() for row in rows})
    return splits, stats


def main():
    splits, stats = build_dataset()
    OUTPUT.mkdir(exist_ok=True)
    for split, rows in splits.items():
        with (OUTPUT / f"{split}.jsonl").open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUTPUT / "stats.json").open("x", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
