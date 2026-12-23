"""Prepare reproducible relation-training data from Google Glossary and WordNet."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
RAW = DATA / "raw"
SOURCES = {
    "google-en.html": "https://developers.google.com/machine-learning/glossary?hl=en",
    "google-ko.html": "https://developers.google.com/machine-learning/glossary?hl=ko",
    "wordnet.zip": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
}
LABELS = ("synonym", "antonym", "derived_from", "has_derivative", "broader", "narrower", "related")
INVERSE = dict(zip(LABELS, ("synonym", "antonym", "has_derivative", "derived_from", "narrower", "broader", "related")))
SEED = 42
REFERENCE = re.compile(r"\b(?:see(?: also)?|compare(?: with| to)?|contrast(?: with)?|related (?:to|term))\b", re.I)
ALIAS = re.compile(r"\b(?:also known as|also called|synonym for|another name for|same as|short for|abbreviation for|acronym for)\s*:?\s*$", re.I)
BROADER = re.compile(r"^\s*(?:a|an|the|one)\s+(?:(?:specific|special|particular)\s+)?(?:type|kind|form|variant|version)\s+of\s+(?:(?:a|an|the)\s+)?$", re.I)
OPPOSITE = re.compile(r"\b(?:opposite of|antonym of)\s+(?:(?:a|an|the)\s+)?$", re.I)
SUFFIXES = ("ness", "ment", "ship", "hood", "ism", "ist", "ity", "less", "ful", "ly", "er", "or", "able", "al", "ation", "ization")


def normalize(text):
    return " ".join(text.replace("_", " ").casefold().split())


def pair_id(left, right):
    return tuple(sorted((left, right)))


def build():
    output_dir = DATA / "wordnet"
    output_dir.mkdir(exist_ok=True)
    outputs = ("glossary_relation_candidates.jsonl", "train.jsonl", "validation.jsonl", "test.jsonl", "stats.json")
    assert not any((output_dir / name).exists() for name in outputs), "Output files already exist. Preserve them before rebuilding."
    with (DATA / "glossary.jsonl").open(encoding="utf-8") as file:
        glossary_rows = [json.loads(line) for line in file]
    en = {row["id"].split(":", 1)[1]: row["en"] for row in glossary_rows}
    ko = {row["id"].split(":", 1)[1]: row["ko"] for row in glossary_rows}
    words = {}
    pairs = defaultdict(dict)
    candidates = []

    def add(left, right, relation, evidence):
        if left != right:
            pairs[(left, right)].setdefault(relation, {**evidence, "relation": relation, "source_id": left, "target_id": right})
            pairs[(right, left)].setdefault(INVERSE[relation], {**evidence, "relation": INVERSE[relation], "source_id": right, "target_id": left})

    def text(entry):
        return f"{entry['title']}: {entry['definition'].splitlines()[0]}"

    for key, entry in en.items():
        node = f"google:{key}"
        words[node] = (entry["title"], text(entry), text(ko[key]), None)
        for link in entry["links"]:
            target = f"google:{link['target']}"
            if link["target"] not in en:
                continue
            evidence = {"source": f"{SOURCES['google-en.html']}#{key}", "context": link["context"], "strength": "weak", "rule": "explicit_glossary_reference"}
            candidates.append({"source_id": node, "target_id": target, **evidence})
            if ALIAS.search(link["before"]):
                add(node, target, "synonym", {**evidence, "rule": "explicit_alias"})
            elif BROADER.search(link["before"]):
                add(node, target, "broader", {**evidence, "rule": "explicit_type_of"})
            elif OPPOSITE.search(link["before"]):
                add(node, target, "antonym", {**evidence, "rule": "explicit_opposite"})
            elif REFERENCE.search(link["before"][-120:]):
                add(node, target, "related", evidence)

    synsets = {}
    with (RAW / "wordnet.jsonl").open(encoding="utf-8") as file:
        for line in file:
            pos, offset, *record = json.loads(line)
            synsets[(pos, offset)] = record
    seeds = {normalize(entry["title"]) for entry in en.values()}
    by_label = defaultdict(list)
    wn_evidence = {"source": "Princeton WordNet 3.0", "strength": "explicit"}

    def wn_node(key, index):
        return f"wn:{key[0]}:{key[1]}:{index}"

    def wn_record(left_key, left_index, right_key, right_index, label, rule, strength="explicit"):
        left_word = synsets[left_key][0][left_index]
        right_word = synsets[right_key][0][right_index]
        priority = normalize(left_word) in seeds or normalize(right_word) in seeds
        by_label[label].append((priority, left_key, left_index, right_key, right_index, rule, strength))

    for key, (lemmas, definition, lexname, pointers) in synsets.items():
        for left, right in combinations(range(len(lemmas)), 2):
            wn_record(key, left, key, right, "synonym", "same_synset")
        for symbol, offset, pos, indices in pointers:
            target = ("a" if pos == "s" else pos, offset)
            if target not in synsets:
                continue
            other = synsets[target][0]
            if symbol in {"@", "@i", "~", "~i"}:
                # Synset-level relations use the first lemma as the representative.
                wn_record(key, 0, target, 0, "broader" if symbol.startswith("@") else "narrower", symbol)
            elif symbol in {"!", "+", "^", "&"}:
                left = int(indices[:2], 16) - 1
                right = int(indices[2:], 16) - 1
                if symbol == "!" and left >= 0 and right >= 0:
                    wn_record(key, left, target, right, "antonym", symbol)
                elif symbol in {"^", "&"}:
                    wn_record(key, max(left, 0), target, max(right, 0), "related", symbol)
                elif symbol == "+" and left >= 0 and right >= 0:
                    first, second = normalize(lemmas[left]), normalize(other[right])
                    # WordNet marks derivational relations but does not specify derivation direction.
                    # Only a literal base + suffix match is used, with an explicitly weak label.
                    if any(first == second + suffix for suffix in SUFFIXES):
                        wn_record(key, left, target, right, "derived_from", "derivational_pointer+suffix", "weak")
                    elif any(second == first + suffix for suffix in SUFFIXES):
                        wn_record(key, left, target, right, "has_derivative", "derivational_pointer+suffix", "weak")

    rng = random.Random(SEED)
    for label, records in by_label.items():
        rng.shuffle(records)
        records.sort(key=lambda row: not row[0])
        selected = set()
        for priority, left_key, left_index, right_key, right_index, rule, strength in records:
            left = wn_node(left_key, left_index)
            right = wn_node(right_key, right_index)
            if pair_id(left, right) in selected:
                continue
            if len(selected) >= 1200 and not priority:
                break
            selected.add(pair_id(left, right))
            for node, key, index in ((left, left_key, left_index), (right, right_key, right_index)):
                lemmas, definition, lexname, _ = synsets[key]
                title = lemmas[index].replace("_", " ")
                words[node] = (title, f"{title}: {definition}", None, lexname)
            add(left, right, label, {**wn_evidence, "rule": rule, "strength": strength})

    # Sample weak negative controls only between clearly different WordNet lexical categories.
    # Absence of an annotation is not proof that a relation does not exist.
    existing = {pair_id(left, right) for left, right in pairs}
    wn_ids = [node for node in words if node.startswith("wn:")]
    negatives = {}
    for _ in range(20000):
        left, right = rng.sample(wn_ids, 2)
        key = pair_id(left, right)
        first, second = words[left], words[right]
        if key in existing or key in negatives or first[3] == second[3]:
            continue
        if normalize(first[0]) == normalize(second[0]) or set(normalize(first[0]).split()) & set(normalize(second[0]).split()):
            continue
        left_pos, left_offset = left.split(":")[1:3]
        right_pos, right_offset = right.split(":")[1:3]
        if any(pointer[1] == right_offset and ("a" if pointer[2] == "s" else pointer[2]) == right_pos for pointer in synsets[(left_pos, left_offset)][3]):
            continue
        if any(pointer[1] == left_offset and ("a" if pointer[2] == "s" else pointer[2]) == left_pos for pointer in synsets[(right_pos, right_offset)][3]):
            continue
        negatives[key] = {"source": "Princeton WordNet 3.0", "rule": "different_lexical_categories_no_direct_link", "strength": "weak"}
        if len(negatives) >= 1200:
            break

    output = defaultdict(list)
    for left, right in sorted(set(pairs) | {(a, b) for pair in negatives for a, b in (pair, pair[::-1])}):
        labels = sorted(pairs.get((left, right), {}))
        group = "|".join(sorted((normalize(words[left][0]), normalize(words[right][0]))))
        bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        use_korean = bucket % 2 == 0
        evidence = list(pairs[(left, right)].values()) if labels else [negatives[pair_id(left, right)]]
        output[split].append({"source_id": left, "target_id": right, "source_text": (words[left][2] if use_korean else None) or words[left][1], "target_text": (words[right][2] if use_korean else None) or words[right][1], "relations": labels, "evidence": evidence, "review_required": any(item["strength"] == "weak" for item in evidence)})

    def write_jsonl(name, rows):
        with (output_dir / name).open("x", encoding="utf-8", newline="\n") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl("glossary_relation_candidates.jsonl", candidates)
    stats = {"glossary_terms": len(glossary_rows), "glossary_candidates": len(candidates), "splits": {}}
    for split in ("train", "validation", "test"):
        rows = output[split]
        counts = Counter(label for row in rows for label in (row["relations"] or ["unrelated"]))
        assert all(counts[label] > 0 for label in (*LABELS, "unrelated")), (split, counts)
        assert len({(row["source_id"], row["target_id"]) for row in rows}) == len(rows)
        write_jsonl(f"{split}.jsonl", rows)
        google = [row for row in rows if row["source_id"].startswith("google:")]
        stats["splits"][split] = {"rows": len(rows), "labels": dict(counts), "google_rows": len(google), "google_labels": dict(Counter(label for row in google for label in row["relations"])), "review_required": sum(row["review_required"] for row in rows)}
    with (output_dir / "stats.json").open("x", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    build()
