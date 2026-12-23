"""Extract bilingual Google ML Glossary entries from downloaded HTML."""

import json
import re
from bisect import bisect_right
from html.parser import HTMLParser
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
GOOGLE = "https://developers.google.com/machine-learning/glossary"


class Fragment(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.blocks = []
        self.block = None
        self.feed(html)
        if self.block is not None:
            self.handle_endtag("p")

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"p", "li", "td", "th", "pre"} and self.block is None:
            self.block = {"text": "", "links": []}
        if tag == "a" and self.block is not None and attrs.get("href", "").startswith("#"):
            self.block["links"].append({"target": attrs["href"][1:], "before": self.block["text"]})

    def handle_data(self, text):
        if self.block is None and text.strip() and not text.strip().startswith("#"):
            self.block = {"text": "", "links": []}
        if self.block is not None:
            self.block["text"] += text

    def handle_endtag(self, tag):
        if tag in {"p", "li", "td", "th", "pre"} and self.block is not None:
            self.block["text"] = " ".join(self.block["text"].split())
            if self.block["text"]:
                self.blocks.append(self.block)
            self.block = None


def glossary(path):
    html = path.read_text(encoding="utf-8")
    headings = list(re.finditer(r'<h2\b[^>]*class="hide-from-toc"[^>]*id="([^"]+)"[^>]*data-text="([^"]+)"[^>]*>.*?</h2>', html, re.S))
    starts = [heading.start() for heading in headings]
    assert starts, f"No glossary headings in {path.name}"
    footer = html.find("<devsite-recommendations", starts[-1])
    if footer != -1:
        html = html[:footer]
    aliases = {heading[1]: heading[1] for heading in headings}
    for anchor in re.finditer(r'<a\b[^>]*\bname="([^"]+)"[^>]*>', html):
        index = bisect_right(starts, anchor.start())
        if index < len(headings) and starts[index] - anchor.end() < 400:
            aliases.setdefault(anchor[1], headings[index][1])
    terms = {}
    for index, heading in enumerate(headings):
        end = starts[index + 1] if index + 1 < len(starts) else len(html)
        blocks = Fragment(html[heading.end():end].split('<h2 class="glossary"', 1)[0]).blocks
        links = []
        for block in blocks:
            for link in block["links"]:
                target = aliases.get(link["target"])
                if target and target != heading[1]:
                    links.append({"target": target, "context": block["text"], "before": " ".join(link["before"].split())})
        title = Fragment(f"<p>{heading[2]}</p>").blocks[0]["text"]
        terms[heading[1]] = {"title": title, "definition": "\n".join(block["text"] for block in blocks), "links": links}
    missing = [key for key, term in terms.items() if not term["definition"]]
    assert terms and not missing, f"Missing definitions in {path.name}: {missing}"
    return terms


def load_terms():
    en = glossary(DATA / "raw/google-en.html")
    ko = glossary(DATA / "raw/google-ko.html")
    assert en.keys() == ko.keys(), "Language entries do not align"
    return {key: {"id": f"google:{key}", "en": entry, "ko": ko[key], "source_en": f"{GOOGLE}?hl=en#{key}", "source_ko": f"{GOOGLE}?hl=ko#{key}", "license": "CC-BY-4.0"} for key, entry in en.items()}


def extract():
    terms = load_terms()
    with (DATA / "glossary.jsonl").open("x", encoding="utf-8") as file:
        for row in terms.values():
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Extracted {len(terms)} bilingual glossary entries")


if __name__ == "__main__":
    extract()
