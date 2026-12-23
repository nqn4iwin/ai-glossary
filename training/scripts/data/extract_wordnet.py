"""Read the WordNet 3.0 archive and convert its synset records to JSONL."""

import json
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"


def extract():
    with zipfile.ZipFile(DATA / "raw/wordnet.zip") as archive:
        with (DATA / "WORDNET_LICENSE.txt").open("xb") as license_file:
            license_file.write(archive.read("wordnet/LICENSE"))
        with (DATA / "raw/wordnet.jsonl").open("x", encoding="utf-8") as output:
            for part in ("noun", "verb", "adj", "adv"):
                for line in archive.read(f"wordnet/data.{part}").decode("utf-8").splitlines():
                    if not line or not line[0].isdigit():
                        continue
                    fields, definition = line.split("|", 1)
                    values = fields.split()
                    offset, lexname, pos = values[:3]
                    pos = "a" if pos == "s" else pos
                    size = int(values[3], 16)
                    end = 4 + 2 * size
                    words = values[4:end:2]
                    pointers = [values[i:i+4] for i in range(end + 1, end + 1 + 4 * int(values[end]), 4)]
                    output.write(json.dumps([pos, offset, words, definition.strip(), lexname, pointers]) + "\n")


if __name__ == "__main__":
    extract()
