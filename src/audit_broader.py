"""Count and inspect the downloaded Folger Marlowe corpus."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

from prepare import ROOT, key

PLAYS = {
    "1Tam": "Tamburlaine the Great, part 1",
    "2Tam": "Tamburlaine the Great, part 2",
    "Dido": "Dido, Queen of Carthage",
    "DrFaust": "Doctor Faustus",
    "Ed2": "Edward the Second",
    "JoM": "The Jew of Malta",
    "MP": "The Massacre at Paris",
}
MARKERS = ("thou", "thee", "thy", "hath", "doth", "loveth")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    files = []
    with zipfile.ZipFile(args.archive) as archive:
        for name in sorted(archive.namelist()):
            match = re.fullmatch(r"EMED-(.+)-3-spokentext\.txt", name)
            if not match:
                raise ValueError(f"unexpected archive entry: {name}")
            raw = archive.read(name)
            text = raw.decode("utf-8-sig")
            words = key(text).split()
            files.append({"file": name, "play": PLAYS[match[1]],
                          "sha256": hashlib.sha256(raw).hexdigest(),
                          "bytes": len(raw), "word_tokens": len(words),
                          "nonempty_lines": sum(bool(line.strip()) for line in text.splitlines()),
                          "archaic_counts": {word: words.count(word) for word in MARKERS}})
    result = {
        "source": "Folger Shakespeare Library, Early Modern English Drama",
        "source_url": "https://emed.folger.edu/research-resources/data",
        "download_url": "https://emed.folger.edu/sites/default/files/EMED-MarloweCorpus-SpokenText.zip",
        "edition_notes_url": "https://emed.folger.edu/featured-plays",
        "terms_url": "https://emed.folger.edu/content/terms-of-use",
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "plays": len(files), "word_tokens": sum(f["word_tokens"] for f in files),
        "nonempty_lines": sum(f["nonempty_lines"] for f in files),
        "word_definition": "lowercase Unicode word sequences, as in prepare.key",
        "archive_content": "seven spoken-text files with regularized spelling, no modern-English reference files",
        "modernization_pairs": 0,
        "decision": "retain as a broader source-data candidate, exclude from supervised training and reference-based evaluation",
        "files": files,
    }
    (ROOT / "results/broader_data_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
