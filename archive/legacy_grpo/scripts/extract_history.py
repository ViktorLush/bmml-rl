"""Extract saved notebook outputs verbatim, explicitly separate from new pipeline results."""

import argparse
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    notebook = json.loads(args.notebook.read_text())
    extracted = []
    for i, cell in enumerate(notebook["cells"]):
        for j, output in enumerate(cell.get("outputs", [])):
            data = output.get("data", {})
            if "text/html" in data and "<table" in "".join(data["text/html"]):
                table = TableParser()
                table.feed("".join(data["text/html"]))
                path = args.output / f"cell_{i:02d}_output_{j:02d}.csv"
                stream = io.StringIO()
                csv.writer(stream, lineterminator="\n").writerows(table.rows)
                path.write_text(stream.getvalue())
                extracted.append(path.name)
            if "text/markdown" in data:
                path = args.output / f"cell_{i:02d}_output_{j:02d}.md"
                path.write_text(
                    "> Historical saved notebook output; not produced by this repository.\n\n"
                    + "".join(data["text/markdown"])
                )
                extracted.append(path.name)
    (args.output / "provenance.json").write_text(
        json.dumps(
            {
                "kind": "historical_saved_outputs_not_reproduced",
                "notebook": args.notebook.name,
                "source_sha256": hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
                "extracted": extracted,
                "limitations": "Saved tables can be truncated by pandas (...); no missing values were reconstructed. "
                "Original result ZIP and final RL/classifier checkpoint files were not in mnist-ft/context.",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Extracted {len(extracted)} historical outputs")


if __name__ == "__main__":
    main()
