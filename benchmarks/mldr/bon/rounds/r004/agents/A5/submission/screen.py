"""Explore-only pair diagnostics. No model fitting or candidate evaluation."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

import method

SEAT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SEAT.parents[3]))
from panel import load_part, pretty, write_once


def lead_pairs(rows):
    # Contrast the first chunk against the best other chunk, in H's winning doc.
    # This descriptive subset requires labels and is never used for prediction.
    counts = defaultdict(Counter)
    for row in rows:
        x, gold = row["x"], row["gold"]
        local = {c: row["local"][c] for c in method.plan(x)}
        scores, h = method.base(x, local)
        same = [c for c in h if method.doc(c) == method.doc(h[0])]
        if gold not in same or len(same) < 2:
            continue
        lead = next((c for c in same if int(c.rsplit("_", 1)[1]) == 0), None)
        if lead is None:
            continue
        rival = next(c for c in same if c != lead)
        gap = scores[lead] - scores[rival]
        if abs(gap) > 0.12:
            continue
        result = "lead" if gold == lead else "rival" if gold == rival else "other"
        band = ("0.06_to_0.12" if gap >= 0.06 else "0_to_0.06" if gap > 0
                else "-0.06_to_0" if gap > -0.06 else "-0.12_to_-0.06")
        text = x["text"]
        words = text.casefold().split()
        labels = [
            "all", f"word_bin_{len(words) // 4}", f"digits_{bool(re.search('[0-9]', text))}",
            "quotes_" + str('"' in text or "“" in text),
            f"acronym_{bool(re.search('[A-Z]{2,}', text))}",
        ]
        for opening in ("what is", "what are", "who is", "who was", "where is", "when did"):
            if words[:2] == opening.split():
                labels.append(opening)
        for label in labels:
            counts[label]["n"] += 1
            counts[label][band + "/" + result] += 1
    return dict(counts)


if __name__ == "__main__":
    summary = lead_pairs(load_part("explore"))
    write_once(SEAT / "artifacts/screen.json", pretty(summary))
    print(summary["all"])
