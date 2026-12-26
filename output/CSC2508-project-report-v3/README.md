# CSC2508 Advanced Data Systems · Draft 3

**Content-Anchored Context Windows for Late-Chunked Retrieval**  
Tianlei Pang and Kent Chen · Fall 2026 · 23 December 2026

## Build the public report

For Overleaf, upload the source ZIP as a project, set `main.tex` as the root file and select pdfLaTeX. Locally, run both passes from the directory containing this file.

```sh
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

The 15-page report uses standard TeX Live packages and Latin Modern. All five vector figures, three generated table bodies and the bibliography are included. The public build prints author names only. It needs no Python, BibTeX, model weights or network access.

## Reading guide

| Pages | Question | Evidence |
| --- | --- | --- |
| 1–5 | Can text boundaries cut maintenance work while preserving retrieval quality? | Original Jina study, 27 development settings, frozen held-out comparison and 900 edits |
| 6–7 | Does the result transfer across corpora and encoders? | Original COVID-QA and InSeNT measurements from Draft 2 |
| 8–10 | When do groups recover, and which passages benefit from context? | Matched control, deletion study, stable IDs and query diagnostics |
| 11–13 | Can we repair singletons and reorder passages within a document at low cost? | New Section 11 covering rounds 12–18, Tables 12–14 and Figures 4–5 |
| 14–15 | What can the project conclude? | Design implications, answers to the proposal, reproducibility and limits |

Draft 3 preserves the original Jina comparison. Its paired interval crosses the prespecified −0.02 margin. The follow-up changes the encoder, uses previously evaluated sources and gives both indexes the same rerankers. Its paired comparisons are exploratory. The matched Long Late run in Section 11 counts every marker against its cap. Section 7 retains the earlier scores. Compare times within each hardware and workload setting.

## Check the bundled measurements

Run from the unpacked source tree with Python 3.10 or newer and assertions enabled. The first command needs only the standard library. It verifies the 31 aggregate files and four method snapshots against their SHA-256 inventories, checks consistency across experiments and compares the generated table bodies and interval data with their bundled versions.

```sh
python followup.py
```

The following optional commands regenerate the three table bodies and plot data in `tables/`, then the five figures in `figures/`. The drawing step uses ReportLab, tested with version 4.4.9. Rebuild the PDF afterwards.

```sh
python followup.py --build
python draw.py
```

| File | What it contains |
| --- | --- |
| `development.csv`, `primary.csv` | Original Jina settings, scores and costs. In the edit study, calls are totals. Tokens, writes and times are per edit. |
| `source-digests.csv`, `figure-values.json` | Original 54 archived input digests and values for Figures 1–3. |
| `evidence/inputs.csv`, `evidence/code.csv` | Exact repository paths and SHA-256 digests for aggregate copies and method snapshots. |
| `evidence/transfer-*.csv`, `evidence/insent-*.csv` | Earlier cross-corpus and encoder results used in Sections 6–7. |
| `evidence/r012-*.csv` through `r015-*.csv` | Training panels for the repair experiments, including the joint candidate library. |
| `evidence/r016-*.csv` | Original anchors, first-only repair, all-singleton repair and Long Late. The historical file reconciles Section 7 with the corrected cap. |
| `evidence/r017-*.csv` | Selection on MLDR training sources. |
| `evidence/r018-*.csv` | Frozen comparison, paired intervals, first-place changes, live timings, agreement with saved rankings and update checks. |
| `tables/intervals.json` | Values for Figure 5 in the order lower bound, estimate, upper bound. |

The confidence intervals use saved source-level paired bootstrap results. The scripts check the point differences against the scores. Repeating the bootstrap itself requires the archived query-level data. The source bundle excludes individual queries, corpus texts, rankings, embeddings and checkpoints.

## Read the methods

The repository reused short candidate names across rounds. In the report **CA+** always means the index with all singletons eligible for repair. **A1** and **A4** in Section 11 are query-time rules.

| Snapshot | Original role | Function |
| --- | --- | --- |
| `methods/repair.py` | r012 A1, called A1 in r016 | CA+ gives a singleton up to one neighbour per side. |
| `methods/first_only.py` | r013 A1, called head in r016 | Only an isolated first chunk can borrow context. |
| `methods/idf.py` | r017 A1 | Weighted lexical support within the retrieved passages from one source. |
| `methods/pairwise.py` | r017 A4 | Bounded pairwise preferences within those same positions. |

The index functions take `plan(x)` with half-open group pairs in `groups`, chunk token counts in `lengths` and the full input budget in `cap`. They return one half-open context window per target. The rerankers take `rank(x, {})` with the full query in `text`, ordered top-ten IDs in `seeds` and per-ID dictionaries `docs`, `chunks` and `raw`. The latter contains MaxSim divided by the actual encoded query length, capped at 32 tokens. Both rules preserve the candidate set and the source document at each rank.

## Verify against the experiment checkout

These optional commands require the full project archives with their original bytes and paths. Run them from `output/CSC2508-project-report-v3/` in the checkout.

```sh
python evidence.py
python collect.py
```

The first reconstructs the original exports in memory, checking 54 inputs, 1,500 stored rankings and 31,500 edit records. The second compares all 31 aggregate inputs and four source snapshots to their originals. Both commands are read-only. To restore missing aggregate or method copies from a matching checkout, `python collect.py --export` creates absent files only. No report script launches inference or retrieval.
