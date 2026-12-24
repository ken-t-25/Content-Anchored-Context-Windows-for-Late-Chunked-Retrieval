# CSC2508 Advanced Data Systems · Report V6

**Content-Anchored Context Windows for Late-Chunked Retrieval**

Tianlei Pang and Kent Chen · University of Toronto · Fall 2026

## Build the report

Import the ZIP as an Overleaf project, choose `main.tex` as the main file and compile with pdfLaTeX and BibTeX. For a local build, install a complete TeX Live distribution with the [ACM article class](https://ctan.org/pkg/acmart), its fonts, and the `ACM-Reference-Format` bibliography style. In this directory run

```sh
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

The [course project](https://www.cs.utoronto.ca/~koudas/csc2508_2026.html) uses the standard ACM proceedings format. The verified PDF is ten US Letter pages including all 14 tables, five vector figures and 11 references. It uses the unmodified `acmart` class (v2.22) with `sigconf,nonacm`. The first option selects the two-column proceedings layout. The second suppresses ACM publication notices for the course report. The class supplies margins, body fonts, line spacing and column widths. The public copy lists both authors and their affiliation.

The ZIP contains the bibliography, graphics, generated tables and all other report inputs. Building the report from these files needs no Python, model weights, external data or network access. A different TeX release can change line breaks. Check the final page count after editing.

## What changed from V5

V6 revises how the report interprets existing measurements. It preserves all 14 numbered tables, the figures, the original method choices and the primary retention test. None of the analyses required new retrieval or model runs.

- Sections 2.2 and 10 separate cached encoder outputs from writes under fresh IDs. Section 10.1 now reports planned work on natural revisions alongside measured write counts.
- Section 5 distinguishes early pooled rebuild checks and pre-prompt token counts from later token-level checks. Section 5.3 separates the effect of the Football lead at fixed nominal windows from the comparison between independently tuned policies.
- Sections 6.1 and 10.4 explain which hash marks replay fixes and where the replacement crossover applies. Section 11 limits the frontier to the seven policies in Table 4.

The Football fixed-window contrasts come from `evidence/football/long_late_prefix/bootstrap.csv` and `update_bootstrap.csv`. In the repository, the additional MLDR and natural-revision evidence is in `benchmarks/mldr/01-retrieval/`, `02-updates/tables/`, `03-controls/tables/` and `05-09/09-validation/` under the same MLDR directory. The separate review folder contains the aggregate checks and the decision record. The ZIP can be compiled without that folder.

## Football evidence introduced in V5

This edition integrates Kent Chen's [Football experiments](https://github.com/ken-t-25/Content-Anchored-Context-Windows-for-Late-Chunked-Retrieval/tree/9000432e0e6b2e35284f350859e0cbea5e0759b0/benchmarks/football) at commit `9000432`. It retains the two-column typesetting, the five figures and the existing MLDR, SciFact, COVID-QA and InSeNT evidence. Section 5.3 and Table 8 compare the seven policies and a Long Late + Prefix control. Table 12 combines ranking quality with query latency (V4 Tables 11 and 12). The abstract and conclusion distinguish information supplied by the lead from the effect of grouping. The new evidence concerns the original anchors with a prefix. There are no CA+ or A1 results on Football in this report.

| Sections | Question | Evidence |
| --- | --- | --- |
| 1-4 | Can content cuts save work while retaining retrieval quality? | Seven policies, SciFact, 27 MLDR development settings, the primary held-out Jina comparison and 900 edits |
| 5 | Does the result transfer? | COVID-QA, ModernColBERT trained with InSeNT, and the Football prefix comparison |
| 6-7 | When do groups recover and when does context help? | Replay of initial cuts, deletions, stable IDs, source competition and lexical coverage |
| 8-9 | Can singleton repair and within-source reranking help? | Rounds 12-18, matched controls, paired intervals, query latency and refresh work |
| 10-11 | What can we conclude? | Natural revisions, stored state, reproducibility, limits and answers to the two research questions |

The original Jina interval crosses the prespecified −0.02 threshold. The follow-up changes the encoder and revisits previously evaluated sources. Its paired comparisons are exploratory. Sections 5.1 and 5.2 retain the original encoder-transfer results. Section 9 counts every marker against the cap and gives both indexes the same rerankers. Compare times within each hardware and workload setting.

## Reproduce the Football table

From the unpacked ZIP with Python 3.10 or newer, run

```sh
python football.py
python football.py --build
```

The first command checks the 11 aggregate CSVs under `evidence/football/`, each encoder's configured selections, score differences, query counts, reported edit savings, cap overruns and the table body. The second regenerates `tables/football.tex`. The table uses the overall settings and the primary ColBERT query convention. The source file `evidence/football/protocol.json` records the split fingerprint, release revision, per-encoder identities and digests of the archived inputs after normalizing CRLF to LF.

In the project checkout, `python football.py --checkout` also checks the original split, run fingerprints, development and held-out counts, sampled rebuild and no-op checks against `benchmarks/football/`. The two encoders have different tokenization, so within each encoder we check the corpus and chunk fingerprints. Across encoders we check raw source, query and relevance fingerprints. The Football experiment uses its own split of the one published training set. The shared-prefix control revisits the same held-out players. Overall ColBERT caps differ across policies, and some recorded inputs exceed the nominal cap. The scripts reproduce the aggregates without recomputing rankings or bootstrap draws.

## Check the other bundled measurements

Run from the unpacked source tree with Python 3.10 or newer and assertions enabled. The first command uses only the standard library. It verifies the 31 aggregate files and four method snapshots against their SHA-256 inventories, checks consistency across experiments and compares the generated table bodies and interval data with their bundled versions.

```sh
python followup.py
```

The following optional commands regenerate the four table bodies and plot data in `tables/`, then the five figures in `figures/`. The drawing step uses ReportLab, tested with version 4.4.9. Rebuild the PDF afterwards.

```sh
python followup.py --build
python draw.py
```

| File | What it contains |
| --- | --- |
| `development.csv`, `primary.csv` | Original Jina settings, scores and costs. In the edit study, calls are totals. Tokens, writes and times are per edit. |
| `source-digests.csv`, `figure-values.json` | Original 54 archived input digests and values for Figures 1-3. |
| `evidence/inputs.csv`, `evidence/code.csv` | Exact repository paths and SHA-256 digests for aggregate copies and method snapshots. |
| `evidence/transfer-*.csv`, `evidence/insent-*.csv` | Earlier cross-corpus and encoder results used in Section 5. |
| `evidence/r012-*.csv` through `r015-*.csv` | Training panels for the repair experiments, including the joint candidate library. |
| `evidence/r016-*.csv` | Original anchors, first-only repair, all-singleton repair and Long Late. The historical file reconciles Section 5.2 with the corrected cap. |
| `evidence/r017-*.csv` | Selection on MLDR training sources. |
| `evidence/r018-*.csv` | Frozen comparison, paired intervals, first-place changes, live timings, agreement with saved rankings and update checks. |
| `tables/intervals.json` | Values for Figure 5 in the order lower bound, estimate, upper bound. |

The confidence intervals use saved source-level paired bootstrap results. The scripts check the point differences against the scores. Repeating the bootstrap itself requires the archived query-level data. The source bundle excludes individual queries, corpus texts, rankings, embeddings and checkpoints.

## Read the methods

The repository reused short candidate names across rounds. In the report **CA+** always means the index with all singletons eligible for repair. **A1** and **A4** in Sections 8-9 are query-time rules.

| Snapshot | Original role | Function |
| --- | --- | --- |
| `methods/repair.py` | r012 A1, called A1 in r016 | CA+ gives a singleton up to one neighbour per side. |
| `methods/first_only.py` | r013 A1, called head in r016 | Only an isolated first chunk can borrow context. |
| `methods/idf.py` | r017 A1 | Weighted lexical support within the retrieved passages from one source. |
| `methods/pairwise.py` | r017 A4 | Bounded pairwise preferences within those same positions. |

The index functions take `plan(x)` with half-open group pairs in `groups`, chunk token counts in `lengths` and the full input budget in `cap`. They return one half-open context window per target. The rerankers take `rank(x, {})` with the full query in `text`, ordered top-ten IDs in `seeds` and per-ID dictionaries `docs`, `chunks` and `raw`. The latter contains MaxSim divided by the actual encoded query length, capped at 32 tokens. Both rules preserve the candidate set and the source document at each rank.

## Verify against the experiment checkout

These optional commands require the full project archives with their original bytes and paths. Run them from `output/CSC2508-project-report-v6/` in the checkout.

```sh
python evidence.py
python collect.py
```

The first reconstructs the original exports in memory, checking 54 inputs, 1,500 stored rankings and 31,500 edit records. The second compares all 31 aggregate inputs and four source snapshots to their originals. Both commands are read-only. To restore missing aggregate or method copies from a matching checkout, `python collect.py --export` creates absent files only. No report script launches inference or retrieval.
