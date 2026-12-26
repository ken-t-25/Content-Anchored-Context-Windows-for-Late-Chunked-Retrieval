# CSC2508 Advanced Data Systems · project report

**Content-Anchored Context Windows for Late-Chunked Retrieval**
Tianlei Pang and Kent Chen · Fall 2026 · Draft 2

## Build the report

Read the [public PDF](../pdf/CSC2508-Project-Report-v2-public.pdf) or build from this directory. Set `main.tex` as the root file and choose pdfLaTeX. All sections, figures and references are included. Draft 2 adds Sections 6 and 7 and updates the abstract, the answers to the proposal and the scope appendix. It was built with Tectonic 0.17.0, which uses the XeTeX engine; pdfLaTeX also works. From a shell in this directory, run both passes.

```sh
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
```

A standard TeX Live installation with Latin Modern fonts and the packages in the preamble is sufficient. There is no BibTeX step. Each numbered file in `sections/` contains one section. Page breaks in the main file separate the research questions and experiments.

## Trace a number

| Files | Purpose |
| --- | --- |
| `development.csv` | The 27 completed configurations on 8,606 development queries and their initial input costs. |
| `primary.csv` | The seven frozen configurations. The test columns refer to the original 100 queries. Costs describe the separate 900-edit workload. Calls are totals. Tokens, writes and latency are per edit. |
| `figure-values.json` | Inputs for the insertion example, quality intervals and matched-position comparisons. Group lengths are measured in chunks. |
| `figures/*.pdf` and `draw.py` | Three vector figures and the optional drawing script. Run `python draw.py` with ReportLab installed to update them from the JSON file. |
| `source-digests.csv` | Repository-relative paths and SHA-256 digests of 54 archived inputs read by the check script. |
| `evidence.py` | Optional Python 3 checks and exports from the full experiment checkout. Uses the standard library. |
| `sections/05a-covid-qa.tex`, `sections/05b-insent.tex` | New in Draft 2. Their numbers come from [`benchmarks/conteb-transfer/`](../../benchmarks/conteb-transfer/) and [`benchmarks/insent/`](../../benchmarks/insent/). `evidence.py` and `source-digests.csv` do not cover them. |

The tables in the text use rounded values. Keep the unrounded exports for comparisons. For instance, calculate token savings as one minus the ratio of the two unrounded mean token counts. Only compare rows from the same workload.

## Check the archived measurements

The source bundle is self-contained for typesetting. Verifying the experiment exports additionally requires the original `benchmarks/` and `results/research-integration/` files listed in the digest inventory. No model, private data exports or rankings are bundled. The scripts never invoke an encoder or retrieval job.

For a fresh check, put a copy of this folder at `<repository>/output/CSC2508-project-report-v1/`. Keep the bundled CSV and JSON files separately for comparison. From that copy, run `python evidence.py` with ordinary assertions enabled. This regenerates the four CSV/JSON exports in the copy and leaves the source measurements untouched. Compare the regenerated digests against the bundled inventory before using changed data.

The script checks SciFact counts, the development fingerprints and query sets, frozen selections and 1,500 saved top-ten rankings. It recomputes original single-positive scores and checks the 31,500 update records against the archived verification summary, including zero work on 13,500 no-ops. It uses the previously measured rebuild errors and saved confidence intervals. It also checks selected controls, source counts and coverage-weighted means. The digest inventory identifies the inputs read by the script. Additional interpretation in the report draws on the phase reports in the original checkout.

## Editing notes

The default build prints author names only. For an instructor copy, define `\CourseSubmission` before loading `main.tex` and keep the complete author line in the ignored file `sections/authors.local.tex`. Keep that file and any private submission archives out of Git.

The primary paired quality interval crosses the prespecified margin. The update timings concern warm in-memory refresh. The later diagnostics use overlapping or reduced samples and should remain identified as exploratory.
