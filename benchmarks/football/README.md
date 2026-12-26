# ConTEB Football · retrieval and update cost

**On Football, Content-Anchored beat Long Late under both encoders, but only with its title prefix.** On the held-out side, Content-Anchored minus Long Late was +0.272 [+0.249, +0.295] nDCG@10 with Jina and +0.061 [+0.045, +0.078] with ModernColBERT + InSeNT. Both pass the pre-declared non-inferiority rule (lower bound above −0.02) and both lower bounds are above zero. Every selected Content-Anchored setting prepends the document's lead (≤64 tokens) to each group. Without that prefix, Content-Anchored lost to Long Late on development under both encoders (Jina 0.228 vs 0.274; ColBERT 0.469 vs 0.674). Independent + Prefix was the best Jina policy overall (0.610).

**Football is a dataset where context clearly matters, and the encoder decides how much late chunking can use it.** Every chunk after the first has had the player's name rewritten out, and every query names the player. With ModernColBERT + InSeNT, Full Late beat Independent by +0.367 [+0.343, +0.390]. With Jina the gain was only +0.032 [+0.006, +0.058]. Prepending the lead recovered most of the gap for Jina (+0.373 over Independent).

**Content-Anchored re-encoded about half as many tokens per body edit as Long Late.** In the overall profile it saved 57.3% with Jina and 49.6% with ColBERT. At matched caps the savings were 44.5–56.0% with Jina and 34.4–40.9% with ColBERT. All 3,150 sampled incremental states per encoder matched a fresh rebuild.

**Giving Long Late the same prefix closes most of the gap, and with ColBERT it matches Content-Anchored.** A follow-up run tuned Long Late + Prefix, in which every Long Late window also reads the lead (see [Long Late + Prefix](#long-late--prefix)). Content-Anchored minus Long Late + Prefix was +0.058 [+0.040, +0.075] with Jina. The pre-declared non-inferiority rule passes, and Content-Anchored is still better. With ColBERT it was −0.008 [−0.021, +0.005]. The lower bound misses the −0.02 margin by 0.001, so non-inferiority is not shown, though the two cannot be told apart. Content-Anchored still re-encoded fewer tokens per body edit than Long Late + Prefix: 57.2% fewer with Jina and 36.1% fewer with ColBERT.

All intervals are 95% source-paired bootstrap intervals (10,000 resamples, seed 0) over held-out documents.

## Data and split

Source: `illuin-conteb/football`, revision `2284b321e96bec5cef5d4ca4d3c48adec96a1203`, split `train` (the only split). One positive chunk per query.

| | Documents | Chunks | Queries |
|---|---:|---:|---:|
| Released | 301 | 6,259 | 2,682 |
| After cleaning | 286 | 5,737 | 2,576 |
| Development (40%) | 115 | 2,324 | 999 |
| Held-out test (60%) | 171 | 3,413 | 1,577 |

Cleaning, in order ([`scripts/split_football.py`](../../scripts/split_football.py)):

1. **Empty chunks dropped (224).** 223 pages end with an empty chunk, and `CristianoRonaldo_9` is a single space. They are empty in the source's `og_chunk` too. No query targets one. The shared loader would otherwise exclude every document that contains one.
2. **Duplicate players removed (15 documents, 106 queries).** 15 players appear under both an accented and an unaccented ID (e.g. `KylianMbappe` / `KylianMbappé`), rewritten separately from the same source page. Five query texts occur in both copies. The copy with more queries is kept, and the accented ID wins a tie.

The split is by document, so no player is on both sides. Documents are ranked by wrapped Jina token length and cut into 5 equal-count bands. Within each band they are ordered by `sha256("0:<doc_id>")`, and the first 40% go to development. Each band has 23 development and 34–35 held-out documents, and median length is 1,378 vs 1,373 tokens. The held-out and update runs refuse to start unless their data carries the same split fingerprint (`38da59a2…7e95e47624`) and shares no document or query text with development. [`split.json`](split.json) records every dropped chunk, every removed duplicate, and each document's side and band.

Things to know about the data:

- **Document lengths.** Source pages were capped at about 10,000 characters, so 78 pages end mid-sentence. Documents have a median of 1,380 Jina tokens and a maximum of 3,751 (4,002 under ColBERT's tokenizer). No document exceeds 4,096 tokens, and the MLDR 4,096 cap would be the same as Full Late here. The grid therefore uses caps of 512, 1,024 and 2,048.
- **Header-only chunks.** 36% of chunks are header-only, such as `Club career (1):`, and 261 queries target one.
- **Our corpus is smaller than the paper's.** Each split searches only its own documents (115 or 171 players, not 301), so absolute scores are not comparable with ConTEB Table 2.

## Tuning

Each encoder was tuned separately on development, over 27 settings:

- Independent, Independent + Prefix and Full Late;
- for each cap of 512, 1,024 and 2,048:
  - Long Late with an overlap of cap/8 or cap/4;
  - Local Contextual (radius 1);
  - Sticky ID Groups;
  - Content-Anchored with k = 4 or 8, with and without the lead prefix.

The selection rule is the MLDR one: each policy's highest development nDCG@10, then the lowest input tokens within 0.01. The overall profile is chosen across all caps, and there is one profile per cap. [`selection.csv`](selection.csv) lists every pick.

| Policy | Jina overall pick | ColBERT overall pick |
|---|---|---|
| Long Late | 1,024 · overlap 128 | 2,048 · overlap 256 |
| Local Contextual | 512 | 512 |
| Sticky ID Groups | 1,024 | 2,048 |
| Content-Anchored | 512 · k 4 · prefix | 1,024 · k 8 · prefix |

Local Contextual's radius-1 neighbourhood fits inside 512 tokens, so its three caps give almost the same groups.

## Held-out results, overall profile

Each query has one positive chunk, so Hit@1 is the fraction of queries with nDCG@10 = 1. ColBERT uses the `primary` query variant (zeroed [MASK] expansion). The `expanded` variant is in [`metrics.csv`](metrics.csv), and it leads to the same conclusions.

| Method | Jina nDCG@10 | Recall@10 | Hit@1 | ColBERT nDCG@10 | Recall@10 | Hit@1 |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 0.23707 | 0.4033 | 0.0862 | 0.30330 | 0.4851 | 0.1452 |
| Independent + Prefix | **0.61031** | **0.8865** | **0.3494** | 0.62297 | 0.8142 | 0.4318 |
| Full Late | 0.26869 | 0.5238 | 0.0818 | 0.66984 | 0.8624 | 0.4616 |
| Long Late | 0.27410 | 0.5257 | 0.0875 | 0.64923 | 0.8377 | 0.4477 |
| Local Contextual | 0.20068 | 0.3817 | 0.0628 | 0.31105 | 0.4971 | 0.1503 |
| Sticky ID Groups | 0.27388 | 0.5238 | 0.0888 | 0.64460 | 0.8326 | 0.4420 |
| Content-Anchored | 0.54637 | 0.8516 | 0.2752 | **0.71061** | **0.8802** | **0.5250** |

| Contrast (nDCG@10) | Jina | Wins / ties / losses | ColBERT | Wins / ties / losses |
|---|---:|---:|---:|---:|
| Content-Anchored − Long Late | +0.272 [+0.249, +0.295] | 996 / 409 / 172 | +0.061 [+0.045, +0.078] | 428 / 931 / 218 |
| Full Late − Independent | +0.032 [+0.006, +0.058] | 492 / 686 / 399 | +0.367 [+0.343, +0.390] | 1,067 / 468 / 42 |
| Content-Anchored − Independent | +0.309 [+0.284, +0.335] | 1,069 / 354 / 154 | +0.407 [+0.384, +0.431] | 1,115 / 417 / 45 |

Content-Anchored minus Long Late at matched caps ([`bootstrap.csv`](bootstrap.csv)):

| Cap | Jina | ColBERT |
|---|---:|---:|
| 512 | +0.272 [+0.248, +0.295] | +0.226 [+0.198, +0.254] |
| 1,024 | +0.219 [+0.197, +0.241] | +0.123 [+0.102, +0.145] |
| 2,048 | +0.207 [+0.185, +0.229] | +0.056 [+0.041, +0.070] |

With ColBERT, Long Late improves as its window grows toward the whole document, and the gap narrows. With Jina, Long Late stays near Full Late at every cap.

### Why the prefix matters here

Only the first chunk of each document names the player; 9 of 5,958 later chunks still contain the surname. Every query names the player. A later chunk can match a query only through context that carries the name.

The prefixed policies copy the lead, which contains the name, into every input:

- Independent + Prefix prepends it to each chunk.
- Content-Anchored with a prefix prepends it to each group.

Policies without a prefix depend on the encoder carrying the name across the window. ModernColBERT + InSeNT was trained for that, so Full Late and Long Late do well with it. Jina was not, and its late-chunked vectors barely improve on Independent. This is consistent with Jina's COVID-QA and MLDR results.

The Content-Anchored versus Long Late comparison therefore pairs a policy that gets the lead with one that does not. The follow-up below adds a Long Late variant with the same prefix.

## Update cost

The lean design is the same as for COVID-QA:

- **Edits:** a token-changing, equal-length body edit to an early, middle and late chunk in each test document, run as replace, insert and delete trials. A no-op is run before and after each trial.
- **Settings:** each encoder's selected settings, per cap profile.
- **Measurement:** counted tokens, vectors and encoder calls; wall time for these only.
- **Verification:** 10 documents checked against a fresh rebuild.
- **Excluded:** `MaxHudson`, which has fewer than four chunks, so 170 of the 171 test documents remain.

Each encoder had 53,550 recorded states and 22,950 no-op states, all of which did zero work. Of the 3,150 rebuild-verified states, the largest error was 9.7e-8 with Jina and exactly 0 with ColBERT (tolerance atol 1e-6, rtol 1e-5).

Mean refreshed input tokens per body edit, 1,530 edits:

| Profile | Encoder | Full Late | Long Late | Sticky | Content-Anchored | CA − LL | Saving |
|---|---|---:|---:|---:|---:|---:|---:|
| overall | Jina | 1,587.4 | 1,136.6 | 721.3 | 485.3 | −651.3 [−701.2, −602.7] | 57.3% |
| overall | ColBERT | 1,666.6 | 1,462.2 | 1,258.9 | 737.1 | −725.1 [−800.1, −652.3] | 49.6% |
| 512 | Jina | | 874.4 | 376.6 | 485.3 | −389.1 [−425.8, −353.0] | 44.5% |
| 512 | ColBERT | | 871.4 | 376.1 | 571.6 | −299.8 [−336.8, −263.4] | 34.4% |
| 1,024 | Jina | | 1,136.6 | 721.3 | 572.7 | −563.9 [−610.7, −519.2] | 49.6% |
| 1,024 | ColBERT | | 1,177.4 | 745.5 | 737.1 | −440.3 [−487.7, −394.9] | 37.4% |
| 2,048 | Jina | | 1,393.1 | 1,216.1 | 612.9 | −780.3 [−847.0, −714.7] | 56.0% |
| 2,048 | ColBERT | | 1,462.2 | 1,258.9 | 864.0 | −598.2 [−667.5, −532.4] | 40.9% |

Notes on the table:

- **Content-Anchored's cost includes its prefix.** It refreshes the lead tokens of every rewritten group.
- **The overall profiles use different caps for each policy.** The per-cap rows compare like with like.
- **At 512, Sticky refreshed fewer tokens than Content-Anchored.** On retrieval at that cap, Sticky scored 0.28 nDCG@10 lower than Content-Anchored with Jina and 0.26 lower with ColBERT.
- **Independent cost:** Independent refreshed 53.8 tokens per edit with Jina and 56.9 with ColBERT. Independent + Prefix refreshed 367.0 and 384.6.

Per-policy means, vectors, calls and wall time are in `updates/<encoder>/metrics.csv`. The bootstraps for every metric are in `updates/<encoder>/bootstrap.csv`.

**Cap overruns.** Jina never exceeded a cap. With ColBERT, 389 of 42,840 policy states exceeded their cap, by at most 30 tokens ([`updates/colbert/cap_excess.csv`](updates/colbert/cap_excess.csv)). ModernColBERT + InSeNT inserts a `[SEP]` between chunks, and the packers count chunk tokens but not these separators. The runner allows an overrun up to the separator count. It also allows one chunk longer than the cap to sit alone, since 23 Football chunks exceed 510 tokens.

## Long Late + Prefix

This was a follow-up run after the main results above. It tests whether Content-Anchored's Football win comes from grouping or only from the prefix.

**Policy.** Each Long Late window reads `[CLS] lead content [SEP]`, where the lead is the same ≤64-token prefix that Content-Anchored and Independent + Prefix use. Windows still fit within the cap, so the lead takes space from content. The lead's own token positions are never pooled into a chunk vector. A chunk too long for the cap is still encoded alone, without the lead. The policy is Long Late with `anchor_prefix=True`. Its windows are planned by `plan_long_windows(prefix_ids=...)` in [`latechunk/encoding.py`](../../latechunk/encoding.py).

**Tuning.** Each encoder was tuned separately on the same development split, over 6 settings: caps 512, 1,024 and 2,048, each with an overlap of cap/8 or cap/4. The selection rule is the same as above. Both encoders picked cap 512 · overlap 64 for the overall profile.

| Setting | Jina dev nDCG@10 | ColBERT dev nDCG@10 |
|---|---:|---:|
| 512 · overlap 64 | 0.4839 **(pick)** | **0.7503 (pick)** |
| 512 · overlap 128 | **0.4861** | 0.7488 |
| 1,024 · overlap 128 | 0.3278 | 0.7348 |
| 1,024 · overlap 256 | 0.3113 | 0.7308 |
| 2,048 · overlap 256 | 0.2704 | 0.7130 |
| 2,048 · overlap 512 | 0.2632 | 0.7124 |

For Jina, overlap 64 is within 0.01 of the best and uses fewer tokens. Smaller windows help both encoders, and Jina most of all. A 64-token lead in a 512-token window carries more weight than in a 2,048-token one.

**Rule declared before the held-out run.** Content-Anchored minus Long Late + Prefix, nDCG@10, overall profile, lower 95% bound above −0.02. The rule is recorded in `long_late_prefix/runs/<encoder>/heldout/run.json`. The held-out run re-encoded only the Long Late + Prefix settings. It compared them with the per-query results of the main held-out run, after checking that both runs used the same split fingerprint, documents, queries and encoder.

Held-out, overall profile:

| Method | Jina nDCG@10 | Recall@10 | Hit@1 | ColBERT nDCG@10 | Recall@10 | Hit@1 |
|---|---:|---:|---:|---:|---:|---:|
| Long Late | 0.27410 | 0.5257 | 0.0875 | 0.64923 | 0.8377 | 0.4477 |
| Long Late + Prefix | 0.48870 | 0.8288 | 0.2086 | **0.71891** | 0.8833 | **0.5314** |
| Independent + Prefix | **0.61031** | **0.8865** | **0.3494** | 0.62297 | 0.8142 | 0.4318 |
| Content-Anchored | 0.54637 | 0.8516 | 0.2752 | 0.71061 | **0.8802** | 0.5250 |

| Contrast (nDCG@10) | Jina | Wins / ties / losses | ColBERT | Wins / ties / losses |
|---|---:|---:|---:|---:|
| Content-Anchored − Long Late + Prefix | +0.058 [+0.040, +0.075] | 614 / 587 / 376 | −0.008 [−0.021, +0.005] | 242 / 1,065 / 270 |
| Long Late + Prefix − Long Late | +0.215 [+0.192, +0.237] | 822 / 519 / 236 | +0.070 [+0.055, +0.086] | 429 / 956 / 192 |
| Long Late + Prefix − Independent + Prefix | −0.122 [−0.141, −0.102] | 302 / 498 / 777 | +0.096 [+0.074, +0.118] | 546 / 776 / 255 |

- **Jina: non-inferiority passes, and Content-Anchored is better.** Even with the lead, Jina's long windows lose to its prefixed groups and fall well short of prefixing each chunk.
- **ColBERT: non-inferiority is not shown.** The lower bound is −0.0209 against a margin of −0.02. The `expanded` query variant gives −0.007 [−0.022, +0.007], and the same conclusion. On development, Long Late + Prefix also scored slightly higher (0.750 vs 0.737).
- **So with ColBERT, most of Content-Anchored's Football advantage over Long Late is the prefix.** Adding the lead to Long Late raises it by +0.070 and leaves it level with Content-Anchored.

Content-Anchored minus Long Late + Prefix at matched caps, nDCG@10 ([`long_late_prefix/bootstrap.csv`](long_late_prefix/bootstrap.csv)):

| Cap | Jina | ColBERT |
|---|---:|---:|
| 512 | +0.058 [+0.040, +0.075] | −0.017 [−0.030, −0.004] |
| 1,024 | +0.166 [+0.143, +0.190] | +0.002 [−0.010, +0.014] |
| 2,048 | +0.203 [+0.180, +0.225] | +0.021 [+0.009, +0.033] |

With ColBERT, Long Late + Prefix is ahead at 512 and Content-Anchored is ahead at 2,048. With Jina, Long Late + Prefix loses most of the lead's benefit as the window grows. At 2,048 it is no better than plain Long Late (+0.004 [−0.004, +0.012]).

**Update cost.** The update study used the same lean design and the same 170 documents. It ran only Long Late + Prefix and Content-Anchored, at each profile's selected settings. Each encoder had 21,420 recorded states. All 9,180 no-op states did zero work, and all 1,260 rebuild-verified states matched exactly (error 0).

Mean refreshed input tokens per body edit, 1,530 edits:

| Profile | Encoder | Long Late + Prefix | Content-Anchored | CA − LLP | Saving |
|---|---|---:|---:|---:|---:|
| overall (512) | Jina | 1,134.5 | 485.3 | −649.2 [−708.2, −592.4] | 57.2% |
| overall | ColBERT | 1,154.3 | 737.1 | −417.3 [−471.3, −363.8] | 36.1% |
| 512 | ColBERT | 1,154.3 | 571.6 | −582.8 [−640.9, −525.1] | 50.5% |
| 1,024 | Jina | 1,305.0 | 572.7 | −732.3 [−795.3, −672.4] | 56.1% |
| 1,024 | ColBERT | 1,361.8 | 737.1 | −624.7 [−689.0, −563.2] | 45.9% |
| 2,048 | Jina | 1,487.8 | 612.9 | −875.0 [−950.9, −800.8] | 58.8% |
| 2,048 | ColBERT | 1,561.1 | 864.0 | −697.1 [−773.8, −623.8] | 44.7% |

For Jina, the 512 profile is the overall profile. The Content-Anchored numbers match the main update run exactly.

Each edited window re-reads the lead, so Long Late + Prefix at cap 512 costs about as much as plain Long Late at 1,024 (Jina 1,134.5 vs 1,136.6). For ColBERT the trade-off is plain. At cap 512, Long Late + Prefix is 0.017 nDCG@10 better than Content-Anchored, but it re-encodes about twice as many tokens per edit.

**Cap overruns** ([`long_late_prefix/cap_excess.csv`](long_late_prefix/cap_excess.csv)):
- Jina never exceeded a cap.
- With ColBERT, Long Late + Prefix exceeded the cap in 2 of 10,710 states, by 7 tokens. Both were a single chunk longer than the cap.
- Content-Anchored exceeded the cap in 197 states, by at most 19 tokens, because of the uncounted separators.

**Provenance.** The `--long-late-prefix` mode was added to [`scripts/run_football_updates.py`](../../scripts/run_football_updates.py) after the main update runs. That change also made it record the replacement anchor only when Content-Anchored is present. The main runs' `updates/<encoder>/run.json` therefore hash an earlier version of that script. Their code path is unchanged, and the Content-Anchored costs above reproduce them exactly.

## Files

| Path | Contents |
|---|---|
| `split.json` | Split rule, dropped chunks and duplicates, per-document side and band, fingerprint |
| `selection.csv` | Selected setting per encoder, profile and policy, with development nDCG@10 and tokens |
| `metrics.csv` | Every development and held-out setting: nDCG@10, Recall@10, Hit@1, tokens, calls, time |
| `bootstrap.csv` | Held-out contrasts per profile and query variant, with per-query wins / ties / losses |
| `runs/<encoder>/<phase>/` | `comparison.json` and `run.json` (provenance, code hashes, non-inferiority rule) |
| `updates/<encoder>/` | `summary.json`, `run.json`, `metrics.csv`, `bootstrap.csv`, `cap_excess.csv` |
| `long_late_prefix/` | Follow-up: `selection.csv`, `metrics.csv`, `bootstrap.csv`, `update_metrics.csv`, `update_bootstrap.csv`, `cap_excess.csv`, and `runs/` and `updates/` records per encoder |

Per-variant rankings, per-query scores and per-document update records stay in `results/football/` and are not copied here.

## Reproduce

```bash
python scripts/prepare_conteb.py --repo illuin-conteb/football --revision 2284b321e96bec5cef5d4ca4d3c48adec96a1203 \
  --source-split train --dataset conteb-football --split full --out results/football/football-full.json
python scripts/split_football.py --native results/football/football-full.json --out-dir results/football
for e in jina colbert; do
  python scripts/run_football.py --encoder $e --phase development --native results/football/development.json \
    --out-dir results/football/$e/development
  python scripts/run_football.py --encoder $e --phase held-out --native results/football/test.json \
    --selection results/football/$e/development/comparison.json --out-dir results/football/$e/heldout
  python scripts/run_football_updates.py --encoder $e --native results/football/test.json \
    --selection results/football/$e/development/comparison.json --out-dir results/football/$e/updates
done
# Long Late + Prefix follow-up
for e in jina colbert; do
  L=results/football/$e/long-late-prefix
  python scripts/run_football_llp.py --encoder $e --phase development --native results/football/development.json \
    --out-dir $L/development
  python scripts/run_football_llp.py --encoder $e --phase held-out --native results/football/test.json \
    --selection $L/development/comparison.json --heldout results/football/$e/heldout --out-dir $L/heldout
  python scripts/run_football_updates.py --encoder $e --native results/football/test.json \
    --selection results/football/$e/development/comparison.json \
    --long-late-prefix $L/development/comparison.json --out-dir $L/updates
done
```

The runs used Apple MPS. Development and held-out retrieval together took about 13 minutes with Jina and 40 minutes with ColBERT. The update runs took about 30 minutes with Jina and 2 hours 10 minutes with ColBERT. The Long Late + Prefix follow-up took about 25 minutes with Jina and 1 hour 20 minutes with ColBERT, most of it in the update runs.
