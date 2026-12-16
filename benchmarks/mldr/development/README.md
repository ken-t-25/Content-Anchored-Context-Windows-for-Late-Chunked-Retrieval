# MLDR development experiments

**27 of 27 policy settings complete.** The table uses completed, full-corpus scores.

## Dataset

Pinned ConTEB MLDR training revision `b2748b9afe9949898cf477563d76b46d4539c3ea`. The common policy kept 8,606 of 9,362 documents, 219,987 of 279,572 native chunks, and 8,606 of 9,362 queries. Eligible queries have 8,606 positive qrels out of 9,362 published positives.

| Eligible distribution | Min | Median | p95 | Max |
|---|---:|---:|---:|---:|
| Wrapped tokens per document | 759 | 3,808.5 | 6,808.25 | 8,190 |
| Tokens per native chunk | 1 | 160.0 | 236.0 | 786 |
| Chunks per document | 4 | 25.0 | 47.0 | 67 |
| Wrapped query tokens | 7 | 16.0 | 27.0 | 53 |

## Completed policy settings

| Setting | nDCG@10 | Recall@10 | Encode (s) | Input tokens | Calls | Groups/windows | Chunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 0.73692 | 0.86300 | 513.4 | 33,195,302 | 14,232 | 219,947 | 219,987 |
| `naive_prefix` | 0.60350 | 0.82907 | 741.6 | 47,037,464 | 14,232 | 219,965 | 219,987 |
| `late` | 0.70948 | 0.85336 | 1613.1 | 32,772,894 | 7,858 | 8,606 | 219,987 |
| `local_contextual-cap1024` | 0.69634 | 0.85278 | 1704.9 | 96,223,640 | 14,661 | 219,977 | 219,987 |
| `sticky-cap1024` | 0.71191 | 0.85522 | 739.4 | 32,832,998 | 5,306 | 38,658 | 219,987 |
| `long_late-cap1024-overlap128` | 0.70825 | 0.85359 | 816.1 | 36,822,134 | 8,818 | 39,754 | 219,987 |
| `long_late-cap1024-overlap256` | 0.70964 | 0.85289 | 912.7 | 41,970,078 | 9,179 | 44,254 | 219,987 |
| `content_anchored-cap1024-k4-prefix0` | 0.70774 | 0.84883 | 728.4 | 32,897,180 | 6,482 | 70,749 | 219,987 |
| `content_anchored-cap1024-k4-prefix1` | 0.63042 | 0.84534 | 813.4 | 37,450,934 | 6,767 | 72,340 | 219,987 |
| `content_anchored-cap1024-k8-prefix0` | 0.70582 | 0.84836 | 752.4 | 32,861,534 | 5,828 | 52,926 | 219,987 |
| `content_anchored-cap1024-k8-prefix1` | 0.64136 | 0.84662 | 820.2 | 36,331,291 | 6,160 | 55,082 | 219,987 |
| `local_contextual-cap2048` | 0.69630 | 0.85254 | 1714.4 | 96,513,816 | 14,748 | 219,987 | 219,987 |
| `sticky-cap2048` | 0.70686 | 0.85103 | 990.7 | 32,796,542 | 9,173 | 20,430 | 219,987 |
| `long_late-cap2048-overlap256` | 0.70700 | 0.85080 | 1079.3 | 36,051,300 | 12,326 | 21,313 | 219,987 |
| `long_late-cap2048-overlap512` | 0.70897 | 0.85243 | 1118.9 | 40,083,002 | 13,020 | 22,828 | 219,987 |
| `content_anchored-cap2048-k4-prefix0` | 0.70561 | 0.84627 | 755.9 | 32,880,678 | 7,609 | 62,498 | 219,987 |
| `content_anchored-cap2048-k4-prefix1` | 0.63374 | 0.84406 | 888.1 | 36,821,081 | 7,976 | 62,633 | 219,987 |
| `content_anchored-cap2048-k8-prefix0` | 0.70336 | 0.84836 | 955.3 | 32,833,908 | 8,087 | 39,113 | 219,987 |
| `content_anchored-cap2048-k8-prefix1` | 0.65165 | 0.84569 | 1017.1 | 35,315,420 | 8,528 | 39,422 | 219,987 |
| `local_contextual-cap4096` | 0.69630 | 0.85254 | 1714.4 | 96,513,816 | 14,748 | 219,987 | 219,987 |
| `sticky-cap4096` | 0.70788 | 0.85196 | 1295.3 | 32,780,636 | 9,709 | 12,477 | 219,987 |
| `long_late-cap4096-overlap512` | 0.70907 | 0.85347 | 1317.3 | 34,829,408 | 11,859 | 12,607 | 219,987 |
| `long_late-cap4096-overlap1024` | 0.70941 | 0.85371 | 1360.0 | 37,037,976 | 12,015 | 12,763 | 219,987 |
| `content_anchored-cap4096-k4-prefix0` | 0.70570 | 0.84615 | 774.3 | 32,878,928 | 7,918 | 61,623 | 219,987 |
| `content_anchored-cap4096-k4-prefix1` | 0.63526 | 0.84534 | 861.0 | 36,755,626 | 8,344 | 61,624 | 219,987 |
| `content_anchored-cap4096-k8-prefix0` | 0.70416 | 0.84743 | 931.4 | 32,826,822 | 9,209 | 35,570 | 219,987 |
| `content_anchored-cap4096-k8-prefix1` | 0.65535 | 0.84406 | 992.1 | 35,067,325 | 9,657 | 35,591 | 219,987 |

## Configuration selection

Within each policy and profile, choose the lowest-token candidate within 0.01 nDCG@10 of its best development result. Break ties by higher nDCG@10, higher Recall@10, and stable ID. Standalone latency and input tokens receive separate Pareto frontiers. Paired source-document intervals describe development comparisons.

- **overall** token frontier: late, sticky-cap1024, naive
- **1024** token frontier: late, sticky-cap1024, naive
- **2048** token frontier: late, naive
- **4096** token frontier: late, naive

[Frozen policies and development comparisons](comparison.json) · [All 27 rows](../../../output/CSC2508-project-report-v1/development.csv)
