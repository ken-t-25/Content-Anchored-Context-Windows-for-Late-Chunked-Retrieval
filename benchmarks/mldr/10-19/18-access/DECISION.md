# 18 · Does the encoder actually see the adjacent evidence?

For the 428 prespecified queries we computed how much of the missing query term weight from the *immediate* neighbors each actual target group contains. Open requires at least 25 points. The archived 4,096-token k=4 and k=8 runs share the encoder, candidate units and gold labels. All k=4 qrels, ranks and group counts were checked.

| Access under k=4 → k=8 | n | k=4 nDCG | k=8 nDCG | Local | k=8 minus k=4 [95%] |
|---|---:|---:|---:|---:|---:|
| Blocked → open | 58 | .1740 | .3507 | .4080 | +.1767 [.0941,.2603] |
| Open → open | 337 | .3769 | .3859 | .4112 | +.0090 [−.0051,.0239] |
| Blocked → blocked | 33 | .1621 | .1965 | .3502 | +.0345 [−.0253,.0852] |
| Open → blocked | 0 | — | — | — | — |

Across all 428, k=8 minus k=4 was +.0337 [.0162,.0519]. In the 58 gaining access, 27 improved and 5 deteriorated. Recall rose from .3448 to .5517. Mean target context also rose from 542 to 1,577 tokens. At k=8, 33 still blocked contributed about 30% of the total Local advantage. Even among the 395 open targets, Local exceeded text by .0300 [.0072,.0532]. Accessible term coverage is not a complete explanation.

For the 163 positives with unchanged target group, nDCG also changed by +.0245 [.0126,.0383]. Non-target negatives elsewhere in the index vary. A paired rank improvement does not establish an isolated causal effect on the positive embedding.

**Final decision test.** For each low-coverage positive select the single most informative adjacent side by missing term mass before looking at hash bits, breaking ties to the left. Include only sides cut by a k=4 mark. Compare k=4 to k=8 score changes between marks disappearing and marks retained. Repeat using low-coverage positives whose neighbors together add less than 25 points. Test the difference between those contrasts and match newly accessible cases to examples of similar context growth. As a cross-check examine within-query access changes across the seven contextual endpoints in the existing GPU panel. This is the last planned phase.
