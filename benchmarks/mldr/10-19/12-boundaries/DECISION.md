# 12 · Fixed retrieval boundaries are a prerequisite

We selected 1,024 MLDR train sources with 1,024–8,064 wrapped tokens by ascending SHA-256 of unit/0/{doc}. For each, prepend 1, 32 or 128 pretokenized tokens from the next sampled document. Both unitizations have exactly the same old and new document token streams. One gives the prefix its own new unit, retaining all native units. The other recomputes 128-token boundaries from offset zero. There is no new relevance evaluation. These inputs test a token-digest member of the anchor family, not the original raw UTF-8 mark.

| Added tokens | Native supplied units, token hash | Fixed re-split, token hash | Fixed re-split, independent |
|---|---:|---:|---:|
| 1 | 33.22% | 100% | 100% |
| 32 | 31.95% | 100% | 100% |
| 128 | 33.65% | 27.95% | 3.99% |

Values are mean shares of each policy's own rebuild. With a 1 or 32 token shift the re-split stream retained no exact previous units across the sample. With a 128 token shift every original unit survived. Length seed 0 marks every full 128-token block, making its apparent saving equivalent to independent encoding. The 128-token donor is always marked under that length seed, including in the native condition. Thus the rates depend on the donor and the retrieval-unit contract.

**Decision.** No encoder-side cut rule alone can preserve the original pooled units after arbitrary re-chunking. Stay on the original native units for a sharper question. Can a difference in ingestion history change a *labeled* vector when the final index is identical in content? Construct counterfactual histories ending precisely at each unmodified MLDR train snapshot. Verify the structural exposure before spending GPU time.
