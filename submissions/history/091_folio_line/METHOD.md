# Transformers · Folio

Heuristic on DivKV r4c. The final tile's mean projected norm gives a continuous
level from 0 at 13 to 1 at 11. For positive levels, preserve original positions
by cutting before layer 0. Keep 40 to 70 percent, plus a small-image bonus.
Select exact tokens by local and global contrast, norm and spatial coverage.
Use query and key projections at layer 14 with the surviving rotary coordinates.
Retain 30 to 20 percent of survivors as the level increases. The optional line
flag gives nearby horizontal evidence priority within that fixed count.
At zero level use the r4c projector and 25 percent of survivors at layer 3.
Multiple spans use separate image quotas and the r4c compute target.

Keep text at all visual cuts. The r4c KV policy uses layer shares, per-image
allocation, attention and a recent window within hard limits. The model is
frozen. No discarded tokens or hidden states are retained.
