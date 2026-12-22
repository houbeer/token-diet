# Winning submission: #159 "Final A: AdaptiveProjector"

**This folder is the source of truth.** It holds the exact archive uploaded to the HAICK 2026 VLM
Token Pruning Optimisation Challenge as submission #159. Team Transformers ranked **1st** in the final
ranking: combined 70.2178, public 75.6209, private 67.7612.

| File | SHA-256 |
|---|---|
| `archive/HAICK_Transformers_final_A_AdaptiveProjector.zip` | `ca3a558ef717a1f48fabd0eca9979a2f124181860590697e339cb25ae1048731` |
| `solution.py` | `f7b08c3a985c1f868d4b06a61fdcced022f90adaa223dda8c1a16bfb5bf61b6b` |
| `config.yaml` | `c78ece7904ed589c0bd72aa559672962a7a76d7a6ed7436ea4ef77d679ab3577` |
| `manifest.yaml` | `7d4e3eb302bd00c1374b0032943a8cd1bcc90bb8fc68ca7a96f6cb4cd7f1cb63` |
| `METHOD.md` | `bd41f7ff3e5d910922db3e57c3b283e062d66c3b9b31c66001f4ebda3414ec03` |

```bash
cd submissions/winning && sha256sum -c SHA256SUMS
```

The four loose files are the unmodified contents of the zip, which `tests/test_packaging.py`
checks byte for byte. Do not edit them. Readable code is in `src/token_diet/`.

**Provenance.** The archive was built on the final day of the challenge by the team's build
script. That script took the round-8 solution code unchanged and wrote a new `config.yaml`.
"#159 = this archive" and the per-setting public results (single 93.7%, multi-image 100%,
multi-turn 68.2%, compute saved 68.8%) match the leaderboard bot's Discord messages (checked against screenshots kept privately). The
mapping of #159 to this archive is the author's; the bot message shows the ID only. See
[docs/winning_solution.md](../../docs/winning_solution.md) for the design rationale, the
difference from Final B (#158), and what was and was not validated before submission.
