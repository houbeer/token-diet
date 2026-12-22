# Earlier submissions

Each folder holds the four files (`solution.py`, `config.yaml`, `manifest.yaml`, `METHOD.md`)
extracted, unchanged, from a submission archive. The archives themselves are not included. Their
SHA-256 sums, recorded when they were packaged, are listed here and in
`results/official_leaderboard.csv`.

| Folder | Official ID | Public score | Archive SHA-256 | Status |
|---|---|---:|---|---|
| `025_v1_progressive` | #25 | 62.32 | `6548136bf7d51708184abf17a1a50ed3818180a9a083587d30c870a5e164abc1` | official |
| `026_v1_grid40` | #26 | 59.71 | `6de95629d3d4dc5cc4f4972c4dda027433f58ab80ee554e7c9d2dd52ed47d4f2` | official |
| `030_divkv_v1` | #30 | 64.60 | `4ba62d1a176eff0913e0be9b717d8bcd805d712452fbf1b290f3199ae2956005` | official |
| `053_divkv_v2_q8` | #53 | 73.31 | `bb8c87c506b8eecc0102285d180ab8e61e679cfdf87b2c67cc75f2965ff8db17` | official |
| `063_divkv_v3_r3a` | #63 | 74.64 | `023c8e026c45955939087cd1abe44656f8eeffcc513e3872389610368d11f61e` | official |
| `073_divkv_r4c` | #73 | 74.61 | `22f7015b4e9eabb929bc753b27f7defda15c358aff09db812dcf09ab6b5d4572` | official |
| `091_folio_line` | #91 | 72.22 | `0cbe10e60e9880810a4c12f1048c85542d03c5fd3975a1f6a0958c800fb0b1c2` | official |
| `106_gemini_g7` | #106 | 66.47 | `f723528578158886d559dcdbf893a2c4ac2b17fe73279134a0c10ee352db0326` | official |
| `119_r7_mtkv` | #119 | 74.77 | `98c94dc839d294dae0d0035442b1438f21f5a787d8bd5b329cce8a46dd2aeb11` | official |
| `155_r8_2_smalltilesafe` | #155 | **76.85** (team's highest public) | `d01f5cc4943f6a471fd1a5d6c36a5f8e0b3496dd5b74393f0a5aebff92a6a083` | official (final day) |
| `156_r8_8_cleanlate14` | #156 | 67.15 | `5ba1ad156f9dcfa57bd21c0954ed8f5dc9e415343f2d3b3737708f216e89e419` | official (final day) |
| `158_final_b_uniform` | #158 | 74.69 | `237da6e5ed768a3d3ff431d621946c1c63ef5adf453a597a9635365ac97dec16` | official (final day) |

The final-day results (#155, #156, #158) match the leaderboard bot's Discord messages (checked
against screenshots kept privately). The ID-to-method mapping is author-provided: the bot messages
show submission IDs only. The archive SHA-256 sums were recorded when the archives were built. The
winning submission #159 is in `../winning/`.

Final B's `solution.py` is byte-identical to the winning one. R8_2 and R8_8 run the same code:
only the module docstring differs. All of them differ from the winner in `config.yaml`
(`tests/test_packaging.py` checks this).

Candidates that were evaluated but have no recorded official result are listed only in
`experiments/registry.csv`.
