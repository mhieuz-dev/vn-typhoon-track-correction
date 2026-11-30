# Registered hypotheses for the 2026 season

The two files in this folder hold, byte for byte (UTF-8, no trailing newline), the Vietnamese hypothesis
statements whose SHA-256 digests were committed before any 2026 best track was available:

| File | SHA-256 | Committed in |
|---|---|---|
| `H2026_main.txt` | `5fa07407f2756019811fce7c269a98c442e5566f30a369fbd1779104549d9195` | commit `4b9b1de`, docstring of `scripts/bang_van_hanh.py` |
| `H2026_supplementary.txt` | `bfbe44dd4f325fe1b4948dd6d4731688da7f81d45de7d805722ceb624c8ba1e3` | commit `defbf13`, same docstring |

Check them with:

```bash
sha256sum hypotheses_2026/*.txt
git log --format='%h %ad %s' --date=iso -- scripts/bang_van_hanh.py
```

English summary (as stated in the paper): NET-pp has lower track error than Pangu at 24-120 h and is at least
as good as TXTCr-pp; the calibrated 70% cone has a coverage interval that contains 0.7; CONS-NET beats CONS at
all lead times; and adding Himawari imagery helps at 96 and 120 h. The model called `NET-anh-op-D2` in the
first statement was renamed `NET-anh-pp-D2` on the day of registration (see the same docstring); it is the
main model, NET-pp, of the paper.
