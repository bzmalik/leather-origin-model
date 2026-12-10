# Regression Results — country as a predictor of zabiha origin

> **What this is.** Regressions on model output, not on a sample of real leather. They characterise the trade structure's homogenising effect. The 2% reference point is dropped from reporting as requested — note this changes only the display, not what the model computes.

## Headline

Country identity is a strong predictor at slaughter and a progressively weaker one downstream. The decay is the result.

| Level | η² (country) | ICC | Pass-through slope | Variance reduction from knowing country |
|---|---|---|---|---|
| L1 slaughter | 0.829 | 0.835 | — (definitional) | 91.8% |
| L2 tanning pool | 0.688 | 0.696 | 0.364 | 80.0% |
| L3 label | 0.668 | 0.677 | 0.239 | 77.4% |

All F-tests p < 0.001. n = 856 country-draws, 60 draws, 16 countries.

## The mechanism regression

Regressing L2 on the country's own slaughter parameter, its self-origin share, and their interaction:

| Term | Coef | SE | t | p |
|---|---|---|---|---|
| const | 0.2295 | 0.0021 | 107.1 | <0.001 |
| L1_slaughter | −0.0070 | 0.0054 | −1.29 | 0.196 |
| self_origin | −0.2359 | 0.0041 | −57.7 | <0.001 |
| L1 × self_origin | **1.0181** | 0.0129 | 78.6 | <0.001 |

R² = 0.973

**The L1 main effect is null. The interaction is 1.0.** A country's own slaughter practice affects its leather *only* in proportion to how much of its own hide it uses, and at unit rate when it does.

The fitted equation is `L2 ≈ 0.23·(1−s) + 1.02·s·L1`, which is the proportional-mixing identity `L2 = s·L1 + (1−s)·m` with m ≈ 0.23, the global imported mix. The regression recovers the generating equation — confirming the solver implements the stated math, and showing the regression adds quantification rather than new information.
