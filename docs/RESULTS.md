# Results

> **Read this first.** The bilateral trade matrices are stylised, not real Comtrade pulls — this environment cannot reach comtradeapi.un.org or FAOSTAT. So **no country ranking below is a finding.** What is real: the model structure, the HS code mapping, the physical coefficients, the slaughter priors, and the robustness verdicts. Swap in a real Comtrade pull and the machinery is unchanged.

## 1. Bovine stream — P(zabiha origin), 90% interval
```
BOVINE STREAM (HS 4101/4104/4107) -- P(zabiha origin), 90% interval
========================================================================================
             pool_Mt           P_zabiha P_islamic_ctry
China           1.15           9% - 17%             1%
India           0.34           7% - 51%             2%
Viet Nam        0.25          15% - 29%             4%
Turkiye         0.15          35% - 52%            37%
Italy           0.15          17% - 32%             5%
Indonesia       0.13          27% - 40%            23%
Mexico          0.13           7% - 12%             1%
Bangladesh      0.11          19% - 54%            38%
Thailand        0.10          16% - 28%             4%
Spain           0.08          15% - 27%             4%
Pakistan        0.08  14% - 61%  (weak)            47%
Russia          0.05           2% - 16%             0%
Korea, Rep.     0.04           7% - 11%             0%
Brazil          0.01          14% - 49%             0%
Nigeria         0.00    negligible pool              -
Argentina       0.00    negligible pool              -
USA             0.00    negligible pool              -
Australia       0.00    negligible pool              -
Netherlands     0.00    negligible pool              -

```
## 2. Sub-origin mix — why India had to be split
```
WHY THE INDIA SPLIT MATTERS -- sub-origin mix of the finished pool
========================================================================================

China:
    China               57.7%
    USA                 13.5%
    Brazil              11.1%
    Australia            3.6%
    Argentina            3.4%
    India (buffalo)      2.5%
    Russia               1.6%

Italy:
    Brazil              33.7%
    USA                 15.1%
    China                9.6%
    Argentina            8.5%
    Italy                7.8%
    India (buffalo)      6.5%
    Pakistan             4.1%

Viet Nam:
    Brazil              26.7%
    USA                 16.3%
    China               11.6%
    India (buffalo)      8.0%
    Viet Nam             7.8%
    Argentina            7.2%
    India (cattle)       4.9%   <- mayta-heavy

India:
    India (buffalo)     44.2%
    India (cattle)      27.1%   <- mayta-heavy
    Brazil              10.1%
    USA                  5.1%
    China                4.8%
    Argentina            2.4%
    Australia            1.4%

========================================================================================
```
## 3. Consumer exposure, all four channels
```
CONSUMER MARKET EXPOSURE, ALL FOUR CHANNELS, HIDE-EQUIVALENT WEIGHTED
============================================================================================
              total_Mm2  dominant P_zabiha P_genuine P_najis_risk
USA                86.4  footwear      25%       49%          37%
Germany           151.5  footwear      18%       51%          42%
UK                 60.4  footwear      21%       47%          37%
France            127.0  footwear      20%       51%          41%
Japan              91.3      auto      22%       43%          34%
Saudi Arabia       86.9  footwear      22%       48%          37%

Market-to-market variation above is NOISE -- the demo's bilateral
```
## 4. What survives randomisation
```
CLAIM-BY-CLAIM VERDICT
====================================================================================
HOLDS  | Zabiha pathway dominates the Islamic-country pathway
         true in 40/40 draws; ratio 3.0x-3.1x
HOLDS  | Major import-fed tanners are not origin-self-sufficient
         max self-origin share across ['Italy', 'Viet Nam', 'Thailand', 'Spain']: 34%
HOLDS  | China is the most self-supplied large producer
         China self-origin 58% vs Italy 8%
HOLDS  | Islamic-country origin is a minor global contributor
         global P_islamic_country stays in 7%-8%
FAILS  | Country ranking by P_zabiha is a real result
         rank swings up to 4 places across seeds (worst: Spain) -- ranking is an ARTIFACT, do not report
HOLDS  | Ignoring hide-waste recovery overstates P_zabiha
         uncorrected run higher in 15/15 draws, by 1.1-1.2 points
HOLDS  | For automotive, genuineness matters more than origin
         P(genuine)=30% vs P(not zabiha)=77%; the smaller term binds, so genuineness is the operative filter

====================================================================================
PARAMETER SENSITIVITY -- what actually moves the answer
====================================================================================
  baseline                              22.9%   (+0.0%)
  Brazil halal share 0.50 -> 0.25       20.4%   (-2.4%)
  Brazil halal share 0.50 -> 0.75       25.3%   (+2.4%)
  Australia jafari 0.70 -> 0.35         21.9%   (-0.9%)
  India cattle fallen 0.70 -> 0.30      23.0%   (+0.2%)
  USA halal share 0.08 -> 0.20          23.7%   (+0.9%)

The Brazil and Australia parameters move the global answer more than
any trade-data refinement would. They are where the work belongs.
```
### Caveat on the robustness test itself
Seeds randomise jitter around a hand-specified trade structure, not the structure. So seed-stability shows robustness to noise, not to my choice of weights — though those weights were set from reported patterns (China taking ~47% of raw cattle hide imports; Italy importing raw hides for its industry). Treat the HOLDS verdicts as "robust given a plausible trade structure," not "robust to any trade structure."
