# Hide Origin Tracing for the Global Leather Industry

## What this model answers

For each leather-producing country: **where did the hides in its tanneries actually come from, and what share of them came from an Islamically slaughtered animal?**

Two outputs per country, matching two distinct sufficient pathways in Sistani's rulings:

| Output | Fiqh relevance |
|---|---|
| `P_zabiha` | P(hide came from an Islamically slaughtered animal) |
| `P_islamic_country` | P(hide originated in a Muslim-majority jurisdiction) |

## The fiqh premise, stated precisely

Your framing is right, and the office's wording is more usable than "nontrivial":

> If the probability of the leather originating from a zabiha source is so weak that people would not normally give any credence (for example, the probability of 2%), it is to be considered impure... But if the probability is not so weak, it can be considered pure. — sistani.org/english/qa/01281

So the threshold is **qualitative** (`ihtimāl mu'tadd bihi` — a probability sensible people would credit), with ~2% offered as an example of a figure below it. The model produces the base rate; it cannot and does not decide whether a given figure clears the bar. That is a question for the marja''s office.

**Three scope limits worth knowing before running any of this**, because they shrink the practical stakes considerably:

1. If you are not certain the leather is genuine, it is treated as pure with **no obligation to investigate** (sistani.org/qa/01237). Most consumer "leather" is bonded, coated, or synthetic. This alone resolves the majority of real-world cases.
2. Leather bought in a Muslim market or from a Muslim's hand is tahir without inquiry.
3. Najis leather may still be worn. The consequence is confined to salat validity and wet-contact transmission — and even then, small items (belts, wallets) that cannot cover the private parts are permitted in salat under the probability cases.

This analysis is therefore for the narrow case: **genuine leather, bought in a non-Muslim market, worn in salat.**

## Why the naive approach fails

The obvious move — look up where a country imports leather from — is wrong for three reasons:

**1. The country of tanning is not the country of slaughter.** An Italian finished hide is very often a Brazilian animal that went to Italy as wet blue. "Made in Italy" tells you nothing about the slaughter event, which is the only fiqh-relevant fact.

**2. HS Chapter 41 stages cannot be summed.** The same hide is counted at HS 4101 (raw), again at 4104 (wet blue), again at 4107 (finished). Summing double- and triple-counts. The stages must be *chained*, with a mass yield between them.

**3. Re-export cycles break single-hop attribution.** India exports crust to Italy; Italy exports finished leather to India. A one-step lookup either double-counts or drops these. The Leontief inverse `(I − A)⁻¹` sums the infinite series of round trips exactly.

## Data pipeline

### UN Comtrade — HS codes

| Stage | Bovine/buffalo | Sheep | Other |
|---|---|---|---|
| Raw (salted, pickled, fresh) | 4101 | 4102 | 4103 |
| Tanned / crust (wet blue) | 4104 | 4105 | 4106 |
| Finished leather | 4107 | 4112 | 4113, 4114, 4115 |

Downstream articles — 4202 (bags), 4203 (apparel), 6403 (footwear), 9401 (seating) — are **excluded from the mass balance**. They are reported in pieces and pairs, carry large non-leather mass, and have no reliable hide-equivalent conversion. Automotive leather (inside HS 8708) is unrecoverable entirely. Use these codes only to identify which countries' pools feed which consumer markets.

Pull settings: `typeCode=C, freqCode=A, clCode=HS, flowCode=M`, all partners, all reporters.

**Use net weight (kg), never trade value.** Value-weighting systematically overweights finished European leather relative to the raw hides it was made from — precisely the distortion this model exists to remove.

Access: `pip install comtradeapicall`. The free preview endpoint caps at 500 records, which is not enough. Register at comtradeplus.un.org for a subscription key, then use bulk download (one file per reporter-year) and filter locally rather than one call per commodity.

### The endowment Comtrade cannot give you

Comtrade only sees goods that cross a border. **Most hides never do.** Without a domestic slaughter endowment the model has no origin at all — every share would trace to a foreign source, which is badly wrong for China, India, and the US.

Use FAOSTAT QCL, either:
- item "Cattle hides, fresh" / "Sheep skins, fresh" (production, tonnes), or
- element 5320 "Producing Animals/Slaughtered" (head) × mean green hide weight (~26 kg bovine, ~4 kg sheep, ~2 kg goat), × ~0.85 for salted equivalent.

Cross-check against USDA-FAS PSD for the major beef producers.

## The math

Per stage *k*, with `M[c,d]` = mass c imports from d and `B[c,o]` = domestically carried-forward mass in c attributable to origin o:

```
T[c]    = B[c,:].sum() + M[c,:].sum()
A[c,d]  = M[c,d] / T[c]
Bhat    = B / T
PI      = (I - A)^-1 @ Bhat          # rows sum to 1
```

Carry-forward to the next stage, where `y` is the processing yield:

```
B_next = y * clip(T - exports, 0) * PI
```

**Proportional mixing** is the core behavioural assumption: once hides are in the soaking drum a tannery cannot distinguish origins, and exports draw from the same pool as domestic use. This is standard in material-flow and MRIO origin tracing, and it is a good fit here — the leather trade genuinely does commingle.

Yields (`raw→semi ≈ 0.60`, `semi→finished ≈ 0.52`) matter more than they look. They set the relative weight of domestic supply against imports, and are worth a sensitivity pass.

## The real bottleneck: estimating zabiha share

The trade data is the easy part. **The answer is dominated by the per-origin slaughter parameters, not by Comtrade precision.** Three points that most naive attempts get wrong:

**Hides are an unsegregated byproduct.** The right denominator is *the share of national slaughter throughput occurring in halal-certified plants*, not the share of meat sold as halal. A plant running a halal line for Gulf export produces halal-origin hides for that entire line regardless of where the meat ends up. This makes the correct figures for Australia and Brazil far higher than a Muslim-population proxy would suggest — reportedly all Australian export abattoirs are halal-certified, and Brazil is the world's largest halal meat exporter by value.

**Halal-certified ≠ Ja'fari-compliant.** The `jafari_factor` parameter discounts for conditions that mainstream certification may not guarantee: a Muslim slaughterer, tasmiya on each animal, orientation to qibla, severance of all four vessels, and the animal being alive at the cut. Irreversible stunning is the sharpest issue; reversible stunning followed by a manual cut is the common export practice and is the more defensible case.

**Fallen stock is definitionally mayta.** Animals that die of disease or on-farm are never slaughtered at all. This is a rounding error in most countries and a first-order effect in India, where cow slaughter bans across most states mean a substantial share of cowhide comes from naturally dead animals. India's parameter is genuinely bimodal by species — buffalo slaughter is legal and the butchering trade is heavily Muslim, so buffalo hide scores high; cowhide scores very low. **Split India by species (4101 buffalo vs. bovine lines) or the country-level number is meaningless.**

The included priors are defensible starting guesses, not measurements. Replace them with sourced estimates before drawing conclusions, and report the Monte Carlo interval rather than the point estimate.

## Defects fixed in v2

Each of these was a caveat in v1 that has become code.

| Defect | v1 behaviour | v2 fix |
|---|---|---|
| India meaningless | one aggregate hide pool | species streams + **sub-origins**; India bovine splits into buffalo/cattle |
| Mirror inconsistency | imports leg only | `reconcile_mirror` — geometric-mean blend, log-discrepancy diagnostic |
| Missing net weight | records **dropped** | `impute_net_weight` — unit value by (commodity, reporter) → commodity → global |
| Exports > supply | clipped to zero, destroying mass and emptying pools | `balance_flows` — iterative column scaling to a fixed point |
| Entrepôt distortion | NL/BE/HK credited as origins | `transit` list forces zero endowment; Leontief inverse passes trade through |
| Stock swings | single-year balance | `build_flow_matrix` averages over years |
| Yield uncertainty | yields held fixed | Monte Carlo perturbs yields alongside priors |
| No consumer link | stopped at the tannery | `consumer_market_exposure` routes HS 4202/4203/6403 to maker pools |
| False precision | point estimates printed | intervals only; `(weak)` flag when the band exceeds 45 points |
| Uniform uncertainty | one global CV for every origin | per-origin `confidence` tier (high/medium/low) |

### On the India split

HS **cannot** separate buffalo from cattle — 4101 and 4104 both read "bovine (including buffalo)". So the disaggregation happens on the **supply** side: the endowment becomes a country × sub-origin matrix and India's bovine row is spread across `India (buffalo)` and `India (cattle)` using FAOSTAT head counts (item 946 Cattle, 947 Buffalo) × species hide weight. Trade stays country-level; proportional mixing carries the sub-origin mix through India's exports automatically, and the solver already accepts a non-square endowment.

This matters because the two sub-origins sit at opposite ends of the range. Buffalo slaughter is legal nationwide and the butchering trade is heavily Muslim; cowhide under state slaughter bans comes substantially from fallen stock, which is mayta by definition rather than by slaughter method. An aggregate India figure averages these into a number that describes neither.

### On the balancer

The naive fix — clip exports at available supply — destroys mass and was what emptied every major exporter's pool in v1. The problem is circular: shrinking d's exports shrinks c's imports, shrinks c's pool, tightens c's own export cap. `balance_flows` iterates to a fixed point (monotone decreasing, so convergence is guaranteed) and reports the fraction of declared mass it had to move. **Treat that fraction as a data-quality score.** Above a few percent, something is wrong with the endowment or a transit country is missing from the list.

### On the confidence tiers

A single global CV produced intervals like Australia 2%–96%, which is not a finding. Australia's export-abattoir certification is well documented; Nigeria's informal northern hide trade is not. Each prior now carries `confidence` in {high, medium, low}, mapping to different CVs in the Monte Carlo. Concentrated single-origin pools are the ones this affects most, because their result is essentially one parameter draw.

## Automotive and furniture: the gap, filled

v2 excluded HS 8708 and 9401 on the grounds that leather content is unrecoverable. That was half wrong, and the wrong half matters.

**The hides were never missing.** A seat trimmer buys finished leather under HS 4107, so those hides are already in the trimming country's pool with a full origin vector. Only the *routing* to the consumer was absent.

**HS 9401 separates at six digits** — a check v2 never made:

| Code | Content |
|---|---|
| 940120 | Seats of a kind used for motor vehicles |
| 940161 | Other seats, wooden frame, **upholstered** |
| 940171 | Other seats, metal frame, **upholstered** |
| 940169 / 940179 | Same frames, **not** upholstered — a control group |

Upholstered vs. not is a real signal; only the leather-vs-fabric split needs a coefficient.

**Most automotive leather never crosses a border as leather or as a seat.** Car seats are bulky, low-density and built just-in-time, so seat plants sit beside assembly plants and the leather then travels *inside the finished vehicle* under HS 8703/8704/8702. The right channel is therefore vehicle trade in **units** — not value, since a Bentley and a hatchback differ ~100× in price but only ~2× in hide content. Trim country ≈ assembly country is a far safer assumption here than the analogous one in apparel.

**HS 8708 stays excluded, and this is not conservatism.** Unlike 9401 it has no seat or upholstery subheading at all; 8708.29 and 8708.99 are catch-alls dominated by metal and plastic. No coefficient there would be anything but invention.

### Hide-equivalent square metres

One hide yields roughly 4.2 m² (40–50 sq ft) of usable finished leather. Putting every channel in m² makes automotive, furniture, footwear and leathergoods commensurable, and lets sector demand be reconciled against the pool that must supply it.

The automotive coefficients cross-check from two directions: reported global automotive interior leather of ~670 million m² against ~95M vehicles built annually gives ~7 m² per vehicle across *all* vehicles; at ~25% penetration that implies ~28 m² per leather-equipped vehicle, i.e. ~6.7 hides — matching the trade figure of ~7 hides for a full interior. Two independent routes agreeing is the only reason these are usable.

`allocate_sectors` computes bottom-up demand from physical drivers, then reconciles against the pool. **Coverage is a diagnostic, not a result:** above 1.0 the drivers imply more leather than the country holds, meaning cut-and-sew on imported components or an inflated coefficient. Below 1.0 the residual is reported as `unallocated` rather than smeared across named sectors.

### The finding: automotive is an outlier, but not for the reason you'd expect

Automotive origin mix is unremarkable — it draws on the same pools as everything else. What separates it is `P_genuine`, set at **0.30** rather than the ~0.40 a reported ~60% synthetic *revenue* share suggests. Synthetic costs less per m², so 60% of revenue implies well over 60% of *area*, and area is the operative unit. Partial-leather interiors (leather on wearing surfaces, vinyl on bolsters, backs and sides) push it lower still.

This engages the ruling directly. The model reports:

```
P_najis_risk = P(genuine leather) x P(not zabiha)
```

Both terms are required. Where `P_genuine` is low the ruling short-circuits before origin is ever reached — if one is not certain the leather is genuine, it is treated as pure with **no obligation to investigate**. For car interiors specifically, the genuineness question resolves most cases before the trade model becomes relevant at all. That is an empirical fact about the market, not a convenient dodge.

### Weakest link

`route_seats` converts trade value to units through a single global `unit_value` before applying a per-seat coefficient. A seat price index by reporter would be a real improvement.

## The label-to-pool bridge

There are **three** countries in this problem, not two:

1. **Slaughter country** — the only fiqh-relevant one
2. **Tanning country** — where the finished-leather pool lives (what the model computes)
3. **Assembly country** — what the label says

`enduse.py` bridged 3 → 2 by assuming an article made in c draws on c's pool. That holds further than it looks, because c's pool already contains whatever finished leather c imported under HS 4107 — a shoe made in Vietnam from Italian leather is covered. It breaks in three places, and only one is fully fixable.

### Fix A — pre-cut components (solved)

Uppers cut in one country and stitched in another trade under **HS 6406**, which the earlier modules never touched. A shoe labelled Vietnam built from Chinese-cut uppers inherits **China's** origin mix. `component_adjusted_pools` blends the assembler's own pool with its cutters' pools by component share:

```
p_effective[a] = (1 - k_a) * p_pool[a] + k_a * sum_s w[a,s] * p_pool[s]
```

This is not a rounding error. At realistic component volumes the correction moves major footwear assemblers by **5–12 percentage points**, and where the component share exceeds 50% the label describes stitching rather than leather sourcing.

**The asymmetry matters:** HS 6406 exists for footwear and has **no counterpart** for leathergoods or apparel — handbag panels and jacket parts move invisibly inside 4202 and 4203. So this correction is available for footwear only. For the others the same leakage exists and cannot be measured, so `widen_for_unmeasured` carries an explicit extra band (±15% leathergoods, ±12% apparel) rather than assuming zero.

### Fix B — rules of origin (bounded, not solved)

A label is a legal determination about substantial transformation, not a physical fact. Modelled as a label → assembly confusion matrix. The split of responsibility is deliberate:

- The leakage **rate** is a policy assumption the analyst supplies. There is no dataset for it, and shipping defaults would be shipping invented findings.
- Where the leakage **goes** is inferred from data — the label country's own import partners, since that is where displaced work actually lands.

The effect scales linearly with the assumed rate: ~1.3 points mean shift at 10% leakage, ~12 points at 90%. Modest at plausible rates, but not the null result a small sample first suggested.

### Fix C — tolling and inward processing (diagnosable only)

Goods sent abroad for processing and returned may sit under customs procedure codes that ordinary Comtrade pulls flatten. A country with large **two-way trade in the same stage** is a flow-through, not a consumer, and its pool is a conveyor belt rather than an input mix. `tolling_index` flags it. There is no correction — only a warning not to trust the row.

### What this means for reading a label

A label puts you three inferential hops from the slaughter event: label → assembly country → that country's pool → origin mix. Each hop loses information. That is another way of saying an item of unknown provenance sits at a base rate and not much better, which is exactly the epistemic situation the ruling is built for.

## Remaining limitations — not fixable in code

- **Ecological fallacy.** A country-level share is a *base rate* for an item of unknown provenance. Anything specific overrides it: a published tannery, a stated hide origin, a halal mark.
- **The priors dominate.** Comtrade precision is not the binding constraint; the zabiha and Ja'fari parameters are. The included values are defensible starting guesses, not measurements, and should be replaced with sourced estimates before any conclusion is drawn.
- **Cut-and-sew.** Consumer routing assumes an article made in country c draws on c's finished-leather pool. That fails where pre-cut components are imported.
- **Domestic production is invisible.** Trade data never sees goods made and sold in the same country; add that share back manually if it matters for the market in question.
- **HS 8708 remains unrecoverable.** Vehicle parts have no seat or upholstery subheading; excluded rather than guessed. Note this omits aftermarket re-trimming entirely.
- **Seat unit values are a single global figure.** See above.

## Structural findings that hold regardless of parameterisation

These fall out of the trade structure itself and are robust to the priors:

1. **China is the pivot.** It consumes roughly a quarter of global raw hide volume and takes close to half of all raw cattle hide imports. Any product with a Chinese tanning step inherits a heavily mixed origin pool.
2. **Almost no tanning country is self-sufficient.** Italy and Vietnam in particular are overwhelmingly import-fed, so their leather's status is inherited from Brazil, the US, India, and Australia rather than determined locally.
3. **The two pathways diverge sharply.** `P_islamic_country` is low almost everywhere outside Muslim-majority producers, because Muslim-majority countries are net *importers* of hides. But `P_zabiha` can be materially higher, carried by halal-certified slaughter in Australia, Brazil, and New Zealand. **The "Islamic country" pathway is the weaker of the two — the zabiha pathway is where the probability mass actually is.** Anyone reasoning informally about this will tend to get it backwards.

## Running it

```bash
pip install comtradeapicall pandas numpy
python leather_origin_model.py     # stylised demo across bovine + ovine streams
python enduse.py                   # automotive + furniture routing
python label_bridge.py             # label -> pool corrections
python robustness.py               # which findings survive randomisation
python test_fixes.py               # 22 checks across all modules
```

To run for real: replace `demo_inputs()` with `fetch_comtrade()` + `build_flow_matrix()` per stage, supply the FAOSTAT endowment series, and replace `DEFAULT_PRIORS`.
