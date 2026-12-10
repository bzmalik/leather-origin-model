"""
robustness.py -- which results are findings and which are artifacts?

The bilateral trade matrices in the demo are synthetic. That means country
rankings and market-level numbers are NOT results. This script re-runs the
whole pipeline across many random draws of the trade network and reports which
conclusions survive the randomisation and which move with it.

A conclusion that holds across every seed is a property of the model's
structure and of the parameters, both of which are real. A conclusion that
moves with the seed is a property of the fake data and must not be reported.
"""
import warnings
import numpy as np
import pandas as pd
import leather_origin_model as L
import enduse as E

warnings.simplefilter("ignore")
SEEDS = range(1, 41)


def run(seed, chain_entry=True):
    C, dom, flows, splits = L.demo_inputs("bovine", seed=seed)
    End = L.build_endowment(dom, C, splits=splits, transit=L.DEFAULT_TRANSIT,
                            apply_chain_entry=chain_entry)
    return L.LeatherOriginModel(C, End, flows).run()


rows, self_share, islamic, zab = [], [], [], []
for s in SEEDS:
    r = run(s)
    pool = r.pool_mass["finished"]
    w = pool / pool.sum()
    rows.append({
        "global_P_zabiha": float((r.p_zabiha.fillna(0) * w).sum()),
        "global_P_islamic": float((r.p_islamic_country.fillna(0) * w).sum()),
        "china_self": float(r.origin_shares["finished"].loc["China", "China"]),
        "italy_self": float(r.origin_shares["finished"].loc["Italy", "Italy"]),
        "india_cattle_in_global": float(
            (r.origin_shares["finished"]["India (cattle)"].fillna(0) * w).sum()),
        "brazil_in_italy": float(
            r.origin_shares["finished"].loc["Italy", "Brazil"]),
    })
    self_share.append(pd.Series(np.diag(
        r.origin_shares["finished"].reindex(columns=r.countries).fillna(0).values),
        index=r.countries))
    islamic.append(r.p_islamic_country)
    zab.append(r.p_zabiha)

D = pd.DataFrame(rows)
Z, I = pd.DataFrame(zab), pd.DataFrame(islamic)

print("=" * 84)
print("STABILITY ACROSS 40 RANDOM TRADE NETWORKS")
print("=" * 84)
print(D.describe().loc[["mean", "std", "min", "max"]].round(3).to_string())

print("\n" + "=" * 84)
print("CLAIM-BY-CLAIM VERDICT")
print("=" * 84)


def verdict(name, ok, detail):
    print(f"{'HOLDS ' if ok else 'FAILS '} | {name}\n         {detail}")


# 1. zabiha pathway beats the Islamic-country pathway
ratio = D["global_P_zabiha"] / D["global_P_islamic"].replace(0, np.nan)
verdict("Zabiha pathway dominates the Islamic-country pathway",
        bool((D["global_P_zabiha"] > D["global_P_islamic"]).all()),
        f"true in {int((D['global_P_zabiha'] > D['global_P_islamic']).sum())}/40 draws; "
        f"ratio {ratio.min():.1f}x-{ratio.max():.1f}x")

# 2. no major tanning country is origin-self-sufficient
S = pd.DataFrame(self_share)
big = ["Italy", "Viet Nam", "Thailand", "Spain"]
verdict("Major import-fed tanners are not origin-self-sufficient",
        bool((S[big].max().max() < 0.35)),
        f"max self-origin share across {big}: {S[big].max().max():.0%}")

# 3. China is the most self-supplied large pool
verdict("China is the most self-supplied large producer",
        bool((D["china_self"] > D["italy_self"]).all()),
        f"China self-origin {D['china_self'].mean():.0%} vs Italy {D['italy_self'].mean():.0%}")

# 4. Muslim-majority origins are a small share of global supply
verdict("Islamic-country origin is a minor global contributor",
        bool((D["global_P_islamic"] < 0.15).all()),
        f"global P_islamic_country stays in "
        f"{D['global_P_islamic'].min():.0%}-{D['global_P_islamic'].max():.0%}")

# 5. does the country RANKING survive? (it should not)
ranks = Z.rank(axis=1, ascending=False)
unstable = (ranks.max() - ranks.min()).sort_values(ascending=False)
verdict("Country ranking by P_zabiha is a real result",
        bool((unstable.max() <= 2)),
        f"rank swings up to {int(unstable.max())} places across seeds "
        f"(worst: {unstable.index[0]}) -- ranking is an ARTIFACT, do not report")

# 6. chain entry bias direction
pairs = [(run(s, True), run(s, False)) for s in list(SEEDS)[:15]]
diffs = []
for a, b in pairs:
    wa = a.pool_mass["finished"] / a.pool_mass["finished"].sum()
    wb = b.pool_mass["finished"] / b.pool_mass["finished"].sum()
    diffs.append(float((b.p_zabiha.fillna(0) * wb).sum()
                       - (a.p_zabiha.fillna(0) * wa).sum()))
d = pd.Series(diffs)
verdict("Ignoring hide-waste recovery overstates P_zabiha",
        bool((d > 0).all()),
        f"uncorrected run higher in {int((d > 0).sum())}/15 draws, "
        f"by {d.min() * 100:.1f}-{d.max() * 100:.1f} points")

# 7. genuineness dominates origin for automotive
co = E.DEFAULT_COEFFICIENTS["automotive"]
p_gen, p_zab = co.genuine_share, D["global_P_zabiha"].mean()
verdict("For automotive, genuineness matters more than origin",
        p_gen < (1 - p_zab),
        f"P(genuine)={p_gen:.0%} vs P(not zabiha)={1 - p_zab:.0%}; "
        f"the smaller term binds, so genuineness is the operative filter")

print("\n" + "=" * 84)
print("PARAMETER SENSITIVITY -- what actually moves the answer")
print("=" * 84)
base = run(7)
w = base.pool_mass["finished"] / base.pool_mass["finished"].sum()
fin = base.origin_shares["finished"].fillna(0)


def global_p(priors):
    h = pd.Series({o: priors.get(o, L.FALLBACK_PRIOR).effective for o in base.origins})
    return float((fin.mul(h, axis=1).sum(axis=1) * w).sum())


b = global_p(L.DEFAULT_PRIORS)
tests = {
    "baseline": L.DEFAULT_PRIORS,
    "Brazil halal share 0.50 -> 0.25": {**L.DEFAULT_PRIORS, "Brazil":
        L.ZabihaPrior(0.25, 0.65, 0.02, False)},
    "Brazil halal share 0.50 -> 0.75": {**L.DEFAULT_PRIORS, "Brazil":
        L.ZabihaPrior(0.75, 0.65, 0.02, False)},
    "Australia jafari 0.70 -> 0.35": {**L.DEFAULT_PRIORS, "Australia":
        L.ZabihaPrior(0.85, 0.35, 0.01, False)},
    "India cattle fallen 0.70 -> 0.30": {**L.DEFAULT_PRIORS, "India (cattle)":
        L.ZabihaPrior(0.10, 0.80, 0.30, False)},
    "USA halal share 0.08 -> 0.20": {**L.DEFAULT_PRIORS, "USA":
        L.ZabihaPrior(0.20, 0.60, 0.03, False)},
}
for name, pr in tests.items():
    v = global_p(pr)
    print(f"  {name:<36s} {v:6.1%}   ({v - b:+.1%})")
print("\nThe Brazil and Australia parameters move the global answer more than")
print("any trade-data refinement would. They are where the work belongs.")
