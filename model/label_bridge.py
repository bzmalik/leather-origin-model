"""
label_bridge.py -- from the label back to the finished-leather pool
===================================================================

There are three countries in this problem, not two:

    1. SLAUGHTER country   the only fiqh-relevant one
    2. TANNING country     where the finished-leather pool lives (the model)
    3. ASSEMBLY country    what the label says

`enduse.py` bridged 3 -> 2 with a single assumption: an article made in c
draws on c's finished-leather pool. That is sound as far as it goes, because
c's pool already contains whatever finished leather c imported under HS 4107 --
a shoe made in Vietnam from Italian leather is covered, since that leather
entered Vietnam's pool on import.

It breaks in three places. This module fixes one properly, bounds the second,
and can only diagnose the third. Being explicit about which is which matters
more than the code.

FIX A -- PRE-CUT COMPONENTS (solvable)
    Uppers cut in one country and stitched in another trade under HS 6406
    ("parts of footwear, including uppers whether or not attached to soles
    other than outer soles"), which `enduse.py` never touched. A shoe labelled
    Vietnam assembled from Chinese-cut uppers draws on CHINA's pool, not
    Vietnam's. This is a real and large hole in footwear specifically, and
    HS 6406 measures it directly.

    NOTE the asymmetry: HS 6406 exists for footwear and has no counterpart for
    leathergoods or apparel. Leather handbag panels and jacket parts have no
    separate heading. So this correction is available for footwear ONLY, and
    for the other sectors the same leakage exists but is unmeasurable. It is
    added to stated uncertainty rather than silently assumed to be zero.

FIX B -- RULES OF ORIGIN (boundable, not solvable)
    A label is a legal determination about substantial transformation, not a
    physical fact about material. "Made in Italy" on leather goods is contested
    for exactly this reason. Modelled as a label -> assembly confusion matrix.
    The leakage RATE is a policy assumption the analyst must supply; where the
    leakage GOES is inferred from data (the label country's own import
    partners), which is the part worth automating.

FIX C -- TOLLING / INWARD PROCESSING (diagnosable only)
    Goods sent abroad for processing and returned may sit under customs
    procedure codes that ordinary Comtrade pulls flatten. A country doing large
    two-way trade in the same stage is a flow-through, not a consumer, and its
    "pool" is not a stock anyone's leather sits in. `tolling_index` flags it.
    There is no correction, only a warning not to trust the row.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

# The only component heading that exists for a leather sector.
COMPONENT_HS: Dict[str, list] = {
    "footwear": ["6406"],      # 640610 = uppers and parts thereof
    "leathergoods": [],        # no heading -- panels trade inside 4202
    "apparel": [],             # no heading -- parts trade inside 4203
    "automotive": [],          # cut hide travels as 4107, already in the pool
    "furniture": [],
}

# Hide-equivalent m2 per unit of component, footwear uppers.
# An upper is most of the leather in a shoe, so this sits close to the
# finished-pair coefficient rather than below it.
UPPER_M2 = 0.16
UPPER_UNIT_VALUE = 6.0     # USD per upper set, for value -> unit conversion


# --------------------------------------------------------------------------
# FIX A: COMPONENT-ADJUSTED POOLS
# --------------------------------------------------------------------------

def component_adjusted_pools(p_pool: pd.Series,
                             component_imports_value: pd.DataFrame,
                             domestic_leather_input_m2: pd.Series,
                             unit_value: float = UPPER_UNIT_VALUE,
                             m2_per_unit: float = UPPER_M2,
                             ) -> pd.DataFrame:
    """Blend an assembler's own pool with the pools its components came from.

    component_imports_value : assembler x source, HS 6406 trade value
    domestic_leather_input_m2 : hide-equivalent m2 the assembler draws from its
        OWN finished pool for this sector (from allocate_sectors)

    p_effective[a] = (1 - k_a) * p_pool[a] + k_a * sum_s w[a,s] * p_pool[s]

    where k_a is the component share of a's total leather input for the sector.
    A country that imports most of its uppers inherits most of its origin mix
    from the cutter, not from its own tanneries -- which is the entire point.
    """
    comp_m2 = component_imports_value.fillna(0.0) / max(unit_value, 1e-9) * m2_per_unit

    p = p_pool.reindex(comp_m2.columns)
    valid = p.notna()
    comp_m2 = comp_m2.loc[:, valid]
    p_src = p[valid]

    comp_total = comp_m2.sum(axis=1)
    dom = domestic_leather_input_m2.reindex(comp_m2.index).fillna(0.0)
    denom = (comp_total + dom).replace(0, np.nan)
    kappa = (comp_total / denom).fillna(0.0)

    w = comp_m2.div(comp_total.replace(0, np.nan), axis=0).fillna(0.0)
    p_from_components = w.mul(p_src, axis=1).sum(axis=1)

    own = p_pool.reindex(comp_m2.index)
    # Where the assembler has no pool of its own, components are all there is.
    p_eff = np.where(own.notna(),
                     (1 - kappa) * own.fillna(0.0) + kappa * p_from_components,
                     p_from_components)
    p_eff = pd.Series(p_eff, index=comp_m2.index)
    p_eff = p_eff.where(own.notna() | (kappa > 0))

    heavy = kappa[kappa > 0.5]
    if len(heavy):
        warnings.warn(
            f"Component share above 50% for {list(heavy.index)}: these labels "
            f"describe stitching, not leather sourcing. Their origin mix is "
            f"inherited from the cutter.")

    return pd.DataFrame({
        "p_effective": p_eff,
        "p_own_pool": own,
        "p_components": p_from_components.where(comp_total > 0),
        "component_share": kappa,
        "top_component_source": w.apply(
            lambda r: r.idxmax() if r.sum() > 0 else pd.NA, axis=1),
    })


# --------------------------------------------------------------------------
# FIX B: LABEL -> ASSEMBLY CONFUSION
# --------------------------------------------------------------------------

def build_label_confusion(countries: Sequence[str],
                          leakage: Dict[str, float],
                          import_partners: Optional[pd.DataFrame] = None,
                          ) -> pd.DataFrame:
    """Label x actual-assembly probability matrix, rows summing to 1.

    leakage : {label_country: share of items bearing that label whose leather
              work was actually done elsewhere}. This RATE is a policy
              assumption about rules of origin and must be supplied by the
              analyst -- there is no dataset for it, and inventing defaults
              would be inventing findings.

    import_partners : where the leaked share goes is NOT a guess. It is
              inferred from the label country's own import structure (its
              component or finished-leather sources), because that is where
              work displaced from the label country actually goes. Falling back
              to a uniform spread when partners are unknown is much weaker and
              is warned about.
    """
    C = list(countries)
    M = pd.DataFrame(np.eye(len(C)), index=C, columns=C)

    for lab, rate in leakage.items():
        if lab not in M.index or rate <= 0:
            continue
        rate = float(np.clip(rate, 0.0, 1.0))
        if import_partners is not None and lab in import_partners.index:
            w = import_partners.loc[lab].reindex(C).fillna(0.0).astype(float)
            w[lab] = 0.0
            if w.sum() <= 0:
                w = None
        else:
            w = None
        if w is None:
            warnings.warn(f"No import-partner data for '{lab}'; leaked share "
                          f"spread uniformly. This is the weakest branch here.")
            w = pd.Series(1.0, index=C)
            w[lab] = 0.0
        w = w / w.sum()
        M.loc[lab] = (1 - rate) * M.loc[lab] + rate * w
    return M


def apply_label_confusion(p_by_assembly: pd.Series,
                          confusion: pd.DataFrame) -> pd.Series:
    """Push assembly-level probabilities out to what a label implies."""
    p = p_by_assembly.reindex(confusion.columns)
    W = confusion.loc[:, p.notna()]
    W = W.div(W.sum(axis=1).replace(0, np.nan), axis=0)
    return W.mul(p.dropna(), axis=1).sum(axis=1).where(W.sum(axis=1) > 0)


# --------------------------------------------------------------------------
# FIX C: TOLLING DIAGNOSTIC
# --------------------------------------------------------------------------

def tolling_index(pool_mass: pd.Series,
                  stage_imports: pd.Series,
                  stage_exports: pd.Series,
                  threshold: float = 0.5) -> pd.DataFrame:
    """Flag countries that are processing flow-through, not consumption.

    Large two-way trade in the SAME stage is the signature of inward
    processing: material enters, is worked, and leaves. Such a country's
    "pool" is a throughput, not a stock that anyone's leather sits in, so its
    origin shares describe a conveyor belt rather than a domestic input mix.

    There is no correction for this -- customs procedure codes that would
    separate processing trade are flattened in ordinary Comtrade pulls. The
    only honest response is to mark the row untrustworthy.
    """
    two_way = pd.concat([stage_imports, stage_exports], axis=1).min(axis=1)
    idx = (two_way / pool_mass.replace(0, np.nan)).fillna(0.0)
    flagged = idx > threshold
    if flagged.any():
        warnings.warn(f"Tolling signature in {list(idx.index[flagged])}: "
                      f"two-way same-stage trade exceeds {threshold:.0%} of the "
                      f"pool. Treat their origin shares as throughput, not input mix.")
    return pd.DataFrame({"tolling_index": idx, "flagged": flagged})


# --------------------------------------------------------------------------
# UNMEASURABLE LEAKAGE -- widen, do not zero
# --------------------------------------------------------------------------

# Sectors with no component heading still have component trade; it is simply
# invisible. Rather than assume zero, carry an extra uncertainty band so
# downstream intervals do not read as tighter than the data supports.
UNMEASURED_COMPONENT_UNCERTAINTY = {
    "footwear": 0.00,       # measured via HS 6406
    "leathergoods": 0.15,   # panels move inside 4202, indistinguishable
    "apparel": 0.12,        # parts move inside 4203
    "automotive": 0.05,     # cut hide moves as 4107, mostly captured
    "furniture": 0.08,
}


def widen_for_unmeasured(p: pd.Series, sector: str) -> pd.DataFrame:
    """Return a band rather than a point where component trade is invisible.

    The leakage pulls an assembler's effective probability toward the global
    mix, so the band is asymmetric only if the assembler sits away from that
    mix. Symmetric here, which is the conservative choice.
    """
    u = UNMEASURED_COMPONENT_UNCERTAINTY.get(sector, 0.10)
    spread = u * p.abs()
    return pd.DataFrame({"p_lo": (p - spread).clip(lower=0.0),
                         "p": p,
                         "p_hi": (p + spread).clip(upper=1.0),
                         "unmeasured_leakage": u})


# --------------------------------------------------------------------------
# DEMO
# --------------------------------------------------------------------------

def demo():
    import leather_origin_model as L
    import enduse as E

    warnings.simplefilter("ignore")
    C, dom, flows, splits = L.demo_inputs("bovine")
    End = L.build_endowment(dom, C, splits=splits, transit=L.DEFAULT_TRANSIT)
    model = L.LeatherOriginModel(C, End, flows)
    base = model.run()
    p_pool = base.p_zabiha
    makers = [c for c in C if base.pool_mass["finished"][c] > L.NEGLIGIBLE_POOL_KG]
    rng = np.random.default_rng(3)

    # HS 6406 upper imports, assembler x cutter, USD (stylised but scaled to
    # the real order of magnitude -- Vietnam alone imports footwear components
    # in the billions, which is why this correction is not a rounding error).
    comp = pd.DataFrame(0.0, index=makers, columns=makers)
    for a, srcs in {"Viet Nam": {"China": 3000, "India": 120},
                    "Indonesia": {"China": 1100, "Viet Nam": 90},
                    "Bangladesh": {"China": 420, "India": 160},
                    "Mexico": {"China": 260},
                    "Italy": {"India": 90, "China": 70, "Turkiye": 110},
                    "Thailand": {"China": 300}}.items():
        if a in comp.index:
            for s, v in srcs.items():
                if s in comp.columns:
                    comp.loc[a, s] = v * 1e6 * rng.uniform(0.8, 1.2)

    # Domestic leather input to footwear, from the sector allocation rather
    # than a flat guess -- the denominator has to be the real one or the
    # component share is meaningless.
    pool_m2 = base.pool_mass["finished"] / 22.0 * E.HIDE_M2
    drivers = pd.DataFrame({"footwear": pd.Series(
        {"China": 8.5e9, "India": 2.6e9, "Viet Nam": 1.4e9, "Indonesia": 1.2e9,
         "Turkiye": 0.5e9, "Brazil": 0.9e9, "Italy": 0.18e9, "Thailand": 0.25e9,
         "Mexico": 0.25e9, "Bangladesh": 0.4e9})}).reindex(makers).fillna(0.0)
    dom_input = E.allocate_sectors(pool_m2, drivers)["footwear"]

    adj = component_adjusted_pools(p_pool, comp, dom_input)
    show = adj[adj["component_share"] > 0].copy()
    print("=" * 86)
    print("FIX A -- HS 6406 COMPONENT CORRECTION (footwear)")
    print("=" * 86)
    print(pd.DataFrame({
        "own_pool": show["p_own_pool"].map(lambda v: f"{v:.0%}"),
        "components": show["p_components"].map(
            lambda v: "-" if pd.isna(v) else f"{v:.0%}"),
        "comp_share": show["component_share"].map(lambda v: f"{v:.0%}"),
        "top_cutter": show["top_component_source"],
        "EFFECTIVE": show["p_effective"].map(lambda v: f"{v:.0%}"),
        "shift": (show["p_effective"] - show["p_own_pool"]).map(
            lambda v: f"{v:+.1%}"),
    }).sort_values("comp_share", ascending=False).to_string())

    print("\n" + "=" * 86)
    print("FIX B -- RULES-OF-ORIGIN LEAKAGE (rate is YOUR assumption)")
    print("=" * 86)
    partners = comp.copy()
    for c in makers:                       # finished-leather sources as fallback
        partners.loc[c] = partners.loc[c] + flows["finished"].loc[c].reindex(
            makers).fillna(0.0)
    leak = {"Italy": 0.25, "Spain": 0.15, "Turkiye": 0.10}
    Mx = build_label_confusion(makers, leak, partners)
    p_lab = apply_label_confusion(adj["p_effective"], Mx)
    cmp_ = pd.DataFrame({
        "assembly_basis": adj["p_effective"].map(
            lambda v: "-" if pd.isna(v) else f"{v:.0%}"),
        "label_basis": p_lab.map(lambda v: "-" if pd.isna(v) else f"{v:.0%}"),
        "leakage_assumed": pd.Series(leak).reindex(makers).map(
            lambda v: "" if pd.isna(v) else f"{v:.0%}"),
    }).loc[list(leak)]
    print(cmp_.to_string())

    print("\n" + "=" * 86)
    print("FIX C -- TOLLING DIAGNOSTIC (no correction available)")
    print("=" * 86)
    fin = flows["finished"]
    t = tolling_index(base.pool_mass["finished"],
                      fin.sum(axis=1), fin.sum(axis=0))
    t = t[t["tolling_index"] > 0.05].sort_values("tolling_index", ascending=False)
    print(t.assign(tolling_index=t["tolling_index"].round(2)).head(8).to_string())

    print("\n" + "=" * 86)
    print("UNMEASURED LEAKAGE -- sectors with no component heading")
    print("=" * 86)
    for sec in ["footwear", "leathergoods", "apparel"]:
        b = widen_for_unmeasured(adj["p_effective"].dropna().head(3), sec)
        u = b["unmeasured_leakage"].iloc[0]
        print(f"  {sec:<14s} extra band +/-{u:.0%}   "
              f"{'measured via HS 6406' if u == 0 else 'no component heading exists'}")


if __name__ == "__main__":
    demo()
