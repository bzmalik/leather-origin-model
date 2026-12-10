"""
enduse.py -- automotive and furniture leather routing
=====================================================

Fills the gap left open in v2, where HS 8708 and 9401 were excluded because
"leather content is unrecoverable from the trade line."

That was half right and half wrong, and the wrong half is worth stating
plainly. The HIDES in a car seat were never missing from the model: the seat
trimmer bought finished leather under HS 4107, so those hides are already
inside the trimming country's finished-leather pool with a full origin vector.
What was missing was only the ROUTING -- the step that says which consumer
ends up sitting on them.

Three things make the routing tractable:

1. HS 9401 separates at six digits, which v2 never checked.
       940120  seats of a kind used for motor vehicles
       940161  other seats, wooden frame, UPHOLSTERED
       940171  other seats, metal frame, UPHOLSTERED
       940110  aircraft seats
   Upholstered vs. not is a genuine signal, and vehicle seats are their own
   line. Only the leather-vs-fabric split needs a coefficient.

2. Most automotive leather never crosses a border as leather or as a seat. Car
   seats are bulky, low-density and built just-in-time, so seat plants sit
   beside assembly plants; the leather then travels inside the finished
   vehicle under HS 8703/8704/8702. So the right channel for automotive is
   VEHICLE trade in units, not parts trade. Trim country ~ assembly country is
   a much safer assumption here than the analogous one in apparel.

3. Everything can be put in one unit -- hide-equivalent square metres -- which
   makes automotive, furniture, footwear and leathergoods commensurable and
   lets sector demand be reconciled against the finished pool that has to
   supply it.

A fiqh point that turns out to dominate the automotive answer specifically:
most "leather" car interiors are partial (leather on wearing surfaces, vinyl
on bolsters, backs and sides) and a majority of the market is now wholly
synthetic. Sistani's ruling is that where one is NOT CERTAIN the leather is
genuine, it is treated as pure and no investigation is required. So for car
interiors the genuineness uncertainty does more work than the origin mix does.
`P_genuine` is carried explicitly rather than assumed away, because here it is
an empirical fact about the market and not a convenient dodge.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# HS CODES FOR THE EMBEDDED CHANNELS
# --------------------------------------------------------------------------

ENDUSE_HS = {
    "vehicle_seats":      ["940120"],
    "furniture_seats":    ["940161", "940171"],   # upholstered only
    "furniture_nonuphol": ["940169", "940179"],   # control group, no leather
    "aircraft_seats":     ["940110"],
    "vehicles":           ["8703", "8704", "8702"],
    "footwear":           ["6403"],
    "leathergoods":       ["4202"],
    "apparel":            ["4203"],
}
# HS 8708 (vehicle parts) stays excluded. Unlike 9401 it has no upholstery or
# seat subheading at all -- 8708.29 and 8708.99 are catch-alls dominated by
# metal and plastic. There is no coefficient that would be anything but a
# guess, so it is left out rather than estimated.

HIDE_M2 = 4.2   # one bovine hide ~ 40-50 sq ft of usable finished leather


@dataclass
class SectorCoefficient:
    """Physical conversion for one end-use sector.

    m2_per_unit    : hide-equivalent m2 per leather-bearing unit
    penetration    : share of units that carry ANY leather
    genuine_share  : of those, the share that is genuine rather than synthetic
                     or coated-split. Carried separately because Sistani's
                     ruling turns on certainty of genuineness, not on origin.
    note           : basis for the numbers
    """
    m2_per_unit: float
    penetration: float
    genuine_share: float
    note: str = ""

    @property
    def m2_per_unit_effective(self) -> float:
        return self.m2_per_unit * self.penetration * self.genuine_share


# Cross-checked against the reported ~670 million m2 of automotive interior
# leather worldwide: at roughly 95M vehicles built a year that is ~7 m2 per
# vehicle averaged over ALL vehicles, which at ~25% penetration implies ~28 m2
# per leather-equipped vehicle, i.e. ~6.7 hides -- consistent with the trade
# figure of ~7 hides for a full interior. Two independent routes agreeing is
# the only reason these are worth using at all.
DEFAULT_COEFFICIENTS: Dict[str, SectorCoefficient] = {
    "automotive": SectorCoefficient(
        28.0, 0.25, 0.30,
        "~7 hides per full interior. Genuine share is 0.30, not the ~0.40 that "
        "a reported ~60% synthetic REVENUE share would suggest: synthetic costs "
        "less per m2, so 60% of revenue implies well over 60% of AREA, and area "
        "is the unit that matters here. Falling further as OEMs drop leather."),
    "furniture": SectorCoefficient(
        16.0, 0.30, 0.45,
        "3-4 hides per leather sofa; bonded/split heavily used at low price points"),
    "footwear": SectorCoefficient(
        0.18, 0.45, 0.55,
        "per pair, uppers only; synthetic dominant in athletic"),
    "leathergoods": SectorCoefficient(
        0.35, 0.60, 0.50,
        "bags, wallets, belts; heavy coated-split and PU use"),
    "apparel": SectorCoefficient(
        1.60, 0.90, 0.80,
        "jackets; if it is sold as leather apparel it usually is"),
}


# --------------------------------------------------------------------------
# DEMAND-SIDE SECTOR ALLOCATION
# --------------------------------------------------------------------------

def allocate_sectors(pool_m2: pd.Series,
                     drivers: pd.DataFrame,
                     coefficients: Optional[Dict[str, SectorCoefficient]] = None,
                     ) -> pd.DataFrame:
    """Split each country's finished-leather pool across end-use sectors.

    pool_m2 : finished-leather pool by country, in hide-equivalent m2
    drivers : country x sector physical output (vehicles assembled, upholstered
              seats made, pairs of footwear, etc.)

    Bottom-up demand is computed from physical drivers, then reconciled
    against the pool that actually has to supply it. Two failure directions,
    both reported rather than hidden:

      coverage > 1  the drivers imply more leather than the country's pool
                    holds -- coefficients too high, or the country imports
                    finished components rather than leather
      coverage < 1  a genuine residual, reported as 'unallocated' instead of
                    being smeared across the named sectors

    Returns country x sector m2, plus 'unallocated' and 'coverage'.
    """
    co = coefficients or DEFAULT_COEFFICIENTS
    sectors = [s for s in co if s in drivers.columns]
    if not sectors:
        raise ValueError(f"No driver columns match sectors {list(co)}")

    demand = pd.DataFrame(
        {s: drivers[s].fillna(0.0) * co[s].m2_per_unit_effective for s in sectors},
        index=drivers.index)

    pool = pool_m2.reindex(demand.index).fillna(0.0)
    total = demand.sum(axis=1)
    coverage = pd.Series(np.where(pool > 0, total / pool.replace(0, np.nan), np.nan),
                         index=demand.index)

    over = coverage > 1.0
    if over.any():
        scale = pd.Series(1.0, index=demand.index)
        scale[over] = 1.0 / coverage[over]
        demand = demand.mul(scale, axis=0)
        warnings.warn(
            f"Sector demand exceeded the finished pool for "
            f"{list(demand.index[over])}; scaled to fit. Usually means the "
            f"country imports finished components (cut-and-sew) rather than "
            f"leather, or a coefficient is too high.")

    out = demand.copy()
    out["unallocated"] = (pool - demand.sum(axis=1)).clip(lower=0.0)
    out["coverage"] = coverage
    return out


# --------------------------------------------------------------------------
# ROUTING CHANNELS
# --------------------------------------------------------------------------

def _weighted_exposure(W: pd.DataFrame, p: pd.Series, label: str) -> pd.DataFrame:
    """Shared core: renormalise weights over makers that have a valid pool,
    then take the weighted mean of their P_zabiha."""
    p = p.reindex(W.columns)
    W = W.loc[:, p.notna()]
    p = p.dropna()
    tot = W.sum(axis=1)
    Wn = W.div(tot.replace(0, np.nan), axis=0).fillna(0.0)
    return pd.DataFrame({
        f"{label}_m2": tot,
        f"{label}_P_zabiha": Wn.mul(p, axis=1).sum(axis=1).where(tot > 0),
        f"{label}_top_source": Wn.apply(
            lambda r: r.idxmax() if r.sum() > 0 else pd.NA, axis=1),
    })


def route_embedded_vehicles(vehicle_trade_units: pd.DataFrame,
                            p_zabiha_by_assembler: pd.Series,
                            coefficient: Optional[SectorCoefficient] = None,
                            ) -> pd.DataFrame:
    """Route leather that travels inside finished vehicles (HS 8703/8704/8702).

    vehicle_trade_units : market x assembler, UNITS (not value -- a Bentley
                          and a hatchback differ 100x in price and ~2x in
                          hide content, so value would badly distort this).

    Weighting by hide-equivalent rather than by unit count is what makes this
    correct: a market importing a few leather-heavy SUVs takes on more exposure
    than one importing many cloth-trimmed compacts.
    """
    co = coefficient or DEFAULT_COEFFICIENTS["automotive"]
    W = vehicle_trade_units.fillna(0.0) * co.m2_per_unit_effective
    return _weighted_exposure(W, p_zabiha_by_assembler, "auto")


def route_seats(seat_trade_value: pd.DataFrame,
                p_zabiha_by_maker: pd.Series,
                kind: str = "furniture",
                unit_value: float = 220.0,
                coefficient: Optional[SectorCoefficient] = None,
                ) -> pd.DataFrame:
    """Route seats traded in their own right: HS 940120 (vehicle seats) or
    940161/940171 (upholstered furniture seats).

    Seat trade is reported in value and, patchily, in units. Value is converted
    to units through `unit_value` before applying the physical coefficient,
    because the coefficient is per seat and not per dollar. That conversion is
    the weakest link in this function -- a seat price index by reporter would
    be a real improvement over one global figure.
    """
    key = "automotive" if kind == "vehicle" else "furniture"
    co = coefficient or DEFAULT_COEFFICIENTS[key]
    units = seat_trade_value.fillna(0.0) / max(unit_value, 1e-9)
    W = units * co.m2_per_unit_effective
    return _weighted_exposure(W, p_zabiha_by_maker, kind)


def route_goods(goods_trade_value: pd.DataFrame,
                p_zabiha_by_maker: pd.Series,
                sector: str,
                unit_value: float,
                coefficient: Optional[SectorCoefficient] = None,
                ) -> pd.DataFrame:
    """Footwear (6403), leathergoods (4202), apparel (4203) on the same
    hide-equivalent basis as the embedded channels, so all four can be
    combined without one silently dominating on units alone."""
    co = coefficient or DEFAULT_COEFFICIENTS[sector]
    units = goods_trade_value.fillna(0.0) / max(unit_value, 1e-9)
    return _weighted_exposure(units * co.m2_per_unit_effective,
                              p_zabiha_by_maker, sector)


# --------------------------------------------------------------------------
# COMBINE
# --------------------------------------------------------------------------

def combined_exposure(channels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge channel results into one hide-equivalent-weighted view per market.

    Also reports the quantity that actually matters for the ruling:

        P_najis_risk = P(genuine leather) x P(not zabiha)

    A high P_najis_risk needs BOTH a genuinely leather article AND an origin
    mix without meaningful zabiha probability. Where P_genuine is low, the
    ruling short-circuits before origin is ever reached -- if one is not
    certain the leather is genuine, it is treated as pure with no obligation
    to investigate.
    """
    frames, mass, num, gen_num = [], None, None, None

    for name, df in channels.items():
        m2 = df[f"{name}_m2"].fillna(0.0)
        p = df[f"{name}_P_zabiha"]
        sector_key = {"auto": "automotive", "vehicle": "automotive"}.get(name, name)
        g = DEFAULT_COEFFICIENTS.get(sector_key, DEFAULT_COEFFICIENTS["leathergoods"]).genuine_share

        contrib = m2.where(p.notna(), 0.0)
        mass = contrib if mass is None else mass.add(contrib, fill_value=0.0)
        num = (contrib * p.fillna(0.0)) if num is None else \
            num.add(contrib * p.fillna(0.0), fill_value=0.0)
        gen_num = (contrib * g) if gen_num is None else \
            gen_num.add(contrib * g, fill_value=0.0)
        frames.append(df)

    out = pd.concat(frames, axis=1)
    out["total_m2"] = mass
    out["P_zabiha_all"] = (num / mass.replace(0, np.nan))
    out["P_genuine_all"] = (gen_num / mass.replace(0, np.nan))
    out["P_najis_risk"] = out["P_genuine_all"] * (1.0 - out["P_zabiha_all"])
    shares = pd.DataFrame({n: channels[n][f"{n}_m2"].fillna(0.0) / mass.replace(0, np.nan)
                           for n in channels})
    out["dominant_channel"] = shares.apply(
        lambda r: r.idxmax() if r.notna().any() and r.sum() > 0 else pd.NA, axis=1)
    return out


# --------------------------------------------------------------------------
# DEMO
# --------------------------------------------------------------------------

def demo():
    import leather_origin_model as L

    C, dom, flows, splits = L.demo_inputs("bovine")
    E = L.build_endowment(dom, C, splits=splits, transit=L.DEFAULT_TRANSIT)
    model = L.LeatherOriginModel(C, E, flows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = model.run()

    # Finished pool converted from kg to hide-equivalent m2.
    # ~22 kg per salted hide surviving to ~4.2 m2 of finished leather.
    pool_m2 = base.pool_mass["finished"] / 22.0 * HIDE_M2
    p = base.p_zabiha

    makers = [c for c in C if base.pool_mass["finished"][c] > L.NEGLIGIBLE_POOL_KG]
    rng = np.random.default_rng(5)

    drivers = pd.DataFrame({
        "automotive": pd.Series({"China": 27e6, "USA": 10e6, "India": 5e6,
                                 "Korea, Rep.": 3.5e6, "Mexico": 3.5e6,
                                 "Brazil": 2.3e6, "Spain": 2.2e6,
                                 "Thailand": 1.8e6, "Turkiye": 1.4e6,
                                 "Italy": 0.8e6, "Russia": 0.6e6,
                                 "Viet Nam": 0.3e6, "Indonesia": 1.4e6}),
        "furniture": pd.Series({"China": 120e6, "Viet Nam": 30e6, "Italy": 14e6,
                                "India": 12e6, "Mexico": 8e6, "USA": 20e6,
                                "Turkiye": 6e6, "Indonesia": 5e6}),
        "footwear": pd.Series({"China": 8.5e9, "India": 2.6e9, "Viet Nam": 1.4e9,
                               "Indonesia": 1.2e9, "Turkiye": 0.5e9,
                               "Brazil": 0.9e9, "Italy": 0.18e9,
                               "Thailand": 0.25e9, "Mexico": 0.25e9}),
        "leathergoods": pd.Series({"China": 3.0e9, "India": 0.4e9,
                                   "Viet Nam": 0.5e9, "Italy": 0.12e9,
                                   "Turkiye": 0.1e9, "Bangladesh": 0.15e9}),
    }).reindex(makers).fillna(0.0)

    print("=" * 92)
    print("SECTOR ALLOCATION OF THE FINISHED POOL (million hide-equivalent m2)")
    print("=" * 92)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alloc = allocate_sectors(pool_m2, drivers)
    show = (alloc.drop(columns=["coverage"]) / 1e6).round(1)
    show["coverage"] = alloc["coverage"].round(2)
    print(show.sort_values("automotive", ascending=False).head(12).to_string())
    print("\ncoverage > 1 means the drivers imply more leather than the pool holds:")
    print("the country is doing cut-and-sew on imported components, or a")
    print("coefficient is too high. It is a diagnostic, not a result.")

    markets = ["USA", "Germany", "UK", "France", "Japan", "Saudi Arabia"]

    def synth(cols, scale, boost=None):
        W = pd.DataFrame(rng.lognormal(0, 1.0, (len(markets), len(cols))),
                         index=markets, columns=cols) * scale
        for k, v in (boost or {}).items():
            if k in W.columns:
                W[k] *= v
        return W

    ch = {
        "auto": route_embedded_vehicles(
            synth(makers, 2e5, {"China": 6, "Korea, Rep.": 4, "Mexico": 4,
                                "Spain": 3, "Thailand": 2}), p),
        "furniture": route_seats(
            synth(makers, 4e7, {"China": 9, "Viet Nam": 5, "Italy": 3}), p,
            kind="furniture", unit_value=220.0),
        "footwear": route_goods(
            synth(makers, 3e8, {"China": 8, "Viet Nam": 6, "Indonesia": 3}), p,
            "footwear", unit_value=14.0),
        "leathergoods": route_goods(
            synth(makers, 1.2e8, {"China": 7, "Italy": 4, "India": 2}), p,
            "leathergoods", unit_value=28.0),
    }

    comb = combined_exposure(ch)
    print("\n" + "=" * 92)
    print("CONSUMER MARKET EXPOSURE, ALL FOUR CHANNELS, HIDE-EQUIVALENT WEIGHTED")
    print("=" * 92)
    view = pd.DataFrame({
        "total_Mm2": (comb["total_m2"] / 1e6).round(1),
        "dominant": comb["dominant_channel"],
        "P_zabiha": comb["P_zabiha_all"].map(lambda v: f"{v:.0%}"),
        "P_genuine": comb["P_genuine_all"].map(lambda v: f"{v:.0%}"),
        "P_najis_risk": comb["P_najis_risk"].map(lambda v: f"{v:.0%}"),
    })
    print(view.to_string())
    print("\nMarket-to-market variation above is NOISE -- the demo's bilateral")
    print("trade weights are synthetic. Only the channel structure and the gap")
    print("between P_zabiha and P_najis_risk are meaningful here.")

    print("\n" + "=" * 92)
    print("BY CHANNEL -- automotive is the outlier, and not because of origin")
    print("=" * 92)
    per = pd.DataFrame({
        n: ch[n][f"{n}_P_zabiha"].map(lambda v: "-" if pd.isna(v) else f"{v:.0%}")
        for n in ch})
    per["auto_P_genuine"] = f"{DEFAULT_COEFFICIENTS['automotive'].genuine_share:.0%}"
    print(per.to_string())
    print("\nAutomotive origin mix is unremarkable. What separates it is that a")
    print("minority of car interiors are genuine leather at all -- and where one")
    print("is not certain the leather is genuine, Sistani's ruling treats it as")
    print("pure with no obligation to investigate. The genuineness question")
    print("resolves most car interiors before origin is ever reached.")


if __name__ == "__main__":
    demo()
