"""
leather_origin_model.py  (v2)
=============================

Traces the slaughter-origin composition of the hide pool inside each
leather-producing country, using UN Comtrade bilateral trade in HS Chapter 41
plus a domestic slaughter endowment (FAOSTAT / USDA-FAS).

Fiqh application (Sistani): leather from a non-Islamically-slaughtered animal
is najis; it is treated as tahir if the probability of zabiha origin is not so
weak that sensible people would disregard it (the office offers ~2% as an
example of a probability too weak to credit). This model produces the base
rate. It does not decide whether that base rate clears the shar'i threshold --
that is a question for a marja', not for code.

----------------------------------------------------------------------------
CHANGES IN v2 -- each fixes a specific defect flagged in v1
----------------------------------------------------------------------------
1. SPECIES STREAMS + SUB-ORIGINS.  v1 ran one aggregate "hide" pool, which
   made India's number meaningless (buffalo hide is largely zabiha; cowhide
   under state slaughter bans is largely fallen stock = mayta). HS cannot
   separate buffalo from cattle -- 4101 and 4104 both read "bovine (including
   buffalo)". So the split is done on the SUPPLY side instead: the endowment
   is a country x sub-origin matrix, and India's bovine row spreads across
   "India (buffalo)" and "India (cattle)" using FAOSTAT head counts. Trade
   stays country-level; proportional mixing carries the sub-origin mix through
   exports automatically. The model now runs once per species stream
   (bovine / ovine / other), which HS *does* separate.

2. MIRROR RECONCILIATION.  v1 used import declarations only. Now blends
   import and export legs by geometric mean, with a discrepancy diagnostic.

3. NET WEIGHT IMPUTATION.  v1 dropped records missing netWgt, silently
   deleting HS 4107 flows from reporters who file in m2 only. Now imputes
   from reporter- and commodity-specific median unit values.

4. FLOW BALANCING.  v1 clipped exports-exceeding-supply to zero, which
   destroyed mass and produced empty pools. Now runs an iterative column
   scaling to a fixed point, and reports how much mass it had to move.

5. TRANSIT COUNTRIES.  Entrepots (NL, BE, HK, SG) are given a zero endowment
   so the Leontief inverse passes their trade through to true origins rather
   than attributing it to them.

6. MULTI-YEAR AVERAGING.  Damps warehouse stock swings, which are large in
   hides (months of inventory) and violate an annual flow balance.

7. YIELD UNCERTAINTY.  The Monte Carlo now perturbs processing yields as well
   as the zabiha priors; yields set the domestic-vs-imported weighting.

8. CONSUMER MARKET MAPPING.  Adds the step that actually answers "what is in
   the leather I can buy here" -- routing HS 4202/4203/6403 imports back to
   the finished-leather pool of the manufacturing country.

9. INTERVAL REPORTING.  Point estimates are no longer printed on their own.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# HS CODE DEFINITIONS
# --------------------------------------------------------------------------

SPECIES_STREAMS: Dict[str, Dict[str, List[str]]] = {
    "bovine": {"raw": ["4101"], "semi": ["4104"], "finished": ["4107"]},
    "ovine":  {"raw": ["4102"], "semi": ["4105"], "finished": ["4112"]},
    "other":  {"raw": ["4103"], "semi": ["4106"], "finished": ["4113", "4114", "4115"]},
}

STAGE_ORDER = ["raw", "semi", "finished"]

# Downstream articles. Value-denominated, used only for consumer-market
# routing -- never in the mass balance (reported in pieces/pairs, large
# non-leather mass, no reliable hide-equivalent conversion).
DOWNSTREAM_HS = {
    "4202": "Trunks, cases, handbags, wallets",
    "4203": "Apparel and clothing accessories of leather",
    "6403": "Footwear with leather uppers",
}
# HS 9401 (seating) and 8708 (vehicle interiors) are deliberately omitted:
# leather content is unrecoverable from the trade line.

# Mass yield, stage k -> k+1. Wet-salted hide to wet blue loses hair, flesh and
# moisture; wet blue to finished loses the split and the shavings.
DEFAULT_YIELDS = {"raw->semi": 0.60, "semi->finished": 0.52}

# Below this finished-pool mass a country is not meaningfully a leather
# producer and no interval is reported for it.
NEGLIGIBLE_POOL_KG = 5e6

# Entrepots: given zero endowment so their exports resolve to true origins.
DEFAULT_TRANSIT = ["Netherlands", "Belgium", "China, Hong Kong SAR",
                   "Singapore", "United Arab Emirates", "Panama"]


# --------------------------------------------------------------------------
# PARAMETERS
# --------------------------------------------------------------------------

@dataclass
class ZabihaPrior:
    """Slaughter parameters for one SUB-ORIGIN (country, optionally x class).

    zabiha_share : share of that sub-origin's SLAUGHTER THROUGHPUT occurring in
                   plants running halal slaughter. Not the share of meat sold
                   as halal -- hides are an unsegregated byproduct, so a plant
                   running a halal line for export yields halal-origin hides
                   for that whole line wherever the meat ends up.
    jafari_factor: share of that halal slaughter plausibly meeting Ja'fari
                   conditions (Muslim slaughterer, tasmiya, qibla, four vessels
                   severed, animal alive at the cut). Discounts mechanical
                   slaughter and irreversible stunning.
    fallen_stock : share dying un-slaughtered (disease, on-farm death,
                   cow-slaughter-ban jurisdictions). Definitionally mayta.
    """
    zabiha_share: float
    jafari_factor: float
    fallen_stock: float = 0.0
    muslim_majority: bool = False
    note: str = ""
    confidence: str = "medium"

    @property
    def effective(self) -> float:
        return max(0.0, (1.0 - self.fallen_stock) * self.zabiha_share * self.jafari_factor)

    @property
    def cv(self) -> Tuple[float, float]:
        return CONFIDENCE_CV.get(self.confidence, CONFIDENCE_CV["medium"])


# Coefficients of variation used by the Monte Carlo, keyed by how well the
# parameter is actually known. v1 (and the first cut of v2) applied one global
# CV to every origin, which treated Australia's documented export-abattoir
# certification as no better established than a guess about Nigeria -- and
# produced 2%-96% intervals that carried no information.
CONFIDENCE_CV: Dict[str, Tuple[float, float]] = {   # (zabiha_cv, jafari_cv)
    "high":   (0.08, 0.12),   # documented certification regime or state monopoly
    "medium": (0.22, 0.25),   # credible trade reporting, no audited figure
    "low":    (0.45, 0.35),   # informal sector, contested, or inferred
}


# ILLUSTRATIVE priors -- defensible starting guesses, not measurements.
# These dominate the result; replace them before drawing any conclusion.
DEFAULT_PRIORS: Dict[str, ZabihaPrior] = {
    # --- Muslim-majority -----------------------------------------------------
    "Pakistan":     ZabihaPrior(0.98, 0.90, 0.02, True,  "Near-universal Muslim slaughter; informal sector uncertainty", confidence="medium"),
    "Bangladesh":   ZabihaPrior(0.98, 0.90, 0.02, True,  "Qurbani hides a large seasonal share of supply", confidence="medium"),
    "Turkiye":      ZabihaPrior(0.97, 0.88, 0.02, True,  "Regulated; stunning widespread but reversible", confidence="high"),
    "Indonesia":    ZabihaPrior(0.97, 0.88, 0.02, True,  "MUI-regulated", confidence="high"),
    "Egypt":        ZabihaPrior(0.96, 0.88, 0.03, True,  "", confidence="medium"),
    "Iran":         ZabihaPrior(0.99, 0.95, 0.02, True,  "Ja'fari-jurisdiction slaughter", confidence="high"),
    "Sudan":        ZabihaPrior(0.95, 0.85, 0.06, True,  "", confidence="low"),
    "Morocco":      ZabihaPrior(0.97, 0.88, 0.03, True,  "", confidence="medium"),
    "Saudi Arabia": ZabihaPrior(0.99, 0.93, 0.02, True,  "", confidence="high"),
    "Nigeria":      ZabihaPrior(0.60, 0.85, 0.05, False, "Split Muslim/Christian; hide trade concentrated in the north", confidence="low"),
    # --- Export-oriented, heavily halal-certified ---------------------------
    "Australia":    ZabihaPrior(0.85, 0.70, 0.01, False, "Effectively all export abattoirs halal-certified; Muslim slaughtermen, reversible stunning", confidence="high"),
    "New Zealand":  ZabihaPrior(0.85, 0.70, 0.01, False, "Similar export-halal structure to AU", confidence="high"),
    "Brazil":       ZabihaPrior(0.50, 0.65, 0.02, False, "World's largest halal meat exporter; many plants dual-certified", confidence="medium"),
    "Argentina":    ZabihaPrior(0.15, 0.65, 0.02, False, "Limited halal capacity, MENA-directed", confidence="medium"),
    "Uruguay":      ZabihaPrior(0.30, 0.65, 0.02, False, "", confidence="low"),
    "Paraguay":     ZabihaPrior(0.25, 0.65, 0.02, False, "", confidence="low"),
    "Ethiopia":     ZabihaPrior(0.45, 0.85, 0.05, False, "Large Muslim population; major skin exporter", confidence="low"),
    "South Africa": ZabihaPrior(0.45, 0.75, 0.03, False, "SANHA/NIHT certification widespread in commercial abattoirs", confidence="medium"),
    # --- India: SPECIES-BIMODAL, the whole reason sub-origins exist ----------
    "India (buffalo)": ZabihaPrior(0.80, 0.85, 0.03, False,
        "Buffalo slaughter legal nationwide; butchering trade heavily Muslim (Deonar, Aligarh, UP belt)", confidence="low"),
    "India (cattle)":  ZabihaPrior(0.10, 0.80, 0.70, False,
        "Cow slaughter banned in most states; hide supply dominated by fallen stock = mayta", confidence="low"),
    "India":           ZabihaPrior(0.55, 0.80, 0.25, False,
        "AGGREGATE FALLBACK -- do not use; split into buffalo/cattle sub-origins", confidence="low"),
    # --- Low halal-certification shares -------------------------------------
    "USA":          ZabihaPrior(0.08, 0.60, 0.03, False, "Small halal share of a very large kill", confidence="medium"),
    "Canada":       ZabihaPrior(0.10, 0.60, 0.02, False, "", confidence="medium"),
    "China":        ZabihaPrior(0.06, 0.75, 0.05, False, "Ningxia/Xinjiang/Gansu Hui slaughter; small share of national kill", confidence="low"),
    "Mexico":       ZabihaPrior(0.03, 0.60, 0.03, False, "", confidence="medium"),
    "Russia":       ZabihaPrior(0.10, 0.75, 0.04, False, "Domestic halal sector plus Tatarstan/N. Caucasus", confidence="low"),
    "France":       ZabihaPrior(0.35, 0.70, 0.02, False, "Large domestic halal market", confidence="medium"),
    "Germany":      ZabihaPrior(0.12, 0.70, 0.02, False, "", confidence="medium"),
    "Italy":        ZabihaPrior(0.05, 0.70, 0.02, False, "Tanning hub, small domestic kill", confidence="medium"),
    "Spain":        ZabihaPrior(0.12, 0.70, 0.02, False, "", confidence="medium"),
    "Poland":       ZabihaPrior(0.25, 0.70, 0.02, False, "Major EU halal/kosher export slaughter hub", confidence="medium"),
    "UK":           ZabihaPrior(0.25, 0.70, 0.02, False, "", confidence="medium"),
    "Japan":        ZabihaPrior(0.01, 0.60, 0.02, False, "", confidence="high"),
    "Korea, Rep.":  ZabihaPrior(0.01, 0.60, 0.02, False, "", confidence="high"),
    "Thailand":     ZabihaPrior(0.15, 0.75, 0.03, False, "Southern halal industry", confidence="low"),
    "Viet Nam":     ZabihaPrior(0.03, 0.60, 0.03, False, "", confidence="medium"),
    # Transit countries: never an origin (zero endowment), listed for safety.
    "Netherlands":  ZabihaPrior(0.20, 0.70, 0.02, False, "TRANSIT -- endowment forced to zero", confidence="medium"),
    "Belgium":      ZabihaPrior(0.20, 0.70, 0.02, False, "TRANSIT", confidence="medium"),
}

FALLBACK_PRIOR = ZabihaPrior(0.05, 0.65, 0.03, False, "Unlisted -- REPLACE")


# --------------------------------------------------------------------------
# CHAIN ENTRY RATE -- share of hides produced that reach a tannery at all
# --------------------------------------------------------------------------
# Roughly 40% of the world's cattle hides never become leather; they are
# landfilled or incinerated. Industry reporting puts US recovery near 85%,
# India near 70%, Ethiopia lower still, against a global average around 60%.
#
# This is NOT a harmless scaling factor. Recovery is systematically higher in
# North America, western Europe, Australia/NZ, China, Argentina and Brazil
# than in much of Africa and South Asia. Using raw slaughter as the endowment
# therefore OVERWEIGHTS low-recovery origins -- which skew Muslim-majority and
# African -- and so OVERSTATES P_zabiha. The direction of the bias is known
# even where the magnitude is not, which is reason enough to correct it rather
# than note it.
DEFAULT_CHAIN_ENTRY: Dict[str, float] = {
    "USA": 0.85, "Canada": 0.85, "Australia": 0.90, "New Zealand": 0.90,
    "Brazil": 0.90, "Argentina": 0.90, "Uruguay": 0.90, "Paraguay": 0.85,
    "China": 0.85, "Italy": 0.90, "Spain": 0.90, "Germany": 0.90,
    "France": 0.90, "Netherlands": 0.90, "Poland": 0.90, "UK": 0.85,
    "Russia": 0.70, "Mexico": 0.75, "Turkiye": 0.80, "Korea, Rep.": 0.85,
    "Japan": 0.85, "Thailand": 0.70, "Viet Nam": 0.70,
    "India": 0.70, "Pakistan": 0.70, "Bangladesh": 0.70, "Indonesia": 0.65,
    "Nigeria": 0.50, "Ethiopia": 0.40, "Sudan": 0.45, "Egypt": 0.65,
    "Morocco": 0.65, "Iran": 0.75, "Saudi Arabia": 0.60, "South Africa": 0.80,
}
DEFAULT_CHAIN_ENTRY_FALLBACK = 0.60   # global average


# --------------------------------------------------------------------------
# FIX 3: NET WEIGHT IMPUTATION
# --------------------------------------------------------------------------

def impute_net_weight(df: pd.DataFrame,
                      weight_col: str = "netWgt",
                      value_col: str = "primaryValue") -> pd.DataFrame:
    """Fill missing net weight from unit values.

    Several reporters file finished leather (HS 4107/4112) in square metres
    only. v1 dropped those records, which silently deleted real flows and
    biased every downstream share. Here weight is recovered as
    value / median_unit_value, using the tightest available stratum:
    (commodity, reporter) -> (commodity) -> global.
    """
    d = df.copy()
    if weight_col not in d.columns:
        d[weight_col] = np.nan

    have = d[weight_col].notna() & (d[weight_col] > 0) & (d[value_col] > 0)
    if not have.any():
        raise ValueError("No records carry both weight and value; cannot impute.")

    d["_uv"] = np.where(have, d[value_col] / d[weight_col].replace(0, np.nan), np.nan)

    by_cmd_rep = d[have].groupby(["cmdCode", "reporterCode"])["_uv"].median()
    by_cmd = d[have].groupby("cmdCode")["_uv"].median()
    global_uv = float(d.loc[have, "_uv"].median())

    idx = pd.MultiIndex.from_frame(d[["cmdCode", "reporterCode"]])
    uv = pd.Series(by_cmd_rep.reindex(idx).to_numpy(), index=d.index)
    uv = uv.fillna(pd.Series(by_cmd.reindex(d["cmdCode"]).to_numpy(), index=d.index))
    uv = uv.fillna(global_uv)

    need = (~have) & (d[value_col] > 0)
    d.loc[need, weight_col] = d.loc[need, value_col] / uv[need]
    d["_imputed_weight"] = need

    if need.any():
        share = d.loc[need, weight_col].sum() / d[weight_col].sum()
        warnings.warn(f"Imputed net weight for {int(need.sum())} records "
                      f"({share:.1%} of total mass). Unit-value imputation is "
                      f"least reliable where product mix varies within an HS line.")
    return d.drop(columns=["_uv"])


# --------------------------------------------------------------------------
# FIX 2 + 6: MIRROR RECONCILIATION AND MULTI-YEAR AVERAGING
# --------------------------------------------------------------------------

def _pivot(df: pd.DataFrame, countries: Sequence[str], weight_col: str,
           reporter_is_importer: bool) -> pd.DataFrame:
    """Pivot to M[importer, exporter]. If the reporter declared exports, the
    reporter is the exporter and the matrix must be transposed."""
    d = df[df["partnerCode"] != 0]
    d = d[d["partnerDesc"].notna()]
    d = d[~d["partnerDesc"].str.contains("nes|Areas|Special|Free Zone|World",
                                          case=False, na=False)]
    p = (d.groupby(["reporterDesc", "partnerDesc"])[weight_col]
           .sum().unstack(fill_value=0.0))
    M = p.reindex(index=list(countries), columns=list(countries),
                  fill_value=0.0).astype(float)
    if not reporter_is_importer:
        M = M.T
    # Zero the diagonal without touching .values: pandas copy-on-write returns
    # a read-only array from reindex, so np.fill_diagonal raises there.
    arr = M.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(arr, 0.0)
    return pd.DataFrame(arr, index=M.index, columns=M.columns)


def reconcile_mirror(imports_df: pd.DataFrame,
                     exports_df: Optional[pd.DataFrame],
                     countries: Sequence[str],
                     weight_col: str = "netWgt",
                     ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Blend the two declaration legs of the same flow.

    Import and export declarations for one bilateral flow routinely disagree by
    10-30% (valuation basis, timing, transit attribution, misclassification).
    v1 used imports only. The geometric mean is used because the discrepancy is
    multiplicative rather than additive; where only one leg exists, that leg is
    taken as-is.

    Returns (blended matrix, per-pair log discrepancy) -- inspect the second
    before trusting the first.
    """
    Mi = _pivot(imports_df, countries, weight_col, reporter_is_importer=True)
    if exports_df is None or len(exports_df) == 0:
        return Mi, pd.DataFrame(0.0, index=Mi.index, columns=Mi.columns)

    Mx = _pivot(exports_df, countries, weight_col, reporter_is_importer=False)

    both = (Mi > 0) & (Mx > 0)
    blend = Mi.where(Mi > 0, Mx)                       # whichever leg exists
    gm = np.sqrt(Mi.where(both, 1.0) * Mx.where(both, 1.0))
    blend = blend.where(~both, gm)

    disc = pd.DataFrame(0.0, index=Mi.index, columns=Mi.columns)
    if both.to_numpy().any():
        ratio = (Mx / Mi.replace(0, np.nan)).where(both)
        disc = np.log(ratio).fillna(0.0)
        mean_abs = float(np.abs(disc.to_numpy()[both.to_numpy()]).mean())
        warnings.warn(f"Mirror discrepancy: mean |log ratio| = {mean_abs:.2f} "
                      f"({np.expm1(mean_abs):.0%} typical disagreement) across "
                      f"{int(both.to_numpy().sum())} bilateral pairs.")
    return blend, disc


def build_flow_matrix(df_by_year: Dict[int, pd.DataFrame],
                      countries: Sequence[str],
                      hs_codes: Sequence[str],
                      exports_by_year: Optional[Dict[int, pd.DataFrame]] = None,
                      weight_col: str = "netWgt") -> pd.DataFrame:
    """Average bilateral flows over several years.

    Hides sit in warehouses for months, so a single-year balance is polluted by
    inventory swings. A 3-year mean is the cheapest available fix; it does not
    remove a trend, so do not span a structural break (e.g. an export-ban year).
    """
    mats = []
    for yr, df in df_by_year.items():
        sub = df[df["cmdCode"].astype(str).str[:4].isin(hs_codes)]
        if len(sub) == 0:
            continue
        sub = impute_net_weight(sub, weight_col)
        xdf = None
        if exports_by_year and yr in exports_by_year:
            xd = exports_by_year[yr]
            xd = xd[xd["cmdCode"].astype(str).str[:4].isin(hs_codes)]
            if len(xd) > 0:
                xdf = impute_net_weight(xd, weight_col)
        M, _ = reconcile_mirror(sub, xdf, countries, weight_col)
        mats.append(M)

    if not mats:
        raise ValueError(f"No records for HS {list(hs_codes)}")
    return sum(mats) / len(mats)


# --------------------------------------------------------------------------
# FIX 4: FLOW BALANCING (replaces v1's destructive clip)
# --------------------------------------------------------------------------

def balance_flows(M: pd.DataFrame, endowment: pd.Series,
                  headroom: float = 0.98, max_iter: int = 200,
                  tol: float = 1e-9) -> Tuple[pd.DataFrame, pd.Series, float]:
    """Scale export columns down to a fixed point where no country ships more
    than it can supply.

    v1 clipped `retained = max(pool - exports, 0)`, which zeroed the pools of
    every major hide exporter and destroyed mass. The problem is genuinely
    circular: shrinking d's exports shrinks c's imports, which shrinks c's
    pool, which tightens c's own export cap. Iterating to a fixed point is the
    honest fix -- monotone decreasing, so convergence is guaranteed.

    Returns (balanced matrix, cumulative column scaling, fraction of mass lost).
    """
    M = M.copy().astype(float)
    scale = pd.Series(1.0, index=M.columns)
    original = float(M.to_numpy().sum())

    for _ in range(max_iter):
        pool = endowment.reindex(M.index).fillna(0.0) + M.sum(axis=1)
        exports = M.sum(axis=0)
        cap = headroom * pool.reindex(M.columns).fillna(0.0)
        over = (exports > cap) & (exports > 0)
        if not bool(over.any()):
            break
        f = pd.Series(1.0, index=M.columns)
        f[over] = (cap[over] / exports[over]).clip(lower=0.0)
        M = M.mul(f, axis=1)
        scale *= f
        if float((1.0 - f[over]).abs().max()) < tol:
            break

    moved = (original - float(M.to_numpy().sum())) / original if original > 0 else 0.0
    if moved > 0.02:
        worst = scale[scale < 0.95].sort_values().head(5)
        warnings.warn(
            f"Balancing removed {moved:.1%} of declared flow mass. Largest "
            f"downscalings: {dict(worst.round(2))}. Causes: consignment recorded "
            f"as origin, understated domestic slaughter endowment, or a missing "
            f"transit country. Investigate before trusting these rows.")
    return M, scale, moved


# --------------------------------------------------------------------------
# SOLVER
# --------------------------------------------------------------------------

def solve_stage(M: np.ndarray, B: np.ndarray) -> np.ndarray:
    """PI = (I - A)^-1 @ Bhat, rows summing to 1.

    M : (n, n) imports, M[c, d] = mass c imports from d
    B : (n, k) endowment by SUB-ORIGIN entering c's pool at this stage.
        k need not equal n -- that is what lets India split into
        buffalo/cattle columns while the trade matrix stays country-level.

    The Neumann series sum_k A^k that the inverse represents is literally
    "mass that went abroad and came back k times", which is why this handles
    the India -> Italy -> India crust/finished cycle that single-hop
    attribution gets wrong.
    """
    n = M.shape[0]
    T = B.sum(axis=1) + M.sum(axis=1)
    active = T > 0

    A = np.zeros_like(M, dtype=float)
    Bhat = np.zeros((n, B.shape[1]), dtype=float)
    A[active] = M[active] / T[active, None]
    Bhat[active] = B[active] / T[active, None]

    PI = np.linalg.solve(np.eye(n) - A, Bhat)
    PI = np.clip(PI, 0.0, None)
    rs = PI.sum(axis=1, keepdims=True)
    return np.divide(PI, rs, out=np.zeros_like(PI), where=rs > 1e-12)


# --------------------------------------------------------------------------
# FIX 1 + 5: SUB-ORIGIN ENDOWMENT, TRANSIT COUNTRIES
# --------------------------------------------------------------------------

def build_endowment(domestic: pd.Series,
                    countries: Sequence[str],
                    splits: Optional[Dict[str, Dict[str, float]]] = None,
                    transit: Optional[Sequence[str]] = None,
                    chain_entry: Optional[Dict[str, float]] = None,
                    apply_chain_entry: bool = True) -> pd.DataFrame:
    """Country x sub-origin endowment matrix.

    domestic : kg of raw hide from slaughter, by country
    splits   : {"India": {"India (buffalo)": 0.62, "India (cattle)": 0.38}}
               Shares must come from FAOSTAT head counts (item 946 Cattle,
               947 Buffalo) x species hide weight, NOT from HS data -- HS 4101
               and 4104 both read "bovine (including buffalo)" and cannot
               separate them.
    transit  : entrepots forced to zero endowment, so the Leontief inverse
               resolves their exports to true origins instead of crediting
               them as producers.
    chain_entry : share of each country's hides that reach a tannery rather
               than landfill. Applied by default; set apply_chain_entry=False
               to reproduce the uncorrected run and see the size of the bias.
    """
    splits = splits or {}
    transit = set(transit or [])
    ce = {**DEFAULT_CHAIN_ENTRY, **(chain_entry or {})}

    cols: List[str] = []
    for c in countries:
        cols.extend(splits[c].keys() if c in splits else [c])
    cols = list(dict.fromkeys(cols))

    E = pd.DataFrame(0.0, index=list(countries), columns=cols)
    for c in countries:
        mass = 0.0 if c in transit else float(domestic.get(c, 0.0))
        if apply_chain_entry:
            mass *= ce.get(c, DEFAULT_CHAIN_ENTRY_FALLBACK)
        if c in splits:
            w = splits[c]
            tot = sum(w.values())
            for sub, share in w.items():
                E.loc[c, sub] = mass * share / tot
        else:
            E.loc[c, c] = mass
    return E


# --------------------------------------------------------------------------
# MODEL
# --------------------------------------------------------------------------

@dataclass
class StreamResult:
    species: str
    countries: List[str]
    origins: List[str]
    origin_shares: Dict[str, pd.DataFrame]
    pool_mass: Dict[str, pd.Series]
    p_zabiha: pd.Series
    p_islamic_country: pd.Series
    balance_loss: Dict[str, float] = field(default_factory=dict)


class LeatherOriginModel:
    def __init__(self,
                 countries: Sequence[str],
                 endowment: pd.DataFrame,          # country x sub-origin, kg
                 flows: Dict[str, pd.DataFrame],   # stage -> import matrix, kg
                 species: str = "bovine",
                 priors: Optional[Dict[str, ZabihaPrior]] = None,
                 yields: Optional[Dict[str, float]] = None,
                 balance: bool = True):
        self.countries = list(countries)
        self.species = species
        self.endowment = endowment.reindex(index=self.countries).fillna(0.0)
        self.origins = list(self.endowment.columns)
        self.flows = {k: v.reindex(index=self.countries, columns=self.countries)
                          .fillna(0.0).astype(float) for k, v in flows.items()}
        self.priors = {**DEFAULT_PRIORS, **(priors or {})}
        self.yields = {**DEFAULT_YIELDS, **(yields or {})}
        self.balance = balance

    def _prior(self, o: str) -> ZabihaPrior:
        return self.priors.get(o, FALLBACK_PRIOR)

    def run(self, yields: Optional[Dict[str, float]] = None) -> StreamResult:
        y = {**self.yields, **(yields or {})}
        n = self.countries
        shares, pools, loss = {}, {}, {}

        B = self.endowment.to_numpy(dtype=float)
        supply = self.endowment.sum(axis=1)

        for i, stage in enumerate(STAGE_ORDER):
            M = self.flows[stage]
            if self.balance:
                M, _, moved = balance_flows(M, supply)
                loss[stage] = moved
            Mv = M.to_numpy(dtype=float)

            PI = solve_stage(Mv, B)
            T = B.sum(axis=1) + Mv.sum(axis=1)

            shares[stage] = pd.DataFrame(PI, index=n, columns=self.origins)
            pools[stage] = pd.Series(T, index=n)

            if stage == STAGE_ORDER[-1]:
                break

            retained = np.clip(T - Mv.sum(axis=0), 0.0, None)
            yk = y[f"{stage}->{STAGE_ORDER[i + 1]}"]
            B = (retained * yk)[:, None] * PI
            supply = pd.Series(B.sum(axis=1), index=n)

        final = shares["finished"]
        empty = pools["finished"] <= 0
        final = final.mask(empty)

        h = pd.Series({o: self._prior(o).effective for o in self.origins})
        mm = pd.Series({o: float(self._prior(o).muslim_majority) for o in self.origins})

        return StreamResult(self.species, n, self.origins, shares, pools,
                            final.mul(h, axis=1).sum(axis=1).mask(empty),
                            final.mul(mm, axis=1).sum(axis=1).mask(empty),
                            loss)


# --------------------------------------------------------------------------
# FIX 7 + 9: SENSITIVITY OVER PRIORS *AND* YIELDS, REPORTED AS INTERVALS
# --------------------------------------------------------------------------

def sensitivity(model: LeatherOriginModel, n_draws: int = 400,
                yield_cv: float = 0.12, seed: int = 0,
                cv_override: Optional[Tuple[float, float]] = None) -> pd.DataFrame:
    """Monte Carlo over slaughter priors and processing yields.

    Each origin is perturbed at its own confidence level (see CONFIDENCE_CV),
    not a single global CV. Yields are perturbed too: they set the relative
    weight of domestic supply against imports at every stage, so a country that
    is 60% self-supplied at y=0.60 may be 50% self-supplied at y=0.48 -- real
    spread that a fixed-yield run hides.
    """
    rng = np.random.default_rng(seed)

    def beta_draw(mu: float, cv: float) -> float:
        mu = float(np.clip(mu, 1e-4, 1 - 1e-4))
        var = min((cv * mu) ** 2, mu * (1 - mu) * 0.98)
        k = mu * (1 - mu) / var - 1
        return float(rng.beta(max(mu * k, 1e-3), max((1 - mu) * k, 1e-3)))

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_draws):
            yd = {k: float(np.clip(v * rng.lognormal(0, yield_cv), 0.2, 0.95))
                  for k, v in DEFAULT_YIELDS.items()}
            res = model.run(yields=yd)
            h = {}
            for o in model.origins:
                pr = model._prior(o)
                zcv, jcv = cv_override or pr.cv
                h[o] = ZabihaPrior(beta_draw(pr.zabiha_share, zcv),
                                   beta_draw(pr.jafari_factor, jcv),
                                   pr.fallen_stock).effective
            fin = res.origin_shares["finished"].mask(res.pool_mass["finished"] <= 0)
            rows.append(fin.mul(pd.Series(h), axis=1).sum(axis=1))

    S = pd.DataFrame(rows)
    base = model.run()
    pool = base.pool_mass["finished"]

    # A country processing a rounding error of hide gets no reported interval:
    # the share vector is dominated by numerical noise and would read as a
    # confident claim about a pool that does not meaningfully exist.
    negligible = pool < NEGLIGIBLE_POOL_KG

    return pd.DataFrame({
        "P_zabiha_p05": S.quantile(0.05).mask(negligible),
        "P_zabiha_p50": S.quantile(0.50).mask(negligible),
        "P_zabiha_p95": S.quantile(0.95).mask(negligible),
        "P_islamic_country": base.p_islamic_country.mask(negligible),
        "pool_Mt": pool / 1e9,
        "negligible": negligible,
    })


def as_interval(df: pd.DataFrame, lo="P_zabiha_p05", hi="P_zabiha_p95") -> pd.Series:
    """FIX 9. Never print a bare point estimate: prior spread alone runs to
    tens of percentage points, so '27.4%' is false precision."""
    def fmt(r):
        if pd.isna(r[lo]) or pd.isna(r[hi]):
            return "negligible pool"
        width = r[hi] - r[lo]
        band = f"{r[lo]:.0%} - {r[hi]:.0%}"
        return band + ("  (weak)" if width > 0.45 else "")
    return df.apply(fmt, axis=1)


# --------------------------------------------------------------------------
# FIX 8: CONSUMER MARKET EXPOSURE
# --------------------------------------------------------------------------

def consumer_market_exposure(downstream_imports: pd.DataFrame,
                             p_zabiha_by_maker: pd.Series) -> pd.DataFrame:
    """Route finished-goods imports back to the maker's finished-leather pool.

    downstream_imports : market x manufacturer, TRADE VALUE (not weight --
                         footwear and handbag mass is mostly not leather).
    Assumption: an article made in country c draws on c's finished-leather
    pool. Sound, because c's pool already includes whatever leather c imported.
    Fails for cut-and-sew operations importing pre-cut components, and ignores
    domestic production (never appears in trade data) -- add that share back
    explicitly if known.
    """
    W = downstream_imports.div(downstream_imports.sum(axis=1), axis=0).fillna(0.0)
    p = p_zabiha_by_maker.reindex(W.columns)
    W = W.loc[:, p.notna()]
    p = p.dropna()
    W = W.div(W.sum(axis=1), axis=0).fillna(0.0)
    return pd.DataFrame({
        "P_zabiha_shelf": W.mul(p, axis=1).sum(axis=1),
        "top_maker": W.apply(lambda r: r.idxmax() if r.sum() > 0 else pd.NA, axis=1),
        "top_maker_share": W.max(axis=1),
        "maker_hhi": (W ** 2).sum(axis=1),
    })


# --------------------------------------------------------------------------
# DEMO
# --------------------------------------------------------------------------

def demo_inputs(species: str = "bovine", seed: int = 7):
    """Stylised inputs, order-of-magnitude consistent with FAO hide production
    (~21 Mt raw hides globally, cattle ~60%) and reported trade concentration
    (China ~27% of global raw hide consumption, ~47% of raw cattle hide
    imports). NOT the real Comtrade matrix -- machinery demonstration only.
    """
    C = ["China", "Brazil", "India", "Italy", "USA", "Pakistan", "Viet Nam",
         "Bangladesh", "Turkiye", "Mexico", "Argentina", "Australia",
         "Indonesia", "Nigeria", "Thailand", "Spain", "Korea, Rep.", "Russia",
         "Netherlands"]

    dom_bovine = pd.Series({
        "China": 2600, "Brazil": 1150, "India": 1500, "Italy": 95, "USA": 1050,
        "Pakistan": 320, "Viet Nam": 90, "Bangladesh": 180, "Turkiye": 210,
        "Mexico": 320, "Argentina": 330, "Australia": 250, "Indonesia": 130,
        "Nigeria": 190, "Thailand": 70, "Spain": 145, "Korea, Rep.": 75,
        "Russia": 380, "Netherlands": 60}) * 1e6
    dom_ovine = pd.Series({
        "China": 300, "India": 90, "Pakistan": 70, "Turkiye": 60, "Nigeria": 45,
        "Australia": 130, "Spain": 25, "Italy": 8, "USA": 10, "Brazil": 12,
        "Bangladesh": 20, "Indonesia": 18, "Viet Nam": 3, "Mexico": 12,
        "Argentina": 15, "Thailand": 2, "Korea, Rep.": 1, "Russia": 40,
        "Netherlands": 5}) * 1e6

    dom = dom_bovine if species == "bovine" else dom_ovine
    rng = np.random.default_rng(seed)

    def mk(total, importers, exporters):
        M = pd.DataFrame(0.0, index=C, columns=C)
        for c, wi in importers.items():
            for d, we in exporters.items():
                if c != d:
                    M.loc[c, d] = wi * we * rng.uniform(0.6, 1.4)
        return M * (total / M.to_numpy().sum())

    sc = 1.0 if species == "bovine" else 0.12
    raw = mk(2.0e9 * sc,
             {"China": 47, "Italy": 12, "Viet Nam": 6, "Thailand": 4,
              "Korea, Rep.": 4, "Mexico": 3, "Turkiye": 5, "Pakistan": 3,
              "India": 4, "Spain": 5, "Indonesia": 3, "Netherlands": 4},
             {"USA": 30, "Australia": 12, "Brazil": 8, "Russia": 5,
              "Argentina": 5, "Nigeria": 3, "Spain": 4, "Italy": 3,
              "Netherlands": 6})
    semi = mk(1.5e9 * sc,
              {"China": 30, "Italy": 22, "Viet Nam": 12, "India": 8,
               "Turkiye": 6, "Spain": 6, "Indonesia": 5, "Thailand": 4,
               "Bangladesh": 4, "Pakistan": 5},
              {"Brazil": 26, "India": 12, "Italy": 10, "Argentina": 8,
               "Pakistan": 6, "China": 8, "USA": 6, "Australia": 5,
               "Netherlands": 4})
    fin = mk(0.8e9 * sc,
             {"Viet Nam": 20, "China": 14, "Indonesia": 8, "India": 8,
              "Italy": 8, "Bangladesh": 6, "Mexico": 5, "Turkiye": 5,
              "Thailand": 5, "Pakistan": 4},
             {"Italy": 24, "China": 20, "Brazil": 12, "India": 8,
              "Korea, Rep.": 5, "Spain": 5, "Turkiye": 4, "Argentina": 4})

    # India bovine split from FAOSTAT-style head counts x species hide weight.
    splits = ({"India": {"India (buffalo)": 0.62, "India (cattle)": 0.38}}
              if species == "bovine" else None)

    return C, dom, {"raw": raw, "semi": semi, "finished": fin}, splits


def demo_downstream(markets, makers, seed=11):
    rng = np.random.default_rng(seed)
    W = pd.DataFrame(rng.lognormal(0, 1.1, (len(markets), len(makers))),
                     index=markets, columns=makers)
    boost = {"China": 9, "Viet Nam": 6, "India": 3, "Italy": 4, "Indonesia": 3}
    for m, b in boost.items():
        if m in W.columns:
            W[m] *= b
    return W


def main():
    pd.set_option("display.width", 170)
    pd.set_option("display.max_columns", 30)

    results = {}
    for species in ["bovine", "ovine"]:
        C, dom, flows, splits = demo_inputs(species)
        E = build_endowment(dom, C, splits=splits, transit=DEFAULT_TRANSIT)
        model = LeatherOriginModel(C, E, flows, species=species)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results[species] = (model, sensitivity(model, n_draws=250))

    m, s = results["bovine"]
    s = s.sort_values("pool_Mt", ascending=False)
    print("=" * 88)
    print("BOVINE STREAM (HS 4101/4104/4107) -- P(zabiha origin), 90% interval")
    print("=" * 88)
    print(pd.DataFrame({
        "pool_Mt": s["pool_Mt"].round(2),
        "P_zabiha": as_interval(s),
        "P_islamic_ctry": s["P_islamic_country"].map(
            lambda v: "-" if pd.isna(v) else f"{v:.0%}"),
    }).to_string())

    print("\n" + "=" * 88)
    print("WHY THE INDIA SPLIT MATTERS -- sub-origin mix of the finished pool")
    print("=" * 88)
    fin = m.run().origin_shares["finished"]
    for c in ["China", "Italy", "Viet Nam", "India"]:
        print(f"\n{c}:")
        for o, v in fin.loc[c].sort_values(ascending=False).head(7).items():
            if v > 0.005:
                tag = "   <- mayta-heavy" if o == "India (cattle)" else ""
                print(f"    {o:<18s} {v:6.1%}{tag}")

    mo, so = results["ovine"]
    so = so.sort_values("pool_Mt", ascending=False).head(8)
    print("\n" + "=" * 88)
    print("OVINE STREAM (HS 4102/4105/4112) -- a structurally different pool")
    print("=" * 88)
    print(pd.DataFrame({"pool_Mt": so["pool_Mt"].round(3),
                        "P_zabiha": as_interval(so)}).to_string())

    base = m.run()
    makers = [c for c in base.countries if base.pool_mass["finished"][c] > 0]
    markets = ["USA", "Germany", "UK", "France", "Japan", "Saudi Arabia"]
    exp = consumer_market_exposure(demo_downstream(markets, makers), base.p_zabiha)
    print("\n" + "=" * 88)
    print("CONSUMER SHELF EXPOSURE -- HS 4202/4203/6403 routed to maker pools")
    print("=" * 88)
    exp["P_zabiha_shelf"] = exp["P_zabiha_shelf"].map(lambda v: f"{v:.0%}")
    print(exp.round(3).to_string())

    print("\n" + "-" * 88)
    print("Reference: sistani.org offers ~2% as an example of a probability too")
    print("weak for sensible people to credit. Every figure above is a country-")
    print("level BASE RATE for an item of unknown provenance. It is overridden by")
    print("anything specific -- a published tannery, a stated hide origin, a halal")
    print("mark -- and whether it clears the threshold is a question for a marja'.")


if __name__ == "__main__":
    main()
