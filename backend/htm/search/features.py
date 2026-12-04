"""Search features (docs/MODEL_PLAN.md section 2): topic index X, volume share V, surge Z, local vs national.

  X = log(0.01 + v / mean(v))                    each DMA-topic series relative to its own average
  B = mean of X in the same weeks (+-2) of the previous 1-3 years    normal for this time of year
  Z = (X - B) / robust SD of past (X - B)        surge: 0 normal, 3 very unusual; uses past data only
  Zloc = Z - Z_national                          surge beyond what the whole country is doing
  V = v / sum over topics of v                   share of all health-search interest (volume)

Computed for DMAs, for states (population-weighted from DMAs) and nationally.
Outputs: interim/search_features_dma.parquet, interim/search_features_state.parquet
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..config import INTERIM

EPS = 0.01
YEAR_OFFSETS = (52, 104, 156)
MIN_SIGMA = 0.05


def _surge(wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """wide: index week_end, columns = series, values = raw interest. Returns (X, Z)."""
    X = np.log(EPS + wide / wide.mean())
    lagged = [X.shift(o + d) for o in YEAR_OFFSETS for d in (-2, -1, 0, 1, 2)]
    stack = np.stack([l.to_numpy() for l in lagged])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices in the first year
        B = pd.DataFrame(np.nanmean(stack, axis=0), index=X.index, columns=X.columns)
    r = X - B
    mad = (r - r.rolling(52, min_periods=8).median()).abs().rolling(52, min_periods=8).median().shift(1)
    sigma = (1.4826 * mad).clip(lower=MIN_SIGMA)
    return X, r / sigma


def _long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide frames with (geo, topic) column MultiIndex -> one long table."""
    parts = [f.stack(list(range(f.columns.nlevels)), future_stack=True).rename(name) for name, f in frames.items()]
    return pd.concat(parts, axis=1).reset_index()


def build() -> dict[str, int]:
    s = pd.read_parquet(INTERIM / "search_dma.parquet")
    ds = pd.read_parquet(INTERIM / "dma_state.parquet")
    # ---- DMA level
    wide = s.pivot_table(index="week_end", columns=["dma", "topic"], values="value")
    X, Z = _surge(wide)
    total = wide.T.groupby(level="dma").sum().T  # all topics, per DMA
    V = wide / total.reindex(columns=wide.columns, level="dma").to_numpy()
    # ---- national (population-weighted over DMAs)
    dpop = ds.groupby("dma")["pop"].sum()
    w = wide.columns.get_level_values("dma").map(dpop).to_numpy()
    nat = (wide * w).T.groupby(level="topic").sum().T / dpop.sum()
    _, Znat = _surge(nat)
    Zloc = Z - Znat.reindex(columns=wide.columns, level="topic").to_numpy()
    feats = {"v": wide, "X": X, "Z": Z, "Zloc": Zloc, "V": V}
    dma_long = _long(feats)
    dma_long = dma_long.merge(Znat.stack().rename("Znat").reset_index(), on=["week_end", "topic"], how="left")
    dma_long.to_parquet(INTERIM / "search_features_dma.parquet", index=False)
    # ---- state level: population of each DMA living in the state
    rows = []
    for state, g in ds.groupby("state"):
        cols = [c for c in wide.columns if c[0] in set(g.dma)]
        sub = wide[cols]
        wts = sub.columns.get_level_values("dma").map(g.set_index("dma")["pop"]).to_numpy()
        st = (sub * wts).T.groupby(level="topic").sum().T / g["pop"].sum()
        st.columns = pd.MultiIndex.from_product([[state], st.columns], names=["state", "topic"])
        rows.append(st)
    swide = pd.concat(rows, axis=1)
    sX, sZ = _surge(swide)
    sZloc = sZ - Znat.reindex(columns=swide.columns, level="topic").to_numpy()
    sV = swide / swide.T.groupby(level="state").sum().T.reindex(columns=swide.columns, level="state").to_numpy()
    sfeats = {"v": swide, "X": sX, "Z": sZ, "Zloc": sZloc, "V": sV}
    st_long = _long(sfeats)
    st_long = st_long.merge(Znat.stack().rename("Znat").reset_index(), on=["week_end", "topic"], how="left")
    st_long.to_parquet(INTERIM / "search_features_state.parquet", index=False)
    return {"dma_rows": len(dma_long), "state_rows": len(st_long),
            "first_week_with_Z": str(dma_long.dropna(subset=["Z"]).week_end.min().date())}
