"""Build the outcome and control tables the three models use, from files in raw/.

Outputs (interim/):
  state_acs.parquet            state x ACS vintage: population, 65+ share, poverty share, uninsured share
  state_week.parquet           state x week: NHSN admissions per 100k, NSSP % of ED visits      (Model 1)
  state_prevalence.parquet     state x data year x PLACES measure: adult crude prevalence         (Model 2)
  hospitals.parquet            current hospital list (CCN, name, state, type) + beds from HCRIS
  hospital_volume.parquet      hospital x year x condition: Medicare discharges                  (Model 3)
"""
from __future__ import annotations

import pandas as pd

from ..config import INTERIM, RAW, STATE_BY_ABBR, STATE_BY_FIPS, STATE_BY_NAME
from ..terms import CONDITIONS

ACS_VINTAGES = (2022, 2023, 2024)


# ---------------------------------------------------------------- ACS (state controls)
def _acs_state(vintage: int, table: str, cols: list[str]) -> pd.DataFrame:
    path = RAW / "acs_5year" / str(vintage) / f"acsdt5y{vintage}-{table}.dat"
    df = pd.read_csv(path, sep="|", usecols=["GEO_ID", *cols], dtype={"GEO_ID": str})
    df = df[df.GEO_ID.str.startswith("0400000US")].copy()
    df["fips"] = df.GEO_ID.str[-2:]
    df = df[df.fips.isin(STATE_BY_FIPS)]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").where(lambda s: s >= 0)  # negative = Census code value
    return df.drop(columns="GEO_ID")


def build_state_acs() -> pd.DataFrame:
    frames = []
    for v in ACS_VINTAGES:
        age_cols = ["B01001_E001"] + [f"B01001_E{n:03d}" for n in (*range(20, 26), *range(44, 50))]
        age = _acs_state(v, "b01001", age_cols)
        age["population"] = age["B01001_E001"]
        age["share_65plus"] = age[age_cols[1:]].sum(axis=1) / age["B01001_E001"]
        pov = _acs_state(v, "c17002", ["C17002_E001", "C17002_E002", "C17002_E003"])
        pov["share_poverty"] = (pov.C17002_E002 + pov.C17002_E003) / pov.C17002_E001
        ins_cols = ["B27010_E001", "B27010_E017", "B27010_E033", "B27010_E050", "B27010_E066"]
        ins = _acs_state(v, "b27010", ins_cols)
        ins["share_uninsured"] = ins[ins_cols[1:]].sum(axis=1) / ins.B27010_E001
        df = (age[["fips", "population", "share_65plus"]]
              .merge(pov[["fips", "share_poverty"]], on="fips")
              .merge(ins[["fips", "share_uninsured"]], on="fips"))
        df["acs_vintage"] = v
        df["state"] = df.fips.map(lambda f: STATE_BY_FIPS[f].abbr)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out[["state", "fips", "acs_vintage", "population", "share_65plus", "share_poverty", "share_uninsured"]]


# ---------------------------------------------------------------- weekly outcomes (Model 1)
NHSN_COLS = {
    "Total Influenza Admissions": "nhsn_flu_adm",
    "Total COVID-19 Admissions": "nhsn_covid_adm",
    "Total RSV Admissions": "nhsn_rsv_adm",
}
NHSN_VOLUNTARY = ("2024-05-01", "2024-10-31")  # reporting was voluntary; counts are not comparable
NHSN_RSV_START = "2024-11-01"                 # RSV admissions were barely reported before this


def build_state_week(acs: pd.DataFrame) -> pd.DataFrame:
    nhsn = pd.read_csv(RAW / "nhsn_hospital_respiratory" / "NHSN_HRD_by_jurisdiction_ua7e-t2fy.csv",
                       usecols=["Week Ending Date", "Geographic aggregation", *NHSN_COLS])
    nhsn = nhsn.rename(columns={"Week Ending Date": "week_end", "Geographic aggregation": "state", **NHSN_COLS})
    nhsn = nhsn[nhsn.state.isin(STATE_BY_ABBR)]
    nhsn["week_end"] = pd.to_datetime(nhsn.week_end)
    gap = nhsn.week_end.between(*NHSN_VOLUNTARY)
    nhsn.loc[gap, list(NHSN_COLS.values())] = pd.NA
    nhsn.loc[nhsn.week_end < NHSN_RSV_START, "nhsn_rsv_adm"] = pd.NA

    pop = acs[acs.acs_vintage == max(ACS_VINTAGES)].set_index("state")["population"]
    for col in NHSN_COLS.values():
        nhsn[f"{col}_per100k"] = nhsn[col] / nhsn.state.map(pop) * 1e5

    nssp = pd.read_csv(RAW / "nssp_ed_visits" / "NSSP_ED_trajectories_state_substate_rdmq-nq56.csv",
                       usecols=["week_end", "geography", "county", "percent_visits_combined", "percent_visits_covid",
                                "percent_visits_influenza", "percent_visits_rsv"])
    nssp = nssp[(nssp.county == "All") & nssp.geography.isin(STATE_BY_NAME)].copy()
    nssp["state"] = nssp.geography.map(lambda n: STATE_BY_NAME[n].abbr)
    nssp["week_end"] = pd.to_datetime(nssp.week_end)
    nssp = nssp.rename(columns={"percent_visits_combined": "nssp_pct_combined", "percent_visits_covid": "nssp_pct_covid",
                                "percent_visits_influenza": "nssp_pct_flu", "percent_visits_rsv": "nssp_pct_rsv"})
    nssp = nssp.drop(columns=["geography", "county"]).groupby(["state", "week_end"], as_index=False).mean()

    out = nhsn.merge(nssp, on=["state", "week_end"], how="outer").sort_values(["state", "week_end"])
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- prevalence (Model 2)
PLACES_RELEASES = {  # release -> (file, data year of most measures)
    2023: ("PLACES_tract_GIS_2023release_hky2-3tpn.csv", 2021),
    2024: ("PLACES_tract_GIS_2024release_k9zj-b28y.csv", 2022),
    2025: ("PLACES_tract_GIS_2025release_yjkw-uj5s.csv", 2023),
}


def build_state_prevalence() -> pd.DataFrame:
    measures = sorted({c.places_measure for c in CONDITIONS if c.places_measure})
    frames = []
    for release, (fname, data_year) in PLACES_RELEASES.items():
        path = RAW / "cdc_places_tract" / fname
        header = pd.read_csv(path, nrows=0).columns
        weight = "TotalPop18plus" if "TotalPop18plus" in header else "TotalPopulation"
        cols = [f"{m}_CrudePrev" for m in measures if f"{m}_CrudePrev" in header]
        df = pd.read_csv(path, usecols=["StateAbbr", weight, *cols])
        df = df[df.StateAbbr.isin(STATE_BY_ABBR)]
        long = df.melt(id_vars=["StateAbbr", weight], var_name="measure", value_name="prev").dropna()
        long["measure"] = long.measure.str.removesuffix("_CrudePrev")
        long["w"] = long[weight].clip(lower=0)
        agg = (long.assign(wp=long.prev * long.w).groupby(["StateAbbr", "measure"], as_index=False)
               .agg(wp=("wp", "sum"), w=("w", "sum")))
        agg["prevalence"] = agg.wp / agg.w
        agg["data_year"], agg["places_release"] = data_year, release
        frames.append(agg.rename(columns={"StateAbbr": "state"})[["state", "measure", "data_year", "places_release", "prevalence"]])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- hospitals and volumes (Model 3)
INPATIENT_FILES = {2022: "MUP_INP_DY22_PrvSvc.csv", 2023: "MUP_INP_DY23_PrvSvc.csv", 2024: "MUP_INP_DY24_PrvSvc.csv"}


def build_hospitals() -> pd.DataFrame:
    gi = pd.read_csv(RAW / "cms_hospital_compare" / "current_Hospital_General_Information.csv", dtype=str)
    gi = gi.rename(columns={"Facility ID": "ccn", "Facility Name": "name", "City/Town": "city", "State": "state",
                            "ZIP Code": "zip", "County/Parish": "county", "Hospital Type": "hospital_type",
                            "Hospital Ownership": "ownership", "Emergency Services": "emergency_services",
                            "Hospital overall rating": "overall_rating"})
    gi = gi[["ccn", "name", "city", "state", "zip", "county", "hospital_type", "ownership", "emergency_services", "overall_rating"]]
    gi["ccn"] = gi.ccn.str.zfill(6)
    gi = gi[gi.state.isin(STATE_BY_ABBR)]

    cr = pd.read_csv(RAW / "cms_hospital_provider_cost_report" / "CostReport_2024_Final.csv",
                     usecols=["Provider CCN", "Number of Beds", "Fiscal Year End Date"], dtype={"Provider CCN": str})
    cr = cr.rename(columns={"Provider CCN": "ccn", "Number of Beds": "beds"})
    cr["ccn"] = cr.ccn.str.zfill(6)
    cr = cr.sort_values("Fiscal Year End Date").groupby("ccn", as_index=False).last()[["ccn", "beds"]]
    return gi.merge(cr, on="ccn", how="left")


def build_hospital_volume() -> pd.DataFrame:
    drg_to_condition = {d: c.key for c in CONDITIONS for d in c.drgs}
    frames = []
    for year, fname in INPATIENT_FILES.items():
        df = pd.read_csv(RAW / "cms_inpatient_by_provider_service" / fname, encoding="latin-1",
                         usecols=["Rndrng_Prvdr_CCN", "Rndrng_Prvdr_State_Abrvtn", "DRG_Cd", "Tot_Dschrgs"],
                         dtype={"Rndrng_Prvdr_CCN": str})
        df["condition"] = pd.to_numeric(df.DRG_Cd, errors="coerce").map(drg_to_condition)
        df = df.dropna(subset=["condition"])
        g = (df.groupby(["Rndrng_Prvdr_CCN", "Rndrng_Prvdr_State_Abrvtn", "condition"], as_index=False)["Tot_Dschrgs"].sum()
             .rename(columns={"Rndrng_Prvdr_CCN": "ccn", "Rndrng_Prvdr_State_Abrvtn": "state", "Tot_Dschrgs": "discharges"}))
        g["ccn"] = g.ccn.str.zfill(6)
        g["year"] = year
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    return out[out.state.isin(STATE_BY_ABBR)]


def build_all(log=print) -> dict[str, int]:
    INTERIM.mkdir(exist_ok=True)
    acs = build_state_acs()
    tables = {
        "state_acs": acs,
        "state_week": build_state_week(acs),
        "state_prevalence": build_state_prevalence(),
        "hospitals": build_hospitals(),
        "hospital_volume": build_hospital_volume(),
    }
    for name, df in tables.items():
        df.to_parquet(INTERIM / f"{name}.parquet", index=False)
        log(f"  {name}: {len(df):,} rows")
    return {k: len(v) for k, v in tables.items()}
