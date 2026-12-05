# Hospital Search Signals

What people in a media market are searching for tells you what its hospitals are about to see. This app watches
health searches in every US media market (DMA), finds what is surging, and forecasts the hospital impact 1–4
weeks ahead with a piecewise model that uses the best outcome data each health issue has, falling back to simpler
models where data runs out. The full design, with the math, is in [docs/MODEL_PLAN.md](docs/MODEL_PLAN.md).

**Status: proof of concept on synthetic search data.** Hospital, ER and case data are real (CDC, CMS). Search data
is generated (see "Demo search data") until the Google Trends API is connected; the app says so on every page.

## How it works

| | Outcome data | Level | Model |
|---|---|---|---|
| **Tier 1** | Weekly ER visit share (CDC NSSP, county data rolled up to DMAs); weekly hospital admissions and all-cause bed occupancy (CDC NHSN) | DMA / state | Recent weeks + season + searches, pooled gradient boosting per horizon |
| **Tier 2** | Weekly reported cases for ~20 notifiable infections (CDC NNDSS) | State | Count model (Poisson boosting), shared to DMAs by population × local search surge |
| **Tier 4** | None | — | Search effect borrowed from tier 1–2 issues in the same group, applied to the DMA's usual admissions (Medicare discharges × all-payer ratio) |

Every tier 1–2 forecaster is scored on held-out seasons (Aug 2024 onward) against its search-free version and
"same as now"; the best one is used at each horizon. Searches: each topic's weekly interest is compared with the
same weeks in earlier years to get a **surge** score (0 = normal, 3+ = big), plus its **share** of all health
searching. 48 topics are defined in [backend/htm/topics.py](backend/htm/topics.py).

## The app

1. **Find your media market:** enter the hospital's address. The US Census Bureau geocoder places it (falling back to
   the ZIP code or city against the CMS hospital list), the map zooms to that market, then opens its page. You can also
   type a market name or click the map; the choice is remembered in the browser.
2. **Market page:**
   - hospital load: all-cause bed occupancy now and forecast
   - expected extra admissions next week by issue
   - "What people here are searching for": issues ranked by surge or by share, each with what the model expects and how
     trustworthy that is
   - click an issue for its chart: searches against the outcome it's trained on, held-out calls and forecast
3. **Surge map:** where a chosen issue is surging across all markets.
4. **How it's tested:** skill of every forecaster with and without searches, and the borrowed search effects.

## Setup

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -e "backend[dev]" shapely pyshp
```

```bash
npm --prefix frontend install
```

## Building the data and model (from `backend/`)

```bash
../.venv/bin/python -m htm build-outcomes
```

```bash
../.venv/bin/python -m htm build-dma
```

```bash
../.venv/bin/python -m htm search-demo
```

```bash
../.venv/bin/python -m htm train-dma
```

`build-dma` builds the DMA geography (census tracts placed inside DMA boundaries, weighted by population) and the
DMA outcome tables. `search-demo` writes the synthetic search data and surge features. `train-dma` fits and
backtests every piece and writes the outlook for all 206 markets; it takes about 30 minutes.

## Running the app

Backend (from `backend/`):

```bash
../.venv/bin/python -m htm serve --port 8000
```

Frontend (proxies `/api` to port 8000), then open http://localhost:5173:

```bash
npm --prefix frontend run dev
```

Or build once and let the backend serve everything at http://localhost:8000:

```bash
npm --prefix frontend run build
```

## Demo search data

[backend/htm/search/demo.py](backend/htm/search/demo.py) generates weekly interest for every DMA and topic over
Google's ~5-year window. Topics with outcome data partly follow that outcome one week ahead, so **search "leads"
hospitals by construction and the search gains shown are built in**. Other topics are seasonality and noise.
A few outbreaks are planted in the latest weeks for the demo: norovirus (Boston, Seattle, Denver, Minneapolis),
food poisoning (Phoenix, Atlanta), ice-storm fractures (Chicago, Detroit), carbon monoxide and cold exposure
(Minneapolis, Buffalo, Chicago, Detroit), measles (Dallas–Fort Worth), whooping cough (San Francisco, Sacramento).

## Connecting the Google Trends API

The client is [backend/htm/trends/google.py](backend/htm/trends/google.py). Google's official API is in alpha and
its endpoint, auth and response format aren't public, so those are placeholders in one block (`API_SPEC`) and two
parsing functions; `python -m htm trends google check` sends one request and shows what to change. Google says the
alpha breaks results down to ISO 3166-2 sub-regions (states); whether it offers DMAs isn't confirmed yet. The DMA
pipeline needs weekly interest per (DMA, topic) in `interim/search_dma.parquet` (columns `dma, topic, week_end,
value`); once that comes from Google instead of the demo, rebuild the features and run `train-dma`.

## Data sources

CDC NHSN hospital respiratory data (admissions, bed occupancy), CDC NSSP ER visits (state and county), CDC NNDSS
weekly notifiable disease cases, CDC PLACES (tract population), CMS Medicare inpatient discharges by hospital and
diagnosis group, CMS hospital cost reports, CMS hospital general information, 2020 Census tract files. DMA
boundaries come from an unofficial community file of Nielsen DMAs (206 lower-48 markets; Alaska and Hawaii not
included). Every download is listed in `raw/_download_log.tsv`.

## Known limits

- Search data is synthetic; nothing here shows that real searches predict hospital use yet.
- NHSN admissions and occupancy, and NNDSS cases, exist only by state; DMA figures are shares of state figures
  (adjusted by the DMA's ER share or search surge).
- Tier 4 effects are borrowed from other issues: an early warning, not a number to staff to. Baselines use broad
  Medicare diagnosis groups scaled to all payers, so they're approximate; issues with no diagnosis group (heat, cold,
  allergic reactions, Lyme, care-seeking) show the surge only.
- Not built yet from the plan: tier 3 (national/monthly/death data scaled down), weighted interval scoring (MAE is
  used), reconciliation against total load, hospital-level HHS 2020–24 data, state health department data.
- The earlier state-level models (`train`, `/api/states/...`) are still in the code but no longer in the app.

## Tests

```bash
cd backend && ../.venv/bin/python -m pytest
```
