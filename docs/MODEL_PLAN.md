# Model plan: predicting what a state's hospitals will be hit with, from what people search

Status: the proof of concept implements this plan at **DMA (media market)** level instead of state, on synthetic
search data. Built: §2 surge/volume features; Tier 1 (ER by DMA, admissions and bed occupancy by state); Tier 2
(NNDSS cases); Tier 4 (borrowed effects); the fallback rule; sharing out to hospitals. Simplified or not yet built:
Tier 3, weighted interval score (MAE used), reconciliation against total load (§8.2), live monitoring, HHS
hospital-level data, state health department data. Where this document says "state", the app uses DMAs where the
data allows and shares state figures out to DMAs otherwise.

## 0. The idea in one paragraph

Every week, for every state, we measure how much people are searching for each health issue, and how unusual
that is for the time of year. A **piecewise "super model"** turns those search signals into a forecast of hospital
burden 1–4 weeks ahead, issue by issue. Each issue (and each state–issue pair) gets the most data-rich model its
data can support, and **falls back to a simpler model** when the data runs out or the richer model doesn't beat
the simpler one on held-out weeks. A separate **total-load model** forecasts how full the state's beds will be
from all searches at once, and keeps the issue-level numbers honest. Results are then shared out to individual
hospitals.

### Where Google Trends comes in

Google Trends is the model's input and the reason it can see ahead. Hospital and case data are published 1–2
weeks late; Google Trends data runs to about 2 days ago. Outcome data is the answer key: it is used to learn how
much a search surge translates into hospital burden (the β's below) and to test the forecasts, not to make them.

```
Google Trends API  →  ~150 topics × 51 states × weekly
                   →  Volume V and Surge Z (local vs national), §2
                   →  β·Z in every tier model (§4–7) and the total-load model (§8)
                   →  forecast of each state's hospital burden by issue, 1–4 weeks ahead
```

## 1. Notation

```
s        state (51)                       t      week (Sunday–Saturday, labelled by its Saturday)
k        search topic (≈150, see §2)      h      forecast horizon, 1–4 weeks
c        health issue we forecast         g(c)   issue group: respiratory, GI infection, other infection,
j        hospital                                 cardiovascular, injury, environmental, mental health/substance,
                                                  chronic flare-up
y_{s,c,t}   outcome for issue c in state s, week t (admissions, ER visits, cases, deaths, beds occupied …)
v_{s,q,t}   Google Trends interest for query q (consistently scaled across requests)
Pop_s       state population (ACS)
```

## 2. Search signals

### 2.1 Topics

A catalog of ≈150 health topics (flu, norovirus, food poisoning, heat stroke, asthma attack, chest pain, stroke
symptoms, broken bone, overdose, suicide/crisis, Lyme disease, …), each with 3–8 consumer queries Q_k, grouped by
g. Plus **discovery**: each week, Google's rising health-related queries per state are matched to a topic by a
synonym dictionary (consumer health vocabulary mapped to ICD-10 chapters). Unmatched rising queries are listed as
"new / unclassified" for a person to review and, if relevant, add to the catalog.

### 2.2 Topic index

Each query is first divided by its own long-run mean, so common and rare queries count equally, then averaged:

```
X_{s,k,t} = log( ε + (1/|Q_k|) · Σ_{q∈Q_k}  v_{s,q,t} / mean_t(v_{s,q,·}) )          ε = 0.01
```

### 2.3 "Searched a lot": both measures

**Volume** (how big a topic is in the state, for display and for weighting):

```
V_{s,k,t} = Σ_q v_{s,q,t}  /  Σ_{k'} Σ_q v_{s,q,t}                    share of all health-search interest
```

**Surge**: how unusual this week is versus what is normal for this state, topic and time of year. The baseline
is fitted only on data before week t (no peeking):

```
B_{s,k,t} = a_{s,k} + b_{s,k}·t + Σ_{m=1..3} [ c_m sin(2π m w_t/52.18) + d_m cos(2π m w_t/52.18) ]
            fitted by robust regression (Huber) on weeks < t, w_t = week of year

Z_{s,k,t} = ( X_{s,k,t} − B_{s,k,t} ) / σ_{s,k}         σ = 1.4826 · median absolute residual (robust SD)
```

Z = 0 is normal for this week of the year; Z = 3 is a large surge. Because Z is measured against each state's own
history, it doesn't matter whether Google's scale is comparable between states.

### 2.4 Separating local illness from national news

A celebrity diagnosis or a news story spikes searches everywhere at once; an outbreak spikes them in one place.

```
Z^nat_{k,t} = Z_{US,k,t}                     national surge
Z^loc_{s,k,t} = Z_{s,k,t} − Z^nat_{k,t}      surge beyond the national level
```

Both are model inputs; the models learn how much each matters. Momentum features: ΔZ_{s,k,t} = Z_t − Z_{t−1}, and
lags Z_{t−ℓ}, ℓ = 0..3.

## 3. Outcome data and how each issue is assigned a tier

Tiers are assigned per **(state, issue)** pair, not just per issue, because some states publish data others don't.

| Tier | What outcome data exists | Examples (sources) | Model |
|---|---|---|---|
| **1** | Weekly hospital or ER data for that state | Flu/COVID/RSV admissions (NHSN); ER % for flu/COVID/RSV (NSSP, also by county); all respiratory ER % (ARI); **all-cause inpatient and ICU beds occupied** (NHSN); hospital-level beds and COVID/flu patients 2020–Apr 2024 (HHS); any state-health-department weekly series we find | §4 direct forecast |
| **2** | Weekly reported cases for that state | ~120 notifiable infections: salmonella, campylobacter, shigella, E. coli (STEC), pertussis, measles, Legionnaires', West Nile, … (NNDSS) | §5 count model, then cases → admissions |
| **3** | Outcome exists, but only coarser: national, regional, monthly, yearly, or deaths | ER visits for pneumonia, bronchiolitis, croup, strep (national weekly); mental-health ER visits (national monthly); heat-illness ER (HHS region weekly); overdose deaths (state monthly); weekly deaths by cause incl. heart disease and stroke (state, 2020–2023); Medicare discharges by condition (hospital, yearly) | §6 learn the search effect at the coarse level, scale it down |
| **4** | No outcome data | Injuries, norovirus outside outbreaks, allergic reactions, … | §7 borrow the search effect from similar issues |

Rule: a (s, c) pair is Tier 1 if it has ≥ 2 full seasons of weekly data overlapping the search window; Tier 2 if
≥ 2 seasons of weekly cases with ≥ 20 non-zero weeks; otherwise Tier 3 if any coarse outcome exists; else Tier 4.

**Fallback inside every tier:** each tier model is compared on held-out weeks (§9) with its search-free version
and with a seasonal-naive forecast. Whichever has the lowest error is used for that (issue, horizon). So the search
model is only used where it has actually earned it.

## 4. Tier 1: direct forecast (weekly hospital/ER data)

Transform the outcome so changes are comparable across sizes:

```
u_{s,c,t} = log(1 + y_{s,c,t} per 100k)        for counts
u_{s,c,t} = logit(y_{s,c,t})                    for shares and occupancy (ER %, beds occupied / beds)
```

Predict the **change** h weeks ahead (one model per horizon, pooled across all states so small states borrow
strength from big ones):

```
u_{s,c,t+h} − u_{s,c,t} = α_{c,h} + μ_{s,c}                                 state level
                        + Σ_{i=0..2} φ_{c,h,i} u_{s,c,t−i}                    recent trajectory
                        + Σ_{m=1..2} [γ_m sin(2π m w_t/52.18) + δ_m cos(…)]   season
                        + Σ_{k∈R(c)} Σ_{ℓ=0..3} [ β_{c,k,ℓ,h} Z^loc_{s,k,t−ℓ} + β'_{c,k,ℓ,h} Z^nat_{k,t−ℓ} ]   searches
                        + λ_{c,h} · W_{s,c,t}                                 other early signals (wastewater, ER→admissions)
                        + ε
```

R(c) = topics plausibly related to c (from the catalog) plus any topic whose surge led c by 1–3 weeks in the
training data (cross-correlation of de-seasonalised series, training years only).

Two estimators, combined:

1. **Elastic net** (interpretable; the β's say which searches drive the forecast):
   `min  Σ (Δu − ŷ)² + λ[ α‖β‖₁ + (1−α)‖β‖²₂ ]`, λ and α picked by rolling-origin cross-validation.
2. **Gradient-boosted trees** (catches non-linear effects such as "surge matters only above a threshold").

Final forecast = weighted average, with weights w ∝ 1 / backtest error, recomputed every refit.

**Uncertainty:** an 80% range from the spread of held-out errors at that horizon (split conformal):
`[ ŷ + q_{0.1}(e_h),  ŷ + q_{0.9}(e_h) ]`, where e_h are backtest residuals, scaled by recent volatility.

## 5. Tier 2: reported cases (NNDSS)

Weekly cases are counts, often small, so a negative binomial model, pooled across states with a shared search
effect:

```
n_{s,c,t+h} ~ NegBin( mean μ, dispersion θ_c )

log μ_{s,c,t+h} = log Pop_s + α_{s,c} + season_c(w_{t+h})
                + ρ_{c,h} · log(1 + n_{s,c,t})
                + Σ_{k∈R(c)} Σ_ℓ β_{c,k,ℓ,h} Z_{s,k,t−ℓ}

α_{s,c} ~ Normal(ᾱ_c, τ²)      state intercepts shrink toward the national level when a state has few cases
```

**Late reporting:** recent weeks are incomplete when first published. We store each weekly release, estimate the
share of eventual cases reported d weeks after the fact, π_{c,d}, and correct: n̂_true = n_obs / π_{c,d}.

**Cases to hospital burden:** expected admissions = h_c × predicted cases, where h_c is the share of cases
hospitalised for that disease, taken from CDC published figures (e.g. FoodNet for foodborne illness), each value
cited in the code.

## 6. Tier 3: coarse outcomes, scaled down to states and weeks

**National weekly outcome** (e.g. ER visits for bronchiolitis). Fit the Tier 1 model nationally to get the
search effect β_c, then share the national forecast out to states by their baseline share and their *relative*
surge:

```
Ŷ_{US,c,t+h}  from the national model

Ŷ_{s,c,t+h} = Ŷ_{US,c,t+h} ·  S_{s,c} · exp( β_c · Z^loc_{s,c,t} )  /  Σ_{s'} S_{s',c} · exp( β_c · Z^loc_{s',c,t} )
```

S_{s,c} = the state's usual share of that burden (population × prevalence from PLACES, or its share of Medicare
discharges for matching diagnosis groups).

**Monthly outcome** (mental-health ER, overdose deaths): fit monthly, then split months into weeks in proportion
to that month's weekly search index, adjusted so weeks add up to the month (Denton method).

**Deaths as a stand-in for events** (heart attack, stroke; weekly by state 2020–2023): estimate the search
effect on deaths, assuming short-term ups and downs in deaths track ups and downs in admissions. Admissions are
then baseline admissions × exp(β·Z). We label these as estimated from deaths.

**Yearly hospital data** (Medicare discharges per hospital by condition, 2022–2024): sets each hospital's
baseline level and share (§8). It is too coarse to learn weekly search effects from.

## 7. Tier 4: no outcome data, borrow from similar issues

The search effect for an issue with no data is borrowed from issues in the same group that do have data, using a
hierarchical (partial-pooling) model fitted across Tiers 1–3:

```
β_c ~ Normal( β̄_{g(c)}, τ²_{g(c)} )
```

With plenty of data, an issue's β is its own estimate; with none, it is the group average β̄_g, and its
uncertainty includes τ²_g, so the range is wide. This is the "fall back to the simpler model" done smoothly rather
than as an on/off switch.

Expected extra burden from a surge:

```
baseline  b_{s,c,w} = A_{s,c} · p_c(w)
          A_{s,c} = yearly admissions for c in state s
                    (Medicare discharges for matching diagnosis groups × all-payer/Medicare ratio from hospital cost reports)
          p_c(w)  = week-of-year profile (from that topic's normal search seasonality; flat if none)

excess    E_{s,c,t+h} = b_{s,c,w_{t+h}} · ( exp( β̄_{g(c)} · Z_{s,c,t} ) − 1 )
```

Tier 4 results are always shown as "search surge, hospital effect estimated, not validated".

## 8. Total load, consistency, and individual hospitals

### 8.1 Total-load model (all causes, Tier 1)

The one weekly hospital measure that covers every cause: occupancy O_{s,t} = inpatient beds occupied / inpatient
beds (NHSN, weekly, every state, Aug 2020 to now, gap May–Oct 2024), and the same for ICU.

```
logit O_{s,t+h} − logit O_{s,t} = α_h + μ_s + AR + season
                                 + Σ_k Σ_ℓ β_{k,ℓ,h} Z_{s,k,t−ℓ}              all ≈150 topics
                                 + Σ_c κ_{c,h} · ΔŶ_{s,c,t+h}                 Tier 1–2 forecasts as inputs
```

With ≈150 topics × 4 lags, use the **group lasso** (each topic's lags form one group, so whole topics are kept or
dropped):

```
min  Σ (residual)²  +  λ Σ_k √L · ‖β_{k,·,h}‖₂
```

Each topic's **contribution** to the forecast, β_k·Z_k, gives the explanation the app shows: "beds expected 4 points
fuller, mainly from flu, norovirus and heat-illness searches."

### 8.2 Making the pieces agree

Issue-level forecasts (in admissions) should add up to roughly the predicted change in total load (in admissions,
via beds ÷ average length of stay). The trusted pieces (Tiers 1–2) are kept as they are; the less certain pieces
(Tiers 3–4) are scaled to fill whatever gap is left:

```
gap_{s,t+h}  = ΔTotal_{s,t+h} − Σ_{c∈T1,T2} E_{s,c,t+h}
scale        = clip( gap / Σ_{c∈T3,T4} E_{s,c,t+h},  0, 1 )
E'_{s,c,t+h} = scale · E_{s,c,t+h}            for c in Tiers 3–4
```

### 8.3 Down to an individual hospital

```
Ŷ_{j,c,t+h} = π_{j,c} · Ŷ_{s(j),c,t+h}

π_{j,c} = hospital j's share of the state's discharges for issue group c
          (Medicare data by diagnosis group for specific issues; cost-report total discharges for all causes)
```

Refinements: (1) where sub-state ER data exists (NSSP county / health service area), weight each hospital by the
areas its patients come from (Medicare service-area file, patients by ZIP); (2) for respiratory illness and
occupancy, check and adjust π against the hospital-level HHS data (weekly, 2020–2024).

## 9. Testing, and when a piece is switched off

- **Rolling-origin backtests:** train on data before a cut-off, forecast the next 1–4 weeks, move the cut-off
  forward a week, repeat across every season in the search window (≈2022–2026). No future data is ever used.
- **Score:** weighted interval score (WIS, the scoring rule CDC uses for forecasting challenges) and absolute
  error; 80% range coverage should be close to 80%.
- **Skill vs. the fallback:** `skill = 1 − WIS_model / WIS_fallback`. A piece is used only if skill > 0 on
  held-out seasons; otherwise its fallback is used and the app says so.
- **Live monitoring:** if a piece's live error over the last 8 weeks is more than 1.5× its backtest error, switch
  it back to its fallback until it recovers. This guards against what sank Google Flu Trends in 2012–13, when
  searches drifted away from illness.
- **Refit weekly**, so the search effects adapt as search habits change.

## 10. Known limits

- Search history only goes back ~5 years (Google's window), so search effects are learned from ~4–5 seasons.
- Reported cases (Tier 2) lag the illness and miss people who never get tested.
- Tier 3 national and death-based effects assume states and admissions behave like the national figures and deaths.
- Tier 4 effects are borrowed, not measured: useful as an early warning, not as a number to staff to.
- Without Google API access the pipeline can only run on synthetic demo search data, which can't validate anything.

## 11. Build order

1. **Data:** load the unused NHSN columns (occupancy, ICU, age groups); add ARI, NNDSS weekly, RSV-NET, the
   national ER condition series, mental-health ER, overdose deaths, weekly deaths by cause 2020–2023, and the HHS
   hospital-level file; survey all 50 state health departments for downloadable weekly ER/syndrome data.
2. **Topic catalog** (~150 topics, queries, groups, ICD-10 mapping) and the surge/volume features (§2), running on
   demo data until Google access arrives.
3. **Backtest harness** with WIS and the fallback rule (§9).
4. **Tier models** in order 1 → 2 → 3 → 4 (§4–7), then the total-load model and reconciliation (§8).
5. **Hospital allocation** (§8.3).
6. **App**: the state page shows the ranked list of what's coming (layout still to be decided).
