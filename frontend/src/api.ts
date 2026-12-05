// Typed access to the FastAPI backend (backend/htm/api/main.py).

export interface Condition {
  key: string
  label: string
  terms: string[]
  weekly_targets: string[]
  places_measure: string | null
  drgs: number[]
}
export interface Target { key: string; label: string }
export interface StateInfo { abbr: string; name: string; fips: string }

export interface Meta {
  conditions: Condition[]
  targets: Target[]
  states: StateInfo[]
  models: Record<string, Record<string, unknown>>
  trends: {
    tasks: { kind: string; status: string; count: number; cost: number }[]
    collected: boolean
    source: { source: 'google' | 'dataforseo' | 'demo'; label: string; note: string; built_at: string | null; weeks?: [string, string] | null } | null
    google: { configured: boolean; base_url: string; requests_saved: number; requests_planned: number }
  }
  data_through: string | null
}

export interface MapValue {
  state: string
  value: number | null
  [k: string]: string | number | null
}
export interface MapLayer { layer: string; label?: string; values: MapValue[] }

export interface WeeklyPoint { week_end: string; actual: number }
export interface SearchPoint { week_end: string; search_index: number }
export interface BacktestPoint { target_week: string; [model: string]: string | number | null }
export interface ForecastRow {
  h: number; model: string; origin_week: string; target_week: string
  last_value: number; predicted: number; lo80: number; hi80: number
}
export interface MetricRow { h: number; model: string; mae: number }
export interface StateWeekly {
  state: string; target: string; label: string; condition: string; chosen_model: string | null
  history: WeeklyPoint[]; search: SearchPoint[]; backtest: BacktestPoint[]
  forecast: ForecastRow[]; metrics: MetricRow[]
}

export interface PrevalenceRow {
  condition: string; label: string; data_year: number; prevalence: number
  national_rank: number; states: number; predicted: number | null; model: string | null
  history: { data_year: number; prevalence: number }[]
}

export interface HospitalRow {
  ccn: string; name: string; city: string; hospital_type: string
  beds: number | null; overall_rating: string | null
  last_year: number | null; projected: number | null
}

export interface HospitalDetail {
  hospital: Record<string, string | number | null>
  conditions: {
    condition: string; label: string
    history: { year: number; discharges: number }[]
    projection: { year: number; predicted: number; model: string }[]
  }[]
  model: Record<string, unknown>
}

export interface SeriesSummary {
  target: string; label: string; unit: 'adm' | 'pct'
  latest_week: string; latest: number
  forecast: { h: number; target_week: string; predicted: number; lo80: number; hi80: number; model: string }[]
  trend: 'rising' | 'falling' | 'steady' | 'unknown'; change_pct: number | null
  statewide_latest: number | null; statewide_next: number | null
  spark: { week_end: string; value: number }[]
}
export interface StateSummary {
  state: string; name: string; population: number | null; data_through: string | null
  respiratory: { condition: string; label: string; admissions: SeriesSummary | null; er: SeriesSummary | null }[]
  chronic: { condition: string; label: string; data_year: number; prevalence: number; us_avg: number; rank: number; states: number }[]
}

export interface DMA { dma: number; name: string; rank: number; population: number; main_state: string; states: string }
export interface LocateResult { dma: DMA; matched: string | null; point: { lon: number; lat: number } | null; method: 'address' | 'zip_or_city' }

export interface OutlookTopic {
  dma: number; topic: string; label: string; group: string; group_label: string; tier: 1 | 2 | 4
  Z: number | null; Zloc: number | null; V: number | null; v_rank: number
  measure: string; unit: 'admissions' | 'pct' | 'cases' | null; now: number | null; normal_h1: number | null
  validated: boolean; model: string | null
  pred_h1: number | null; pred_h2: number | null; pred_h3: number | null; pred_h4: number | null
  lo_h1: number | null; lo_h2: number | null; lo_h3: number | null; lo_h4: number | null
  hi_h1: number | null; hi_h2: number | null; hi_h3: number | null; hi_h4: number | null
  excess_adm_h1: number | null; excess_adm_h2: number | null; excess_adm_h3: number | null; excess_adm_h4: number | null
  spark: number[] | null; queries: string[]
}
export interface DmaOutlook {
  dma: DMA; latest_search_week: string
  search_source: { source: string; label: string; note: string; planted?: { topic: string; dmas: number[] }[] } | null
  groups: Record<string, string>
  load: null | {
    now: number; origin_week: string; beds: number; states: string[]; model: string | null
    forecast: { h: number; target_week: string; predicted: number; lo80: number; hi80: number }[]
    skill: Record<string, Record<string, number>>
  }
  drivers: { topic: string; label: string; tier: number; excess_adm_h1: number; Z: number }[]
  topics: OutlookTopic[]
}
export interface TopicDetail {
  dma: DMA
  topic: { key: string; label: string; group: string; queries: string[] }
  outlook: OutlookTopic
  search: { week_end: string; v: number; Z: number | null }[]
  outcome: { week_end: string; actual: number }[]
  outcome_level: 'dma' | 'state' | null; outcome_geo: string | null; outcome_label: string | null
  forecast: { h: number; target_week: string; predicted: number; lo80: number; hi80: number; model: string; last_value: number; origin_week: string }[]
  backtest: { target_week: string; predicted: number }[]
  chosen: Record<string, string> | null
  skill: Record<string, Record<string, number>> | null
}
export interface DmaHospital { ccn: string; name: string; city: string; state: string; hospital_type: string; beds: number | null; overall_rating: string | null; share: number | null }
export interface HospitalOutlook {
  hospital: Record<string, string | number | null>; overall_share: number
  topics: { topic: string; label: string; tier: number; Z: number | null; share: number; excess_h1: number | null; excess_h2: number | null; excess_h3: number | null; excess_h4: number | null }[]
}
export interface SuperModels {
  info: {
    run_at: string; latest_search_week: string
    series: Record<string, { label: string; chosen: Record<string, string>; skill: Record<string, Record<string, number>> }>
    load: { label: string; chosen: Record<string, string>; skill: Record<string, Record<string, number>> }
    elasticities: { topic: string; group: string; elasticity: number; n: number }[]
    group_elasticity: Record<string, { mean: number; sd: number }>
    overall_elasticity: { mean: number; sd: number }
    surge_persistence: Record<string, number>
  }
  metrics: { series: string; topic: string; kind: string; h: number; model: string; mae: number; n: number; skill: number }[]
}

export interface ModelsResponse {
  m1: { info: Record<string, unknown>; metrics: M1Metric[] }
  m2: { info: Record<string, unknown>; metrics: M2Metric[]; term_correlations: { condition: string; term: string; data_year: number; spearman: number }[] }
  m3: { info: Record<string, unknown>; metrics: M3Metric[] }
}
export interface M1Metric {
  condition: string; target: string; target_label: string; h: number; model: string
  mae: number; n: number; seasons: number; skill_vs_persistence: number
}
export interface M2Metric { condition: string; measure: string; model: string; n: number; r2: number; mae: number }
export interface M3Metric { condition: string; model: string; n: number; mae: number; median_ape: number }

async function get<T>(path: string, params?: Record<string, string | number | undefined>): Promise<T> {
  const qs = params
    ? '?' + new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined).map(([k, v]) => [k, String(v)])).toString()
    : ''
  const res = await fetch(`/api${path}${qs}`)
  if (!res.ok) {
    const detail = await res.json().then((b) => (typeof b?.detail === 'string' ? b.detail : null)).catch(() => null)
    throw new Error(detail ?? `${res.status} ${res.statusText} for ${path}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  meta: () => get<Meta>('/meta'),
  map: (p: { layer: string; target?: string; h?: number; condition?: string }) => get<MapLayer>('/map', p),
  dmas: () => get<{ dmas: DMA[] }>('/dmas'),
  locate: (address: string) => get<LocateResult>('/locate', { address }),
  outlook: (dma: number) => get<DmaOutlook>(`/dmas/${dma}/outlook`),
  topic: (dma: number, key: string) => get<TopicDetail>(`/dmas/${dma}/topics/${key}`),
  dmaHospitals: (dma: number) => get<{ hospitals: DmaHospital[] }>(`/dmas/${dma}/hospitals`),
  hospitalOutlook: (dma: number, ccn: string) => get<HospitalOutlook>(`/dmas/${dma}/hospitals/${ccn}`),
  surgeMap: (topic: string) => get<{ topic: string; label: string; week: string; values: { dma: number; name: string; Z: number | null; V: number | null }[] }>('/surge-map', { topic }),
  topics: () => get<{ groups: Record<string, string>; topics: { key: string; label: string; group: string; queries: string[]; tier: number }[] }>('/topics'),
  superModels: () => get<SuperModels>('/super/models'),
  summary: (state: string) => get<StateSummary>(`/states/${state}/summary`),
  weekly: (state: string, target: string) => get<StateWeekly>(`/states/${state}/weekly`, { target }),
  prevalence: (state: string) => get<{ state: string; conditions: PrevalenceRow[] }>(`/states/${state}/prevalence`),
  hospitals: (state: string, condition?: string) =>
    get<{ state: string; hospitals: HospitalRow[] }>(`/states/${state}/hospitals`, { condition }),
  hospital: (ccn: string) => get<HospitalDetail>(`/hospitals/${ccn}`),
  models: () => get<ModelsResponse>('/models'),
}

export const MODEL_LABELS: Record<string, string> = {
  persistence: 'Same as now',
  ar: 'Recent data + season (no searches)',
  ar_trends: 'Time-series + search data',
  ar_search: 'Recent data + season + searches',
  controls: 'Demographics only',
  trends: 'Search data only',
  controls_trends: 'Demographics + search data',
  last_year: 'Same as last year',
  base: 'Hospital model',
  base_trends: 'Hospital model + search data',
}
