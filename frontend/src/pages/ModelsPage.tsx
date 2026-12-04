import { api, MODEL_LABELS } from '../api'
import { fmt, useLoad, useMeta } from '../hooks'

const pct = (v: number | null | undefined) => (v === null || v === undefined || Number.isNaN(v) ? '—' : `${v > 0 ? '+' : ''}${fmt(v * 100, 0)}%`)
const TIER_TEXT: Record<string, string> = {
  er: 'Tier 1 · weekly ER data, by market',
  adm: 'Tier 1 · weekly hospital admissions, by state',
  load: 'Tier 1 · weekly bed occupancy, by state',
  cases: 'Tier 2 · weekly reported cases, by state',
}

export default function ModelsPage() {
  const meta = useMeta()
  const d = useLoad(() => api.superModels(), [])
  const topics = useLoad(() => api.topics(), [])
  if (d.error) return <div className="page"><p className="error">{d.error}</p></div>
  if (!d.data) return <div className="page"><p className="muted">Loading…</p></div>
  const { info } = d.data
  const series = [...Object.entries(info.series), ['load|all', info.load] as const]
  const demo = meta.trends.source?.source === 'demo'
  const groups = topics.data?.groups ?? {}
  const t4 = (topics.data?.topics ?? []).filter((t) => t.tier === 4)

  return (
    <div className="page">
      <h1>How each piece of the model is tested</h1>
      <p className="lede">
        Every issue gets the richest model its data supports. Each one is trained on earlier seasons and scored on
        seasons it never saw, against two fallbacks: the same model <em>without</em> searches, and “same as now”. The
        version with the lowest error is the one used, at each horizon.
        {demo && <> <strong>Search data here is synthetic and partly built from the outcomes</strong>, so the gains from searches below show how the test works, not real results.</>}
      </p>

      <section className="card">
        <h2>Tiers 1 and 2: issues with weekly outcome data</h2>
        <p className="muted small">Skill = how much smaller the error is than “same as now” on held-out seasons (Aug 2024 – now). Higher is better; the model used at each horizon is bold and underlined.</p>
        <table>
          <thead><tr><th>Outcome</th><th>Data</th><th>Model</th>{[1, 2, 3, 4].map((h) => <th key={h}>{h} wk</th>)}</tr></thead>
          <tbody>
            {series.flatMap(([key, s]) => {
              const kind = key.split('|')[0]
              const models = ['ar_search', 'ar']
              return models.map((m, i) => (
                <tr key={key + m}>
                  {i === 0 && <td rowSpan={models.length}>{s.label}</td>}
                  {i === 0 && <td rowSpan={models.length} className="small muted">{TIER_TEXT[kind]}</td>}
                  <td className="small">{MODEL_LABELS[m]}</td>
                  {[1, 2, 3, 4].map((h) => {
                    const v = s.skill?.[String(h)]?.[m]
                    const used = s.chosen?.[String(h)] === m
                    return <td key={h} className={v === undefined ? '' : v > 0 ? 'up-good' : 'down-bad'} style={{ fontWeight: used ? 700 : 400, textDecoration: used ? 'underline' : 'none' }}>{pct(v)}</td>
                  })}
                </tr>
              ))
            })}
          </tbody>
        </table>
        <p className="muted small">Where neither beats “same as now” at a horizon, “same as now” is used.</p>
      </section>

      <section className="card">
        <h2>Tier 4: issues with no outcome data</h2>
        <p className="muted small">
          The search effect (how much a one-unit surge raises next week's outcome, as a proportion) is measured on the tier 1–2 issues and
          averaged by group. Issues with no data borrow their group's average, or the overall average if the group has none. Surges fade:
          on average {fmt((info.surge_persistence['1'] ?? 0) * 100, 0)}% of a surge is still there a week later, {fmt((info.surge_persistence['4'] ?? 0) * 100, 0)}% after four.
        </p>
        <table>
          <thead><tr><th>Group</th><th>Search effect</th><th>Spread</th><th>Measured on</th></tr></thead>
          <tbody>
            {Object.entries(info.group_elasticity).map(([g, v]) => (
              <tr key={g}><td>{groups[g] ?? g}</td><td>{fmt(v.mean, 2)}</td><td>± {fmt(v.sd, 2)}</td>
                <td className="small">{info.elasticities.filter((e) => e.group === g).map((e) => e.topic).join(', ')}</td></tr>
            ))}
            <tr className="hl"><td>All groups</td><td>{fmt(info.overall_elasticity.mean, 2)}</td><td>± {fmt(info.overall_elasticity.sd, 2)}</td><td /></tr>
          </tbody>
        </table>
        <p className="small"><strong>Borrowing for {t4.length} issues:</strong> {t4.map((t) => t.label).join(', ')}.</p>
      </section>
    </div>
  )
}
