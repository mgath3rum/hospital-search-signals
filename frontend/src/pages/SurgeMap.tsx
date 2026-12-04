import { useNavigate, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import DMAMap from '../components/DMAMap'
import { fmt, useLoad } from '../hooks'

/** Where is a given health issue surging in searches right now? */
export default function SurgeMap() {
  const nav = useNavigate()
  const [params, setParams] = useSearchParams()
  const topic = params.get('topic') ?? 'flu'
  const topics = useLoad(() => api.topics(), [])
  const m = useLoad(() => api.surgeMap(topic), [topic])
  const values: Record<number, number | null> = Object.fromEntries((m.data?.values ?? []).map((v) => [v.dma, v.Z]))
  const ranked = [...(m.data?.values ?? [])].filter((v) => v.Z !== null).sort((a, b) => (b.Z ?? 0) - (a.Z ?? 0))
  const groups = topics.data?.groups ?? {}
  return (
    <div className="page">
      <h1>Where is it surging?</h1>
      <div className="controls">
        <select value={topic} onChange={(e) => setParams({ topic: e.target.value })}>
          {Object.entries(groups).map(([g, label]) => (
            <optgroup key={g} label={label}>
              {(topics.data?.topics ?? []).filter((t) => t.group === g).map((t) => <option key={t.key} value={t.key}>{t.label}</option>)}
            </optgroup>
          ))}
        </select>
        {m.data && <span className="muted small">Searches in the week ending {m.data.week}</span>}
      </div>
      <div className="grid-2">
        <section className="card">
          <h2>Search surge: {m.data?.label}</h2>
          <DMAMap values={values} format={(v) => `surge ${fmt(v, 1)}`} onSelect={(c) => nav(`/dma/${c}`)} />
        </section>
        <section className="card">
          <h2>Biggest surges</h2>
          <ol className="ranking">
            {ranked.slice(0, 40).map((r, i) => (
              <li key={r.dma} onClick={() => nav(`/dma/${r.dma}`)}>
                <span className="rank">{i + 1}</span>
                <span className="name">{r.name}</span>
                <span className="val">{fmt(r.Z, 1)}</span>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </div>
  )
}
