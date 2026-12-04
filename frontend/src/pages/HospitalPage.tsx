import { Link, useParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, MODEL_LABELS } from '../api'
import { fmtInt, useLoad, useMeta } from '../hooks'

export default function HospitalPage() {
  const { ccn = '' } = useParams()
  const meta = useMeta()
  const d = useLoad(() => api.hospital(ccn), [ccn])
  if (d.error) return <div className="page"><p className="error">{d.error}</p></div>
  if (!d.data) return <div className="page"><p className="muted">Loading…</p></div>
  const h = d.data.hospital
  const state = meta.states.find((s) => s.abbr === h.state)
  return (
    <div className="page">
      <p className="crumbs"><Link to="/">My market</Link> / {state?.name} / {String(h.name)}</p>
      <h1>{String(h.name)}</h1>
      <p className="muted">{[h.city, h.state].join(', ')} · {String(h.hospital_type)} · {h.beds ? `${fmtInt(h.beds as number)} beds` : 'beds not reported'} · CMS rating {h.overall_rating ?? 'n/a'} · CCN {String(h.ccn)}</p>
      {d.data.conditions.length === 0 && <p className="empty">No modelled condition has 11+ Medicare discharges here, so CMS doesn't report it.</p>}
      <div className="grid-3">
        {d.data.conditions.map((c) => {
          const rows = [
            ...c.history.map((x) => ({ year: String(x.year), actual: x.discharges })),
            ...c.projection.map((x) => ({ year: `${x.year} (proj.)`, projected: Math.round(x.predicted) })),
          ]
          return (
            <section className="card" key={c.condition}>
              <h3>{c.label}</h3>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={rows} margin={{ top: 4, right: 4, left: -16, bottom: 0 }}>
                  <CartesianGrid stroke="var(--grid)" vertical={false} />
                  <XAxis dataKey="year" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="actual" name="Medicare discharges" fill="var(--ink-2)" isAnimationActive={false} />
                  <Bar dataKey="projected" name="Projected" fill="var(--accent)" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
              {c.projection[0] && <p className="muted small">Projection: {MODEL_LABELS[c.projection[0].model] ?? c.projection[0].model}</p>}
            </section>
          )
        })}
      </div>
    </div>
  )
}
