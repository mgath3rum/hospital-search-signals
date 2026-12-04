import { useState } from 'react'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import DMAMap from '../components/DMAMap'
import { fmtInt, useLoad } from '../hooks'
import { savedDma, saveDma } from '../selection'

/** First screen: pick your media market. Returning visitors go straight to it. */
export default function Home() {
  const nav = useNavigate()
  const [params] = useSearchParams()
  const list = useLoad(() => api.dmas(), [])
  const [query, setQuery] = useState('')
  const current = savedDma()

  if (current && !params.has('pick')) return <Navigate to={`/dma/${current}`} replace />

  const choose = (code: number) => {
    saveDma(code)
    nav(`/dma/${code}`)
  }
  const dmas = list.data?.dmas ?? []
  const q = query.trim().toLowerCase()
  const matches = q ? dmas.filter((d) => d.name.toLowerCase().includes(q) || d.states.toLowerCase().split(',').includes(q)).slice(0, 8) : []

  return (
    <div className="page picker">
      <h1>Which media market is your hospital in?</h1>
      <p className="lede">
        Google Trends reports searches by media market (DMA). Pick yours to see which health issues people there are
        searching for more than usual, and what the model expects that to mean for hospitals over the next four weeks.
      </p>
      <div className="picker-row">
        <div className="search-box">
          <input autoFocus value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Type a city or state, e.g. Boston or TX"
            onKeyDown={(e) => { if (e.key === 'Enter' && matches[0]) choose(matches[0].dma) }} aria-label="Search media markets" />
          {matches.length > 0 && (
            <ul className="search-results">
              {matches.map((d) => (
                <li key={d.dma}><button onClick={() => choose(d.dma)}>{d.name} <span className="muted small">{fmtInt(d.population)} people · {d.states}</span></button></li>
              ))}
            </ul>
          )}
        </div>
        <span className="muted">or click it on the map</span>
      </div>
      <div className="card picker-map">
        <DMAMap mode="plain" selected={current ?? undefined} onSelect={choose} />
      </div>
      <p className="muted small">206 media markets in the lower 48 states. Alaska and Hawaii aren't in the boundary file yet.</p>
    </div>
  )
}
