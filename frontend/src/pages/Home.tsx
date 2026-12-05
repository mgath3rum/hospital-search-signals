import { useRef, useState, type FormEvent } from 'react'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import DMAMap, { type MapFocus } from '../components/DMAMap'
import { fmtInt, useLoad } from '../hooks'
import { savedDma, saveDma } from '../selection'

/** First screen: pick your media market. Returning visitors go straight to it. */
export default function Home() {
  const nav = useNavigate()
  const [params] = useSearchParams()
  const list = useLoad(() => api.dmas(), [])
  const [query, setQuery] = useState('')
  const [address, setAddress] = useState('')
  const [finding, setFinding] = useState(false)
  const [findError, setFindError] = useState<string | null>(null)
  const [focus, setFocus] = useState<MapFocus | null>(null)
  const mapRef = useRef<HTMLDivElement>(null)
  const current = savedDma()

  if (current && !params.has('pick') && !focus) return <Navigate to={`/dma/${current}`} replace />

  const findByAddress = async (e: FormEvent) => {
    e.preventDefault()
    if (address.trim().length < 3 || finding) return
    setFinding(true)
    setFindError(null)
    try {
      const r = await api.locate(address.trim())
      mapRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
      setFocus({ dma: r.dma.dma, lon: r.point?.lon, lat: r.point?.lat,
        subtitle: r.method === 'address' ? `Matched ${r.matched}` : `Placed by ${r.matched} (no exact street match)` })
    } catch (err) {
      setFindError(err instanceof Error ? err.message : String(err))
      setFinding(false)
    }
  }
  const arrive = (code: number) => {
    saveDma(code)
    nav(`/dma/${code}`, { state: { arrived: true } })
  }

  const choose = (code: number) => {
    saveDma(code)
    nav(`/dma/${code}`)
  }
  const dmas = list.data?.dmas ?? []
  const q = query.trim().toLowerCase()
  const matches = q ? dmas.filter((d) => d.name.toLowerCase().includes(q) || d.states.toLowerCase().split(',').includes(q)).slice(0, 8) : []

  return (
    <div className="page picker">
      <h1>Where is your hospital?</h1>
      <p className="lede">
        Google Trends reports searches by media market (DMA). Enter your hospital's address and we'll find its market,
        then show which health issues people there are searching for more than usual, and what the model expects that to
        mean for hospitals over the next four weeks.
      </p>
      <form className="address-form" onSubmit={findByAddress}>
        <input autoFocus value={address} onChange={(e) => setAddress(e.target.value)} disabled={!!focus}
          placeholder="Hospital address, e.g. 55 Fruit St, Boston, MA 02114" aria-label="Hospital address" />
        <button type="submit" className="primary" disabled={finding || address.trim().length < 3}>
          {finding ? <><span className="spinner" /> Finding…</> : 'Find my market'}
        </button>
      </form>
      {findError && <p className="error small">{findError}</p>}
      <p className="muted small">The address is sent to the US Census Bureau's free geocoder to place it on the map; it isn't stored.</p>
      <div className="picker-row">
        <div className="search-box">
          <input value={query} disabled={!!focus} onChange={(e) => setQuery(e.target.value)} placeholder="Or type a market name, e.g. Boston or TX"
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
      <div className="card picker-map" ref={mapRef}>
        <DMAMap mode="plain" selected={current ?? undefined} onSelect={(code) => setFocus({ dma: code })} focus={focus} onFocusDone={arrive} />
      </div>
      <p className="muted small">206 media markets in the lower 48 states. Alaska and Hawaii aren't in the boundary file yet.</p>
    </div>
  )
}
