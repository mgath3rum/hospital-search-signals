import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { api } from './api'
import { MetaContext, useLoad } from './hooks'
import { savedDma } from './selection'

export default function App() {
  const meta = useLoad(() => api.meta(), [])
  useLocation() // re-render on navigation so the saved state below stays current
  const mine = savedDma()
  return (
    <>
      <header className="topbar">
        <NavLink to="/" className="brand">Hospital Search Signals</NavLink>
        <nav>
          {mine && <NavLink to={`/dma/${mine}`}>My market</NavLink>}
          <NavLink to="/surge">Surge map</NavLink>
          <NavLink to="/models">How it's tested</NavLink>
        </nav>
        <NavLink to="/?pick" className="muted small">{mine ? 'Change market' : 'Choose market'}</NavLink>
      </header>
      {meta.data && !meta.data.trends.collected && (
        <div className="banner">
          No search data yet. Every model runs without it. Run <code>python -m htm trends demo</code> to try the pipeline with
          synthetic data, or connect the Google Trends API (see the README).
        </div>
      )}
      {meta.data?.trends.source?.source === 'demo' && (
        <div className="banner demo">
          <strong>Demo mode:</strong> search data is synthetic (built from real outcome data plus noise and a few planted outbreaks) until
          the Google Trends API is connected. Hospital, ER and case data are real. Gains from searches here are built in and are <strong>not real findings</strong>.
        </div>
      )}
      {meta.error && <div className="page"><p className="error">Can't reach the API ({meta.error}). Start it with <code>python -m htm serve</code>.</p></div>}
      {meta.data && (
        <MetaContext.Provider value={meta.data}>
          <Outlet />
        </MetaContext.Provider>
      )}
    </>
  )
}
