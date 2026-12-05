import { useEffect, useState } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { api, MODEL_LABELS, type DmaOutlook, type OutlookTopic } from '../api'
import Sparkline from '../components/Sparkline'
import TopicChart from '../components/TopicChart'
import { fmt, fmtInt, useLoad } from '../hooks'
import { saveDma } from '../selection'

const shortDate = (d: string) => new Date(d + 'T00:00:00').toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
const signed = (v: number, digits = 0) => `${v > 0 ? '+' : ''}${fmt(v, digits)}`

/** One media market: what people are searching for, and what the model expects hospitals to see. */
export default function DmaDashboard() {
  const { code = '' } = useParams()
  const dma = Number(code)
  const nav = useNavigate()
  const arrived = (useLocation().state as { arrived?: boolean } | null)?.arrived ?? false
  const d = useLoad(() => api.outlook(dma), [dma])
  const list = useLoad(() => api.dmas(), [])
  const [selected, setSelected] = useState<string | null>(null)
  useEffect(() => { if (dma) saveDma(dma) }, [dma])
  useEffect(() => { setSelected(null) }, [dma])

  if (d.error) return <div className="page"><p className="error">{d.error} <Link to="/?pick">Choose a market</Link></p></div>
  if (!d.data) return <div className="page"><p className="muted">Loading…</p></div>
  const o = d.data
  const demo = o.search_source?.source === 'demo'
  const surging = [...o.topics].filter((t) => t.Z !== null).sort((a, b) => (b.Z ?? 0) - (a.Z ?? 0))
  const focus = selected ?? surging[0]?.topic

  return (
    <div className={`page dash ${arrived ? 'arrive' : ''}`}>
      <header className="dash-head">
        <div>
          <h1>{o.dma.name}</h1>
          <p className="muted">
            Searches through the week of {shortDate(o.latest_search_week)} · {fmtInt(o.dma.population)} people · {o.dma.states.split(',').join(', ')}
          </p>
        </div>
        <label className="field">
          <span>Media market</span>
          <select value={dma} onChange={(e) => nav(`/dma/${e.target.value}`)}>
            {(list.data?.dmas ?? []).map((x) => <option key={x.dma} value={x.dma}>{x.name}</option>)}
          </select>
        </label>
      </header>

      <WhatsComing topics={o.topics} focus={focus} onPick={setSelected} />
      {focus && <TopicPanel dma={dma} topicKey={focus} demo={demo} />}

      <div className="dash-grid top">
        <LoadCard o={o} />
        <DriversCard o={o} onPick={setSelected} />
      </div>
      <p className="muted small dash-foot">
        Search data: {o.search_source?.label ?? 'none'}. Hospital outcomes: CDC NHSN admissions and bed occupancy, CDC NSSP ER visits,
        CDC NNDSS reported cases, CMS Medicare discharges. <Link to="/models">How each piece is tested</Link>
      </p>
    </div>
  )
}

// ------------------------------------------------------------------ total load
function LoadCard({ o }: { o: DmaOutlook }) {
  const l = o.load
  if (!l) return <section className="card"><h2>Hospital load</h2><p className="empty">No bed data for this market's state.</p></section>
  const last = l.forecast.at(-1)
  const states = l.states.join(' + ')
  return (
    <section className="card">
      <h2>Hospital load <span className="muted small">all causes, {states}</span></h2>
      <div className="load-row">
        <div><span className="muted small">Inpatient beds full, week of {shortDate(l.origin_week)}</span><strong className="big">{fmt(l.now, 1)}%</strong></div>
        {last && <div><span className="muted small">Expected by {shortDate(last.target_week)}</span><strong className="big">{fmt(last.predicted, 1)}%</strong>
          <span className="muted small">likely {fmt(last.lo80, 1)}–{fmt(last.hi80, 1)}%</span></div>}
      </div>
      <div className="fc-strip slim">
        {l.forecast.map((f) => <div key={f.h}><span className="muted small">{f.h} wk</span><strong>{fmt(f.predicted, 1)}%</strong></div>)}
      </div>
      {l.beds > 0 && <p className="small">≈ {fmtInt(l.beds * l.now / 100)} of {fmtInt(l.beds)} beds in this market's hospitals are in use at that rate.</p>}
      <p className="muted small">Method: {MODEL_LABELS[l.model ?? ''] ?? l.model}, the one that did best on held-out seasons. Searches across every topic are offered to this model; it only keeps them where they cut the error.</p>
    </section>
  )
}

function DriversCard({ o, onPick }: { o: DmaOutlook; onPick: (k: string) => void }) {
  const max = Math.max(1, ...o.drivers.map((x) => x.excess_adm_h1))
  return (
    <section className="card">
      <h2>Expected extra admissions next week <span className="muted small">vs normal for this time of year</span></h2>
      {o.drivers.length === 0 ? <p className="empty">Nothing is running above normal.</p> : (
        <div className="drivers">
          {o.drivers.map((x) => (
            <button key={x.topic} className="driver" onClick={() => onPick(x.topic)}>
              <span className="d-label">{x.label}</span>
              <span className="d-bar"><i style={{ width: `${(x.excess_adm_h1 / max) * 100}%` }} className={x.tier === 4 ? 'est' : ''} /></span>
              <span className="d-val">+{fmtInt(x.excess_adm_h1)}</span>
            </button>
          ))}
        </div>
      )}
      <p className="muted small"><i className="key solid" /> forecast from hospital or case data <i className="key est" /> estimated from similar issues (no outcome data)</p>
    </section>
  )
}

// ------------------------------------------------------------------ the search-driven list
function TierBadge({ t }: { t: OutlookTopic }) {
  if (t.tier === 4 && t.unit === 'admissions') return <span className="badge est" title="No outcome data for this issue: the search effect is borrowed from similar issues">Estimated</span>
  if (t.unit === null) return <span className="badge none" title="No hospital baseline for this issue">Search only</span>
  if (t.validated) return <span className="badge ok" title="Forecast tested on held-out seasons; adding searches cut the error">Forecast · search helps</span>
  return <span className="badge plain" title="Forecast tested on held-out seasons; searches didn't cut the error here, so the search-free version is used">Forecast · no search gain</span>
}

function Effect({ t }: { t: OutlookTopic }) {
  if (t.pred_h1 === null || t.now === null) return <span className="muted small">No hospital baseline. Watch the trend.</span>
  if (t.unit === 'pct') return <span>ER visits {fmt(t.now, 1)}% → <strong>{fmt(t.pred_h4, 1)}%</strong> in 4 wk</span>
  if (t.unit === 'cases') {
    const adm = t.excess_adm_h1
    return <span>≈ {fmt(t.now, 1)} cases/wk → <strong>{fmt(t.pred_h4, 1)}</strong> in 4 wk{adm !== null ? <span className="muted small"> · {signed(adm, 1)} adm vs normal</span> : null}</span>
  }
  const ex = t.excess_adm_h1
  return <span>≈ <strong>{fmtInt(t.pred_h1)}</strong> admissions next wk{t.normal_h1 !== null ? <span className="muted small"> (normally {fmtInt(t.normal_h1)})</span> : null}{ex !== null && Math.abs(ex) >= 1 ? <span className={ex > 0 ? 'up' : 'down'}> {signed(ex)}</span> : null}</span>
}

function WhatsComing({ topics, focus, onPick }: { topics: OutlookTopic[]; focus?: string; onPick: (k: string) => void }) {
  const [view, setView] = useState<'surge' | 'volume'>('surge')
  const [showAll, setShowAll] = useState(false)
  const sorted = [...topics].filter((t) => t.Z !== null)
    .sort((a, b) => view === 'surge' ? (b.Z ?? 0) - (a.Z ?? 0) : (b.V ?? 0) - (a.V ?? 0))
  const shown = showAll ? sorted : sorted.slice(0, 10)
  return (
    <section className="card">
      <div className="controls spread">
        <h2>What people here are searching for</h2>
        <div className="segmented small">
          <button className={view === 'surge' ? 'active' : ''} onClick={() => setView('surge')}>Surging now</button>
          <button className={view === 'volume' ? 'active' : ''} onClick={() => setView('volume')}>Most searched</button>
        </div>
      </div>
      <p className="muted small">
        {view === 'surge'
          ? 'Ranked by surge: how unusual this week\'s searching is compared with what\'s normal here for this time of year (0 = normal, 3+ = a big surge).'
          : 'Ranked by share of all health-related searching in this market this week.'}
        {' '}Click a row for the detail.
      </p>
      <table className="coming">
        <thead><tr><th>#</th><th>Health issue</th><th>Surge</th><th>Searches, last 16 wk</th><th>Share</th><th>What the model expects</th><th /></tr></thead>
        <tbody>
          {shown.map((t, i) => (
            <tr key={t.topic} className={`clickable ${focus === t.topic ? 'hl' : ''}`} onClick={() => onPick(t.topic)}>
              <td className="muted">{i + 1}</td>
              <td><strong>{t.label}</strong><div className="muted small">{t.group_label}</div></td>
              <td><span className={`surge ${(t.Z ?? 0) >= 3 ? 'hot' : (t.Z ?? 0) >= 1.5 ? 'warm' : ''}`}>{fmt(t.Z, 1)}</span></td>
              <td className="spark-cell">{t.spark && <Sparkline history={t.spark} forecast={[]} width={140} height={30} />}</td>
              <td className="small">{fmt((t.V ?? 0) * 100, 1)}%</td>
              <td><Effect t={t} /></td>
              <td><TierBadge t={t} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      {sorted.length > 10 && <button className="link small" onClick={() => setShowAll(!showAll)}>{showAll ? 'Show top 10' : `Show all ${sorted.length} issues`}</button>}
    </section>
  )
}

// ------------------------------------------------------------------ one topic in detail
function TopicPanel({ dma, topicKey, demo }: { dma: number; topicKey: string; demo: boolean }) {
  const d = useLoad(() => api.topic(dma, topicKey), [dma, topicKey])
  if (!d.data) return <section className="card"><p className="muted">{d.error ?? 'Loading…'}</p></section>
  const t = d.data
  const o = t.outlook
  const skill1 = t.skill?.['1']
  const gain = skill1 && skill1.ar_search !== undefined && skill1.ar !== undefined ? (skill1.ar_search - skill1.ar) * 100 : null
  const where = t.outcome_level === 'dma' ? 'this market' : t.outcome_geo ? `${t.outcome_geo} (state level)` : ''
  return (
    <section className="card">
      <div className="controls spread">
        <h2>{t.topic.label} <span className="muted small">{t.topic.group}</span></h2>
        <TierBadge t={o} />
      </div>
      <p className="muted small">Searches tracked: {t.topic.queries.map((q) => `“${q}”`).join(', ')}</p>
      <TopicChart d={t} demo={demo} />
      <div className="explain">
        {o.tier === 1 && <p>Trained on weekly {t.outcome_label?.toLowerCase()} for {where}. The forecast uses recent weeks, the time of year and this topic's searches.</p>}
        {o.tier === 2 && <p>Trained on weekly reported cases for {where}; cases are shared out to this market by population and how much more it is searching than the rest of the state.</p>}
        {o.tier === 4 && o.unit === 'admissions' && <p>No weekly outcome data exists for this issue. The size of the hospital effect is borrowed from similar issues where we can measure it, applied to this market's usual {fmtInt((o.now ?? 0) * 52)} admissions a year (Medicare data scaled to all patients). Treat it as an early warning, not a number to staff to.</p>}
        {o.unit === null && <p>No outcome data and no specific diagnosis group to size it, so only the search surge is shown.</p>}
        {gain !== null && (
          <p className="small">Held-out test, 1 week ahead: {fmt(skill1!.ar_search * 100, 0)}% more accurate than "same as now" with searches,
            {' '}{fmt(skill1!.ar * 100, 0)}% without them (searches {gain >= 0 ? 'add' : 'cost'} <strong>{fmt(Math.abs(gain), 0)} points</strong>).
            {' '}Used for this forecast: {MODEL_LABELS[t.chosen?.['1'] ?? ''] ?? t.chosen?.['1']}.</p>
        )}
      </div>
    </section>
  )
}
