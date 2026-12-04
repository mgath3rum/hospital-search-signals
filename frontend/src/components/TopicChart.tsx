import { Area, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { TopicDetail } from '../api'
import { fmt } from '../hooks'

interface Row { week: string; search?: number; actual?: number; backtest?: number; forecast?: number; band?: [number, number] }

/** Search interest (right axis) against the outcome the model forecasts (left axis), with backtest and forecast. */
export default function TopicChart({ d, demo }: { d: TopicDetail; demo: boolean }) {
  const rows = new Map<string, Row>()
  const row = (w: string) => rows.get(w) ?? rows.set(w, { week: w }).get(w)!
  const since = d.search[0]?.week_end ?? '0000'
  for (const p of d.search) row(p.week_end).search = p.v
  for (const p of d.outcome) if (p.week_end >= since) row(p.week_end).actual = p.actual
  for (const p of d.backtest) if (p.target_week >= since) row(p.target_week).backtest = p.predicted
  const fc = [...d.forecast].sort((a, b) => a.h - b.h)
  if (fc.length) {
    const o = row(fc[0].origin_week)
    o.forecast = fc[0].last_value
    o.band = [fc[0].last_value, fc[0].last_value]
    for (const f of fc) {
      const r = row(f.target_week)
      r.forecast = f.predicted
      r.band = [f.lo80, f.hi80]
    }
  }
  const data = [...rows.values()].sort((a, b) => a.week.localeCompare(b.week))
  const hasOutcome = d.outcome.length > 0
  return (
    <ResponsiveContainer width="100%" height={300}>
      <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        <CartesianGrid stroke="var(--grid)" vertical={false} />
        <XAxis dataKey="week" tick={{ fontSize: 11 }} minTickGap={40} tickFormatter={(w: string) => w.slice(0, 7)} />
        {hasOutcome && <YAxis yAxisId="y" tick={{ fontSize: 11 }} width={48} />}
        <YAxis yAxisId="s" orientation={hasOutcome ? 'right' : 'left'} tick={{ fontSize: 11 }} width={40} />
        <Tooltip formatter={(v) => (Array.isArray(v) ? `${fmt(v[0] as number, 2)} – ${fmt(v[1] as number, 2)}` : fmt(v as number, 2))} labelFormatter={(l) => `Week ending ${l}`} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {hasOutcome && <Area yAxisId="y" dataKey="band" name="80% range" stroke="none" fill="var(--accent)" fillOpacity={0.15} connectNulls isAnimationActive={false} />}
        {hasOutcome && <Line yAxisId="y" dataKey="actual" name={d.outcome_label ?? 'Reported'} stroke="var(--ink)" dot={false} strokeWidth={1.6} isAnimationActive={false} />}
        {hasOutcome && d.backtest.length > 0 && <Line yAxisId="y" dataKey="backtest" name="Model's 1-week-ahead call (held-out)" stroke="var(--accent)" strokeDasharray="4 3" dot={false} strokeWidth={1.3} isAnimationActive={false} />}
        {hasOutcome && <Line yAxisId="y" dataKey="forecast" name="Forecast" stroke="var(--accent)" strokeWidth={2.2} dot={{ r: 3 }} connectNulls isAnimationActive={false} />}
        <Line yAxisId="s" dataKey="search" name={demo ? 'Search interest (synthetic demo)' : 'Search interest'} stroke="var(--search)" dot={false} strokeWidth={1.4} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  )
}
