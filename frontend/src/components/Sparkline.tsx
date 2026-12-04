/** Tiny line of recent weeks, with the forecast weeks dashed and their 80% range shaded. */
export default function Sparkline({ history, forecast, width = 240, height = 48 }: {
  history: number[]
  forecast: { predicted: number; lo80: number; hi80: number }[]
  width?: number
  height?: number
}) {
  const n = history.length + forecast.length
  if (history.length < 2) return null
  const all = [...history, ...forecast.flatMap((f) => [f.lo80, f.hi80, f.predicted])]
  const lo = Math.min(0, ...all)
  const hi = Math.max(...all) || 1
  const x = (i: number) => (i / (n - 1)) * (width - 4) + 2
  const y = (v: number) => height - 3 - ((v - lo) / (hi - lo)) * (height - 6)
  const line = (pts: [number, number][]) => pts.map(([a, b], i) => `${i ? 'L' : 'M'}${a.toFixed(1)},${b.toFixed(1)}`).join('')
  const last = history.length - 1
  const histPts = history.map((v, i) => [x(i), y(v)] as [number, number])
  const fcPts: [number, number][] = [[x(last), y(history[last])], ...forecast.map((f, i) => [x(last + 1 + i), y(f.predicted)] as [number, number])]
  const band = forecast.length
    ? line([[x(last), y(history[last])], ...forecast.map((f, i) => [x(last + 1 + i), y(f.hi80)] as [number, number]),
            ...forecast.map((f, i) => [x(last + 1 + i), y(f.lo80)] as [number, number]).reverse()]) + 'Z'
    : ''
  return (
    <svg className="spark" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
      {band && <path d={band} fill="var(--accent)" opacity={0.14} />}
      <path d={line(histPts)} fill="none" stroke="var(--ink)" strokeWidth={1.6} />
      {forecast.length > 0 && <path d={line(fcPts)} fill="none" stroke="var(--accent)" strokeWidth={2} strokeDasharray="4 3" />}
      <circle cx={histPts[last][0]} cy={histPts[last][1]} r={2.5} fill="var(--ink)" />
    </svg>
  )
}
