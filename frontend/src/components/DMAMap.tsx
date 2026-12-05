import { geoAlbersUsa, geoPath } from 'd3-geo'
import { useEffect, useMemo, useRef, useState } from 'react'
import { feature } from 'topojson-client'
import type { GeometryCollection, Topology } from 'topojson-specification'
import dmaTopo from '../assets/dma.topo.json'

// Nielsen DMA boundaries (unofficial community file; 206 lower-48 markets), lon/lat.
const topo = dmaTopo as unknown as Topology<{ nielsen_dma: GeometryCollection<{ dma: number; dma1: string }> }>
export const dmaShapes = feature(topo, topo.objects.nielsen_dma).features
// The file swaps the labels of these two markets (the shapes are right); same fix as backend/htm/geo.py.
const NAME_FIX: Record<number, string> = { 538: 'Rochester, NY', 611: 'Rochester, MN-Mason City, IA-Austin, MN' }
for (const f of dmaShapes) if (NAME_FIX[f.properties.dma]) f.properties.dma1 = NAME_FIX[f.properties.dma]
const W = 975, H = 610
const projection = geoAlbersUsa().fitSize([W, H], { type: 'FeatureCollection', features: dmaShapes })
const path = geoPath(projection)

const SEQ = ['#eef5fb', '#c1d9eb', '#86bde6', '#1d92ed', '#1a6fb0', '#154e79']
const SURGE = ['#f1f3f6', '#fde2c4', '#f6b27a', '#e9793e', '#c8441f', '#8f230f']

function ramp(stops: string[], t: number) {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const a = stops[i], b = stops[i + 1], f = x - i
  const pa = [1, 3, 5].map((k) => parseInt(a.slice(k, k + 2), 16))
  const pb = [1, 3, 5].map((k) => parseInt(b.slice(k, k + 2), 16))
  return `rgb(${pa.map((v, k) => Math.round(v + (pb[k] - v) * f)).join(',')})`
}

/** A market to fly to: the map zooms onto it, drops a pin, then calls onFocusDone. */
export interface MapFocus { dma: number; lon?: number; lat?: number; subtitle?: string }
type Box = [number, number, number, number]
type Stage = 'zoom' | 'land' | 'exit'
const FULL: Box = [0, 0, W, H]
const ZOOM_MS = 1700, HOLD_MS = 1300, EXIT_MS = 550
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2)

function boxAround(code: number): Box {
  const f = dmaShapes.find((x) => x.properties.dma === code)
  if (!f) return FULL
  const [[x0, y0], [x1, y1]] = path.bounds(f)
  const w = Math.min(W, Math.max(120, (x1 - x0) * 2.4, (y1 - y0) * 2.4 * (W / H)))
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2
  return [cx - w / 2, cy - (w * H / W) / 2, w, w * H / W]
}

/** DMA map. `values` colours markets (surge: 0 -> 5+ sigma); without values every market is a plain clickable shape. */
export default function DMAMap({ values, selected, onSelect, mode = 'surge', format, highlight = [], focus, onFocusDone }: {
  values?: Record<number, number | null>
  selected?: number
  onSelect?: (dma: number) => void
  mode?: 'surge' | 'plain' | 'sequential'
  format?: (v: number) => string
  highlight?: number[]
  focus?: MapFocus | null
  onFocusDone?: (dma: number) => void
}) {
  const [hover, setHover] = useState<number | null>(null)
  const [box, setBox] = useState<Box>(FULL)
  const [stage, setStage] = useState<Stage | null>(null)
  const done = useRef(onFocusDone)
  done.current = onFocusDone

  // Fly-to: zoom geometrically (so the target stays put on screen), hold with the pin, then fade out.
  useEffect(() => {
    if (!focus) { setBox(FULL); setStage(null); return }
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const zoomMs = reduce ? 1 : ZOOM_MS, holdMs = reduce ? 400 : HOLD_MS, exitMs = reduce ? 1 : EXIT_MS
    const from = FULL, to = boxAround(focus.dma)
    const c0 = [from[0] + from[2] / 2, from[1] + from[3] / 2], c1 = [to[0] + to[2] / 2, to[1] + to[3] / 2]
    const start = performance.now()
    let raf = 0, t1 = 0, t2 = 0
    setStage('zoom')
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / zoomMs), e = ease(t)
      const w = from[2] * Math.pow(to[2] / from[2], e)
      const s = Math.abs(from[2] - to[2]) < 1 ? e : (from[2] - w) / (from[2] - to[2])
      const cx = c0[0] + (c1[0] - c0[0]) * s, cy = c0[1] + (c1[1] - c0[1]) * s
      setBox([cx - w / 2, cy - (w * H / W) / 2, w, w * H / W])
      if (t < 1) { raf = requestAnimationFrame(tick); return }
      // hold and exit are timed from when the zoom actually lands, so a slow machine never cuts the zoom short
      setStage('land')
      t1 = window.setTimeout(() => setStage('exit'), holdMs)
      t2 = window.setTimeout(() => done.current?.(focus.dma), holdMs + exitMs)
    }
    raf = requestAnimationFrame(tick)
    return () => { cancelAnimationFrame(raf); clearTimeout(t1); clearTimeout(t2) }
  }, [focus])

  const nums = useMemo(() => Object.values(values ?? {}).filter((v): v is number => typeof v === 'number'), [values])
  const hi = nums.length ? Math.max(...nums) : 1
  const fill = (code: number) => {
    if (focus?.dma === code) return 'var(--accent)'
    if (mode === 'plain') return code === selected && !focus ? 'var(--accent)' : highlight.includes(code) ? '#86bde6' : '#d3dde6'
    const v = values?.[code]
    if (typeof v !== 'number') return 'var(--no-data)'
    return mode === 'surge' ? ramp(SURGE, v / 5) : ramp(SEQ, hi > 0 ? v / hi : 0)
  }
  const name = (code: number) => dmaShapes.find((f) => f.properties.dma === code)?.properties.dma1
  const focusShape = focus ? dmaShapes.find((f) => f.properties.dma === focus.dma) : undefined
  // Pin only for a real address point; a market picked on the map (or placed by ZIP) gets the outline alone.
  const pin = focus && focus.lon !== undefined && focus.lat !== undefined ? projection([focus.lon, focus.lat]) : null
  const k = box[2] / W // keeps the pin the same size on screen while zooming

  return (
    <div className={`map-wrap ${focus ? 'focusing' : ''} ${stage ?? ''}`}>
      <div className="map-frame">
        <svg viewBox={box.join(' ')} role="img" aria-label="Map of US media markets (DMAs)">
          {dmaShapes.map((f) => {
            const code = f.properties.dma
            return (
              <path key={code} d={path(f) ?? undefined} fill={fill(code)}
                className={`dma ${mode === 'plain' ? 'pick' : ''} ${selected === code && !focus ? 'selected' : ''} ${focus?.dma === code ? 'focus' : ''}`}
                onMouseEnter={() => setHover(code)} onMouseLeave={() => setHover(null)} onClick={() => !focus && onSelect?.(code)}>
                <title>{f.properties.dma1}</title>
              </path>
            )
          })}
          {focusShape && <path className="dma-outline" d={path(focusShape) ?? undefined} />}
          {pin && (stage === 'land' || stage === 'exit') && (
            <g transform={`translate(${pin[0]},${pin[1]}) scale(${k})`}>
              <circle className="pin-pulse" r="14" />
              <circle className="pin-pulse late" r="14" />
              <g className="pin-drop">
                <path d="M0 0 C-3 -9 -13 -14 -13 -24 A13 13 0 1 1 13 -24 C13 -14 3 -9 0 0Z" />
                <circle cy="-24" r="5" fill="#fff" />
              </g>
            </g>
          )}
        </svg>
        {focus && (stage === 'land' || stage === 'exit') && (
          <div className="focus-label">
            <span className="muted small">Your media market</span>
            <strong>{name(focus.dma)}</strong>
            {focus.subtitle && <span className="muted small">{focus.subtitle}</span>}
          </div>
        )}
      </div>
      <div className="map-hover">
        {focus ? <span className="muted">{stage === 'zoom' ? 'Finding your market…' : 'Opening its forecast…'}</span>
          : hover ? (
            <><strong>{name(hover)}</strong>{values && typeof values[hover] === 'number' && format ? <> · {format(values[hover] as number)}</> : null}</>
          ) : <span className="muted">{onSelect ? 'Hover a market · click to open it' : ' '}</span>}
      </div>
      {mode === 'surge' && (
        <div className="legend">
          <span>normal</span>
          <div className="legend-bar" style={{ background: `linear-gradient(to right, ${SURGE.join(',')})` }} />
          <span>5× usual variation or more</span>
        </div>
      )}
    </div>
  )
}
