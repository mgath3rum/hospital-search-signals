import { geoAlbersUsa, geoPath } from 'd3-geo'
import { useMemo, useState } from 'react'
import { feature } from 'topojson-client'
import type { GeometryCollection, Topology } from 'topojson-specification'
import dmaTopo from '../assets/dma.topo.json'

// Nielsen DMA boundaries (unofficial community file; 206 lower-48 markets), lon/lat.
const topo = dmaTopo as unknown as Topology<{ nielsen_dma: GeometryCollection<{ dma: number; dma1: string }> }>
export const dmaShapes = feature(topo, topo.objects.nielsen_dma).features
const projection = geoAlbersUsa().fitSize([975, 610], { type: 'FeatureCollection', features: dmaShapes })
const path = geoPath(projection)

const SEQ = ['#eef3fb', '#c6d8f0', '#8fb3e0', '#4f86c6', '#1f5aa6', '#0b3473']
const SURGE = ['#f1f3f6', '#fde2c4', '#f6b27a', '#e9793e', '#c8441f', '#8f230f']

function ramp(stops: string[], t: number) {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  const a = stops[i], b = stops[i + 1], f = x - i
  const pa = [1, 3, 5].map((k) => parseInt(a.slice(k, k + 2), 16))
  const pb = [1, 3, 5].map((k) => parseInt(b.slice(k, k + 2), 16))
  return `rgb(${pa.map((v, k) => Math.round(v + (pb[k] - v) * f)).join(',')})`
}

/** DMA map. `values` colours markets (surge: 0 -> 5+ sigma); without values every market is a plain clickable shape. */
export default function DMAMap({ values, selected, onSelect, mode = 'surge', format, highlight = [] }: {
  values?: Record<number, number | null>
  selected?: number
  onSelect?: (dma: number) => void
  mode?: 'surge' | 'plain' | 'sequential'
  format?: (v: number) => string
  highlight?: number[]
}) {
  const [hover, setHover] = useState<number | null>(null)
  const nums = useMemo(() => Object.values(values ?? {}).filter((v): v is number => typeof v === 'number'), [values])
  const hi = nums.length ? Math.max(...nums) : 1
  const fill = (code: number) => {
    if (mode === 'plain') return code === selected ? 'var(--accent)' : highlight.includes(code) ? '#8fb3e0' : '#dfe6ef'
    const v = values?.[code]
    if (typeof v !== 'number') return 'var(--no-data)'
    return mode === 'surge' ? ramp(SURGE, v / 5) : ramp(SEQ, hi > 0 ? v / hi : 0)
  }
  const name = (code: number) => dmaShapes.find((f) => f.properties.dma === code)?.properties.dma1
  return (
    <div className="map-wrap">
      <svg viewBox="0 0 975 610" role="img" aria-label="Map of US media markets (DMAs)">
        {dmaShapes.map((f) => {
          const code = f.properties.dma
          return (
            <path key={code} d={path(f) ?? undefined} fill={fill(code)}
              className={`dma ${mode === 'plain' ? 'pick' : ''} ${selected === code ? 'selected' : ''}`}
              onMouseEnter={() => setHover(code)} onMouseLeave={() => setHover(null)} onClick={() => onSelect?.(code)}>
              <title>{f.properties.dma1}</title>
            </path>
          )
        })}
      </svg>
      <div className="map-hover">
        {hover ? (
          <><strong>{name(hover)}</strong>{values && typeof values[hover] === 'number' && format ? <> · {format(values[hover] as number)}</> : null}</>
        ) : <span className="muted">{onSelect ? 'Hover a market · click to open it' : ' '}</span>}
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
