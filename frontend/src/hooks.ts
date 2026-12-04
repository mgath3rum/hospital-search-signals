import { createContext, useContext, useEffect, useState } from 'react'
import type { Meta } from './api'

export interface Loadable<T> { data: T | null; error: string | null; loading: boolean }

/** Run an async loader whenever `deps` change; ignores results from stale calls. */
export function useLoad<T>(loader: () => Promise<T>, deps: unknown[]): Loadable<T> {
  const [state, setState] = useState<Loadable<T>>({ data: null, error: null, loading: true })
  useEffect(() => {
    let live = true
    setState((s) => ({ ...s, loading: true, error: null }))
    loader()
      .then((data) => live && setState({ data, error: null, loading: false }))
      .catch((e: Error) => live && setState({ data: null, error: e.message, loading: false }))
    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return state
}

export const MetaContext = createContext<Meta | null>(null)
export function useMeta(): Meta {
  const m = useContext(MetaContext)
  if (!m) throw new Error('Meta not loaded')
  return m
}

export const fmt = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : v.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })

export const fmtInt = (v: number | null | undefined) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : Math.round(v).toLocaleString()
