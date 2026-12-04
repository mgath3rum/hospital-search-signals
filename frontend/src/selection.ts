// The user's media market (DMA) and hospital, remembered in the browser between visits.
const DMA_KEY = 'htm.dma'
const HOSPITAL_KEY = 'htm.dmaHospital'

export function savedDma(): number | null {
  const v = localStorage.getItem(DMA_KEY)
  return v ? Number(v) : null
}
export function saveDma(code: number) {
  if (savedDma() !== code) localStorage.removeItem(HOSPITAL_KEY) // a hospital belongs to one market
  localStorage.setItem(DMA_KEY, String(code))
}
export function savedHospital(code: number): string | null {
  const raw = localStorage.getItem(HOSPITAL_KEY)
  if (!raw) return null
  const [dma, ccn] = raw.split(':')
  return Number(dma) === code ? ccn : null
}
export function saveHospital(code: number, ccn: string | null) {
  if (ccn) localStorage.setItem(HOSPITAL_KEY, `${code}:${ccn}`)
  else localStorage.removeItem(HOSPITAL_KEY)
}
