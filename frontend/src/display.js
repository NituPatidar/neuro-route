export const formatCost = (value) => value == null ? 'Unavailable' : '$' + Number(value).toFixed(6)
export const formatMs = (value) => value == null ? 'Unavailable' : Number(value).toFixed(1) + ' ms'
export const formatPercent = (value, fallback = 'Unavailable') => value == null ? fallback : (Number(value) * 100).toFixed(1) + '%'

export const CHART = {
  primary: '#52525b',
  comparison: '#868690',
  grid: 'var(--line)',
  text: 'var(--text-secondary)',
  highlight: 'var(--code)',
  tooltip: { backgroundColor: 'var(--surface)', borderColor: 'var(--line)', borderRadius: '8px', color: 'var(--ink)' },
}
