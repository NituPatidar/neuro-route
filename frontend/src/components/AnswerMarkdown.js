import { createElement as h } from 'react'

// Render the Markdown used by answers as React nodes. Literal HTML and link
// targets stay text, so generated content cannot create executable markup.
function inline(text) {
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g
  const nodes = []
  let offset = 0
  for (const match of text.matchAll(pattern)) {
    const token = match[0]
    nodes.push(text.slice(offset, match.index))
    const key = match.index
    if (token.startsWith('`')) nodes.push(h('code', { key }, token.slice(1, -1)))
    else if (token.startsWith('**')) nodes.push(h('strong', { key }, token.slice(2, -2)))
    else nodes.push(h('em', { key }, token.slice(1, -1)))
    offset = key + token.length
  }
  nodes.push(text.slice(offset))
  return nodes
}

const heading = /^(#{1,6})\s+(.+)$/
const item = /^( *)([-*+]|\d{1,9}\.)\s+(.+)$/
const rule = /^\s*(?:---+|\*\*\*+|___+)\s*$/
const fence = /^\s*```[\w+-]*\s*$/
const cells = (line) => line.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/)
  .map((cell) => cell.trim().replaceAll('\\|', '|'))
const tableStart = (line, next = '') => {
  if (!line.includes('|')) return false
  const separators = cells(next)
  return separators.length > 1 && cells(line).length === separators.length
    && separators.every((cell) => /^:?-{3,}:?$/.test(cell))
}

function renderBlocks(lines) {
  const blocks = []
  for (let i = 0; i < lines.length;) {
    const key = i
    const line = lines[i++]
    if (!line.trim()) continue
    const title = line.match(heading)
    const firstItem = line.match(item)
    if (fence.test(line)) {
      const code = []
      while (i < lines.length && !fence.test(lines[i])) code.push(lines[i++])
      if (i < lines.length) i++
      blocks.push(h('pre', { key }, h('code', null, code.join('\n'))))
    } else if (title) {
      blocks.push(h(`h${Math.min(6, title[1].length + 2)}`, { key }, inline(title[2])))
    } else if (rule.test(line)) {
      blocks.push(h('hr', { key }))
    } else if (tableStart(line, lines[i])) {
      const headers = cells(line)
      const row = (values, tag, rowKey) => h('tr', { key: rowKey }, headers.map((_, column) =>
        h(tag, { key: column, ...(tag === 'th' ? { scope: 'col' } : {}) }, inline(values[column] ?? ''))))
      i++
      const rows = []
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        rows.push(row(cells(lines[i]), 'td', i))
        i++
      }
      blocks.push(h('div', { key, className: 'overflow-x-auto' }, h('table', null,
        h('thead', null, row(headers, 'th', 'header')), h('tbody', null, rows))))
    } else if (firstItem) {
      const indent = firstItem[1].length
      const ordered = firstItem[2].endsWith('.')
      const children = []
      i--
      while (i < lines.length) {
        const match = lines[i].match(item)
        if (!match || match[1].length !== indent || match[2].endsWith('.') !== ordered) break
        const itemKey = i++
        const continuation = []
        while (i < lines.length && lines[i].startsWith(' '.repeat(indent + 2))) {
          continuation.push(lines[i++].slice(indent + 2))
        }
        children.push(h('li', { key: itemKey }, inline(match[3]), renderBlocks(continuation)))
        while (i < lines.length && !lines[i].trim()) i++
      }
      blocks.push(h(ordered ? 'ol' : 'ul', { key, ...(ordered ? { start: parseInt(firstItem[2], 10) } : {}) }, children))
    } else {
      const paragraph = [line]
      while (i < lines.length && lines[i].trim() && !heading.test(lines[i]) && !item.test(lines[i])
        && !rule.test(lines[i]) && !fence.test(lines[i]) && !tableStart(lines[i], lines[i + 1])) {
        paragraph.push(lines[i++])
      }
      blocks.push(h('p', { key }, inline(paragraph.join('\n'))))
    }
  }
  return blocks
}

export default function AnswerMarkdown({ answer }) {
  return h('div', { className: 'answer-markdown' }, renderBlocks(answer.split(/\r?\n/)))
}
