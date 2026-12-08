import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import AnswerMarkdown from './src/components/AnswerMarkdown.js'

const render = (answer) => renderToStaticMarkup(createElement(AnswerMarkdown, { answer }))

test('renders the Markdown structures found in saved answers', () => {
  const html = render([
    '### Architectural Comparison',
    '| Dimension | Approach |',
    '| :--- | :--- |',
    '| **Security** | *Depends on configuration* |',
    '',
    '---',
    '1. **Trade-off**',
    '   * Use modular boundaries.',
  ].join('\n'))
  assert.match(html, /<h5>Architectural Comparison<\/h5>/)
  assert.match(html, /<table><thead>/)
  assert.match(html, /<strong>Security<\/strong>/)
  assert.match(html, /<em>Depends on configuration<\/em>/)
  assert.match(html, /<hr\/>/)
  assert.match(html, /<ol start="1"><li><strong>Trade-off<\/strong><ul>/)
})

test('escapes model-supplied HTML and leaves link and image syntax inert', () => {
  const html = render('<img src=x onerror=alert(1)> **<script>x</script>**\n[click](javascript:alert(1))')
  assert.match(html, /&lt;img/)
  assert.match(html, /&lt;script&gt;/)
  assert.doesNotMatch(html, /<(img|script|a)\b/)
})

test('preserves plain working lines and escapes fenced code', () => {
  const html = render('Calculation working\nA = 100\n\n```html\n<b>tag</b>\n```')
  assert.match(html, /Calculation working\nA = 100/)
  assert.match(html, /<pre><code>&lt;b&gt;tag&lt;\/b&gt;<\/code><\/pre>/)
})

