// Windows release smoke using installed Chromium and the Node WebSocket API.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'

const root = resolve(import.meta.dirname, '..')
mkdirSync(resolve(root, '.pytest_cache'), { recursive: true })
const scratch = mkdtempSync(resolve(root, '.pytest_cache/browser-redesign-'))
const screenshots = resolve(scratch, 'screenshots')
mkdirSync(screenshots)
const browser = process.env.NEUROROUTE_BROWSER ?? [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
].find(existsSync)
const children = []
const consoleErrors = []
const networkErrors = []
const checks = []
const captures = []
const layouts = []
let socket
let send
let confirmation

async function waitFor(check, label) {
  for (let index = 0; index < 100; index++) {
    try {
      const result = await check()
      if (result) return result
    } catch (error) {
      if (error instanceof assert.AssertionError) throw error
    }
    await sleep(100)
  }
  throw new Error('Timed out waiting for ' + label)
}

async function port() {
  const server = createServer()
  await new Promise((done) => server.listen(0, '127.0.0.1', done))
  const number = server.address().port
  await new Promise((done) => server.close(done))
  return number
}

function launch(command, args, cwd, env = process.env) {
  const child = spawn(command, args, { cwd, env, windowsHide: true, stdio: 'ignore' })
  children.push(child)
  child.on('error', (error) => consoleErrors.push('Process: ' + error.code))
  return child
}

async function evaluate(expression) {
  const result = await send('Runtime.evaluate', { expression, returnByValue: true })
  if (result.exceptionDetails) throw new Error('Browser evaluation failed: ' + expression)
  return result.result.value
}

const text = (fragment) => evaluate('document.body.innerText.toLowerCase().includes(' + JSON.stringify(fragment.toLowerCase()) + ')')
const button = (label) => evaluate(
  '[...document.querySelectorAll("button")].find(b => b.textContent.trim() === ' + JSON.stringify(label) + ')?.click()',
)

async function capture(name) {
  await evaluate('document.activeElement.blur(); window.scrollTo(0, 0)')
  await sleep(150)
  const { data } = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false })
  const file = name + '.png'
  writeFileSync(resolve(screenshots, file), Buffer.from(data, 'base64'))
  captures.push('screenshots/' + file)
}

const clickLabel = (label) => evaluate(
  'document.querySelector(' + JSON.stringify('button[aria-label="' + label + '"]') + ')?.click()',
)
const details = () => evaluate('document.querySelector(".execution-details").open = true')

async function confirmAction(selector, expected, accept) {
  confirmation = null
  await evaluate('setTimeout(() => document.querySelector(' + JSON.stringify(selector) + ').click(), 0); true')
  const message = await waitFor(() => confirmation, 'confirmation dialog')
  await send('Page.handleJavaScriptDialog', { accept })
  assert.ok(message.includes(expected), message)
}

async function navigate(label, width) {
  if (width < 900) {
    await clickLabel('Open navigation')
    await waitFor(() => evaluate('document.querySelector("dialog").open'), 'mobile drawer')
    await evaluate('[...document.querySelectorAll("dialog nav button")].find(b => b.textContent.trim() === ' + JSON.stringify(label) + ').click()')
    await waitFor(() => evaluate('!document.querySelector("dialog").open'), 'closed mobile drawer')
  } else {
    await evaluate('[...document.querySelectorAll(".desktop-sidebar nav button")].find(b => b.textContent.trim() === ' + JSON.stringify(label) + ').click()')
  }
}

async function submit(query, expected, { keyboard = false } = {}) {
  await waitFor(() => evaluate('!document.querySelector("[aria-label=\\"Send request\\"]")?.disabled && !!document.querySelector("#query-input")'), 'enabled query input')
  await evaluate('document.querySelector("#query-input").focus()')
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'a', code: 'KeyA', modifiers: 2, windowsVirtualKeyCode: 65 })
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'a', code: 'KeyA', modifiers: 2, windowsVirtualKeyCode: 65 })
  await send('Input.insertText', { text: query })
  if (keyboard) {
    await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', modifiers: 2, windowsVirtualKeyCode: 13 })
    await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', modifiers: 2, windowsVirtualKeyCode: 13 })
  } else await clickLabel('Send request')
  await waitFor(() => evaluate('!document.querySelector("[aria-label=\\"Send request\\"]")?.disabled && document.querySelector(".submitted-query p")?.textContent === ' + JSON.stringify(query)), 'completed request')
  await waitFor(() => text(expected), expected)
  checks.push(query)
}
try {
  assert.ok(browser, 'No installed Chromium browser was found.')
  const apiPort = await port()
  const uiPort = await port()
  const api = 'http://127.0.0.1:' + apiPort
  const ui = 'http://127.0.0.1:' + uiPort
  launch(resolve(root, '.venv/Scripts/python.exe'),
    ['scripts/demo_offline.py', '--serve', '--port', String(apiPort)], root, { ...process.env, TMP: scratch, TEMP: scratch, HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1' })
  await waitFor(async () => (await (await fetch(api + '/api/health')).json()).provider.mode === 'offline_mock', 'offline Flask health')
  launch(process.execPath, ['node_modules/vite/bin/vite.js', 'preview', '--host', '127.0.0.1',
    '--port', String(uiPort), '--strictPort'], resolve(root, 'frontend'), { ...process.env, NEUROROUTE_BACKEND_URL: api })
  await waitFor(async () => (await fetch(ui)).ok, 'Vite preview')
  const profile = resolve(scratch, 'profile')
  launch(browser, ['--headless=new', '--no-sandbox', '--disable-gpu', '--disable-breakpad',
    '--disable-crash-reporter', '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
    '--no-proxy-server', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1',
    '--remote-debugging-port=0',
    '--user-data-dir=' + profile, 'about:blank'], root)
  const activePort = resolve(profile, 'DevToolsActivePort')
  const debugPort = await waitFor(() => existsSync(activePort) && readFileSync(activePort, 'utf8').split('\n')[0].trim(), 'Chromium DevTools endpoint')
  const targets = await (await fetch('http://127.0.0.1:' + debugPort + '/json/list')).json()
  socket = new WebSocket(targets.find((target) => target.type === 'page').webSocketDebuggerUrl)
  await new Promise((done, reject) => {
    socket.addEventListener('open', done, { once: true })
    socket.addEventListener('error', reject, { once: true })
  })
  let nextId = 0
  const pending = new Map()
  const urls = new Map()
  socket.addEventListener('message', ({ data }) => {
    const msg = JSON.parse(data)
    const request = pending.get(msg.id)
    if (request) {
      pending.delete(msg.id)
      clearTimeout(request.timer)
      if (msg.error) request.reject(new Error(msg.error.message))
      else request.done(msg.result)
    }
    const event = msg.params
    if (msg.method === 'Page.javascriptDialogOpening') confirmation = event.message
    if (msg.method === 'Runtime.exceptionThrown') consoleErrors.push(event.exceptionDetails.text)
    if (msg.method === 'Runtime.consoleAPICalled' && event.type === 'error') {
      consoleErrors.push(event.args.map((arg) => arg.value ?? arg.description).join(' '))
    }
    if (msg.method === 'Network.requestWillBeSent') urls.set(event.requestId, event.request.url)
    if (msg.method === 'Network.loadingFailed' && !event.canceled) networkErrors.push({ url: urls.get(event.requestId), error: event.errorText })
    if (msg.method === 'Network.responseReceived' && event.response.status >= 400) {
      networkErrors.push({ url: event.response.url, status: event.response.status })
    }
  })
  send = (method, params = {}) => new Promise((done, reject) => {
    const id = ++nextId
    const timer = setTimeout(() => reject(new Error('CDP timeout: ' + method)), 8000)
    pending.set(id, { done, reject, timer })
    socket.send(JSON.stringify({ id, method, params }))
  })
  for (const domain of ['Page', 'Runtime', 'Network', 'DOM']) await send(domain + '.enable')
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1120, deviceScaleFactor: 1, mobile: false })
  await send('Page.navigate', { url: ui })
  await waitFor(() => text('Offline simulation'), 'simulation banner')
  await waitFor(() => text('What would you like to explore?'), 'query workspace')
  assert.equal(await text('Your requests will appear here'), true)
  assert.equal(await evaluate('getComputedStyle(document.body).backgroundColor'), 'rgb(255, 255, 255)')
  const sidebarWidth = await evaluate('document.querySelector(".desktop-sidebar").getBoundingClientRect().width')
  assert.ok(sidebarWidth >= 280 && sidebarWidth <= 300, 'desktop sidebar width')
  await clickLabel('Collapse sidebar')
  assert.equal(await evaluate('document.querySelector(".app-shell").classList.contains("sidebar-collapsed")'), true)
  await clickLabel('Expand sidebar')
  await button('Ask a factual question')
  assert.equal(await evaluate('document.querySelector("#query-input").value'), 'What is the capital of Japan?')
  await evaluate('document.querySelector("#query-input").focus()')
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'a', code: 'KeyA', modifiers: 2, windowsVirtualKeyCode: 65 })
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'a', code: 'KeyA', modifiers: 2, windowsVirtualKeyCode: 65 })
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8 })
  const composerHeight = () => evaluate('document.querySelector(".composer").getBoundingClientRect().height')
  const compactHeight = await composerHeight()
  assert.ok(compactHeight >= 100 && compactHeight <= 115, 'compact composer height: ' + compactHeight)
  assert.equal(await evaluate('getComputedStyle(document.querySelector("#query-input")).resize'), 'none')
  await send('Input.insertText', { text: 'A longer prompt\nwith several lines\nfor the compiler\nand composer' })
  assert.ok(await composerHeight() > compactHeight, 'composer grows with a longer prompt')
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'a', code: 'KeyA', modifiers: 2, windowsVirtualKeyCode: 65 })
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'a', code: 'KeyA', modifiers: 2, windowsVirtualKeyCode: 65 })
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8 })
  assert.equal(await composerHeight(), compactHeight)
  await capture('query-workspace')

  await submit('What is the capital of Japan?', 'Tokyo', { keyboard: true })
  assert.equal(await evaluate('document.querySelector(".execution-details").open'), false)
  assert.equal(await evaluate('Boolean(document.querySelector(".execution-summary").compareDocumentPosition(document.querySelector(".answer-markdown")) & Node.DOCUMENT_POSITION_FOLLOWING)'), true)
  await evaluate('document.querySelector(".execution-details > summary").focus()')
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: ' ', code: 'Space', text: ' ', windowsVirtualKeyCode: 32 })
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: ' ', code: 'Space', windowsVirtualKeyCode: 32 })
  await waitFor(() => evaluate('document.querySelector(".execution-details").open'), 'keyboard expansion of execution details')
  assert.equal(await text('Heuristic confidence'), true)
  await capture('execution-details')
  await submit('What is 15% of 2400?', '360')
  await submit('Calculate compound interest on 100000 at 12% annually, compounded monthly for 6 months. Show the formula.', 'Calculation working')
  assert.equal(await text('106,152.02'), true)
  assert.equal(await text('6,152.02'), true)
  await details()
  await capture('financial-working')
  await submit('Calculate the average of 10, 20 and 30.', 'The average is 20.')
  await submit('Summarize the attached report.', 'Attach the source document')
  await details()
  assert.equal(await text('Execution details'), true)

  const file = resolve(scratch, 'orion.txt')
  const draftFile = resolve(scratch, 'draft.txt')
  writeFileSync(file, 'Project Orion launches on 18 May. Ada Chen leads it.')
  writeFileSync(draftFile, 'This draft must be removed before submitting.')
  const { root: dom } = await send('DOM.getDocument')
  const { nodeId } = await send('DOM.querySelector', { nodeId: dom.nodeId, selector: '#doc-upload' })
  await send('DOM.setFileInputFiles', { nodeId, files: [file, draftFile] })
  await waitFor(() => text('draft.txt'), 'draft upload feedback')
  await clickLabel('Remove attachment: draft.txt')
  await waitFor(() => evaluate('document.querySelectorAll(".attachments .attachment-chip").length === 1'), 'one draft attachment remains')
  await submit('According to the attached report, when does Project Orion launch and who leads it?', 'Ada Chen')
  await details()
  assert.equal(await text('rag_pipeline'), true)
  assert.equal(await text('orion.txt'), true)
  assert.equal(await text('draft.txt'), false)
  await capture('document-grounded')
  await confirmAction('.saved-attachments button', 'Remove this attachment', true)
  await waitFor(() => evaluate('!document.querySelector(".saved-attachments")'), 'saved attachment removed')
  await evaluate('[...document.querySelectorAll(".desktop-sidebar .history-item")].find(b => b.title.includes("capital of Japan")).click()')
  await waitFor(() => text('The capital of Japan is Tokyo.'), 'switch away from the edited chat')
  await evaluate('[...document.querySelectorAll(".desktop-sidebar .history-item")].find(b => b.title.includes("when does Project Orion")).click()')
  await waitFor(() => evaluate('!document.querySelector(".saved-attachments") && document.querySelector(".answer-markdown")?.textContent.includes("Ada Chen")'), 'saved answer retained')

  await submit('Design a university document architecture and compare privacy, latency, and cost.', 'local document index')
  assert.equal(await text('advanced_llm'), true)
  await submit('Verify whether this syllogism is valid: all roses are plants, all trees are plants, so all trees are roses.', 'The syllogism is invalid')
  await details()
  assert.equal(await text('Escalation history'), true)
  await submit('Verify the roots of x\u00b2=x.', 'The roots are 0 and 1.')
  await submit('Design a provider recovery strategy and compare architectural trade-offs.', 'Verification: passed')
  await details()
  assert.equal(await text('Component notice'), true)
  await submit('Verify that the architecture meets the stated constraints in this verifier timeout test.', 'Uncertainty')
  const fullHistoryTitle = await evaluate(`(() => {
    const row = [...document.querySelectorAll('.desktop-sidebar .history-item')].find((button) => {
      const label = button.querySelector('.history-query'); return label.scrollHeight > label.clientHeight
    });
    row?.focus({ preventScroll: true });
    return row?.title
  })()`)
  assert.ok(fullHistoryTitle, 'truncated history title retains the full text')
  await waitFor(() => evaluate('document.querySelector(".desktop-sidebar .history-tooltip")?.textContent === ' + JSON.stringify(fullHistoryTitle)), 'history tooltip on focus')
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 })
  assert.equal(await evaluate('!document.querySelector(".desktop-sidebar .history-tooltip")'), true)
  await evaluate('[...document.querySelectorAll(".desktop-sidebar .history-item")].find(b => b.title.includes("capital of Japan")).click()')
  await waitFor(() => text('The capital of Japan is Tokyo.'), 'persisted history selection')

  await navigate('Analytics', 1440)
  await waitFor(() => text('Known subtotal'), 'analytics summary')
  assert.equal(await text('Unavailable'), true)
  await waitFor(() => evaluate('!!document.querySelector(".recharts-bar-rectangle path")'), 'analytics charts')
  await capture('analytics')
  await navigate('Benchmark', 1440)
  await waitFor(() => text('No benchmark runs yet'), 'empty benchmark')
  await button('Run benchmark')
  await waitFor(() => text('Per-query results'), 'completed offline benchmark view')
  await waitFor(() => evaluate('document.querySelectorAll(".benchmark-table tbody tr").length === 20'), 'paired benchmark rows')
  await capture('benchmark')

  for (const width of [390, 768, 1280, 1440]) {
    await send('Emulation.setDeviceMetricsOverride', { width, height: 950, deviceScaleFactor: 1, mobile: width < 900 })
    for (const [page, expected] of [['Query & Trace', 'The capital of Japan is Tokyo.'], ['Analytics', 'Known subtotal'], ['Benchmark', 'Per-query results']]) {
      await navigate(page, width)
      await waitFor(() => text(expected), page)
      if (page === 'Query & Trace') await details()
      const layout = await evaluate('({viewport: innerWidth, content: document.documentElement.scrollWidth})')
      assert.equal(layout.viewport, width, 'Viewport width')
      assert.ok(layout.content <= width, page + ' overflows at ' + width + 'px: ' + layout.content)
      layouts.push({ width, page })
    }
  }
  await navigate('Query & Trace', 1440)
  await evaluate('document.querySelector(".desktop-sidebar .new-request").click()')
  await waitFor(() => text('What would you like to explore?'), 'new request reset')
  assert.equal(await evaluate('document.querySelector("#query-input").value'), '')
  assert.equal(await evaluate('document.querySelectorAll(".desktop-sidebar .history-item").length >= 11'), true)
  await evaluate('const select = document.querySelector("#execution-mode"); select.value = "fixed"; select.dispatchEvent(new Event("change", { bubbles: true }))')
  await submit('What is the capital of Japan?', 'Tokyo')
  await details()
  assert.equal(await text('Execution policy Fixed route'), true)
  const countChats = () => evaluate('document.querySelectorAll(".desktop-sidebar .history-row").length')
  await waitFor(() => evaluate('!!document.querySelector(".desktop-sidebar .history-row[data-current] .history-delete")'), 'saved selected chat')
  const beforeDelete = await countChats()
  const selectedDelete = '.desktop-sidebar .history-row[data-current] .history-delete'
  await confirmAction(selectedDelete, 'Delete this chat', false)
  assert.equal(await countChats(), beforeDelete)
  await confirmAction(selectedDelete, 'Delete this chat', true)
  await waitFor(() => text('What would you like to explore?'), 'deleted selection cleared')
  assert.equal(await countChats(), beforeDelete - 1)
  await send('Page.reload')
  await waitFor(async () => (await countChats()) === beforeDelete - 1, 'chat remains deleted after reload')
  assert.deepEqual(consoleErrors, [])
  assert.ok(networkErrors.length === 1 && networkErrors[0].status === 502 && networkErrors[0].url.endsWith('/api/query'),
    'Only the expected missing attachment error should occur: ' + JSON.stringify(networkErrors))
  console.log('Rendered Chromium smoke passed: ' + checks.length + ' scenarios, ' + layouts.length + ' page and viewport checks.')
  console.log('Screenshots: ' + screenshots)
} catch (error) {
  if (send) {
    try {
      const { data } = await send('Page.captureScreenshot', { format: 'png' })
      writeFileSync(resolve(scratch, 'last-browser-state.png'), Buffer.from(data, 'base64'))
    } catch { /* preserve original error */ }
  }
  console.error(error)
  process.exitCode = 1
} finally {
  writeFileSync(resolve(scratch, 'BROWSER_RESULTS.json'), JSON.stringify({
    status: process.exitCode ? 'failed' : 'passed', checks, layouts, screenshots: captures, consoleErrors, networkErrors,
  }, null, 2) + '\n')
  if (socket?.readyState === WebSocket.OPEN) socket.close()
  for (const child of children.reverse()) child.kill()
}
