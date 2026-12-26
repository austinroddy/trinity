'use strict'

const el = id => document.getElementById(id)
const encoder = new TextEncoder()
const decoder = new TextDecoder('utf-8', {ignoreBOM: true})
const probes = ['hi', 'HI', 'How are you?', 'Can you hear me?', 'What year is it?',
  'What is Doom?', 'What is a Macintosh?', 'What is Y2K?']
const runs = []
const empty = el('empty')
let catalog = {}
let active = null
let busy = false
let stopping = false

function node(tag, text = '') {
  const item = document.createElement(tag)
  item.textContent = text
  return item
}

function button(text, handler) {
  const item = node('button', text)
  item.type = 'button'
  item.onclick = handler
  return item
}

function setStatus(text, error = false) {
  el('status').textContent = text
  el('status').classList.toggle('error', error)
}

function visible(text) {
  return text.replaceAll('\n', '↵\n').replaceAll('\t', '⇥').replaceAll('\r', '␍')
}

function settings() {
  const format = el('format').value
  return {
    models: [el('a').value, el('b').value].filter(Boolean), format,
    prefix: format === 'custom' ? el('pre').value : '',
    suffix: format === 'custom' ? el('post').value : format === 'line' ? '\n' : '',
    temperature: Number(el('temp').value), top_p: el('mass').valueAsNumber,
    seed: el('seed').valueAsNumber, bytes: Number(el('limit').value)
  }
}

function preview() {
  const cfg = settings()
  const input = cfg.prefix + el('msg').value + cfg.suffix
  const raw = encoder.encode(input)
  const limit = Math.min(...cfg.models.map(id => catalog[id].context))
  const canRun = !busy && cfg.models.length > 0 &&
    el('seed').validity.valid && el('mass').validity.valid
  el('wrapping').hidden = cfg.format !== 'custom'
  el('size').textContent = raw.length + (cfg.models.length ? ' / ' + limit : '') + ' bytes'
  el('wire').textContent = visible(input)
  el('ids').textContent = raw.join(' ') || 'Empty input'
  el('go').disabled = !canRun || !input.trim() || raw.length > limit
  const tooLong = probes.some(p => encoder.encode(cfg.prefix + p + cfg.suffix).length > limit)
  el('suite').disabled = !canRun || tooLong
  const hint = cfg.format === 'line' ? 'Dialogue adds one LF (↵).' :
    cfg.format === 'raw' ? 'Raw sends exactly the message.' : 'Prefix + message + suffix.'
  el('hint').textContent = [hint, raw.length > limit ? 'Input exceeds the context.' : '',
    tooLong ? 'Shorten the wrapping to run all 8 prompts.' : '',
    cfg.temperature === 0 ? 'Greedy ignores Top P and seed.' : 'Each response resets the seed.'
  ].filter(Boolean).join(' ')
}

function controls() {
  for (const field of el('run').querySelectorAll('select,input,textarea,button')) {
    field.disabled = busy
  }
  el('stop').hidden = !busy
  el('stop').disabled = stopping
  el('clear').disabled = el('save').disabled = busy || !runs.length
  preview()
}

function check(ok) {
  if (!ok) throw new Error('Local response failed byte or trace verification.')
}

const byte = id => Number.isInteger(id) && id >= 0 && id <= 255
const probability = p => Number.isFinite(p) && p >= 0 && p <= 1

async function generate(id, raw, cfg) {
  const response = await fetch('/debug/run', {
    method: 'POST', body: raw, redirect: 'error', cache: 'no-store',
    headers: {'Content-Type': 'application/octet-stream', 'X-Model': id,
      'X-Temperature': String(cfg.temperature), 'X-Bytes': String(cfg.bytes),
      'X-Seed': String(cfg.seed), 'X-Top-P': String(cfg.top_p)}
  })
  if (!response.ok) throw new Error('Local generation failed (HTTP ' + response.status + ').')
  const r = await response.json()
  const model = catalog[id]
  check(r.model === id && r.seed === cfg.seed && r.top_p === cfg.top_p &&
    Number.isFinite(r.ms) && r.ms >= 0 && Array.isArray(r.in_bytes) &&
    r.in_bytes.length === raw.length && raw.every((b, i) => b === r.in_bytes[i]) &&
    Array.isArray(r.out_bytes) && r.out_bytes.length === cfg.bytes && r.out_bytes.every(byte) &&
    decoder.decode(Uint8Array.from(r.out_bytes)) === r.output &&
    Array.isArray(r.trace) && r.trace.length === cfg.bytes)
  r.trace.forEach((t, i) => {
    check(t && t.id === r.out_bytes[i] && probability(t.prob) &&
      t.dropped === Math.max(0, raw.length + i - model.context) &&
      Array.isArray(t.top) && t.top.length === 5)
    const ids = new Set()
    let prev = 1
    let sum = 0
    for (const pair of t.top) {
      check(Array.isArray(pair) && pair.length === 2)
      const [b, p] = pair
      check(byte(b) && !ids.has(b) && probability(p) && p <= prev &&
        (b !== t.id || p === t.prob))
      ids.add(b)
      prev = p
      sum += p
    }
    check((ids.has(t.id) || t.prob <= prev) &&
      sum + (ids.has(t.id) ? 0 : t.prob) <= 1 + 1e-12 &&
      (cfg.temperature !== 0 || t.prob === t.top[0][1]))
  })
  return {...r, checkpoint: model, bytes_per_second: r.ms ? 1000 * cfg.bytes / r.ms : null}
}

function glyph(id) {
  if (id === 32) return '␣'
  if (id === 10) return '↵'
  if (id === 9) return '⇥'
  if (id > 32 && id < 127) return String.fromCharCode(id)
  return '0x' + id.toString(16).padStart(2, '0')
}

const percent = p => p > 0 && p < 0.0001 ? '<0.01%' : (100 * p).toFixed(2) + '%'

function showByte(index) {
  const r = active.responses[Number(el('inspect').value)]
  const t = r.trace[index]
  const ids = r.in_bytes.concat(r.out_bytes.slice(0, index)).slice(t.dropped)
  el('step').value = index + 1
  el('left').disabled = index === 0
  el('right').disabled = index === r.trace.length - 1
  for (const [i, b] of Array.from(el('tokens').children).entries()) {
    b.setAttribute('aria-pressed', String(i === index))
  }
  el('info').textContent = 'Byte ' + (index + 1) + ' / ' + r.trace.length + ' · ' +
    glyph(t.id) + ' (ID ' + t.id + ') · ' + percent(t.prob) + ' · ' + ids.length +
    ' context bytes · ' + t.dropped + ' dropped'
  el('context').textContent = visible(decoder.decode(Uint8Array.from(ids)))
  el('context').title = ids.join(' ')
  el('bars').replaceChildren(...t.top.map(([id, p]) => {
    const row = node('div')
    const bar = node('meter')
    bar.value = p
    bar.setAttribute('aria-label', 'Probability of byte ' + id)
    row.append(node(id === t.id ? 'b' : 'span', glyph(id) + ' · ' + id), bar, node('span', percent(p)))
    return row
  }))
}

function inspectModel() {
  const r = active.responses[Number(el('inspect').value)]
  el('tokens').replaceChildren(...r.out_bytes.map((id, i) => {
    const b = button(glyph(id), () => showByte(i))
    b.title = 'Byte ' + (i + 1) + ' · ID ' + id + ' · ' + percent(r.trace[i].prob)
    b.setAttribute('aria-label', b.title)
    return b
  }))
  el('step').max = r.trace.length
  showByte(0)
}

function card(r, i) {
  const box = node('div')
  box.className = 'card'
  const cfg = active.settings
  const details = node('details')
  details.append(node('summary', 'Settings, rule fingerprint and byte IDs'),
    node('pre', [r.checkpoint.filename, r.checkpoint.sha256,
      r.checkpoint.parameters.toLocaleString() + ' trained parameters · ' + r.checkpoint.context + ' context',
      cfg.format + ' · T ' + cfg.temperature + ' · Top P ' + cfg.top_p + ' · Seed ' + cfg.seed,
      'Input ' + JSON.stringify(active.input), r.in_bytes.join(' '),
      'Output ' + JSON.stringify(r.output), r.out_bytes.join(' ')].join('\n')))
  const speed = r.bytes_per_second === null ? '' : ' · ' + r.bytes_per_second.toFixed(1) + ' bytes/s'
  box.append(node('h3', (i ? 'B' : 'A') + ' · ' + r.checkpoint.label),
    node('b', '> ' + visible(active.input)), node('pre', visible(r.output).replaceAll('↵\n', '↵')),
    node('p', r.out_bytes.length + ' bytes · ' + r.ms.toFixed(1) + ' ms' + speed),
    details)
  return box
}

function view(run) {
  active = run
  el('cards').replaceChildren(...run.responses.map(card))
  el('inspect').replaceChildren(...run.responses.map((r, i) =>
    new Option((i ? 'B' : 'A') + ' · ' + r.model, i)))
  el('inspect').disabled = run.responses.length < 2
  el('inspector').hidden = false
  inspectModel()
  el('history').replaceChildren(...runs.map((item, i) => {
    const text = '#' + (i + 1) + ' ' + item.message + ' · ' + item.responses.map(r => r.model).join(' / ')
    const b = button(text, () => {
      view(item)
      if (!busy) setStatus('Viewing test #' + (i + 1) + ' · input and trace verified.')
    })
    b.title = text
    b.setAttribute('aria-pressed', String(item === active))
    return b
  }).reverse())
}

async function runTests(messages) {
  if (busy) return
  const cfg = settings()
  busy = true
  stopping = false
  controls()
  let count = 0
  const total = messages.length * cfg.models.length
  try {
    for (const message of messages) {
      const input = cfg.prefix + message + cfg.suffix
      const raw = encoder.encode(input)
      const entry = {message, input, settings: cfg, responses: []}
      for (const id of cfg.models) {
        setStatus('Response ' + (count + 1) + ' of ' + total + ' · ' + catalog[id].label + ' · ' + message)
        const result = await generate(id, raw, cfg)
        if (!entry.responses.length) runs.push(entry)
        entry.responses.push(result)
        count++
        view(entry)
        if (stopping) break
      }
      if (stopping) break
    }
    setStatus((count < total ? 'Stopped · ' : 'Complete · ') + count + ' of ' + total +
      ' responses · input and trace verified.')
  } catch (err) {
    setStatus(err.message + ' ' + count + ' verified responses retained.', true)
  } finally {
    busy = stopping = false
    controls()
  }
}

el('run').oninput = el('run').onchange = preview
el('run').onsubmit = event => {
  event.preventDefault()
  if (!el('go').disabled) runTests([el('msg').value])
}
el('msg').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    if (!el('go').disabled) el('run').requestSubmit()
  }
}
el('suite').onclick = () => runTests(probes)
el('stop').onclick = () => {
  stopping = true
  el('stop').disabled = true
  setStatus('Stopping after the current response…')
}
el('inspect').onchange = inspectModel
el('step').oninput = () => showByte(Number(el('step').value) - 1)
el('left').onclick = () => showByte(Number(el('step').value) - 2)
el('right').onclick = () => showByte(Number(el('step').value))
el('clear').onclick = () => {
  active = null
  runs.length = 0
  for (const id of ['history', 'inspect', 'tokens', 'context', 'bars']) el(id).replaceChildren()
  el('context').removeAttribute('title')
  el('cards').replaceChildren(empty)
  el('inspector').hidden = el('inspect').disabled = true
  el('info').textContent = 'Select an output byte to see the prediction rule’s top five choices.'
  setStatus('Results cleared.')
  controls()
}
el('save').onclick = () => {
  const blob = new Blob([JSON.stringify({version: 'trinity-demo-v1', runs}, null, 2)], {type: 'application/json'})
  const link = node('a')
  link.href = URL.createObjectURL(blob)
  link.download = 'trinity-demo.json'
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
for (const p of probes) el('probes').append(button(p, () => {
  el('msg').value = p
  preview()
  el('msg').focus()
}))

async function connect() {
  controls()
  try {
    if (location.hostname !== '127.0.0.1') throw new Error('Open Trinity on 127.0.0.1.')
    const response = await fetch('/debug/models', {redirect: 'error', cache: 'no-store'})
    if (!response.ok) throw new Error('Could not load local byte predictors.')
    catalog = await response.json()
    const keys = Object.keys(catalog)
    if (!keys.length) throw new Error('No verified predictors available.')
    for (const key of keys) {
      const m = catalog[key]
      check(/^[0-9a-f]{64}$/.test(m.sha256) && Number.isInteger(m.context) && m.context > 0)
      for (const id of ['a', 'b']) el(id).append(new Option(m.label, key))
    }
    el('a').value = 'repeat'
    el('b').value = 'advance'
    controls()
    setStatus(keys.length + ' local byte predictors · ready to test.')
  } catch (err) {
    setStatus(err.message, true)
  }
}

connect()
