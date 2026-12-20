const { createHash } = require('node:crypto')
const { createReadStream, createWriteStream } = require('node:fs')
const fs = require('node:fs/promises')
const path = require('node:path')
const { pipeline } = require('node:stream/promises')

// sherpa-onnx Qwen3-ASR 0.6B int8: runtime files only, no archive extraction.
const base = 'https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/68818b2313fe77bd06f6a7c5068ff3ef59d02b8a/'
const files = [
  ['tokenizer/tokenizer_config.json', 12487, '4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c'],
  ['tokenizer/merges.txt', 1671853, '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'],
  ['tokenizer/vocab.json', 2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'],
  ['conv_frontend.onnx', 44148281, 'd22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e'],
  ['encoder.int8.onnx', 182491662, '60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9'],
  ['decoder.int8.onnx', 755914231, '4f6885be5959ae26af3089d38ee7972c5fafbeeb1cf8d5e76eab6d8b61ca5771'],
]

async function valid(dir) {
  try {
    if (!(await fs.lstat(path.join(dir, 'tokenizer'))).isDirectory()) return false
    for (const [name, size, digest] of files) {
      const file = path.join(dir, name)
      const stat = await fs.lstat(file)
      if (!stat.isFile() || stat.size !== size) return false
      const hash = createHash('sha256')
      for await (const chunk of createReadStream(file)) hash.update(chunk)
      if (hash.digest('hex') !== digest) return false
    }
    return true
  } catch (error) {
    if (error.code === 'ENOENT') return false
    throw error
  }
}

async function download(dir, name, size, digest) {
  let url = new URL(name, base)
  const signal = AbortSignal.timeout(30 * 60 * 1000)
  for (let redirects = 0; redirects <= 5; redirects++) {
    if (url.protocol !== 'https:' || !(url.host === 'huggingface.co' || url.host.endsWith('.hf.co'))) {
      throw new Error('Untrusted Qwen3 download redirect')
    }
    const response = await fetch(url, { signal, redirect: 'manual', credentials: 'omit' })
    if (response.status !== 200 || !response.body) {
      await response.body?.cancel()
      const location = response.headers.get('location')
      if (![301, 302, 303, 307, 308].includes(response.status) || !location) {
        throw new Error(`Qwen3 download failed: ${name} (HTTP ${response.status})`)
      }
      url = new URL(location, url)
      continue
    }

    const hash = createHash('sha256')
    let bytes = 0
    await pipeline(response.body, async function* (source) {
      for await (const chunk of source) {
        bytes += chunk.length
        if (bytes > size) throw new Error(`Oversized Qwen3 download: ${name}`)
        hash.update(chunk)
        yield chunk
      }
    }, createWriteStream(path.join(dir, name), { flags: 'wx' }), { signal })
    if (bytes !== size || hash.digest('hex') !== digest) {
      throw new Error(`Qwen3 integrity check failed: ${name}`)
    }
    return
  }
  throw new Error('Too many Qwen3 download redirects')
}

/** Verify or install the model in an app-owned directory after explicit consent. */
async function ensureModel(dir) {
  const existing = await fs.lstat(dir).catch(error => {
    if (error.code !== 'ENOENT') throw error
  })
  if (existing && !existing.isDirectory()) throw new Error('Expected a Qwen3 model directory')
  if (existing && await valid(dir)) return

  await fs.mkdir(path.dirname(dir), { recursive: true })
  const stage = await fs.mkdtemp(dir + '.partial-')
  const rejected = stage + '.rejected'
  try {
    await fs.mkdir(path.join(stage, 'tokenizer'))
    for (const file of files) await download(stage, ...file)

    // Never delete an unrecognized old directory. Keep it beside the new model.
    if (existing) await fs.rename(dir, rejected)
    try {
      await fs.rename(stage, dir)
    } catch (error) {
      if (existing) await fs.rename(rejected, dir)
      throw error
    }
  } finally {
    await fs.rm(stage, { recursive: true, force: true, maxRetries: 3 })
  }
}

module.exports = { ensureModel, valid }
