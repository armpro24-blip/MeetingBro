const assert = require('node:assert/strict')
const { existsSync, createReadStream } = require('node:fs')
const fs = require('node:fs/promises')
const os = require('node:os')
const path = require('node:path')
const { Readable } = require('node:stream')
const test = require('node:test')
const { ensureModel } = require('../app/frontend/electron/enhanced-model.cjs')

async function fixture(t) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'enhanced-model-'))
  t.after(() => fs.rm(root, { recursive: true, force: true, maxRetries: 3 }))
  return path.join(root, 'model')
}

for (const [label, response, error] of [
  ['HTTP error', () => new Response(null, { status: 503 }), /HTTP 503/],
  ['downgrade', () => Response.redirect('http://huggingface.co/'), /Untrusted/],
  ['foreign host', () => Response.redirect('https://hf.co.example.com/'), /Untrusted/],
  ['redirect loop', () => Response.redirect('https://huggingface.co/'), /Too many/],
  ['oversized body', () => new Response(Buffer.alloc(12488)), /Oversized/],
  ['truncated body', () => new Response('short'), /integrity/],
  ['wrong hash', () => new Response(Buffer.alloc(12487)), /integrity/],
]) {
  test(label + ' leaves existing directory intact and cleans staging', async t => {
    const dir = await fixture(t)
    await fs.mkdir(dir)
    await fs.writeFile(path.join(dir, 'old'), 'preserve')
    t.mock.method(globalThis, 'fetch', response)
    await assert.rejects(ensureModel(dir), error)
    assert.deepEqual(await fs.readdir(path.dirname(dir)), ['model'])
    assert.equal(await fs.readFile(path.join(dir, 'old'), 'utf8'), 'preserve')
  })
}

const model = 'sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25'
const local = path.join(__dirname, '..', 'models', model)
test('install pinned local weights, verify offline, detect same-size corruption', {
  skip: !existsSync(path.join(local, 'decoder.int8.onnx')),
}, async t => {
  const dir = await fixture(t)
  const base = `https://huggingface.co/csukuangfj2/${model}/resolve/68818b2313fe77bd06f6a7c5068ff3ef59d02b8a/`
  const requests = t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(options.redirect, 'manual')
    assert.ok(url.href.startsWith(base))
    assert.ok(!existsSync(dir))
    return new Response(Readable.toWeb(createReadStream(path.join(local, url.href.slice(base.length)))))
  })
  await ensureModel(dir)
  assert.equal(requests.mock.callCount(), 6)
  requests.mock.mockImplementation(() => { throw new Error('offline') })
  await ensureModel(dir)
  await fs.writeFile(path.join(dir, 'tokenizer/tokenizer_config.json'), Buffer.alloc(12487))
  await assert.rejects(ensureModel(dir), /offline/)
})
