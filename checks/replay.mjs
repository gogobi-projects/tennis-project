import assert from 'node:assert/strict'
import { chromium } from 'playwright'
import { preview } from 'vite'

const server = await preview({ preview: { host: '127.0.0.1', port: 0 } })
const browser = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] })
try {
  const page = await browser.newPage({ viewport: {width: 1360, height: 850} })
  const errors = []
  page.on('pageerror', e => console.error(e) || errors.push(e.message))
  page.setDefaultTimeout(5000)
  await page.goto(server.resolvedUrls.local[0])
  await page.locator('#view canvas').waitFor({timeout: 8000})
  await page.click('#far')
  await page.waitForFunction(() => document.querySelector('#tag').textContent.toLowerCase().includes('far'))
  await page.click('#near')
  await page.click('#play')
  await page.waitForFunction(() => Number(document.querySelector('#seek').value) > 0)
  await page.click('#play')
  assert.ok((await page.locator('#stats').innerText()).length)
  if (process.argv[2]) {
    await page.setInputFiles('#file', process.argv[2])
    await page.locator('#marks').waitFor()
    await page.waitForFunction(() => document.querySelector('video').readyState >= 2)
    const broadcast = process.argv[3] === 'broadcast'
    if (broadcast) {
      await page.locator('#seek').evaluate(el => {
        el.value = 22.24
        el.dispatchEvent(new Event('input'))
      })
      await page.waitForFunction(() => {
        const v = document.querySelector('video')
        return !v.seeking && Math.abs(v.currentTime-22.24)<.05
      })
    }
    const marks = page.locator('#marks')
    for (const [u,v] of broadcast ? [[196,90],[435,90],[532,261],[101,261],[221,307]] : [[235,95],[405,95],[550,300],[90,300],[320,295]]) {
      const {width,height} = await marks.boundingBox()
      await marks.click({position: {x: width*u/640, y: height*v/360}})
    }
    assert.match(await page.innerText('#count'), /Near 1/)
    await page.selectOption('#mode','nearHead')
    const bounds = await marks.boundingBox()
    await marks.click({position:{x:bounds.width*(broadcast?232:320)/640,y:bounds.height*(broadcast?242:220)/360}})
    await page.waitForFunction(() => /Head N:[2-9]|Head N:[1-9]\d/.test(document.querySelector('#count').textContent))
    console.log(await page.innerText('#count'), await page.innerText('#head-status'))
    await page.click('#demo')
  }
  await page.setViewportSize({width: 390, height: 844})
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  assert.deepEqual(errors, [])
  console.log('Replay smoke check passed')
} finally {
  await browser.close()
  await server.close()
}

