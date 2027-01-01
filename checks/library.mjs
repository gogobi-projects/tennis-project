import {chromium} from 'playwright'
import assert from 'node:assert/strict'
const browser=await chromium.launch()
try{
 const page=await browser.newPage()
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.setDefaultTimeout(5000)
 await page.goto(new URL('../references/index.html',import.meta.url).href)
 console.log(await page.innerText('#dataset-stats'),await page.innerText('#deck-a-title'))
 for(const [id,slot] of [['ao-06','a'],['drive-01','b']]){
   await page.fill('#search-input',id)
   await page.locator('.btn-slot-'+slot).first().click()
   await page.waitForFunction(([id,slot])=>{
     const v=document.querySelector('#video-'+slot)
     return v.readyState>=2&&v.currentSrc.includes(id)
   },[id,slot])
 }
 await page.click('#btn-contact')
 const times=()=>page.locator('video').evaluateAll(v=>v.map(x=>x.currentTime))
 for(const t of await times())assert.ok(Math.abs(t-1)<.01)
 await page.click('#btn-step-fwd')
 for(const t of await times())assert.ok(Math.abs(t-1.04)<.01)
 await page.click('[data-rate="0.25"]')
 await page.click('#btn-play')
 await page.waitForFunction(()=>[...document.querySelectorAll('video')].every(v=>v.currentTime>1.13&&v.playbackRate===.25))
 const [a,b]=await times()
 assert.ok(Math.abs(a-b)<.08)
 assert.deepEqual(errors,[])
 console.log('Compared two matches at quarter speed',a,b)
}finally{await browser.close()}
