import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {prepareMotion,smoothTrack} from '../src/motion.js'

test('constant-speed travel has no phase lag through subframes',()=>{
  const f=smoothTrack(Array.from({length:30},(_,i)=>[i/25,i/5,0,0]))
  for(let i=8;i<48;i++){
    const [x,,,v]=f(i/50)
    assert.ok(Math.abs(x-i/10)<1e-9)
    assert.ok(Math.abs(v-18)<1e-9)
  }
})

test('smoothed head and body retain racket targets for both ends',()=>{
  const d=JSON.parse(readFileSync(new URL('../corrected.json',import.meta.url)))
  for(const side of ['near','far']){
    const frame=prepareMotion(d,side,()=>()=>null)
    const sign=side==='near'?1:-1
    for(const t of d.hits[side]){
      const p=frame(t), c=p.contacts[side].find(c=>c.t===t)
      assert.ok(Math.abs(p[side][0]+p.head.dx+sign*c.right-p.ball[0])<1e-6)
      assert.ok(Math.abs(p[side][1]-sign*c.forward-p.ball[1])<1e-6)
      assert.equal(p.lookAround[10].t,t)
    }
  }
})
