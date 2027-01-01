import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { contactsFor, sample } from '../src/model.js'
const read = path => JSON.parse(readFileSync(path,'utf8').replace(/^\uFEFF/,''))
const d = process.argv[2] ? read(process.argv[2]) : {
  ...read('player-data.json'), ...read('flight.json'), strokes:read('checks/stroke-types.json')
}
const contacts = contactsFor(d,d.hits,(side,t)=>({dx:sample(d[side+'Head'],t)[0]}),d.strokes)
const events = Object.values(contacts).flat().sort((a,b)=>a.t-b.t)
if (!process.argv[2]) {
  // A clean animation can still depict the wrong player striking the ball.
  const times = events.map(c=>c.t).filter(t=>t>=10 && t<=25)
  const expected = read('checks/reviewed.json').filter(s=>s.t>=10 && s.t<=25)
  const misses = expected.filter(s=>!d.hits[s.side].some(t=>Math.abs(t-s.t)<=.08))
  const extra = ['near','far'].flatMap(side=>d.hits[side].filter(t=>t>=10 && t<=25 &&
    !expected.some(s=>s.side===side && Math.abs(t-s.t)<=.08)))
  if (!times.length || times.length !== expected.length || misses.length || extra.length) {
    throw Error('Source contact mismatch: '+JSON.stringify({misses,extra}))
  }
}
let reversals=0
for(const [i,c] of events.entries()){
  const next=events[i+1]
  if (!next) break
  const points=d.ball.filter(p=>p[0]>c.t && p[0]<next.t)
  points.unshift([c.t,...sample(d.ball,c.t,0,true)])
  points.push([next.t,...sample(d.ball,next.t,0,true)])
  const xs=points.map(p=>p[1])
  const extra=xs.slice(1).reduce((s,x,j)=>s+Math.abs(x-xs[j]),0)-Math.abs(xs.at(-1)-xs[0])
  if(extra>.02) {reversals++; console.log('Lateral retracing (m)',c.t,extra.toFixed(3))}
  if(!process.argv[2]) console.log(c.t,c.hand,c.right.toFixed(2),c.forward.toFixed(2),c.height.toFixed(2))
}
console.log('Intervals with >2 cm lateral retracing:',reversals,'of',events.length-1)
if (!process.argv[2]) {
  const labels = d.strokes
  if (labels.length !== events.length) throw Error('Incomplete stroke review')
  d.arms = read('arms.json')
  if (existsSync('racket.json')) d.racket = read('racket.json')
  for (const side of ['near','far']) {
    for (const t of d.hits[side]) {
      const matches = labels.filter(s=>s.side===side && Math.abs(s.t-t)<.08)
      if (matches.length!==1) throw Error('Unmatched stroke '+side+' '+t)
    }
    const track = d.arms[side]
    if (!track.length || track.some((p,i)=> !Number.isFinite(p.t) ||
        (i>0 && p.t<=track[i-1].t) ||
        ['rw','lw','re','le','rs','ls'].some(k=>p[k]?.length!==3 || !p[k].every(Number.isFinite)))) {
      throw Error('Invalid arm track for '+side)
    }
  }
  writeFileSync('corrected.json',JSON.stringify(d))
}
