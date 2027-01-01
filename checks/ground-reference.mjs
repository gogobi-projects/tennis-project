import {readFileSync} from 'node:fs'
import {bridge} from '../src/referenceBridge.js'
const data=JSON.parse(readFileSync('corrected.json'))
const groups={}
for(const side of ['near','far']){
  const samples=data.arms[side]
  const shots=data.strokes.filter(c=>c.side===side&&c.kind==='ground')
  for(const shot of shots){
    const key=[side,shot.hand,shot.twoHanded?'2H':'1H'].join(' ')
    const g=groups[key]??={count:0,linear:0,reference:0,changed:0}
    for(const offset of [-.24,0,.24]){
      const mid=Math.round((shot.t+offset-samples[0].t)*25)
      const l=mid-3,r=mid+3
      if(Math.min(samples[l].rw[2],samples[r].rw[2])<.55)continue
      const linear=bridge(samples,[],shot,l,r)
      const predicted=bridge(samples,shots,shot,l,r)
      for(let j=0;j<5;j++){
        const [x,y,c]=samples[l+1+j].rw
        if(c<.55)continue
        const error=([u,v])=>Math.hypot(u-x,v-y)*100
        g.count++
        g.linear+=error(linear[j])
        g.reference+=error(predicted[j])
        g.changed+=Number(error(linear[j])!==error(predicted[j]))
      }
    }
  }
}
for(const [key,g] of Object.entries(groups))console.log(key,g.count,g.changed,(g.linear/g.count).toFixed(2),(g.reference/g.count).toFixed(2))
