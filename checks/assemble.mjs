import {readFileSync,writeFileSync} from 'node:fs'
import {sample} from '../src/model.js'
import assert from 'node:assert/strict'
const read = file => JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''))
const data = {...read('player-data.json'), ...read('ball-data.json')}
for (const key of ['near','far','ball','nearHead','farHead']) {
  const points = data[key]
  assert.ok(points.length > 1,key)
  let peak = 0
  for (const [i,p] of points.entries()) {
    assert.ok(p.length >= 4 && p.every(Number.isFinite), JSON.stringify(p))
    if (!i) continue
    assert.ok(p[0] > points[i-1][0],key+' timestamp '+p[0])
    peak = Math.max(peak,sample(points,points[i-1][0],0,key==='ball')[3])
  }
  console.log(key, points.length, points[0][0], points.at(-1)[0], 'peak km/h',peak.toFixed(1))
}

// Fit uncertain contacts to the player's reachable space.
for(const side of ['near','far']){
  const sign=side==='near'?1:-1
  for(const t of data.hits[side]){
    if(t<5) continue
    const [x,z]=sample(data[side],t)
    const point=data.ball.find(p=>p[0]===t)
    const offset=point[1]-x
    point[1]=x+Math.sign(offset||sign)*Math.min(1.1,Math.max(.48,Math.abs(offset)))
    point[2]=z-sign*Math.max(.45,Math.min(1.1,sign*(z-point[2])))
  }
}
// Avoid reversing direction at a bounce behind a player. Short volleys have no bounce.
const hits=[...data.hits.near,...data.hits.far].sort((a,b)=>a-b)
const keep=[]
for(const p of data.ball){
  const next=hits.find(t=>t>p[0])
  if(p[3]<.04 && next){
    const end=data.ball.find(q=>q[0]===next)
    const start=data.ball.find(q=>q[0]===hits[hits.indexOf(next)-1])
    if(Math.abs(end[2])<4.5 || (next-start[0]<.65 && Math.abs(end[2])<9)) continue
    if(Math.abs(p[2])>Math.abs(end[2])-1 || Math.sign(p[2])!==Math.sign(end[2])){
      const u=(p[0]-start[0])/(next-start[0])
      p[2]=end[2]*Math.max(.4,u)
      p[1]=start[1]+(end[1]-start[1])*u
    }
  }
  keep.push(p)
}
// Fallback only for the legacy guessed tracks. Preserve the horizontal
// direction through each bounce, allowing a change in speed.
for (const [index,t] of hits.entries()) {
  const shot = keep.filter(p=>p[0]>=t && p[0]<=hits[index+1])
  if (shot.length<3) continue
  const a=shot[0], b=shot.at(-1)
  for (const p of shot.slice(1,-1)) {
    const fraction=(p[2]-a[2])/(b[2]-a[2])
    p[1]=a[1]+(b[1]-a[1])*fraction
  }
}
data.ball=[]
for(const [i,p] of keep.entries()){
  const q=keep[i-1]
  if(q && q[2]*p[2]<0){
    const u=q[2]/(q[2]-p[2]), t=q[0]+u*(p[0]-q[0])
    const [x,,y]=sample([q,p],t,0,true)
    if(y<1.15) data.ball.push([t,x,0,1.15])
  }
  data.ball.push(p)
}
for (const side of ['near','far']) {
  for (const t of data.hits[side]) {
    const [x,z] = sample(data[side],t)
    const [bx,bz] = sample(data.ball,t,0,true)
    if(Math.hypot(x-bx,z-bz)>1.9) console.warn('Check reach',side,t,[x,z,bx,bz].map(n=>n.toFixed(1)))
  }
}
for(let i=1;i<data.ball.length;i++){
  const [t,,z] = data.ball[i-1], [end,,Z] = data.ball[i]
  if (z*Z>=0) continue
  const cross = t+(end-t)*z/(z-Z)
  const h = sample(data.ball,cross,0,true)[2]
  if(h<.94) console.warn('Check net clearance',cross.toFixed(2),h.toFixed(2))
}
writeFileSync('rally.json',JSON.stringify(data))
