import {readFileSync,writeFileSync} from 'node:fs'
const json = file=>JSON.parse(readFileSync(file))
const tracks=json('arms.json'), shots=json('checks/stroke-types.json')
const groups={}
for(const c of shots){
  const name=[c.side,c.hand,c.kind,c.twoHanded?'2h':'1h'].join('-')
  const frames=tracks[c.side].filter(p=>Math.abs(p.t-c.t)<=.42)
  const good=frames.filter(p=>p.rw[2]>=.55).length
  ;(groups[name]??=[]).push({t:c.t,confidence:c.confidence,good,frames})
}
// Hide 200 ms of wrist observations and compare a same-player example
// against straight interpolation. Never let the target supply its own reference.
for(const [name,clips] of Object.entries(groups)){
  clips.sort((a,b)=>b.good-a.good)
  let linear=0,ref=0,n=0
  for(const clip of clips) for(const offset of [-.2,0,.2]){
    const center=Math.round((clip.t+offset-clip.frames[0].t)*25)
    const a=clip.frames[center-3]?.rw,b=clip.frames[center+3]?.rw
    if(!a||!b||Math.min(a[2],b[2])<.55) continue
    const other=clips.find(x=>x!==clip&&x.confidence==='high')
    if(!other) continue
    const idx=Math.round((other.t+offset-other.frames[0].t)*25)
    const u=other.frames[idx-3]?.rw,v=other.frames[idx+3]?.rw
    if(!u||!v||Math.min(u[2],v[2])<.55) continue
    for(let i=-2;i<=2;i++){
      const p=clip.frames[center+i].rw,q=other.frames[idx+i].rw
      if(Math.min(p[2],q[2])<.55) continue
      const mix=(x,y)=>x+(y-x)*(i+3)/6
      const error=[0,1].map(j=>mix(a[j],b[j])-p[j])
      linear+=Math.hypot(...error)
      ref+=Math.hypot(...error.map((e,j)=>e+q[j]-mix(u[j],v[j])))
      n++
    }
  }
  console.log(name,clips.length,'best',clips[0].t,'samples',n,'linear/reference cm',n?[linear,ref].map(x=>(100*x/n).toFixed(1)):'-')
}
writeFileSync('stroke-library.json',JSON.stringify(groups))
