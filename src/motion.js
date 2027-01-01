import {computeGazePose} from './gaze.js'
import {prepareShaft} from './shaft.js'
import {sample,contactsFor} from './model.js'

// A symmetric five-frame filter on player positions avoids delaying the shot.
// Interpolate with shared tangents so velocity is continuous at sample times.
export function smoothTrack(track, fallback) {
  if (track.length<3) return t=>track.length?sample(track,t):fallback
  const rows=track.map((row,i)=>[row[0],...[1,2,3].map(k=>{
    if (i===0 || i===track.length-1) return row[k]
    return [1,4,6,4,1].reduce((sum,w,j)=>{
      const index=Math.min(track.length-1,Math.max(0,i+j-2))
      return sum+w*track[index][k]
    },0)/16
  })])
  const slopes=rows.map((row,i)=>{
    const a=rows[i-1]??row, b=rows[i+1]??row
    return row.map((_,k)=>(b[k]-a[k])/(b[0]-a[0]))
  })
  return t=>{
    let lo=0,hi=rows.length-1
    if (t<rows[lo][0] || t>rows[hi][0]) return sample(rows,t)
    while(hi-lo>1){
      const mid=(lo+hi)>>1
      if(rows[mid][0]<=t) lo=mid
      else hi=mid
    }
    const a=rows[lo],b=rows[hi],dt=b[0]-a[0],u=(t-a[0])/dt
    let speed2=0
    const pos=[1,2,3].map(k=>{
      const d=b[k]-a[k], m=slopes[lo][k]*dt, n=slopes[hi][k]*dt
      const A=m+n-2*d,B=3*d-2*m-n
      speed2+=((m+u*(2*B+3*u*A))/dt)**2
      return a[k]+u*(m+u*(B+u*A))
    })
    return [...pos,Math.sqrt(speed2)*3.6]
  }
}

export function prepareMotion(data,side,prepareArmTrack) {
  const body={},eye={},arms={}
  for(const s of ['near','far']){
    body[s]=smoothTrack(data[s],[0,s==='near'?12.5:-12.5,0,0])
    eye[s]=smoothTrack(data[s+'Head'],[0,0,0,0])
  }
  const headAt=(s,t)=>{
    const [dx,dy]=eye[s](t)
    return {dx,dy,yaw:0,pitch:0}
  }
  const contacts=contactsFor(data,data.hits,headAt,data.strokes,(s,t)=>body[s](t))
  for(const s of ['near','far']) {
    const joints = data.arms[s].length ? prepareArmTrack(data.arms[s],contacts[s]) : ()=>null
    const direction = prepareShaft(data.racket?.[s] ?? [])
    arms[s] = t => {
      const pose = joints(t)
      const shaft = direction(t)
      return pose && shaft ? {...pose,shaft} : pose
    }
  }
  // Dense flight samples are sorted once, then evaluated at 21 gaze times per frame.
  const path = data.ball.slice().sort((a,b)=>a[0]-b[0])
  function ballAt(t) {
    if (!path.length) return [0,0,1,0]
    if (path.length===1) return sample(path,t)
    let lo=0, hi=path.length-1
    while(hi-lo>1){
      const mid=(lo+hi)>>1
      if(path[mid][0]<=t) lo=mid
      else hi=mid
    }
    return sample([path[lo],path[hi]],t,data.spin,true)
  }
  const frame=t=>({t,near:body.near(t),far:body.far(t),head:headAt(side,t),
    ball:ballAt(t)})
  const baseFrame=t=>{
    const lookAround=Array.from({length:21},(_,i)=>frame(t+(i-10)/50))
    return {...lookAround[10],lookAround,side,contacts,hits:data.hits,
      arms:{near:arms.near(t),far:arms.far(t)},
      headOffsets:{near:headAt('near',t),far:headAt('far',t)}}
  }
  const track=data.pairedCamera?.[side]
  if (!track?.length) return baseFrame
  const start=track[0][0], end=track.at(-1)[0]
  const [pitch0,yaw0]=computeGazePose(baseFrame(start)).rotation
  return t=>{
    const state=baseFrame(t)
    if (t<=start || t>=end) return state
    const [right,up]=sample(track,t)
    const [pitch,yaw]=computeGazePose(state).rotation
    // Predictions are relative to the initial camera, not additive to ball gaze.
    const weight=Math.min(1,(t-start)/.2,(end-t)/.2)
    const limit=x=>Math.max(-.35,Math.min(.35,x))*weight
    state.head={...state.head,yaw:limit(yaw0-right-yaw),pitch:limit(pitch0+up-pitch)}
    return state
  }
}
