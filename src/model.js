export const corners = [[-5.485,-11.885],[5.485,-11.885],[5.485,11.885],[-5.485,11.885]]
const CALIBRATION_ERROR = 'Mark four distinct court corners.'

// Solve the image-to-court homography from four marked court corners.
export function calibrate(points){
 if(
  !Array.isArray(points)||
  points.length!==4||
  points.some(p=>!Array.isArray(p)||p.length<2||!Number.isFinite(p[0])||!Number.isFinite(p[1]))
 ){
  throw Error(CALIBRATION_ERROR)
 }
 // Center and scale image coordinates so the homogeneous system stays well-conditioned at any scale.
 const mu=points.reduce((s,[u])=>s+u,0)/4
 const mv=points.reduce((s,[,v])=>s+v,0)/4
 const scale=points.reduce((m,[u,v])=>Math.max(m,Math.abs(u-mu),Math.abs(v-mv)),0)
 if(!Number.isFinite(scale)||scale===0) throw Error(CALIBRATION_ERROR)

 const norm=points.map(([u,v])=>[(u-mu)/scale,(v-mv)/scale])
 for(const [i,j,k] of [[0,1,2],[0,1,3],[0,2,3],[1,2,3]]){
  const area2=(norm[j][0]-norm[i][0])*(norm[k][1]-norm[i][1])-(norm[j][1]-norm[i][1])*(norm[k][0]-norm[i][0])
  if(Math.abs(area2)<1e-9) throw Error(CALIBRATION_ERROR)
 }

 const rows=norm.flatMap(([un,vn],i)=>{
  const [x,z]=corners[i]
  return [[un,vn,1,0,0,0,-un*x,-vn*x,-x],[0,0,0,un,vn,1,-un*z,-vn*z,-z]]
 })

 // Complete pivoting solves the 8x9 nullspace regardless of where the vanishing line lies.
 const perm=[0,1,2,3,4,5,6,7,8]
 for(let i=0;i<8;i++){
  let bestRow=i, bestCol=i, bestVal=0
  for(let r=i;r<8;r++){
   for(let c=i;c<9;c++){
    const val=Math.abs(rows[r][c])
    if(val>bestVal){bestVal=val;bestRow=r;bestCol=c}
   }
  }
  if(bestVal<1e-9) throw Error(CALIBRATION_ERROR)
  if(bestRow!==i) [rows[i],rows[bestRow]]=[rows[bestRow],rows[i]]
  if(bestCol!==i){
   ;[perm[i],perm[bestCol]]=[perm[bestCol],perm[i]]
   for(let r=0;r<8;r++) [rows[r][i],rows[r][bestCol]]=[rows[r][bestCol],rows[r][i]]
  }
  const divisor=rows[i][i]
  for(let c=i;c<9;c++) rows[i][c]/=divisor
  for(let r=0;r<8;r++){
   if(r===i) continue
   const factor=rows[r][i]
   if(factor===0) continue
   for(let c=i;c<9;c++) rows[r][c]-=factor*rows[i][c]
  }
 }

 const h=Array(9)
 h[perm[8]]=1
 for(let i=0;i<8;i++) h[perm[i]]=-rows[i][8]
 const [a,b,c,d,e,f,g,h2,k]=h
 const hNorm=Math.hypot(...h)
 const det=(a*(e*k-f*h2)-b*(d*k-f*g)+c*(d*h2-e*g))/(hNorm*hNorm*hNorm)
 if(!Number.isFinite(det)||Math.abs(det)<1e-12) throw Error(CALIBRATION_ERROR)
 return (u,v)=>{
  const un=(u-mu)/scale, vn=(v-mv)/scale, w=g*un+h2*vn+k
  return [(a*un+b*vn+c)/w,(d*un+e*vn+f)/w]
 }
}

// Each sample stores seconds, lateral position, depth and height in metres.
export function sample(track,t,spin=0,ball=false){
 if(!Array.isArray(track)||track.length===0||typeof t!=='number'||Number.isNaN(t)) return [0,0,0,0]

 let sorted=track
 for(let k=1;k<track.length;k++){
  if(track[k][0]<track[k-1][0]){
   sorted=track.slice().sort((a,b)=>a[0]-b[0])
   break
  }
 }

 if(sorted.length===1||t<sorted[0][0]) return sorted[0].slice(1,4).concat(0)
 const last=sorted.at(-1)
 if(t>last[0]) return last.slice(1,4).concat(0)

 let i=sorted.findIndex(p=>p[0]>t)
 if(i===-1) i=sorted.length-1
 const [s,x,z,y]=sorted[i-1], [end,X,Z,Y]=sorted[i], dt=end-s
 if(dt<=0) return [X,Z,Y,0]

 const u=(t-s)/dt
 const a=ball?9.81+(Number.isFinite(spin)?spin:0):0
 return [x+(X-x)*u,z+(Z-z)*u,y+(Y-y)*u+a*dt*dt*u*(1-u)/2,
 Math.hypot((X-x)/dt,(Z-z)/dt,(Y-y)/dt+a*dt*(.5-u))*3.6]
}
export const demo={
 near:[[0,-2,13,0],[1.2,1,12.6,0],[2.22,2.6,13,0],[3.5,-1,12,0],[4.44,-3,12.7,0]],
 far:[[0,0,-12,0],[1.1,2,-13,0],[2.4,-.5,-12,0],[3.33,-2,-13,0],[4.44,0,-12,0]],
 ball:[[0,-1.3,12,1],[.78,1.6,-8,.033],[1.1,1.3,-12,.95],[1.89,2.6,8,.033],[2.22,3.3,12,1.1],[3,-1.7,-8,.033],[3.33,-2.7,-12,1],[4.12,-2,8,.033],[4.44,-2.3,11.8,1]],
 hits:{near:[0,2.22,4.44],far:[1.1,3.33]}
}

// A change in ball momentum constrains the string-bed normal, but includes
// tangential friction too. Use this as a pose hint only at genuine hit knots.
export function impactNormal(ball,t,side,spin=0) {
  const i=ball.findIndex(p=>Math.abs(p[0]-t)<1e-6)
  if(i<=0 || i===ball.length-1) return null
  const dt=.04
  const window=ball.filter(p=>Math.abs(p[0]-t)<=dt+.000001)
  if(window.some(p=>p[3]<=.04)) return null
  // Only use the two adjacent flight segments. A sparse segment can span
  // many frames, while a dense path may have a knot every five milliseconds.
  let lo=i-1,hi=i+1
  while(lo>0 && ball[lo][0]>t-dt) lo--
  while(hi<ball.length-1 && ball[hi][0]<t+dt) hi++
  if(ball[lo][0]>t-dt+1e-6 || ball[hi][0]<t+dt-1e-6) return null
  const before=sample(ball.slice(lo,i+1),t-dt,spin,true)
  const after=sample(ball.slice(i,hi+1),t+dt,spin,true)
  const sign=side==='near'?1:-1
  const [,x,z,h]=ball[i]
  const incoming=sign*(z-before[1])/dt
  const outgoing=sign*(after[1]-z)/dt
  if(incoming<=0 || outgoing>=0) return null
  const right=sign*(after[0]+before[0]-2*x)/dt
  const up=(after[2]+before[2]-2*h)/dt+(9.81+spin)*dt
  const depth=outgoing-incoming
  const length=Math.hypot(right,up,depth)
  return Number.isFinite(length) && length>1 ? [right/length,up/length,depth/length] : null
}

// A stroke belongs to its contact, even when the ball crosses the body later.
export function contactsFor(tracks, hits, headAt, strokes = [], bodyAt = (side,t)=>sample(tracks[side],t)) {
  const contacts = {near: [], far: []}
  for (const side of ['near','far']) {
    const sign = side === 'near' ? 1 : -1
    for (const t of hits[side]) {
      if (!tracks[side].length || !tracks.ball.length) continue
      const [x,z] = bodyAt(side,t)
      const [bx,bz,height] = sample(tracks.ball,t,0,true)
      const head = headAt(side,t)
      const right = sign*(bx-x-(head?.dx ?? 0))
      const forward = sign*(z-bz)
      const observed = strokes.find(s=>s.side===side && Math.abs(s.t-t)<.18)
      const hand = observed?.hand ?? (right<0?'backhand':'forehand')
      const faceNormal=impactNormal(tracks.ball,t,side,tracks.spin)
      contacts[side].push({t,right,forward,height,hand,
        ...(faceNormal ? {faceNormal} : {}),
        kind:observed?.kind ?? 'ground',
        twoHanded:observed?.twoHanded ?? (hand === 'backhand')})
    }
  }
  return contacts
}
