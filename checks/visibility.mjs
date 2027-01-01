import {readFileSync} from 'node:fs'
import {PerspectiveCamera,Vector3} from 'three'
import {prepareMotion} from '../src/motion.js'
import {prepareArmTrack} from '../src/armTrack.js'
import {normalizeState,computePovPose} from '../src/scene.js'
const data=JSON.parse(readFileSync('corrected.json'))
const cam=new PerspectiveCamera(68,16/9,.08,220)
for(const side of ['near','far']){
 const at=prepareMotion(data,side,prepareArmTrack)
 for(const stabilized of [false,true]){
  let count=0,visible=0,lob=0,lobVisible=0,peak=0
  const velocity=[]
  let prev
  for(let i=250;i<2922;i++){
   const t=i/50,state=at(t)
   if(!stabilized) delete state.lookAround
   const {eye,rotation}=computePovPose(normalizeState(state))
   cam.position.fromArray(eye)
   cam.rotation.set(...rotation,'YXZ')
   cam.updateMatrixWorld()
   const [x,z,h]=state.ball
   const p=new Vector3(x,h,z).project(cam)
   const seen=Math.max(Math.abs(p.x),Math.abs(p.y),Math.abs(p.z))<=1
   visible+=Number(seen);count++
   if(t>=43.88&&t<=45.44){lob++;lobVisible+=Number(seen)}
   if(prev) velocity.push(prev.angleTo(cam.quaternion)*50*180/Math.PI)
   prev=cam.quaternion.clone()
  }
  console.log({side,stabilized,visible,count,lobVisible,lob,peakDegreesPerSecond:Math.max(...velocity).toFixed(1)})
 }
}
