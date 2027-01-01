import {test} from 'node:test'
import assert from 'node:assert/strict'
import {prepareMotion} from '../src/motion.js'
import {computeGazePose} from '../src/gaze.js'

for (const side of ['near','far']) test('paired camera changes only '+side+' orientation within its interval',()=>{
  const data={near:[[0,0,12,0]],far:[[0,0,-12,0]],nearHead:[],farHead:[],
    arms:{near:[],far:[]},hits:{near:[],far:[]},ball:[[0,0,0,1]]}
  const base=prepareMotion(data,side)
  const paired={...data,pairedCamera:{[side]:[[1,0,0],[2,.2,.1],[3,.3,.2]]}}
  const motion=prepareMotion(paired,side)
  const other=side==='near'?'far':'near'
  assert.deepEqual(prepareMotion(paired,other)(2),prepareMotion(data,other)(2))
  for(const t of [0,1,3,4]) assert.deepEqual(motion(t),base(t))
  const a=base(1.5), b=motion(1.5)
  const [pitch,yaw]=computeGazePose(a).rotation
  const [p,y]=computeGazePose(b).rotation
  assert.ok(Math.abs(p-pitch-.05)<1e-8 && Math.abs(y-yaw+.1)<1e-8)
  assert.deepEqual({...b,head:a.head},a)
})

import {buildManifest,mapBroadcastToPov,mapPovToBroadcast} from '../paired/ui.js'

test('studio manifest preserves synthetic provenance and maps both sides of a drift change',()=>{
  const anchors=[[9,11.1],[1,3],[5,7]]
  const state={session:'practice',side:'far',source:'synthetic',hfov:92,
    broadcast:'court.mp4',pov:'head.mp4',anchors,strokes:[{t:4,kind:'slice'}]}
  const {manifest}=buildManifest(state)
  assert.deepEqual(manifest,{...state,anchors:[[1,3],[5,7],[9,11.1]]})
  for (const t of [1,3,5,7,9]){
    const mapped=mapBroadcastToPov(manifest.anchors,t)
    assert.ok(Math.abs(mapPovToBroadcast(manifest.anchors,mapped.time).time-t)<1e-8)
  }
  assert.equal(mapBroadcastToPov([[1,3],[5,2]],2),null)
})
