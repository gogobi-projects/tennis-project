import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {contactsFor, impactNormal} from '../src/model.js'

test('mirrored shots yield the same player-local impulse, with gravity removed',()=>{
  for(const side of ['near','far']){
    const s=side==='near'?1:-1
    const ball=[[0,0,0,1],[1,0,10*s,1],[2,5*s,0,1]]
    const n=impactNormal(ball,1,side)
    // Both one-second parabolas have equal endpoint heights.
    const length=Math.hypot(5,9.81,20)
    for(const [k,v] of [5,9.81,-20].entries()) assert.ok(Math.abs(n[k]-v/length)<1e-8)
  }
})

test('no normal from an endpoint, near bounce or uninterrupted flight',()=>{
  const ball=[[0,0,0,1],[1,0,10,1],[2,0,20,1]]
  for(const t of [0,.5,1,2]) assert.equal(impactNormal(ball,t,'near'),null)
  ball.splice(2,1,[1.025,0,9,.033],[2,0,0,1])
  assert.equal(impactNormal(ball,1,'near'),null)
})

test('all original impacts carry forward-facing unit normals',()=>{
  const d=JSON.parse(readFileSync(new URL('../ground-trained.json',import.meta.url)))
  const shots=Object.values(contactsFor(d,d.hits,()=>null,d.strokes)).flat()
  assert.equal(shots.length,35)
  for(const {faceNormal:n,t} of shots) {
    assert.ok(n && n[2]<0 && Math.abs(Math.hypot(...n)-1)<1e-8,String(t))
  }
})

import {Vector3} from 'three'
import {prepareMotion} from '../src/motion.js'
import {prepareArmTrack} from '../src/armTrack.js'
import {computeSwingState} from '../src/scene.js'
import {evaluatePlayerArmPose} from '../src/armPose.js'

test('both rigs use trajectory cues at impact without changing contact position',()=>{
  const d=JSON.parse(readFileSync(new URL('../ground-trained.json',import.meta.url)))
  for(const side of ['near','far']){
    const motion=prepareMotion(d,side,prepareArmTrack)
    for(const firstPerson of [true,false]){
      let before=0,after=0
      for(const t of d.hits[side]){
        const state=motion(t)
        const swing=computeSwingState(state.contacts[side],t,state[side],state.ball,side==='near'?-1:1)
        const normal=new Vector3(...swing.contact.faceNormal)
        const pose=s=>evaluatePlayerArmPose(s,state.head.dy,t,state.arms[side],{firstPerson})
        const baseline=pose({...swing,contact:{...swing.contact,faceNormal:undefined}})
        const current=pose(swing)
        const angle=p=>Math.acos(Math.min(1,Math.abs(new Vector3(0,0,1).applyQuaternion(p.faceQuat).dot(normal))))
        assert.ok(current.facePos.distanceTo(baseline.facePos)<1e-6)
        before+=angle(baseline)
        after+=angle(current)
      }
      console.log(side,firstPerson?'POV':'opponent', ...[before,after].map(x=>(x*180/Math.PI/d.hits[side].length).toFixed(2)))
      assert.ok(after<before)
    }
  }
})
