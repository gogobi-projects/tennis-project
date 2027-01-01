import {prepareMotion} from '../src/motion.js'
import {prepareArmTrack} from '../src/armTrack.js'
import {existsSync, readFileSync} from 'node:fs'
import assert from 'node:assert/strict'

import {computeSwingState} from '../src/scene.js'
import {evaluatePlayerArmPose} from '../src/armPose.js'

const read = file => JSON.parse(readFileSync(file,'utf8'))
const data = {...read('player-data.json'), ...read('flight.json')}
const arms = process.argv[2] ? read(process.argv[2]) : null
data.strokes = read('checks/stroke-types.json')
const replay = process.argv[3] ? read(process.argv[3]) : null
data.racket = replay ? replay.racket : existsSync('racket.json') ? read('racket.json') : undefined
data.arms = replay ? replay.arms : arms ?? {near:[],far:[]}
const motion = Object.fromEntries(['near','far'].map(s=>[s,prepareMotion(data,s,prepareArmTrack)]))
const contacts = motion.near(5).contacts
for (const side of ['near','far']) {
  const sign = side==='near'?1:-1
  let maxMiss=0, tracked=0
  for (const {t} of contacts[side]) {
    const {[side]:player,ball,head,arms:jointSamples} = motion[side](t)
    const sw = computeSwingState(contacts[side],t,player,ball,-sign)
    const frame = arms?.[side].find(p=>Math.round(p.t*25)===Math.round(t*25))
    if(frame?.rw[2]>.5) tracked++
    for(const firstPerson of [true,false]){
      const {facePos:p} = evaluatePlayerArmPose(sw,head.dy,t,jointSamples[side],{firstPerson})
      const miss = Math.hypot(player[0]+head.dx+sign*p.x-ball[0],
        head.dy+p.y-ball[2],player[1]+sign*p.z-ball[1])
      assert.ok(miss<.001,side+' at '+t+' missed by '+miss+' m')
      maxMiss=Math.max(maxMiss,miss)
    }
  }
  console.log({side,hits:contacts[side].length,maxMiss,tracked:arms?tracked:'no arm data'})
}

if (arms) {
  for (const side of ['near','far']) {
    let frames=0, baseline=0, fitted=0
    for (const pose of arms[side]) {
      const {t,rw:[x,h,confidence]}=pose
      if (confidence<=.5 || !contacts[side].some(c=>Math.abs(t-c.t)<=.4)) continue
      const state=motion[side](t)
      const sw=computeSwingState(contacts[side],t,state[side],state.ball,side==='near'?-1:1)
      const {dy}=state.head
      const distance = input => {
        const wrist=evaluatePlayerArmPose(sw,dy,t,input,{firstPerson:true}).rightWrist
        return Math.hypot(wrist.x-x,wrist.y+dy-h)
      }
      baseline+=distance(null)
      fitted+=distance(state.arms[side])
      frames++
    }
    console.log(side,frames,'swing frames, mean right wrist deviation from tracker in cm:',(baseline*100/frames).toFixed(1),'->',(fitted*100/frames).toFixed(1))
    assert.ok(frames>0 && fitted<baseline)
  }
}
