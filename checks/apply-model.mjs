import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {contactsFor,sample} from '../src/model.js'
import {applyStrokeModel} from '../src/strokeModel.js'
import assert from 'node:assert/strict'

const [input='corrected.json',output='trained.json',modelPath='stroke-model.json']=process.argv.slice(2)
assert.notEqual(resolve(input),resolve(output),'Preserve the unmodified observations')
const read=file=>JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''))
const data=read(input), model=read(modelPath)
assert.ok(model.trainingIds?.length,'Model has no training records')
const contacts=contactsFor(data,data.hits,(side,t)=>({dx:sample(data[side+'Head'],t)[0]}),data.strokes)
const changes={}
for(const side of ['near','far']){
  const original=data.arms[side]
  const next=applyStrokeModel(structuredClone(original),contacts[side],model,side)
  assert.equal(next.length,original.length)
  let changed=0
  for(const [i,frame] of next.entries()){
    assert.equal(frame.t,original[i].t)
    for(const joint of ['rw','lw','re','le','rs','ls']){
      assert.ok(frame[joint].length===3 && frame[joint].every(Number.isFinite))
      if(frame[joint].some((x,k)=>Math.abs(x-original[i][joint][k])>1e-6)) changed++
    }
  }
  data.arms[side]=next
  changes[side]=changed
}
data.training={ids:model.trainingIds,changedJointSamples:changes}
console.log('Changed joint samples',changes)
writeFileSync(output,JSON.stringify(data))
