import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {applyStrokeModel} from '../src/strokeModel.js'
import {contactsFor,sample} from '../src/model.js'

const read = name => JSON.parse(readFileSync(new URL('../'+name,import.meta.url)))
test('deployed stroke model uses external data and protects observed joints',()=>{
  const model=read('stroke-model.json'), data=read('corrected.json')
  const sources=new Map(read('references/poses.json').map(p=>[p.id,p.source]))
  assert.ok(model.trainingIds.length)
  for(const id of model.trainingIds){
    assert.ok(sources.has(id))
    assert.doesNotMatch(id,/^ao-/i)
    assert.doesNotMatch(sources.get(id),/Sinner.*Rune|Rune.*Sinner/i)
  }
  const contacts=contactsFor(data,data.hits,(side,t)=>({dx:sample(data[side+'Head'],t)[0]}),data.strokes)
  for(const side of ['near','far']){
    const original=data.arms[side]
    const result=applyStrokeModel(structuredClone(original),contacts[side],model,side)
    assert.notDeepEqual(result,original)
    const specialty=contacts[side].filter(c=>c.kind!=='ground')
    assert.deepEqual(applyStrokeModel(original,specialty,model,side),original)
    original.forEach((f,i)=>{
      for(const key of ['rw','lw','rs','ls','re','le']){
        if(f[key][2]>=.8) assert.deepEqual(result[i][key],f[key])
      }
    })
  }
})
