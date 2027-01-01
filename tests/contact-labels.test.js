import test from 'node:test'
import assert from 'node:assert/strict'
import {contactsFor} from '../src/model.js'

test('a reviewed one-handed slice retains its grip even across the body', () => {
  const tracks = { near:[[0,0,11,0]], ball:[[0,.2,10,1]] }
  const labels = [{side:'near', t:0, kind:'slice', hand:'backhand', twoHanded:false}]
  const {near} = contactsFor(tracks,{near:[0],far:[]},()=>({dx:.1}),labels)
  assert.deepEqual(near[0],{t:0,right:.1,forward:1,height:1,kind:'slice',hand:'backhand',twoHanded:false})
})

test('both players use the reviewed stroke and grip at all broadcast contacts', async () => {
  const {readFileSync} = await import('node:fs')
  const read = file => JSON.parse(readFileSync(new URL('../'+file,import.meta.url),'utf8'))
  const labels = read('checks/stroke-types.json')
  const tracks = {...read('player-data.json'), ...read('refit.json')}
  const contacts = contactsFor(tracks, tracks.hits, ()=>null, labels)
  assert.equal(labels.length, contacts.near.length + contacts.far.length)
  for (const {side,t,kind,hand,twoHanded} of labels) {
    const shot = contacts[side].find(c=>Math.abs(c.t-t)<.08)
    assert.ok(shot, side+' at '+t)
    assert.deepEqual([shot.kind,shot.hand,shot.twoHanded],[kind,hand,twoHanded])
  }
})
