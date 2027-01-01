// Reconstruct missing wrist samples using the bend in other swings at the
// same time relative to contact. Anchor the estimate to the visible endpoints.
export function bridge(samples, contacts, shot, left, right) {
  const a=samples[left], b=samples[right]
  const matches=contacts.filter(c=>c!==shot && Math.abs(c.t-shot.t)>1.2 &&
    c.kind===shot.kind && c.hand===shot.hand && c.twoHanded===shot.twoHanded)
  const refs=matches.map(c=>Math.round((c.t-shot.t)*25)).filter(offset=>
    samples[left+offset]?.rw[2]>=.55 && samples[right+offset]?.rw[2]>=.55)
  return samples.slice(left+1,right).map((p,i)=>{
    const u=(i+1)/(right-left)
    const line=(j,k)=>samples[left+j].rw[k]*(1-u)+samples[right+j].rw[k]*u
    const good=refs.filter(j=>samples[left+1+i+j].rw[2]>=.55)
    return [0,1].map(k=>{
      const bends=good.map(j=>samples[left+1+i+j].rw[k]-line(j,k)).sort((a,b)=>a-b)
      const n=bends.length
      const median=n?(bends[(n-1)>>1]+bends[n>>1])/2:0
      return line(0,k)+median*n/(n+3)
    })
  })
}
