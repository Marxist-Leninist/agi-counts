
import fs from 'node:fs';import crypto from 'node:crypto';import {performance} from 'node:perf_hooks';
const f=fs.readFileSync(process.argv[3] ?? 'ids.bin');
const hash=crypto.createHash('sha256').update(f).digest('hex');if(hash!=='512ffd5db6b175451c3dfe7162c5a0104320df5f04623146ea2003cdad2382d7')throw Error('wrong data');
let a=new Uint32Array(f.buffer,f.byteOffset,f.length/4);
const H=32768,L=8,N=a.length,lo=H,hi=N-H;
const frac=Number(process.argv[2]); const dv0=Math.floor(N/2)-16384,dv1=dv0+32768;
const parts=Array.from({length:16},()=>[]);let st=0, row=0;
for(let i=0;i+2<N;i++)if(a[i]===2969&&a[i+1]===238&&a[i+2]===252){
 const en=i+3, ix=Math.min(15,Math.floor(row/22716*16));
 if(st>=lo&&en<=hi&&(en<=dv0||st>=dv1))parts[ix].push({st,en,key:crypto.createHash('sha256').update('counts-nested-seed-611:'+row).digest('hex').slice(0,16)});
 row++;st=en;
}
if(row!==22716||st!==N)throw Error('Training delimiter mismatch');
const docs=parts.flatMap(g=>g.sort((x,y)=>x.key.localeCompare(y.key)||x.st-y.st).slice(0,Math.floor(g.length*frac))).sort((x,y)=>x.st-y.st);
const n=docs.reduce((s,d)=>s+d.en-d.st,0), train=new Uint32Array(n);
let cursor=0;for(const d of docs){train.set(a.subarray(d.st,d.en),cursor);cursor+=d.en-d.st;}
const nAll=parts.flat().reduce((s,d)=>s+d.en-d.st,0);
const partInfo=parts.map(g=>[g.length,Math.floor(g.length*frac)]);

if(n!==3576772||crypto.createHash('sha256').update(Buffer.from(train.buffer)).digest('hex')!=='c326e24fad0f200515ec886249d978619046ecb740d59434f9ef577f5986d7c3')throw Error('wrong training data');
const cpu0=process.cpuUsage(),wall0=performance.now();
const u=new Uint32Array(201000);for(const i of train){if(i>=u.length)throw Error('vocab');u[i]++};let uni=0;for(let i=1;i<u.length;i++)if(u[i]>u[uni])uni=i;
const pUni=i=>(u[i]+0.1)/(n+0.1*u.length), models=[], hist=new Uint32Array(n+1),details=[];
for(let k=1;k<=L;k++){
 const t=performance.now(), z=new Uint32Array(n-k);for(let j=0;j<z.length;j++)z[j]=j+k;
 function cmp(i,j){for(let d=1;d<=k;d++){let v=train[i-d]-train[j-d];if(v)return v;}return train[i]-train[j];}
 z.sort(cmp);
 let m=0,ctx=0; // compact sorted target-position representatives in place
 const count=new Uint32Array(z.length);
 for(let l=0,r=1;l<z.length;l=r){
  r=l+1;while(r<z.length&&cmp(z[l],z[r])===0)r++;
  const idx=z[l], c=r-l;
  let diff=m===0;if(m)for(let d=1;d<=k;d++)if(train[z[m-1]-d]!==train[idx-d]){diff=true;break;}
  if(diff)ctx++;
  z[m]=idx;count[m]=c;m++;hist[c]++;
 }
 models.push({k,z:z.subarray(0,m),count:count.subarray(0,m),ctx});
 details.push({order:k,pairs:m,contexts:ctx,seconds:(performance.now()-t)/1000});console.log(details.at(-1));
}

const total=hist.reduce((v,c)=>v+c,0), budget=Number(process.argv[3]);
if(!Number.isInteger(budget)||budget<1||budget>total)throw Error('bad budget');
let cut=n,rest=budget;while(cut>=1&&hist[cut]<=rest){rest-=hist[cut--];}
let kept=0;const counts=[];
for(const m of models) {
 let end=0;
 for(let i=0;i<m.z.length;i++) {
  const c=m.count[i];if(c<cut||(c===cut&&rest<=0))continue;
  if(c===cut)rest--;
  m.z[end]=m.z[i];m.count[end]=c;end++;
 }
 m.z=m.z.subarray(0,end);m.count=m.count.subarray(0,end);
 counts.push(end);kept+=end;
}
if(kept!==budget)throw Error('capacity mismatch');
const buildCPU=process.cpuUsage(cpu0),buildSec=(performance.now()-wall0)/1000;
const mixes=[.01,.025,.05,.10,.20,.35,.50,.65,.80,.95], ds=[.1,.25,.5,.75,.9,.97,1.0];
const c=new Uint32Array(L), ns=new Uint32Array(L), ks=new Uint32Array(L);
function stat(context,tok){
  c.fill(0);ns.fill(0);ks.fill(0);let greedy=uni;
  for(const {k,z,count} of models) {
    const o=k-1;
    function cmp(i){for(let d=1;d<=k;d++){const v=train[z[i]-d]-context[d-1];if(v)return v;}return 0;}
    let l=0,r=z.length;
    while(l<r){const h=(l+r)>>>1;if(cmp(h)<0)l=h+1;else r=h;}
    let peak=0;
    for(let i=l;i<z.length&&cmp(i)===0;i++){
      const q=train[z[i]],v=count[i];ns[o]+=v;ks[o]++;
      if(q===tok)c[o]=v;
      if(v>peak){peak=v;greedy=q;}
    }
    if(!ns[o]&&!models[o+1]?.z.length)break;
  }
  return greedy;
}
function absDiscount(base,c,ns,ks,delta){
 let p=base;
 for(let i=0;i<ns.length;i++)if(ns[i]){
    p=Math.max(c[i]-delta,0)/ns[i]+delta*ks[i]/ns[i]*p;
 }
 return p;
}
function bruteFixture(){
 const empirical=[[3,1,0,0],[0,1,2,0],[0,0,0,0],[0,0,0,5]],base=[.4,.3,.2,.1];
 const nn=empirical.map(o=>o.reduce((a,b)=>a+b,0)),distinct=empirical.map(o=>o.filter(x=>x>0).length);
 let checks=0,maxError=0;
 for(const d of ds){let explicit=base.slice();
   for(let j=0;j<nn.length;j++)if(nn[j]){
     const residual=1-empirical[j].reduce((s,v)=>s+Math.max(v-d,0)/nn[j],0);
     explicit=explicit.map((x,i)=>Math.max(empirical[j][i]-d,0)/nn[j]+residual*x);
   }
   let sum=0;for(let k=0;k<base.length;k++){
      const a=absDiscount(base[k],empirical.map(o=>o[k]),nn,distinct,d);
      sum+=a;maxError=Math.max(maxError,Math.abs(a-explicit[k]));checks++;
   }
   if(Math.abs(sum-1)>1e-12||maxError>1e-12)throw Error('normalization parity');
 }
 return {checks,maxError};
}
const parity=bruteFixture(),ctx=new Uint32Array(L);
function lookup(at){
 const tok=a[at],pb=pUni(tok);let q=pb;
 for(let i=0;i<L;i++)ctx[i]=a[at-1-i];
 const greedy=stat(ctx,tok);
 for(let j=L-1;j>=0;j--)if(ns[j]){q=c[j]/ns[j];break;}
 return [pb,q,greedy===tok];
}

const keys=['neither','shortOnly','longOnly','both'];
const retained=[0,counts.slice(0,2).reduce((a,b)=>a+b,0),counts.slice(2).reduce((a,b)=>a+b,0),400000];
const tEval=performance.now();
function evaluate(start,end) {
 const all=[0,0,0,0],blocks=[],access=[0,0,0,0],hits=[0,0,0,0];
 for(let i=start+L;i<end;i++) {
  const [p,q]=lookup(i);
  const s=ns[1]?1:ns[0]?0:-1;
  let l=-1;for(let j=L-1;j>=2;j--)if(ns[j]){l=j;break;}
  const b=l>=0?l:s;
  const picks=[-1,s,l,b];
  const losses=picks.map((o,j)=>{
   if(o>=0){access[j]+=ks[o];hits[j]++;return -Math.log2(.5*p+.5*c[o]/ns[o]);}
   return -Math.log2(p);
  });
  if(Math.abs(losses[3]+Math.log2(.5*p+.5*q))>1e-12)throw Error('parity');
  losses.forEach((v,j)=>all[j]+=v);
  const ix=Math.floor((i-start-L)/512), rec=blocks[ix]??(blocks[ix]=[0,0]);
  rec[0]+=losses[1]+losses[2]-losses[0]-losses[3];rec[1]++;
 }
 const n=end-start-L, bpt=all.map(v=>v/n);
 return {n,bpt,blocks,matchedContexts:hits,selectedRowContinuations:access,synergy:bpt[1]+bpt[2]-bpt[0]-bpt[3]};
}
const head=evaluate(0,lo),tail=evaluate(hi,N);
const bpt=head.bpt.map((v,j)=>(v+tail.bpt[j])/2);
if(head.n+tail.n!==65520||Math.abs(bpt[3]-9.408620727545042)>1e-10)throw Error('control parity');
let seed=6115912;
function drawUniform(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
function interval(...halves){
 const ret=[];
 for(let i=0;i<20000;i++){
  let sum=0,n=0;
  for(const h of halves)for(let j=0;j<h.blocks.length;j++){
   const [v,c]=h.blocks[Math.floor(drawUniform()*h.blocks.length)];sum+=v;n+=c;
  }
  ret.push(sum/n);
 }
 ret.sort((a,b)=>a-b);return [ret[500],ret[19499]];
}
const result={D:n,budget,counts,keys,retained,bpt,head,tail,interaction:bpt[1]+bpt[2]-bpt[0]-bpt[3],CI95:interval(head,tail),CI95Head:interval(head),CI95Tail:interval(tail),buildSec,evalSec:(performance.now()-tEval)/1000};
fs.writeFileSync('result.json',JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify({...result,head:{...head,blocks:head.blocks.length},tail:{...tail,blocks:tail.blocks.length}}));
