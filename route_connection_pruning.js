'use strict';
const fs=require('fs'),crypto=require('crypto'),assert=require('assert/strict');
const {dataset,digest}=require('./route_differentiation_core');
const {DifferentiationPredictor,score}=require('./route_differentiation_model');
const {seedFor}=require('./route_growth_trial');const {RNG}=require('./ten_neuron_context_experiment');
const olddir='runs/adaptive-growth/4f-v1-development',adir='runs/adaptive-growth/4g-a-v1',out='runs/adaptive-growth/4g-b-v1';
const read=f=>JSON.parse(fs.readFileSync(f));const hash=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const counts=[0,1,2,4,6,8], pass=x=>x.A.accuracy>=.9&&x.C.accuracy>=.9;
function runSeed(a,old) {
 const seed=a.seed, ledger={}, used=new Set([seed,...Object.values(old.streams),...Object.values(a.ledger)]);
 const stream=key=>{if(!(key in ledger)){let s=seedFor(seed,`4G-B:v1:${key}`);assert(!used.has(s),`stream collision ${seed}/${key}`);used.add(s);ledger[key]=s;}return ledger[key];};
 const data=Object.fromEntries(['A','C'].map(t=>[t,dataset(stream,'test',t,400,.6)]));const hashes=Object.fromEntries(Object.entries(data).map(([k,v])=>[k,digest(v)]));
 assert(hashes.A!==hashes.C);assert(Object.values(hashes).every(h=>!Object.values(a.hashes).flatMap(Object.values).includes(h)));
 const m=Object.assign(Object.create(DifferentiationPredictor.prototype),structuredClone(old.arms.jointAC.models['184']));const before=digest(m),cache={};
 function evaluate(mask){if(cache[mask])return cache[mask];const saved=[];try{for(let k=0;k<16;k++)if(mask&(1<<k)){let d=k>>2,s=k%4;saved.push([d,s,m.recurrentWeights[d][s]]);m.recurrentWeights[d][s]=0;}let result={A:score(m,data.A),C:score(m,data.C)};cache[mask]=result;return result;}finally{for(const [d,s,w] of saved)m.recurrentWeights[d][s]=w;}}
 const order=fn=>a.edges.map(e=>({k:e.k,v:fn(e)})).sort((x,y)=>x.v-y.v||x.k-y.k).map(e=>e.k);
 const rankings={W:order(e=>e.W),U:order(e=>e.C.U),H:order(e=>e.C.H),F:order(e=>Math.max(e.scores.select.A.loss,e.scores.select.C.loss))};
 let rng=new RNG(stream('random-rankings'));rankings.R=Array.from({length:32},()=>{let v=Array.from({length:16},(_,i)=>i);for(let i=15;i>0;i--){let j=rng.int(0,i);[v[i],v[j]]=[v[j],v[i]];}return v;});
 const maskFor=(arr,n)=>arr.slice(0,n).reduce((x,k)=>x|(1<<k),0);
 const masks={};for(const method of ['W','U','H','F'])masks[method]=Object.fromEntries(counts.map(n=>[n,maskFor(rankings[method],n)]));masks.R=Object.fromEntries(counts.map(n=>[n,rankings.R.map(r=>maskFor(r,n))]));
 for(const method of Object.keys(masks))for(const n of counts)for(const mask of [masks[method][n]].flat())evaluate(mask);
 const safe=pass(a.baseline.select)?a.edges.filter(e=>pass({A:e.scores.select.A.after,C:e.scores.select.C.after})).map(e=>e.k):[];
 const pairs=[];for(let i=0;i<safe.length;i++)for(let j=i+1;j<safe.length;j++){const x=safe[i],y=safe[j],mx=1<<x,my=1<<y,mask=mx|my;evaluate(mx);evaluate(my);evaluate(mask);pairs.push({x,y,mask});}
 assert.equal(digest(m),before);
 return {seed,qualified:a.qualified,ledger,hashes,rankings,masks,safe,pairs,results:cache};
}
function summarize(rows){let out={};for(const [name,pop] of [['all',rows],['qualified',rows.filter(r=>r.qualified)],['qualifiedBaseline',rows.filter(r=>r.qualified&&pass(r.results[0]))]]){
 const methods={};for(const m of ['R','W','U','H','F']){methods[m]={};for(const n of counts){const per=pop.map(r=>{let masks=[r.masks[m][n]].flat(),base=r.results[0];return {dual:mean(masks.map(k=>Number(pass(r.results[k])))),lossA:mean(masks.map(k=>r.results[k].A.loss-base.A.loss)),lossC:mean(masks.map(k=>r.results[k].C.loss-base.C.loss)),accA:mean(masks.map(k=>r.results[k].A.accuracy-base.A.accuracy)),accC:mean(masks.map(k=>r.results[k].C.accuracy-base.C.accuracy))};});methods[m][n]=Object.fromEntries(Object.keys(per[0]).map(k=>[k,mean(per.map(x=>x[k]))]));}}
 let pairTotal=0,pairFailed=0,conditionalTotal=0,conditionalFailed=0,modelsCandidate=0,modelsFailed=0,modelsConditional=0,modelsConditionalFailed=0;
 for(const r of pop){let cf=0,ct=0,f=0;if(r.pairs.length)modelsCandidate++;for(const p of r.pairs){pairTotal++;let failed=!pass(r.results[p.mask]);pairFailed+=Number(failed);f+=Number(failed);if(pass(r.results[0])&&pass(r.results[1<<p.x])&&pass(r.results[1<<p.y])){conditionalTotal++;ct++;conditionalFailed+=Number(failed);cf+=Number(failed);}}modelsFailed+=Number(f>0);modelsConditional+=Number(ct>0);modelsConditionalFailed+=Number(cf>0);}
 out[name]={n:pop.length,methods,pairs:{pairTotal,pairFailed,modelsCandidate,modelsFailed,conditionalTotal,conditionalFailed,modelsConditional,modelsConditionalFailed}};
 }return out;}
function main(){assert(!fs.existsSync(out));const ar=read(`${adir}/rows.json`),p4=read(`${olddir}/protocol.json`);assert.deepEqual(ar.map(r=>r.seed),p4.seedList);
 const files=['experiment_4g_b.md','route_connection_pruning.js','route_differentiation_core.js','route_differentiation_model.js','route_growth_trial.js','ten_neuron_context_experiment.js'];const protocol={version:'4G-B:v1',sourceHashes:Object.fromEntries(files.map(f=>[f,hash(f)])),fourAHash:hash(`${adir}/rows.json`),fourAProtocolHash:hash(`${adir}/protocol.json`),fourFHashes:Object.fromEntries(p4.seedList.map(s=>[s,hash(`${olddir}/seed-${s}.json`)])),seeds:p4.seedList,counts,randomOrders:32};fs.mkdirSync(out);fs.writeFileSync(`${out}/protocol.json`,JSON.stringify(protocol,null,2));
 const rows=ar.map((a,i)=>{const r=runSeed(a,read(`${olddir}/seed-${a.seed}.json`));console.log(`${i+1}/40 ${a.seed}: ${Object.keys(r.results).length} masks`);return r;});assert.equal(rows.filter(r=>r.qualified).length,33);for(const f of files)assert.equal(hash(f),protocol.sourceHashes[f]);fs.writeFileSync(`${out}/rows.json`,JSON.stringify(rows,null,2));fs.writeFileSync(`${out}/summary.json`,JSON.stringify(summarize(rows),null,2));}
if(require.main===module)main();module.exports={runSeed,summarize,pass};
