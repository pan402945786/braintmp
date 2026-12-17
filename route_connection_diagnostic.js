'use strict';
const fs = require('fs'), path = require('path'), crypto = require('crypto'), assert = require('assert/strict');
const { dataset, digest } = require('./route_differentiation_core');
const { DifferentiationPredictor, score } = require('./route_differentiation_model');
const { seedFor } = require('./route_growth_trial');
const input = 'runs/adaptive-growth/4f-v1-development';
const output = 'runs/adaptive-growth/4g-a-v1';
const hash = f => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const mean = a => a.reduce((s,x)=>s+x,0)/a.length;
const modelOf = x => Object.assign(Object.create(DifferentiationPredictor.prototype), structuredClone(x));
const ranks = a => a.map(x => 1 + a.filter(y=>y<x).length + (a.filter(y=>y===x).length-1)/2);
function corr(a,b) { const x=mean(a),y=mean(b); let xy=0,xx=0,yy=0; for(let i=0;i<a.length;i++){const u=a[i]-x,v=b[i]-y;xy+=u*v;xx+=u*u;yy+=v*v;} return xx*yy < 1e-24 ? null : xy/Math.sqrt(xx*yy); }
const rho = (a,b) => corr(ranks(a),ranks(b));
function activity(m,data) {
 const xs=Array.from({length:16},()=>[]), ys=Array.from({length:16},()=>[]), u=Array(16).fill(0);
 for(const ep of data) {const {hidden}=m.forward(ep); for(let t=1;t<12;t++) for(let d=0;d<4;d++) for(let s=0;s<4;s++) {let k=d*4+s,x=hidden[t-1][s],y=hidden[t][d];xs[k].push(x);ys[k].push(y);u[k]+=Math.abs(m.recurrentWeights[d][s]*x);}}
 return u.map((v,k)=>({U:v/xs[k].length,H:Math.abs(corr(xs[k],ys[k]) ?? 0)}));
}
function block(m,data,k,base) {let d=Math.floor(k/4),s=k%4,w=m.recurrentWeights[d][s]; m.recurrentWeights[d][s]=0; let out; try {out=score(m,data);} finally {m.recurrentWeights[d][s]=w;} return {loss:out.loss-base.loss, accuracy:base.accuracy-out.accuracy, after:out}; }
function argmin(a) {return a.reduce((best,v,i)=>v<a[best]?i:best,0);}
function runSeed(seed, original) {
 let used=new Set([seed,...Object.values(original.streams)]), ledger={};
 const stream = key => {if(!(key in ledger)){let v=seedFor(seed,`4G-A:v1:${key}`);assert(!used.has(v),`stream collision ${seed} ${key}`);used.add(v);ledger[key]=v;}return ledger[key];};
 const data={}; for(const split of ['select','test']) {data[split]={};for(const task of ['A','C'])data[split][task]=dataset(stream,split,task,400,0.6);}
 const hashes=Object.fromEntries(Object.entries(data).map(([k,v])=>[k,Object.fromEntries(Object.entries(v).map(([t,d])=>[t,digest(d)]))]));
 assert.equal(new Set(Object.values(hashes).flatMap(Object.values)).size,4);
 const snapshot=original.arms.jointAC.models['184']; const m=modelOf(snapshot); const before=digest(m);
 const base={},activities={};for(const split of ['select','test']) {base[split]={};for(const t of ['A','C'])base[split][t]=score(m,data[split][t]);}
 for(const t of ['A','C'])activities[t]=activity(m,data.select[t]);
 const edges=Array.from({length:16},(_,k)=>{const d=Math.floor(k/4),s=k%4; const scores={};for(const split of ['select','test']){scores[split]={};for(const t of ['A','C'])scores[split][t]=block(m,data[split][t],k,base[split][t]);}return {k,d,s,W:Math.abs(m.recurrentWeights[d][s]), A:activities.A[k],C:activities.C[k],scores};});
 assert.equal(digest(m),before);assert.equal(before,digest(snapshot));
 const chosen={W:argmin(edges.map(e=>e.W)),U:argmin(edges.map(e=>e.C.U)),H:argmin(edges.map(e=>e.C.H)),F:argmin(edges.map(e=>Math.max(e.scores.select.A.loss,e.scores.select.C.loss)))};
 const orig=original.arms.jointAC.scores.find(s=>s.window===184); let qualified=orig.A.accuracy>=.9&&orig.next.accuracy>=.9;
 const ranksOut={}; for(const [name,get] of Object.entries({W:e=>e.W,U_A:e=>e.A.U,H_A:e=>e.A.H,U_C:e=>e.C.U,H_C:e=>e.C.H})) {ranksOut[name]={};for(const t of ['A','C'])ranksOut[name][t]=rho(edges.map(get),edges.map(e=>e.scores.test[t].loss));}
 return {seed,qualified,ledger,hashes,baseline:base,edges,chosen,ranks:ranksOut};
}
function summarize(rows) {
 let result={};for(const [label,pop] of [['all',rows],['qualified',rows.filter(r=>r.qualified)]]) {
  const groups={};for(const method of ['R','W','U','H','F']) {let per=pop.map(r=>{const edges=method==='R'?r.edges:[r.edges[r.chosen[method]]];return {A:mean(edges.map(e=>e.scores.test.A.loss)),C:mean(edges.map(e=>e.scores.test.C.loss)),accA:mean(edges.map(e=>e.scores.test.A.accuracy)),accC:mean(edges.map(e=>e.scores.test.C.accuracy)),dual:mean(edges.map(e=>Number(e.scores.test.A.after.accuracy>=.9&&e.scores.test.C.after.accuracy>=.9))),aImportant:mean(edges.map(e=>Number(e.scores.test.A.loss>=.05)))};}); groups[method]=Object.fromEntries(Object.keys(per[0]).map(k=>[k,mean(per.map(p=>p[k]))]));}
  const rank={};for(const key of ['W','U_A','H_A','U_C','H_C']){rank[key]={};for(const t of ['A','C']){const v=pop.map(r=>r.ranks[key][t]).filter(x=>x!==null);rank[key][t]={mean:v.length?mean(v):null,n:v.length};}}
  const categories={both:0,onlyA:0,onlyC:0,neither:0};for(const r of pop)for(const e of r.edges){let a=e.scores.test.A.loss>=.05,c=e.scores.test.C.loss>=.05;categories[a&&c?'both':a?'onlyA':c?'onlyC':'neither']++;}
  result[label]={n:pop.length,groups,rank,categories,baselineDual:pop.filter(r=>r.baseline.test.A.accuracy>=.9&&r.baseline.test.C.accuracy>=.9).length};
 }return result;
}
function main() {
 assert(!fs.existsSync(output),'output exists'); const protocol4=JSON.parse(fs.readFileSync(path.join(input,'protocol.json'))); const files=['experiment_4g_a.md','route_connection_diagnostic.js','route_differentiation_core.js','route_differentiation_model.js','route_growth_trial.js','ten_neuron_context_experiment.js'];
 const protocol={version:'4G-A:v1',description:'see experiment_4g_a.md; exploratory fixed 40 snapshots, no training',sourceHashes:Object.fromEntries(files.map(f=>[f,hash(f)])),inputProtocolHash:hash(path.join(input,'protocol.json')),inputSeedHashes:Object.fromEntries(protocol4.seedList.map(s=>[s,hash(path.join(input,`seed-${s}.json`))])),seeds:protocol4.seedList};
 fs.mkdirSync(output);fs.writeFileSync(path.join(output,'protocol.json'),JSON.stringify(protocol,null,2));
 const rows=protocol.seeds.map((seed,i)=>{const old=JSON.parse(fs.readFileSync(path.join(input,`seed-${seed}.json`)));const row=runSeed(seed,old);console.log(`${i+1}/${protocol.seeds.length} ${seed}`);return row;});
 assert.equal(rows.length,40);assert.equal(rows.filter(r=>r.qualified).length,33);for(const f of files)assert.equal(hash(f),protocol.sourceHashes[f]);
 fs.writeFileSync(path.join(output,'rows.json'),JSON.stringify(rows,null,2));fs.writeFileSync(path.join(output,'summary.json'),JSON.stringify(summarize(rows),null,2));
}
if(require.main===module)main();
module.exports={runSeed,summarize,corr,rho};
