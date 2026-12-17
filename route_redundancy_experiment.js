'use strict';
const fs = require('fs'), crypto = require('crypto'), assert = require('assert/strict');
const {dataset,digest,qualify} = require('./route_differentiation_core');
const {DifferentiationPredictor,score} = require('./route_differentiation_model');
const {streamBook} = require('./route_coexistence_core');
const {seedFor} = require('./route_growth_trial');
const {episodeWork,parameterCount} = require('./route_growth_study');
const input='runs/adaptive-growth/4f-v1-development', out=process.argv[2] || 'runs/adaptive-growth/4h-a-v1';
const groups=['K4','K6','K8','G2','G4','P2','P4'], points=[0,1,4,8,16,32,48,56,60,64], eta=.015;
const read=f=>JSON.parse(fs.readFileSync(f)), hash=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const modelOf=x=>Object.assign(Object.create(DifferentiationPredictor.prototype),structuredClone(x));
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const dual=p=>p.A.accuracy>=.9 && p.C.accuracy>=.9;
function addUnits(m,n,seed){ for(let i=0;i<n;i++) {m.grow(seedFor(seed,`4H-A:birth:${i}`)); for(const row of m.outputWeights) row[m.activeNeurons-1]=0;} }
function frozen(m){return {inputWeights:m.inputWeights.slice(0,4).map(x=>x.slice()), hiddenBias:m.hiddenBias.slice(0,4), recurrentWeights:m.recurrentWeights.slice(0,4).map(x=>x.slice(0,4)), outputWeights:m.outputWeights.map(x=>x.slice(0,4)), outputBias:m.outputBias.slice()};}
function restore(m,f){for(let i=0;i<4;i++){m.inputWeights[i]=f.inputWeights[i].slice();m.hiddenBias[i]=f.hiddenBias[i];for(let j=0;j<4;j++)m.recurrentWeights[i][j]=f.recurrentWeights[i][j];}for(let k=0;k<3;k++){for(let i=0;i<4;i++)m.outputWeights[k][i]=f.outputWeights[k][i];m.outputBias[k]=f.outputBias[k];}for(let i=0;i<m.activeNeurons;i++)for(let j=0;j<m.activeNeurons;j++)if((i<4)!=(j<4))m.recurrentWeights[i][j]=0;}
function shift(a,b,data){let max=0;for(const ep of data){const x=a.predict(ep.inputs).map(v=>Array.from(v));const y=b.predict(ep.inputs);for(let t=0;t<12;t++)for(let k=0;k<3;k++)max=Math.max(max,Math.abs(x[t][k]-y[t][k]));}return max;}
function runSeed(seed,old){const sb=streamBook(seed), used=new Set([seed,...Object.values(old.streams)]),ledger={};const st=k=>{if(!(k in ledger)){const v=seedFor(seed,'4H-A:v1:'+k);assert(!used.has(v));used.add(v);ledger[k]=v;}return ledger[k];};
 const test=Object.fromEntries(['A','C'].map(t=>[t,dataset(st,'test',t,400,.6)]));
 const A=Array.from({length:120},(_,i)=>dataset(sb.stream,`train:old:${i+1}`,'A',60,.6));
 const C=Array.from({length:64},(_,i)=>dataset(sb.stream,`train:next:${i+1}`,'C',60,.6));
 assert.deepEqual(A.map(digest),old.dataHashes.training.A);assert.deepEqual(C.map(digest),old.dataHashes.training.C);
 const bases={4:modelOf(old.oldFinal)}, qualifications={4:old.qualification};
 for(const h of [6,8]){const m=new DifferentiationPredictor(h,sb.stream('initialization')), checks=[];for(let w=1;w<=120;w++){for(const ep of A[w-1])m.trainEpisode(ep,eta);if([112,116,120].includes(w))checks.push({window:w,...score(m,dataset(sb.stream,`qualification:${w}`,'A',200,.6))});}bases[h]=m;qualifications[h]=checks;}
 const arms={};for(const g of groups){const width=g==='K6'?6:g==='K8'?8:4;const m=modelOf(bases[width]);const n=g.endsWith('2')?2:g.endsWith('4')&&g!=='K4'?4:0;let predictionShift=0;if(n){addUnits(m,n,seed);predictionShift=shift(bases[4],m,test.A.slice(0,20).concat(test.C.slice(0,20)));assert(predictionShift<1e-12);}const f=g[0]==='P'?frozen(m):null;
 const curve=[];const record=w=>curve.push({window:w,A:score(m,test.A),C:score(m,test.C)});record(0);
 for(let w=1;w<=64;w++){for(const ep of C[w-1]){m.trainEpisode(ep,eta);if(f)restore(m,f);}if(points.includes(w))record(w);}
 if(f){assert.deepEqual(frozen(m),f);for(let i=0;i<m.activeNeurons;i++)for(let j=0;j<m.activeNeurons;j++)if((i<4)!=(j<4))assert.equal(m.recurrentWeights[i][j],0);}
 arms[g]={width:m.activeNeurons,stable:width===4?old.stable:qualify(qualifications[width]),predictionShift,curve,finalModel:structuredClone(m),workEstimate:7200*episodeWork(width,true)+3840*episodeWork(m.activeNeurons,true),parameters:parameterCount(m.activeNeurons)};
 }return {seed,ledger,qualification:qualifications,hashes:{A:A.map(digest),C:C.map(digest),testA:digest(test.A),testC:digest(test.C)},arms};}
function summarize(rows){const result={};for(const g of groups){const all=rows.map(r=>r.arms[g]),end=all.map(a=>a.curve.at(-1)),ref=rows.map(r=>r.arms.K4.curve.at(-1));let cells={both:0,onlyGroup:0,onlyK4:0,neither:0};end.forEach((p,i)=>{const a=dual(p),b=dual(ref[i]);cells[a&&b?'both':a?'onlyGroup':b?'onlyK4':'neither']++;});const stable=all.filter(a=>a.stable);result[g]={n:all.length,stable:stable.length,dual:end.filter(dual).length,stableDual:stable.filter(a=>dual(a.curve.at(-1))).length,sustained:all.filter(a=>a.curve.slice(-3).every(dual)).length,Apass:end.filter(p=>p.A.accuracy>=.9).length,Cpass:end.filter(p=>p.C.accuracy>=.9).length,meanA:mean(end.map(p=>p.A.accuracy)),meanC:mean(end.map(p=>p.C.accuracy)),meanLossA:mean(end.map(p=>p.A.loss)),meanLossC:mean(end.map(p=>p.C.loss)),cells,workEstimate:all[0].workEstimate,parameters:all[0].parameters};}return result;}
function main(){assert(!fs.existsSync(out),'output already exists');const p=read(`${input}/protocol.json`),seeds=process.argv.includes('--smoke')?p.seedList.slice(0,2):p.seedList;const sources=['experiment_4h_a.md','route_redundancy_experiment.js','route_coexistence_core.js','route_differentiation_core.js','route_differentiation_model.js','route_growth_trial.js','route_growth_study.js','ten_neuron_context_experiment.js'];fs.mkdirSync(out,{recursive:true});const protocol={version:'4H-A:v1',seeds,groups,points,node:process.version,sourceHashes:Object.fromEntries(sources.map(f=>[f,hash(f)])),inputProtocolHash:hash(`${input}/protocol.json`),inputHashes:Object.fromEntries(seeds.map(s=>[s,hash(`${input}/seed-${s}.json`)]))};fs.writeFileSync(`${out}/protocol.json`,JSON.stringify(protocol,null,2));const rows=seeds.map((s,i)=>{const r=runSeed(s,read(`${input}/seed-${s}.json`));fs.writeFileSync(`${out}/seed-${s}.json`,JSON.stringify(r));console.log(`${i+1}/${seeds.length}: ${s}`);return r;});for(const f of sources)assert.equal(hash(f),protocol.sourceHashes[f]);fs.writeFileSync(`${out}/summary.json`,JSON.stringify(summarize(rows),null,2));}
if(require.main===module)main();module.exports={runSeed,summarize,addUnits,restore,frozen,shift};
