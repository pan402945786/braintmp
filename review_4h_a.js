'use strict';
// Post-hoc read-only intervention; it is not used to choose or train models.
const fs=require('fs'),assert=require('assert/strict');
const {dataset,digest}=require('./route_differentiation_core');
const {DifferentiationPredictor,score}=require('./route_differentiation_model');
const {summarize}=require('./route_redundancy_experiment');
const root='runs/adaptive-growth/4h-a-v1/', read=f=>JSON.parse(fs.readFileSync(f));
const p=read(root+'protocol.json'),rows=p.seeds.map(s=>read(root+'seed-'+s+'.json'));
assert.deepEqual(summarize(rows),read(root+'summary.json'));
const results=[];for(const r of rows){const st=k=>{assert(k in r.ledger);return r.ledger[k];};const sets=Object.fromEntries(['A','C'].map(t=>[t,dataset(st,'test',t,400,.6)]));assert.equal(digest(sets.A),r.hashes.testA);assert.equal(digest(sets.C),r.hashes.testC);for(const group of ['P2','P4']){const a=r.arms[group],m=Object.assign(Object.create(DifferentiationPredictor.prototype),structuredClone(a.finalModel));assert.deepEqual({A:score(m,sets.A),C:score(m,sets.C)},{A:a.curve.at(-1).A,C:a.curve.at(-1).C});for(const row of m.outputWeights)for(let i=4;i<m.activeNeurons;i++)row[i]=0;results.push({seed:r.seed,group,stable:a.stable,original:a.curve.at(-1),ablated:{A:score(m,sets.A),C:score(m,sets.C)},baseline:a.curve[0]});}}
const stats={};for(const g of ['P2','P4']){const x=results.filter(r=>r.group===g),mean=f=>x.reduce((s,r)=>s+f(r),0)/x.length;stats[g]={n:x.length,ablatedApass:x.filter(r=>r.ablated.A.accuracy>=.9).length,ablatedCpass:x.filter(r=>r.ablated.C.accuracy>=.9).length,baselineApass:x.filter(r=>r.baseline.A.accuracy>=.9).length,maxBaselineLossDifference:Math.max(...x.map(r=>Math.abs(r.ablated.A.loss-r.baseline.A.loss))),meanA:mean(r=>r.ablated.A.accuracy),meanC:mean(r=>r.ablated.C.accuracy)};}
fs.writeFileSync(root+'posthoc-ablation.json',JSON.stringify({method:'zero all candidate output weights after training; no training or selection',stats,results},null,2));console.log(JSON.stringify(stats,null,2));
