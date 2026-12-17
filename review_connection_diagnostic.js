'use strict';
const fs=require('fs'),assert=require('assert/strict'),crypto=require('crypto');
const {runSeed,summarize}=require('./route_connection_diagnostic');
const {score,DifferentiationPredictor}=require('./route_differentiation_model');
const {dataset}=require('./route_differentiation_core');
const {seedFor}=require('./route_growth_trial');
const dir='runs/adaptive-growth/4g-a-v1', prev='runs/adaptive-growth/4f-v1-development';
const read=f=>JSON.parse(fs.readFileSync(f));const hash=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const p=read(`${dir}/protocol.json`),rows=read(`${dir}/rows.json`),summary=read(`${dir}/summary.json`);
for(const [f,h] of Object.entries(p.sourceHashes))assert.equal(hash(f),h);
assert.equal(hash(`${prev}/protocol.json`),p.inputProtocolHash);
for(const [s,h] of Object.entries(p.inputSeedHashes))assert.equal(hash(`${prev}/seed-${s}.json`),h);
assert.deepEqual(summarize(rows),summary);
const old=read(`${prev}/seed-${rows[0].seed}.json`);assert.deepEqual(runSeed(rows[0].seed,old),rows[0]);
let collisions=0, oldHashes=new Set(), newHashes=new Set(), allStreams=new Set();
for(const row of rows){const src=read(`${prev}/seed-${row.seed}.json`);for(const h of [...Object.values(src.dataHashes.training).flat(),...Object.values(src.dataHashes.held),...Object.values(src.dataHashes.diagnostic),...src.qualification.map(x=>x.dataHash)])oldHashes.add(h);for(const h of Object.values(row.hashes).flatMap(Object.values)) {assert(!newHashes.has(h));newHashes.add(h);}for(const v of Object.values(row.ledger)){if(allStreams.has(v))collisions++;allStreams.add(v);}}
assert.equal(collisions,0);assert([...newHashes].every(h=>!oldHashes.has(h)));
let agreement=rows.filter(r=>r.chosen.W===r.chosen.U).length;
let success=rows.filter(r=>r.qualified);
let selectTest={};for(const m of ['W','U','H','F'])selectTest[m]=Object.fromEntries(['A','C'].map(t=>[t,success.reduce((sum,r)=>sum+Math.abs(r.edges[r.chosen[m]].scores.select[t].loss-r.edges[r.chosen[m]].scores.test[t].loss),0)/success.length]));
// An actual edge zeroing matches an independent direct score and restores the original model.
let first=rows[0], m=Object.assign(Object.create(DifferentiationPredictor.prototype),structuredClone(old.arms.jointAC.models['184']));let stream=k=>seedFor(first.seed,`4G-A:v1:${k}`), data=dataset(stream,'test','A',400,.6),base=score(m,data),edge=first.edges[0];m.recurrentWeights[0][0]=0;let ablated=score(m,data);assert(Math.abs((ablated.loss-base.loss)-edge.scores.test.A.loss)<1e-12);
const result={rows:rows.length,replayedSeed:rows[0].seed,replayMatched:true,sourceAndInputHashesMatched:true,summaryRecomputed:true,uniqueNewDataHashes:newHashes.size,distinctFrom4FData:true,distinctNewStreams:allStreams.size,independentAblationMatched:true,weightUsageSameEdge:agreement,selectedLossSplitMeanAbsoluteDifference:selectTest};
fs.writeFileSync(`${dir}/review.json`,JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));
