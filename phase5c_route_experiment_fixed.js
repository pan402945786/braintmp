'use strict';
const fs=require('fs'),path=require('path'),crypto=require('crypto');
const out=process.argv[2]||'runs/phase5/5c-route-v1';if(fs.existsSync(out))throw Error('output exists');fs.mkdirSync(out,{recursive:true});
const cfg={experiment:'5C learned routing over reusable modules',version:'v1',seeds:[661,662,663,664,665,666,667,668,669,670],split_seed:55501,hidden_module:64,hidden_router:32,source_epochs:80,router_epochs:40,ops:['identity','reverse','left_rotate','shift'],train_pairs:['identity_then_reverse','identity_then_left_rotate','identity_then_shift','reverse_then_shift','left_rotate_then_shift','shift_then_reverse','shift_then_left_rotate'],heldout_pairs:['reverse_then_left_rotate','left_rotate_then_reverse'],routing_supervision:'operation labels for this staged upper-bound experiment',code_sha256:crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex')};fs.writeFileSync(path.join(out,'protocol.json'),JSON.stringify(cfg,null,2));
function rng(seed){let x=seed>>>0;return()=>{x=(x+0x6D2B79B5)|0;let t=Math.imul(x^(x>>>15),1|x);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296;};}function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}function apply(x,op){if(op==='identity')return[...x];if(op==='reverse')return[...x].reverse();if(op==='left_rotate')return[x[1],x[2],x[3],x[0]];return x.map(v=>(v+1)%5)}function pairOps(s){return s.split('_then_')}
const all=[];for(let n=0;n<625;n++){let k=n,x=[];for(let i=0;i<4;i++){x.push(k%5);k=Math.floor(k/5)}all.push(x)}shuffle(all,rng(cfg.split_seed));const sets={train:all.slice(0,400),test:all.slice(500)};const opIndex=Object.fromEntries(cfg.ops.map((x,i)=>[x,i]));
function init(seed,h,input,output){let r=rng(seed),m={h,a:new Float64Array(h*input),b:new Float64Array(h),c:new Float64Array(output*h),d:new Float64Array(output)};for(let i=0;i<m.a.length;i++)m.a[i]=(r()*2-1)*Math.sqrt(6/(h+input));for(let i=0;i<m.c.length;i++)m.c[i]=(r()*2-1)*Math.sqrt(6/(h+output));return m}
function one(x){let z=new Float64Array(20);for(let p=0;p<4;p++)z[p*5+x[p]]=1;return z}function cue(op){let z=new Float64Array(4);z[opIndex[op]]=1;return z}
function moduleF(m,x,op){let z=one(x),q=cue(op),h=new Float64Array(m.h),o=new Float64Array(20);for(let j=0;j<m.h;j++){let v=m.b[j];for(let i=0;i<20;i++)v+=m.a[j*24+i]*z[i];for(let i=0;i<4;i++)v+=m.a[j*24+20+i]*q[i];h[j]=Math.tanh(v)}for(let qx=0;qx<20;qx++){let v=m.d[qx];for(let j=0;j<m.h;j++)v+=m.c[qx*m.h+j]*h[j];o[qx]=v}return o}
function predModule(m,x,op){let o=moduleF(m,x,op),y=[];for(let p=0;p<4;p++){let k=0;for(let v=1;v<5;v++)if(o[p*5+v]>o[p*5+k])k=v;y.push(k)}return y}
function learnModule(m,x,op){let y=apply(x,op),z=one(x),q=cue(op),hO=moduleF(m,x,op),h=new Float64Array(m.h),dh=new Float64Array(m.h),g=new Float64Array(20);for(let j=0;j<m.h;j++){let v=m.b[j];for(let i=0;i<20;i++)v+=m.a[j*24+i]*z[i];for(let i=0;i<4;i++)v+=m.a[j*24+20+i]*q[i];h[j]=Math.tanh(v)}for(let p=0;p<4;p++){let mx=-Infinity,s=0;for(let v=0;v<5;v++)mx=Math.max(mx,hO[p*5+v]);for(let v=0;v<5;v++)s+=Math.exp(hO[p*5+v]-mx);for(let v=0;v<5;v++){let k=p*5+v;g[k]=(Math.exp(hO[k]-mx)/s-(v===y[p]?1:0))/4}}for(let j=0;j<m.h;j++){let v=0;for(let k=0;k<20;k++)v+=m.c[k*m.h+j]*g[k];dh[j]=v*(1-h[j]*h[j])}for(let k=0;k<20;k++){m.d[k]-=.035*g[k];for(let j=0;j<m.h;j++)m.c[k*m.h+j]-=.035*g[k]*h[j]}for(let j=0;j<m.h;j++){m.b[j]-=.035*dh[j];for(let i=0;i<20;i++)m.a[j*24+i]-=.035*dh[j]*z[i];for(let i=0;i<4;i++)m.a[j*24+20+i]-=.035*dh[j]*q[i]}}
function routerF(m,pair){let q=new Float64Array(8),h=new Float64Array(m.h),o=new Float64Array(8);let [a,b]=pair;for(let i=0;i<4;i++){q[opIndex[a]*1+i]=1;q[4+opIndex[b]*1+i]=1}for(let j=0;j<m.h;j++){let v=m.b[j];for(let i=0;i<8;i++)v+=m.a[j*8+i]*q[i];h[j]=Math.tanh(v)}for(let k=0;k<8;k++){let v=m.d[k];for(let j=0;j<m.h;j++)v+=m.c[k*m.h+j]*h[j];o[k]=v}return{o,h,q}}
function learnRouter(m,pair){
  const {h,o,q}=routerF(m,pair);
  const y=[opIndex[pair[0]],opIndex[pair[1]]];
  const g=new Float64Array(8),dh=new Float64Array(m.h);
  for(let slot=0;slot<2;slot++){
    let mx=-Infinity,s=0;
    for(let v=0;v<4;v++)mx=Math.max(mx,o[slot*4+v]);
    for(let v=0;v<4;v++)s+=Math.exp(o[slot*4+v]-mx);
    for(let v=0;v<4;v++)g[slot*4+v]=Math.exp(o[slot*4+v]-mx)/s-(v===y[slot]?1:0);
  }
  for(let j=0;j<m.h;j++){
    let v=0;for(let k=0;k<8;k++)v+=m.c[k*m.h+j]*g[k];dh[j]=v*(1-h[j]*h[j]);
  }
  for(let k=0;k<8;k++){m.d[k]-=.04*g[k];for(let j=0;j<m.h;j++)m.c[k*m.h+j]-=.04*g[k]*h[j];}
  for(let j=0;j<m.h;j++){m.b[j]-=.04*dh[j];for(let i=0;i<8;i++)m.a[j*8+i]-=.04*dh[j]*q[i];}
}function routePredict(m,pair){let o=routerF(m,pair).o,out=[];for(let s=0;s<2;s++){let k=0;for(let v=1;v<4;v++)if(o[s*4+v]>o[s*4+k])k=v;out.push(cfg.ops[k])}return out}
function scoreRoute(router,module,data,pair){let s=0,t=0,routeOK=0;for(const x of data){let got=routePredict(router,pair),want=pairOps(pair),y=apply(apply(x,want[0]),want[1]),p=apply(apply(x,got[0]),got[1]);if(got[0]===want[0]&&got[1]===want[1])routeOK++;let ok=true;for(let i=0;i<4;i++){if(y[i]===p[i])t++;else ok=false}if(ok)s++}return{sequence:s/data.length,token:t/(data.length*4),routing_exact:routeOK/data.length}};
let results=[];for(const seed of cfg.seeds){let module=init(seed,64,24,20),rm=rng(seed+10000);for(let ep=0;ep<cfg.source_epochs;ep++){let b=[];for(const op of cfg.ops)for(const x of sets.train)b.push([x,op]);shuffle(b,rm);for(const [x,op] of b)learnModule(module,x,op)}let router=init(seed+20000,32,8,8),rr=rng(seed+30000);for(let ep=0;ep<cfg.router_epochs;ep++){let b=shuffle([...cfg.train_pairs],rr);for(const pair of b)learnRouter(router,pairOps(pair))}let row={seed,pairs:{}};for(const pair of cfg.heldout_pairs){row.pairs[pair]={oracle:{sequence:1,token:1},learned:scoreRoute(router,module,sets.test,pairOps(pair)),predicted_route:routePredict(router,pairOps(pair))}}results.push(row);console.log(seed,JSON.stringify(row));}fs.writeFileSync(path.join(out,'results.json'),JSON.stringify({config:cfg,results},null,2));

