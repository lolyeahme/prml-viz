const fs=require('fs'),vm=require('vm'),assert=require('assert');
const path=require('node:path'), projectRoot=path.resolve(__dirname,'..'), html=fs.readFileSync(path.join(projectRoot,'index.html'),'utf8');
const nodes=new Map(), events={};
class El {
 constructor(id=''){this.id=id;this.dataset={};this.attrs={};this.hidden=false;this.value='';this.disabled=false;this.open=false;this.clientWidth=760;this.clientHeight=420;this.scrollTop=0;this.classes=new Set();this.classList={toggle:(x,on)=>{if(on===undefined)on=!this.classes.has(x);on?this.classes.add(x):this.classes.delete(x)},remove:(...a)=>a.forEach(x=>this.classes.delete(x)),add:(...a)=>a.forEach(x=>this.classes.add(x))};}
 set innerHTML(s){this.html=s;for(const m of s.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/g)){const el=new El(m[1]);for(const a of m[0].matchAll(/([\w-]+)="([^"]*)"/g)){el.attrs[a[1]]=a[2];if(a[1].startsWith('data-'))el.dataset[a[1].slice(5)]=a[2];if(a[1]==='value')el.value=a[2]}el.disabled=/\sdisabled\b/.test(m[0]);nodes.set(el.id,el)}}
 get innerHTML(){return this.html||''}setAttribute(k,v){this.attrs[k]=v}getAttribute(k){return this.attrs[k]||null}focus(){this.focused=true}showModal(){this.open=true}close(){this.open=false}click(){events.click({target:this})}closest(q){return q==='button'?this:null}
}
for(const m of html.matchAll(/\bid="([^"]+)"/g))nodes.set(m[1],new El(m[1]));
const root=new El('root'),scroll=new El('scroll');
const document={compatMode:'CSS1Compat',getElementById:id=>nodes.get(id)||null,documentElement:root,addEventListener:(type,fn)=>events[type]=fn,querySelector:s=>s==='.learning-scroll'?scroll:null,querySelectorAll:()=>[]};
const context={document,localStorage:{getItem:()=>null,setItem:()=>{}},structuredClone,console,Math,Map,Set,setTimeout:()=>1,clearTimeout:()=>{},getComputedStyle:()=>({getPropertyValue:k=>({'--blue':'#1756c5','--teal':'#078878','--orange':'#bb7c18','--purple':'#8259ca','--panel':'#fff','--muted':'#7084a2','--line':'#c7d6eb','--soft':'#eaf0f8'}[k]||'#000')}),ResizeObserver:class{observe(){}},requestAnimationFrame:f=>{f();return 1},cancelAnimationFrame:()=>{}};
vm.createContext(context);for(const match of html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g))vm.runInContext(match[1],context);const app=context.PRML, $=id=>nodes.get(id);let count=0;
function click(id,data={}){const b=$(id)||new El(id);b.dataset=data;events.click({target:b})}
function walk(v){if(typeof v==='string')app.rich(v);else if(Array.isArray(v))v.forEach(walk);else if(v&&typeof v==='object')Object.entries(v).filter(([k])=>k!=='eq').forEach(([,x])=>walk(x));}
walk(app.lessons);walk(app.quizBank);walk(app.controlSpecs);walk(app.assemblyConnections);Object.values(app.lessons).flat().forEach(l=>(l.eq||[]).forEach(s=>app.tex(s,true)));Object.values(app.derivations).flat().forEach(([,s,note])=>{app.tex(s,true);app.rich(note)});
for(const module of ['gaussian','bayes','regression'])for(let step=0;step<5;step++){
 app.selectStep(module,step);assert($('learn-pane').innerHTML.includes('lesson-example'));assert($('learn-pane').innerHTML.includes('assembly-connection'));assert($('math-view').innerHTML.includes('katex'));const q=app.quizBank[module][step];
 for(let i=0;i<4;i++){events.change({target:{name:'quiz-answer',value:String(i)}});click('check-answer');assert(app.state.answers[q.id].checked);assert($('quiz-pane').innerHTML.includes(i===q.correct?'回答正确':'正确选项是'));count++}
 const previousId=app.state.module+'-'+app.state.step;const param=app.controlSpecs[module][0][0];events.input({target:{dataset:{param},value:String(app.state.params[module][param])}});assert.strictEqual(app.state.module+'-'+app.state.step,previousId);assert.strictEqual(app.state.answers[q.id].selected,3);
 app.setupExperiment();assert.strictEqual(app.state.module+'-'+app.state.step,previousId);assert(!/NaN|Infinity/.test($('chart').innerHTML));
 for(const [w,h] of [[340,300],[760,420],[1050,550]]){$('plot-area').clientWidth=w;$('plot-area').clientHeight=h;app.renderPlot();const g=app.getGeometry();assert(g.B+59<=g.H);assert(g.L>40&&g.R<g.W);assert(!/NaN|Infinity/.test($('chart').innerHTML));if(module==='gaussian')assert(Math.abs((g.R-g.L)/(g.xmax-g.xmin)-(g.B-g.U)/(g.ymax-g.ymin))<1e-9)}
 if(module!=='gaussian'){app.showRecords();assert($('data-content').innerHTML.includes('<table>'));assert($('data-dialog').open);$('data-dialog').close()}
 click('math-tab');assert.strictEqual(app.state.view,'math');assert($('plot-view').hidden);click('chart-tab');assert(!$('plot-view').hidden);click('quiz-tab');assert(!$('quiz-pane').hidden);click('learn-tab');assert(!$('learn-pane').hidden);
}
// Real math renderer must accept every static formula and every dynamic label.
if(app.mathErrors.length)console.log(JSON.stringify(app.mathErrors,null,2));assert.strictEqual(app.mathErrors.length,0,'All math should render');
app.selectStep('bayes',0);app.setupExperiment();for(let i=0;i<14;i++)click('observe');assert.strictEqual(app.state.params.bayes.n,12);assert.strictEqual(app.state.step,0);
app.selectStep('regression',2);app.showRecords();click('degree',{degree:'9'});assert.strictEqual(app.state.params.regression.degree,9);assert.strictEqual(app.state.step,2);
for(const p of [{m0:0,s0:1,sn:1},{m0:-.8,s0:.2,sn:2},{m0:2,s0:2.5,sn:.2}]){const rows=app.bayesHistory(p,42);for(const r of rows){const v=1/(1/p.s0**2+r.n/p.sn**2),sum=rows.slice(1,r.n+1).reduce((a,b)=>a+b.y,0),m=v*(p.m0/p.s0**2+sum/p.sn**2);assert(Math.abs(r.v-v)<1e-12);assert(Math.abs(r.m-m)<1e-10)}}
for(let seed=0;seed<20;seed++){const d=app.regressionData({n:12,noise:.25},seed);const w3=app.fit(d.train,3,0),w9=app.fit(d.train,9,0);assert(app.mse(d.train,w9)<=app.mse(d.train,w3)+1e-10)}
assert(!/<script[^>]+src=|<link[^>]+href=|url\(["']?https?:|url\(["']?fonts\//.test(html));assert(!html.includes('把抽象公式'));assert(!html.includes('从概率到学习'));assert(!/id="(?:play|speed|records)"/.test(html));assert.strictEqual((html.match(/data:font\/woff2;base64,/g)||[]).length,20);
// Test the actual plotted endpoint coordinates against the inverse covariance,
// rather than comparing one version of the axis-length implementation to itself.
let parameterCases=0,endpointChecks=0,maxBoundaryError=0;
app.selectStep('gaussian',3);
for(const sx of [.3,.75,1.3,2,2.5])for(const sy of [.3,.75,1.3,2,2.5])for(const rho of [-.95,-.8,0,.65,.95])for(const mean of [[0,0],[2,-2]]){
 const p=app.state.params.gaussian;Object.assign(p,{sx,sy,rho,mx:mean[0],my:mean[1]});app.updateExperiment();const g=app.getGeometry(),scale=(g.R-g.L)/(g.xmax-g.xmin);
 const coord=(a,k)=>+a.match(new RegExp('\\b'+k+'="([^"]+)"'))[1];
 const axes=[...$('chart').innerHTML.matchAll(/<line class="probability-axis"[^>]+>/g)];assert.strictEqual(axes.length,2);
 const A=sx*sx,B=rho*sx*sy,C=sy*sy,det=A*C-B*B;
 for(const match of axes)for(const suffix of ['1','2']){const px=coord(match[0],'x'+suffix),py=coord(match[0],'y'+suffix);assert(px>=g.L&&px<=g.R&&py>=g.U&&py<=g.B,'Full ellipse axes must remain visible');const x=g.xmin+(px-g.L)/scale-p.mx,y=g.ymin+(g.B-py)/scale-p.my;const d2=(C*x*x-2*B*x*y+A*y*y)/det;const error=Math.abs(d2-app.GAUSS95);maxBoundaryError=Math.max(maxBoundaryError,error);assert(error<1e-10);endpointChecks++}
 const geom=app.gaussianGeometry(p);assert(Math.abs(geom.axes[0].half/geom.axes[0].std-Math.sqrt(app.GAUSS95))<1e-12);assert($('chart').innerHTML.includes('class="population-mean"'));assert($('chart').innerHTML.includes('class="sample-mean"'));assert(!$('chart').innerHTML.includes('fill-opacity=".94"'));assert($('legend').innerHTML.includes('95% 椭圆主轴'));parameterCases++;
}
const p={mx:1,my:-.5,sx:1.3,sy:.75,rho:.65,n:100000};const pts=app.gaussSamples(p,42),inside=pts.filter(([x,y])=>{const a=(x-p.mx)/p.sx,b=(y-p.my)/p.sy;return(a*a-2*p.rho*a*b+b*b)/(1-p.rho*p.rho)<=app.GAUSS95}).length/p.n;assert(Math.abs(inside-.95)<.003);
assert(Math.abs(1-Math.exp(-app.GAUSS95/2)-.95)<1e-15);assert(Math.abs(1-Math.exp(-.5)-.3934693402873666)<1e-15);
const weight=.2**2/(.2**2+.05**2),fused=.4+weight*(.1-.4);assert(Math.abs(fused-.1176470588235294)<1e-12);
const coverage=1-Math.exp(-(.05**2)/(2*.02**2));assert(coverage>.95);assert(Math.sqrt(app.GAUSS95)*.02<.05);
// Content audit: numeric quiz answers and lesson claims, computed from the app's own functions.
const quizGeo=app.gaussianGeometry(app.quizBank.gaussian[3].setup);assert(Math.abs(quizGeo.axes[0].lambda-4)<1e-12&&Math.abs(quizGeo.axes[1].lambda-1)<1e-12);assert(Math.abs(quizGeo.axes[0].std/quizGeo.axes[1].std-2)<1e-12);assert.strictEqual(app.quizBank.gaussian[3].correct,3);
const bq=app.bayesHistory(app.quizBank.bayes[1].setup,42);assert(Math.abs(bq[1].k-.5)<1e-12);assert.strictEqual(app.quizBank.bayes[1].correct,1);
const bq2=app.bayesHistory(app.quizBank.bayes[2].setup,42);assert(Math.abs(bq2[2].v-1/3)<1e-12);assert(Math.abs(Math.sqrt(bq2[2].v)-.577)<5e-4);assert.strictEqual(app.quizBank.bayes[2].correct,3);
assert(Math.abs(Math.sqrt(app.bayesHistory({m0:0,s0:1,sn:1},42)[5].v)-.408)<5e-4);
for(let seed=0;seed<5;seed++){const a=app.bayesHistory({m0:-.8,s0:1.2,sn:.7},seed),b=app.bayesHistory({m0:-.8,s0:1.2,sn:.7},seed+1000);for(let n=1;n<=12;n++){assert(a[n].v<a[n-1].v);assert(Math.abs(a[n].v-b[n].v)<1e-15)}}
for(let seed=0;seed<20;seed++){const d=app.regressionData({n:12,noise:.25},seed);let prevMse=-Infinity,prevNorm=Infinity;for(let L=-8;L<=2;L+=.25){const w=app.fit(d.train,9,L<=-8?0:10**L),e=app.mse(d.train,w),r=Math.hypot(...w.slice(1));assert(e>=prevMse-1e-9,'Ridge training error must not decrease as lambda grows');assert(r<=prevNorm*(1+1e-7)+1e-9,'Penalized norm must not increase as lambda grows');prevMse=e;prevNorm=r}}
assert.strictEqual(app.mathErrors.length,0);
console.log(JSON.stringify({status:'PASS',quizChoices:count,lessons:15,assemblyScenarios:Object.values(app.assemblyConnections).flat().length,assemblyExtensions:Object.values(app.assemblyConnections).flat().reduce((n,a)=>n+a.more.length,0),chartSizes:3,parameterCases,endpointChecks,maxBoundaryError,syntheticCoverage:inside,mathErrors:app.mathErrors.length,embeddedFonts:20,katex:context.katex.version,bytes:Buffer.byteLength(html)}));
