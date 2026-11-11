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
const modules=Object.keys(app.topics);assert.strictEqual(modules.join(),'gaussian,bayes,regression,info,beta,kde,blr,classification,lincls,descent,nn,gp,svm,rvm,pgm,sumprod,gmm,vi,mcmc,hmc,pca,ppca,hmm,kalman,ens,lt,rl,ddpm');
for(const module of modules)for(let step=0;step<5;step++){
 app.selectStep(module,step);assert($('learn-pane').innerHTML.includes('lesson-example'));assert($('learn-pane').innerHTML.includes('assembly-connection'));assert($('math-view').innerHTML.includes('katex'));const q=app.quizBank[module][step];
 for(let i=0;i<4;i++){events.change({target:{name:'quiz-answer',value:String(i)}});click('check-answer');assert(app.state.answers[q.id].checked);assert($('quiz-pane').innerHTML.includes(i===q.correct?'回答正确':'正确选项是'));count++}
 const previousId=app.state.module+'-'+app.state.step;const param=app.controlSpecs[module][0][0];events.input({target:{dataset:{param},value:String(app.state.params[module][param])}});assert.strictEqual(app.state.module+'-'+app.state.step,previousId);assert.strictEqual(app.state.answers[q.id].selected,3);
 app.setupExperiment();assert.strictEqual(app.state.module+'-'+app.state.step,previousId);assert(!/NaN|Infinity/.test($('chart').innerHTML));
 for(const [w,h] of [[340,300],[760,420],[1050,550]]){$('plot-area').clientWidth=w;$('plot-area').clientHeight=h;app.renderPlot();const g=app.getGeometry();assert(g.B+59<=g.H);assert(g.L>40&&g.R<g.W);assert(!/NaN|Infinity/.test($('chart').innerHTML));if(['gaussian','descent','pca'].includes(module))assert(Math.abs((g.R-g.L)/(g.xmax-g.xmin)-(g.B-g.U)/(g.ymax-g.ymin))<1e-9)}
 if(module==='bayes'||module==='regression'){app.showRecords();assert($('data-content').innerHTML.includes('<table>'));assert($('data-dialog').open);$('data-dialog').close()}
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
// Classification module: theory, decision rule, fitting, and the numeric claims in lessons and quiz.
{
 const simpson=(f,a,b,n=4000)=>{const h=(b-a)/n;let s=f(a)+f(b);for(let i=1;i<n;i++)s+=(i%2?4:2)*f(a+i*h);return s*h/3};
 for(const z of [-4,-2.5,-1.6667,-.3,0,.7,1.96,3.2])assert(Math.abs(app.normCdf(z)-(.5+Math.sign(z)*simpson(t=>Math.exp(-t*t/2)/Math.sqrt(2*Math.PI),0,Math.abs(z))))<2e-7,'normCdf '+z);
 for(const gap of [.4,1,2,5])for(const sigma of [.3,.6,2])for(const prior of [.1,.5,.9])for(const threshold of [.05,.2,.5,.95]){
  const p={gap,sigma,prior,threshold},th=app.classTheory(p),v=sigma*sigma;
  for(const x of [-3,-.5,0,.7,gap/2,gap,gap+2]){const num=prior*Math.exp(-.5*(x-gap)**2/v),den=num+(1-prior)*Math.exp(-.5*x*x/v);if(den>1e-300)assert(Math.abs(num/den-app.sigmoid(th.w*x+th.w0))<1e-12,'posterior = sigmoid(wx+w0)')}
  assert(Math.abs(app.sigmoid(th.w*th.xstar+th.w0)-threshold)<1e-12,'x* solves posterior = tau');
  const lo=Math.min(th.xstar,0)-12*sigma,hi=Math.max(th.xstar,gap)+12*sigma,pd=(x,m)=>Math.exp(-.5*(x-m)**2/v)/Math.sqrt(2*Math.PI*v);
  assert(Math.abs(th.miss-prior*simpson(x=>pd(x,gap),lo,th.xstar))<2e-7,'miss rate');assert(Math.abs(th.falseAlarm-(1-prior)*simpson(x=>pd(x,0),th.xstar,hi))<2e-7,'false-alarm rate');
 }
 // Lesson and quiz numbers.
 const base=app.classTheory({gap:2,sigma:.6,prior:.5,threshold:.5});assert(Math.abs(base.w-5.5556)<1e-4&&Math.abs(base.w0+5.5556)<1e-4&&Math.abs(base.xstar-1)<1e-12);
 assert(Math.abs(app.sigmoid(base.w*1.3+base.w0)-.841)<5e-4);assert(Math.abs(base.w*1.3+base.w0-1.667)<5e-4);
 const t02=app.classTheory({gap:2,sigma:.6,prior:.5,threshold:.2});assert(Math.abs(t02.xstar-.75)<1e-3);assert(t02.miss<base.miss&&t02.falseAlarm>base.falseAlarm);
 const p08=app.classTheory({gap:2,sigma:.6,prior:.8,threshold:.5});assert(Math.abs(p08.w-base.w)<1e-12&&Math.abs(p08.w0-base.w0-Math.log(4))<1e-12&&p08.xstar<base.xstar);
 assert.strictEqual(app.quizBank.classification[1].correct,0);assert.strictEqual(app.quizBank.classification[2].correct,2);assert(Math.abs(1/(1+4)-.2)<1e-15);
 assert(Math.abs(-Math.log(.9)-.105)<5e-4&&Math.abs(-Math.log(.1)-2.303)<5e-4);assert(Math.abs(app.classTheory({gap:3,sigma:.5,prior:.5,threshold:.5}).w-12)<1e-12);
 // Cross-entropy is computed without clipping and stays finite for extreme logits.
 const ext=[{x:1,t:1},{x:-1,t:0}];assert(Math.abs(app.crossEntropy(ext,1000,0))<1e-12);assert(Math.abs(app.crossEntropy(ext,-1000,0)-1000)<1e-9);
 // Fit: zero gradient at the optimum; agrees with a finite-difference check; approaches theory with many samples.
 for(const seed of [1,2,3]){const p={...app.defaults.classification,n:200},d=app.classData(p,seed),fit=app.logisticFit(d,0);assert(fit.finite&&!fit.separable);
  let g0=0,g1=0;for(const q of d){const e=app.sigmoid(fit.w*q.x+fit.w0)-q.t;g0+=e;g1+=e*q.x}assert(Math.abs(g0)<1e-7&&Math.abs(g1)<1e-7,'gradient zero at optimum');
  const E=(w0,w)=>app.crossEntropy(d,w,w0)*d.length,h=1e-5;assert(Math.abs((E(fit.w0,fit.w+h)-E(fit.w0,fit.w-h))/(2*h))<1e-4);
  for(const [dw0,dw] of [[.05,0],[0,.05],[-.05,.05]])assert(E(fit.w0+dw0,fit.w+dw)>E(fit.w0,fit.w),'local minimum')}
 {const p={...app.defaults.classification,n:20000},d=app.classData(p,7),fit=app.logisticFit(d,0),th=app.classTheory(p);assert(Math.abs(fit.w/th.w-1)<.06&&Math.abs(fit.w0-th.w0)<.4,'large-sample fit near theory')}
 // Separable data (quiz 5 / lesson 5 setup at seed 42): no finite MLE; the estimate grows as lambda shrinks.
 const sp={...app.defaults.classification,...app.quizBank.classification[4].setup},sd=app.classData(sp,42);assert(app.classSeparable(sd),'lesson 5 setup must be separable');
 const nofit=app.logisticFit(sd,0);assert(!nofit.finite);let prevW=0,prevCE=Infinity;for(const L of [10,1,.1,.01,.001,1e-4]){const f=app.logisticFit(sd,L);assert(f.finite&&f.w>prevW,'w grows as lambda shrinks');const ce=app.crossEntropy(sd,f.w,f.w0);assert(ce<prevCE);prevW=f.w;prevCE=ce}
 for(const seed of [3,4]){const d=app.classData({...app.defaults.classification,n:60},seed);let prev=Infinity;for(const L of [1e-3,.01,.1,1,10]){const f=app.logisticFit(d,L);assert(Math.abs(f.w)<=prev+1e-9,'|w| non-increasing in lambda');prev=Math.abs(f.w)}}
 assert.strictEqual(app.classLambda({loglambda:-6}),0);assert.strictEqual(app.classLambda({loglambda:-1}),.1);
}
// PCA module: maximum variance = eigenvector, variance + error = trace, unit dependence, whitening, lesson numbers.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 for(const rho of [-.9,-.3,0,.6,.95])for(const [sx,sy] of [[1.5,.8],[.5,2],[1,1]])for(const seed of [1,42]){
  const p={...app.defaults.pca,rho,sx,sy,n:150},pts=app.pcaData(p,seed),st=app.pcaStats(pts),N=pts.length;
  near(st.mean[0],pts.reduce((s,q)=>s+q[0],0)/N,1e-12,'mean');
  for(const [u,l] of [[st.u1,st.l1],[st.u2,st.l2]]){near(st.S[0][0]*u[0]+st.S[0][1]*u[1],l*u[0],1e-10,'Su=lu');near(st.S[1][0]*u[0]+st.S[1][1]*u[1],l*u[1],1e-10,'Su=lu')}
  near(st.l1+st.l2,st.trace,1e-12,'trace');assert(st.l1>=st.l2&&st.l2>=0);
  // Scan directions: variance + J = tr S for every direction, the maximum variance is lambda_1 at u_1, the minimum J is lambda_2.
  let best=-1;for(let d=0;d<180;d+=.5){const pr=app.pcaProject(pts,st,d*Math.PI/180);near(pr.variance+pr.J,st.trace,1e-10,'variance + J = trace');near(pr.z.reduce((s,z)=>s+z*z,0)/N,pr.variance,1e-10,'mean z^2 = u^T S u');best=Math.max(best,pr.variance);
   for(let i=0;i<N;i+=37){const e=[pts[i][0]-pr.recon[i][0],pts[i][1]-pr.recon[i][1]];near(e[0]*pr.u[0]+e[1]*pr.u[1],0,1e-12,'error orthogonal to u')}}
  assert(best<=st.l1+1e-12&&best>st.l1-1e-4,'max variance = lambda_1');const at=app.pcaProject(pts,st,st.angle);near(at.variance,st.l1,1e-10,'u1 variance');near(at.J,st.l2,1e-10,'u1 error');
  // Whitening: zero mean, identity covariance; |y|^2 equals the Mahalanobis distance.
  const w=app.pcaWhiten(pts,st);near(w.reduce((s,q)=>s+q[0],0)/N,0,1e-12,'white mean');near(w.reduce((s,q)=>s+q[0]*q[0],0)/N,1,1e-10,'white c11');near(w.reduce((s,q)=>s+q[0]*q[1],0)/N,0,1e-10,'white c12');near(w.reduce((s,q)=>s+q[1]*q[1],0)/N,1,1e-10,'white c22');
  const S=st.S,det=S[0][0]*S[1][1]-S[0][1]**2;for(let i=0;i<N;i+=29){const dx=pts[i][0]-st.mean[0],dy=pts[i][1]-st.mean[1],m2=(S[1][1]*dx*dx-2*S[0][1]*dx*dy+S[0][0]*dy*dy)/det;near(w[i][0]**2+w[i][1]**2,m2,1e-9,'Mahalanobis')}
  // Unit change y -> k y: correlation unchanged, standardized eigenvalues are 1 +/- |r|, PC1 moves toward the y axis as k grows.
  let prev=-1;for(const k of [.1,1,10]){const s2=app.pcaStats(pts.map(([x,y])=>[x,k*y]));near(s2.r,st.r,1e-10,'r invariant');const tilt=Math.abs(Math.sin(s2.angle));if(Math.abs(st.r)>.05)assert(tilt>prev,'PC1 turns toward y as k grows');prev=tilt}
  const R=[[1,st.r],[st.r,1]],e=app.eigen2(1,st.r,1);near(e.l1,1+Math.abs(st.r),1e-12,'R eigen');near(e.l2,1-Math.abs(st.r),1e-12,'R eigen');
 }
 // Lesson numbers use the population covariance [[2.25,.72],[.72,.64]].
 const e=app.eigen2(2.25,.72,.64);near(e.l1,2.53,5e-3,'l1');near(e.l2,.36,5e-3,'l2');near(e.angle*180/Math.PI,20.9,.05,'angle');near(e.l1/(2.25+.64),.87,5e-3,'87%');near(Math.sqrt(e.l1),1.59,5e-3,'sqrt l1');near(Math.sqrt(e.l2),.60,5e-3,'sqrt l2');
 const th=Math.PI/3;near(2.25*Math.cos(th)**2+2*.72*Math.cos(th)*Math.sin(th)+.64*Math.sin(th)**2,1.67,5e-3,'60 deg variance');
 const e10=app.eigen2(2.25,7.2,64);near(e10.angle*180/Math.PI,83.4,.05,'k=10 angle');near(e10.l1/(e10.l1+e10.l2),.98,5e-3,'98%');const e01=app.eigen2(2.25,.072,.0064);near(e01.angle*180/Math.PI,1.8,.05,'k=0.1 angle');
 near(-2*Math.log(.05),5.99,5e-3,'chi2 95%');assert.strictEqual(app.quizBank.pca.map(q=>q.correct).join(),'2,0,3,1,2');
 // Sample readouts at the default seed are close to the population values quoted in the lessons.
 const ds=app.pcaStats(app.pcaData(app.defaults.pca,42));near(ds.l1,2.53,.5,'sample l1');near(app.pcaAngle(ds.angle),20.9,8,'sample angle');
}
// Gradient descent chart: every contour ellipse lies completely inside the plot area (user feedback 2026-11-08).
{let ellipses=0;for(const step of [0,1,2,3,4])for(const xbar of [0,.5,1,2,3])for(const [w,h] of [[340,300],[760,420],[1050,550],[1300,420]]){
 app.selectStep('descent',step);Object.assign(app.state.params.descent,{xbar});$('plot-area').clientWidth=w;$('plot-area').clientHeight=h;app.renderPlot();const g=app.getGeometry();
 for(const m of $('chart').innerHTML.matchAll(/<ellipse class="(?:error|current)-contour"[^>]*>/g)){const a=k=>+m[0].match(new RegExp(' '+k+'="([^"]+)"'))[1],rot=+m[0].match(/rotate\(([^ ]+) /)[1]*Math.PI/180,rx=a('rx'),ry=a('ry'),hw=Math.hypot(rx*Math.cos(rot),ry*Math.sin(rot)),hh=Math.hypot(rx*Math.sin(rot),ry*Math.cos(rot));
  assert(a('cx')-hw>=g.L-.5&&a('cx')+hw<=g.R+.5&&a('cy')-hh>=g.U-.5&&a('cy')+hh<=g.B+.5,`descent step ${step+1} xbar ${xbar} ${w}x${h}: contour clipped`);ellipses++}
 assert($('chart').innerHTML.includes('error-contour'))}
 assert(ellipses>=500)}
// Gradient descent module: exact quadratic structure, closed-form iterates, step-size limits and lesson numbers.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 for(const xbar of [0,.5,1,2,3])for(const noise of [0,.3,.6])for(const seed of [1,42,99]){
  const p={...app.defaults.descent,xbar,noise},d=app.descentData(p,seed),N=d.length,H=app.descentHessian(xbar);
  // Data Hessian equals the closed form, det H = 0.25, and the least-squares optimum is exactly (1, 2).
  const s1=d.reduce((s,q)=>s+q.x,0)/N,s2=d.reduce((s,q)=>s+q.x*q.x,0)/N,st=d.reduce((s,q)=>s+q.t,0)/N,sxt=d.reduce((s,q)=>s+q.x*q.t,0)/N;
  near(s1,H[0][1],1e-12,'H01');near(s2,H[1][1],1e-12,'H11');near(H[0][0]*H[1][1]-H[0][1]**2,.25,1e-12,'det H');
  const det=s2-s1*s1,w1=(sxt-s1*st)/det,w0=st-w1*s1;near(w0,1,1e-10,'w0 hat');near(w1,2,1e-10,'w1 hat');
  // E(w) - E* equals the quadratic form, and the analytic gradient matches a finite difference.
  const Es=app.descentLoss(d,app.DESCENT_OPT);for(const w of [[-1,-1],[0,3],[2.5,-.7]]){near(app.descentLoss(d,w)-Es,app.descentExcess(H,w),1e-9,'quadratic form');const g=app.descentGradient(H,w),e=1e-6;near((app.descentLoss(d,[w[0]+e,w[1]])-app.descentLoss(d,[w[0]-e,w[1]]))/(2*e),g[0],1e-6,'dE/dw0');near((app.descentLoss(d,[w[0],w[1]+e])-app.descentLoss(d,[w[0],w[1]-e]))/(2*e),g[1],1e-6,'dE/dw1')}
  // Eigen-decomposition: H u = lambda u, orthonormal, and the derived limits.
  const G=app.descentGeometry(p);for(const [u,l] of [[G.u1,G.l1],[G.u2,G.l2]]){near(H[0][0]*u[0]+H[0][1]*u[1],l*u[0],1e-12,'Hu0');near(H[1][0]*u[0]+H[1][1]*u[1],l*u[1],1e-12,'Hu1')}near(G.u1[0]*G.u2[0]+G.u1[1]*G.u2[1],0,1e-15,'orthogonal');near(G.l1*G.l2,.25,1e-12,'l1 l2');
  near(Math.max(Math.abs(1-G.etaBest*G.l1),Math.abs(1-G.etaBest*G.l2)),(G.kappa-1)/(G.kappa+1),1e-12,'best rate');
  for(const eta of [G.etaBest*.9,G.etaBest*1.1])assert(Math.max(Math.abs(1-eta*G.l1),Math.abs(1-eta*G.l2))>G.rateBest,'eta* minimizes the worst factor');
  // Batch gradient descent equals the closed form d_K = sum_i (1 - eta lambda_i)^K alpha_i u_i.
  for(const rate of [.1,.5*G.etaMax,.99*G.etaMax])for(const iter of [0,1,7,40]){const run=app.descentRun({...p,rate,iter,batch:20},seed),d0=[app.DESCENT_START[0]-1,app.DESCENT_START[1]-2];let pred=[1,2];for(const [u,l] of [[G.u1,G.l1],[G.u2,G.l2]]){const a=(d0[0]*u[0]+d0[1]*u[1])*(1-rate*l)**iter;pred=[pred[0]+a*u[0],pred[1]+a*u[1]]}near(run.w[0],pred[0],1e-8,'BGD closed form w0');near(run.w[1],pred[1],1e-8,'BGD closed form w1');assert.strictEqual(run.path.length,iter+1)}
  // Convergence iff eta < 2 / lambda_max.
  assert(!app.descentRun({...p,rate:.98*G.etaMax,iter:200,batch:20},seed).diverged);const big=app.descentRun({...p,rate:Math.min(2,1.05*G.etaMax),iter:200,batch:20},seed);if(1.05*G.etaMax<=2)assert(big.diverged||app.descentExcess(H,big.w)>app.descentExcess(H,app.DESCENT_START),'diverges above 2/lambda_max');
  // Mini-batch with B = N is batch gradient descent.
  const a=app.descentRun({...p,rate:.3,iter:30,batch:20},seed),b=app.descentRun({...p,rate:.3,iter:30,batch:25},seed);near(a.w[0],b.w[0],0,'B clamp');assert.strictEqual(b.B,20);
 }
 // SGD with a fixed rate hovers: it gets close but does not keep shrinking; noise-free data lets it converge.
 for(const seed of [42,139,236]){const p={...app.defaults.descent,...app.quizBank.descent[4].setup},run=app.descentRun(p,seed),dist=run.path.slice(100).map(w=>Math.hypot(w[0]-1,w[1]-2));assert.strictEqual(run.epochs,10);assert(Math.max(...dist)>.05&&Math.max(...dist)<1,'SGD hovers near the optimum');assert(Math.min(...dist)<Math.max(...dist)/3,'distance goes up and down');
  const bgd=app.descentRun({...p,batch:20},seed);assert(Math.hypot(bgd.w[0]-1,bgd.w[1]-2)<1e-4,'BGD with 200 updates is essentially converged');
  const clean=app.descentRun({...p,noise:0,iter:200},seed);assert(Math.hypot(clean.w[0]-1,clean.w[1]-2)<1e-3,'noise-free SGD converges')}
 // Lesson and quiz numbers.
 const g05=app.descentGeometry({xbar:.5}),g0=app.descentGeometry({xbar:0}),g2=app.descentGeometry({xbar:2});
 near(g05.l1,1.309,5e-4,'l1 at 0.5');near(g05.l2,.191,5e-4,'l2 at 0.5');near(Math.sqrt(g05.kappa),2.6,.05,'axis ratio');near(g05.etaMax,1.53,5e-3,'eta max');
 near(1-.5*g05.l1,.35,5e-3,'factor');near(1-.5*g05.l2,.90,5e-3,'factor');near(1-1.4*g05.l1,-.83,5e-3,'factor');near(1-1.6*g05.l1,-1.09,5e-3,'factor');near(Math.abs(1-g05.l1),.31,5e-3,'factor');
 near(g0.kappa,4,1e-12,'kappa 0');near(g0.etaBest,1.6,1e-12,'eta* 0');near(g0.rateBest,.6,1e-12,'rate 0');near(Math.log(.01)/Math.log(.6),9,.05,'9 steps');
 near(g2.l1,5.20,5e-3,'l1 at 2');near(g2.l2,.048,5e-4,'l2 at 2');near(g2.kappa,108,.5,'kappa 2');near(g2.etaBest,.38,5e-3,'eta* 2');near(g2.rateBest,.982,5e-4,'rate 2');near(Math.log(.01)/Math.log(g2.rateBest),250,2,'250 steps');assert(.35<g2.etaMax&&1>g2.etaMax);near(1-.2*g2.l1,-.04,5e-3,'u1 factor at eta .2');near(1-.2*g2.l2,.99,5e-3,'u2 factor at eta .2');assert.strictEqual(app.quizBank.descent[3].setup.rate,.2);
 const first=app.descentRun({...app.defaults.descent,...app.quizBank.descent[0].setup},42),H05=app.descentHessian(.5);near(first.w[0],.75,1e-12,'w1 x');near(first.w[1],.25,1e-12,'w1 y');near(app.descentExcess(H05,app.DESCENT_START),7.25,1e-12,'E0');near(app.descentExcess(H05,first.w),1.02,5e-3,'E1');
 const gs=app.descentGradient(H05,app.DESCENT_START);near(gs[0],-3.5,1e-12,'grad');near(gs[1],-2.5,1e-12,'grad');
 assert.strictEqual(app.quizBank.descent.map(q=>q.correct).join(),'0,1,3,2,0');
 const q2=app.quizBank.descent[2].setup;assert(!app.descentRun({...q2,rate:1.4,iter:200},42).diverged);assert(app.descentRun({...q2,rate:1.6,iter:200},42).diverged);
 const q3=app.quizBank.descent[3].setup,slow=app.descentRun(q3,42),fast=app.descentRun({...q3,xbar:0},42);assert(app.descentExcess(app.descentHessian(0),fast.w)<.1*app.descentExcess(app.descentHessian(2),slow.w),'centering speeds up');
 // Standardized centered readings give H = I: one step with eta = 1 reaches the optimum.
 {const H=[[1,0],[0,1]],d=[-2,-3],w=[-1-(H[0][0]*d[0]),-1-(H[1][1]*d[1])];near(w[0],1,0,'one step');near(w[1],2,0,'one step')}
}
// Neural network module: backpropagation equals finite differences, training loop equals the reference update, symmetries, lesson numbers.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const base=app.defaults.nn,norm=a=>Math.hypot(...a);
 for(const M of [1,2,3,6,10])for(const init of [1,7])for(const seed of [42,139]){
  const run=app.nnRun({...base,M,init},seed),pts=run.data.train;
  for(const k of [0,10,1000]){const net=app.nnAt(run,k).net,bp=app.nnBackprop(net,pts),g=app.nnFlat(bp.g);near(bp.E,app.nnLoss(net,pts),1e-14,'E');
   const c=app.nnNumGrad(net,pts,1e-5,true);assert(norm(c.map((x,i)=>x-g[i]))<=1e-7*norm(g)+1e-12,'central difference matches backprop');
   // Truncation error: forward difference shrinks like eps, central like eps^2.
   const rf=e=>norm(app.nnNumGrad(net,pts,e,false).map((x,i)=>x-g[i])),rc=e=>norm(app.nnNumGrad(net,pts,e,true).map((x,i)=>x-g[i]));if(norm(g)>1e-3){near(Math.log10(rf(1e-2)/rf(1e-3)),1,.2,'forward O(eps)');near(Math.log10(rc(1e-2)/rc(1e-3)),2,.2,'central O(eps^2)')}
   // Sign flip of any hidden unit and swapping two units leave y(x) unchanged.
   for(let j=0;j<M;j++){const fl=app.nnFlip(net,j);for(const x of [0,.3,.77,1])near(app.nnPredict(fl,x),app.nnPredict(net,x),1e-14,'flip')}
   if(M>1){const sw=app.nnCopy(net);for(const key of ['w','b','v'])[sw[key][0],sw[key][1]]=[sw[key][1],sw[key][0]];for(const x of [0,.5,1])near(app.nnPredict(sw,x),app.nnPredict(net,x),1e-14,'swap')}}
  // The unrolled training loop performs exactly w <- w - eta * grad E.
  if(init===1&&seed===42){let net=app.nnInit(M,init);for(let k=1;k<=100;k++){const {g}=app.nnBackprop(net,pts);net={w:net.w.map((w,j)=>w-base.rate*g.w[j]),b:net.b.map((b,j)=>b-base.rate*g.b[j]),v:net.v.map((v,j)=>v-base.rate*g.v[j]),c:net.c-base.rate*g.c}}
   const s=app.nnAt(run,100).net;near(norm(app.nnFlat(s).map((x,i)=>x-app.nnFlat(net)[i])),0,1e-12,'training loop')}
  assert(!run.diverged,'eta = 0.3 does not diverge');assert(app.nnAt(run,10000).train<app.nnAt(run,10).train);
 }
 assert.strictEqual(app.NN_KS[0],1);assert.strictEqual(app.NN_KS[80],10000);assert.strictEqual(app.nnK({logiter:3}),1000);assert.strictEqual(app.nnK({logiter:1.15}),14);
 for(let i=0;i<=6000;i++){const x=-31+i*.01033;assert(Math.abs(app.nnTanh(x)-Math.tanh(x))<=2e-15*Math.max(1e-300,Math.abs(Math.tanh(x)))+1e-300,'nnTanh accuracy');assert.strictEqual(app.nnTanh(-x),-app.nnTanh(x))}assert.strictEqual(app.nnSymmetry(2),8);assert.strictEqual(app.nnSymmetry(3),48);assert.strictEqual(app.nnSymmetry(10),3715891200);
 // Lesson examples.
 near(app.nnPredict({w:[4,6],b:[-2,-1],v:[1,.5],c:-.2},.5),.282,5e-4,'two-unit example');near(Math.tanh(2),.964,5e-4,'tanh 2');
 {const n={w:[2],b:[-.5],v:[1.5],c:0},pts=[{x:.5,y:1}],bp=app.nnBackprop(n,pts);near(Math.tanh(.5),.462,5e-4,'z');near(1.5*Math.tanh(.5),.693,5e-4,'y');near(bp.g.c,-.307,5e-4,'delta_k');near(bp.g.b[0],-.362,5e-4,'delta_j');near(bp.g.w[0],-.181,5e-4,'dE/dw');near(bp.g.v[0],-.142,5e-4,'dE/dv');
  const c=app.nnNumGrad(n,pts,.01,true)[0],f=app.nnNumGrad(n,pts,.01,false)[0];near(c,-.18098,5e-6,'central');near(Math.abs(c-bp.g.w[0]),7e-6,1e-6,'central error');near(f,-.1788,5e-5,'forward');near(Math.abs(f-bp.g.w[0]),2e-3,3e-4,'forward error')}
 const def=app.nnRun(base,42),at=k=>app.nnAt(def,k);near(at(0).train,.483,5e-4,'MSE 0');near(at(10).train,.156,5e-4,'MSE 10');near(at(100).train,.107,5e-4,'MSE 100');near(at(1000).train,.055,5e-4,'MSE 1000');near(at(1000).train/at(100).train,.5,.05,'about half');
 let best=null;for(const [k,s] of def.snaps)if(k>0&&(!best||s.valid<best[1].valid))best=[k,s];assert.strictEqual(best[0],1413);near(best[1].valid,.070,5e-4,'best valid');near(best[1].train,.037,5e-4,'train at best');near(at(10000).train,.014,5e-4,'train 10000');near(at(10000).valid,.165,5e-4,'valid 10000');
 const m1=app.nnAt(app.nnRun({...base,M:1},42),10000);assert(m1.train>.09&&m1.valid>.13,'M = 1 underfits');
 const m2=[1,2,3,4,5].map(init=>app.nnAt(app.nnRun({...base,M:2,init},42),10000));assert.strictEqual(m2.map(s=>s.train.toFixed(3)).join(),'0.043,0.043,0.043,0.043,0.038');assert.strictEqual(m2.map(s=>s.valid.toFixed(3)).join(),'0.147,0.144,0.096,0.096,0.190');near(Math.min(...m2.map(s=>s.valid)),.096,5e-4,'M2 valid min');near(Math.max(...m2.map(s=>s.valid)),.190,5e-4,'M2 valid max');
 const big=app.nnRun({...base,M:10,rate:1},42);assert.deepStrictEqual(Object.keys(app.quizBank.nn[1].setup),['logiter']);assert.strictEqual(big.diverged,9);
 for(let M=1;M<=10;M++)for(let init=1;init<=5;init++)assert(!app.nnRun({...base,M,init},42).diverged,'default rate is stable');
 assert.strictEqual(app.quizBank.nn.map(q=>q.correct).join(),'1,3,0,2,1');
}
// Gaussian mixtures and EM: engine-independent exp, E and M steps against closed forms, monotone log-likelihood, lesson numbers, singularity.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 for(let i=0;i<=3000;i++){const x=-740*i/3000-(i%7)*1e-3,e=Math.exp(x);assert(Math.abs(app.gmmExpNeg(x)-e)<=4.5e-16*e,'gmmExpNeg '+x)}assert.strictEqual(app.gmmExpNeg(-800),0);assert.strictEqual(app.gmmExpNeg(0),1);
 const base=app.defaults.gmm,truth=app.gmmTrue(base),def=app.gmmRun(base,42),data=def.data,N=data.length,xs=data.map(q=>q.x),mean=xs.reduce((a,b)=>a+b,0)/N,sd=Math.sqrt(xs.reduce((a,b)=>a+(b-mean)**2,0)/N);
 assert.strictEqual(N,200);assert.strictEqual(data.filter(q=>q.z===0).length,120);near(mean,11.7103,5e-5,'mean');near(sd,2.2329,5e-5,'sd');near(Math.max(...xs),17.4826,5e-5,'max');
 const comp=(m,k,x)=>m.pi[k]*Math.exp(-.5*((x-m.mu[k])/m.s[k])**2)/(Math.sqrt(2*Math.PI)*m.s[k]);
 near(comp(truth,0,12)/truth.pi[0],.05399,5e-6,'N1(12)');near(comp(truth,1,12)/truth.pi[1],.10934,5e-6,'N2(12)');near(comp(truth,0,12),.03239,5e-6,'w1');near(comp(truth,1,12),.04374,5e-6,'w2');near(app.gmmDensity(truth,12),.07613,5e-6,'p(12)');near(app.gmmResp(truth,12)[0],.4255,5e-5,'gamma1(12)');
 let lo=10,hi=14;for(let i=0;i<60;i++){const m=(lo+hi)/2;app.gmmResp(truth,m)[0]>.5?lo=m:hi=m}near(lo,11.895,5e-4,'boundary');
 for(let x=4;x<=24;x+=.25){const g=app.gmmResp(truth,x),a=comp(truth,0,x),b=comp(truth,1,x);near(g[0]+g[1],1,1e-15,'resp sum');if(a+b>1e-300)near(g[0],a/(a+b),1e-12,'resp formula');near(app.gmmDensity(truth,x),a+b,1e-15+1e-13*(a+b),'density')}
 // M step equals the weighted closed forms (PRML 9.17, 9.19, 9.22).
 for(const k of [0,3,20]){const m=def.models[k],nx=def.models[k+1],G=data.map(q=>app.gmmResp(m,q.x));for(let j=0;j<2;j++){const Nk=G.reduce((a,g)=>a+g[j],0),mu=G.reduce((a,g,n)=>a+g[j]*data[n].x,0)/Nk,v=G.reduce((a,g,n)=>a+g[j]*(data[n].x-mu)**2,0)/Nk;near(nx.mu[j],mu,1e-12,'mu');near(nx.s[j],Math.sqrt(v),1e-12,'sigma');near(nx.pi[j],Nk/N,1e-14,'pi');near(nx.Nk[j],Nk,1e-10,'Nk')}near(nx.pi[0]+nx.pi[1],1,1e-14,'pi sum');near(def.ll[k],data.reduce((a,q)=>a+Math.log(comp(m,0,q.x)+comp(m,1,q.x)),0),1e-9,'loglik')}
 const hand=[9,10,13,15].map(x=>({x})),m0={pi:[.5,.5],mu:[9,15],s:[2,2]},m1=app.gmmStep(m0,hand);
 assert.strictEqual(hand.map(q=>app.gmmResp(m0,q.x)[0].toFixed(4)).join(),'0.9890,0.9526,0.1824,0.0110');near(m1.Nk[0],2.135,5e-4,'hand N1');near(m1.pi[0],.5337,5e-5,'hand pi1');near(m1.mu[0],9.819,5e-4,'hand mu1');near(m1.mu[1],13.961,5e-4,'hand mu2');near(m1.s[0],1.152,5e-4,'hand s1');near(m1.s[1],1.233,5e-4,'hand s2');near(app.gmmLogLik(m0,hand),-9.574,5e-4,'hand ll0');near(app.gmmLogLik(m1,hand),-8.043,5e-4,'hand ll1');
 assert.strictEqual([0,1,2,3,5,10,20,35,50].map(k=>def.ll[k].toFixed(2)).join(),'-616.73,-442.71,-441.99,-441.21,-438.70,-420.06,-416.69,-416.61,-416.60');
 const fin=def.models[50];assert.strictEqual([...fin.pi,...fin.mu,...fin.s].map(v=>v.toFixed(3)).join(),'0.568,0.432,10.086,13.845,0.919,1.551');assert.strictEqual(def.models[0].mu.map(v=>v.toFixed(2)).join(),'14.04,15.56');
 for(let init=0;init<=20;init++){const r=app.gmmRun({...base,init},42);for(let k=1;k<=50;k++)assert(r.ll[k]>=r.ll[k-1]-1e-9,'monotone init '+init);if(init)near(r.ll[50],-416.60,.025,'converges init '+init)}
 const sym=app.gmmRun({...base,init:0},42);sym.models.forEach(m=>{near(m.mu[0],m.mu[1],1e-12,'sym mu');near(m.mu[0],11.7103,5e-5,'sym mean')});sym.ll.forEach(v=>near(v,-444.45,5e-3,'sym ll'));
 assert.strictEqual([3,4,6,7].map(i=>app.gmmRun({...base,init:i},42).ll[2]<-440).join(),'true,true,true,true');near(app.gmmBest(base,42),-416.60,5e-3,'best');
 // Singularity: a component collapsed on the largest reading gains ln 10 per decade of s.
 const spike=ls=>app.gmmLogLik(app.gmmSpike(data,10**ls),data);assert.strictEqual([0,-1,-2,-4,-8,-12,-15,-16,-20].map(v=>spike(v).toFixed(3)).join(),'-444.614,-443.979,-441.962,-437.387,-428.177,-418.967,-412.059,-409.757,-400.546');
 near(spike(-19)-spike(-20),-Math.LN10,1e-9,'slope');const cross=app.gmmCrossing(data,app.gmmBest(base,42));near(cross,-13.03,.01,'crossing');near(spike(cross),app.gmmBest(base,42),1e-6,'crossing value');
 // EM stays finite with the sigma floor across the parameter ranges.
 for(const d of [0,1.5,6])for(const pi1 of [.1,.9])for(const s2 of [.5,3])for(const n of [20,400])for(const init of [0,1,2]){const r=app.gmmRun({...base,d,pi1,s2,n,init},42);r.models.forEach(m=>{assert(m.s.every(v=>v>=app.GMM_SMIN&&isFinite(v))&&m.mu.every(isFinite)&&m.pi.every(isFinite),'finite EM')});for(let k=1;k<=50;k++)assert(r.ll[k]>=r.ll[k-1]-1e-7*Math.abs(r.ll[k]),'monotone sweep '+[d,pi1,s2,n,init])}
 assert.strictEqual(app.quizBank.gmm.map(q=>q.correct).join(),'2,0,1,3,0');assert.strictEqual(app.quizBank.gmm.map(q=>JSON.stringify(q.setup)).join('|'),'{"iter":0}|{"x0":12}|{"iter":0}|{"iter":50}|{"logsig":0}');
}
// Kernel methods and Gaussian processes: Cholesky solve against Gauss-Jordan, 6.66/6.67 by explicit conditioning, evidence and its gradient (6.70), prior covariance, lesson numbers.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const inv=A=>{const n=A.length,M=A.map((r,i)=>[...r,...Array.from({length:n},(_,j)=>i===j?1:0)]);for(let c=0;c<n;c++){let piv=c;for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[piv][c]))piv=r;[M[c],M[piv]]=[M[piv],M[c]];const d=M[c][c];for(let j=0;j<2*n;j++)M[c][j]/=d;for(let r=0;r<n;r++)if(r!==c){const q=M[r][c];for(let j=0;j<2*n;j++)M[r][j]-=q*M[c][j]}}return M.map(r=>r.slice(n))};
 const logdet=A=>{const n=A.length,M=A.map(r=>[...r]);let s=0;for(let c=0;c<n;c++){for(let r=c+1;r<n;r++){const q=M[r][c]/M[c][c];for(let j=c;j<n;j++)M[r][j]-=q*M[c][j]}s+=Math.log(M[c][c])}return s};
 for(let i=0;i<=2000;i++){const d=i*.0007,e=Math.exp(-.5*(d/.1)**2);assert(Math.abs(app.gpK(0,d,.1)-e)<=4.5e-16*e+1e-300,'gpK '+d)}
 const base=app.defaults.gp;
 for(const logell of [-2,-1,-.5,0])for(const logsn of [-2,-.6,0])for(const n of [4,12,30])for(const noise of [0,.5]){
  const p={...base,logell,logsn,n,noise},run=app.gpFit(p,42),tr=run.data.train,l=10**logell,s2=(10**logsn)**2,C=tr.map((a,i)=>tr.map((b,j)=>Math.exp(-.5*((a.x-b.x)/l)**2)+(i===j?s2:0))),Ci=inv(C),t=tr.map(q=>q.y);
  const a=Ci.map(r=>r.reduce((s,v,j)=>s+v*t[j],0)),scale=1+Math.max(...a.map(Math.abs));a.forEach((v,i)=>near(run.a[i],v,1e-7*scale,'dual a'));
  for(const x of [-.3,0,.37,1,1.3]){const k=tr.map(q=>Math.exp(-.5*((x-q.x)/l)**2)),Cik=Ci.map(r=>r.reduce((s,v,j)=>s+v*k[j],0)),m=k.reduce((s,v,i)=>s+v*a[i],0),vf=1-k.reduce((s,v,i)=>s+v*Cik[i],0),q=run.predict(x);near(q.m,m,1e-7*scale,'mean');near(q.vf,Math.max(0,vf),1e-7,'variance');near(q.vt,q.vf+s2,1e-15,'vt');assert(q.vf>=0&&q.vf<=1+1e-12)}
  near(run.evidence,-.5*t.reduce((s,v,i)=>s+v*a[i],0)-.5*logdet(C)-.5*n*Math.log(2*Math.PI),1e-6*(1+Math.abs(run.evidence)),'evidence');
 }
 // Variance does not depend on t (6.67); far from data it returns to the prior k(x,x) + sigma^2.
 {const run=app.gpFit(base,42),scaled=app.gpFitData(run.data.train.map(q=>({x:q.x,y:3*q.y+1})),run.l,run.s2);for(const x of [0,.5,1.15])near(scaled.predict(x).vf,run.predict(x).vf,1e-15,'variance independent of t');near(run.predict(1.3).vt,1+run.s2,1e-3,'prior far away')}
 // Gradient of ln p(t | l) (6.70 form) against a central difference.
 for(const logell of [-1.5,-1,-.6,-.2]){const run=app.gpFit({...base,logell},42),tr=run.data.train,l=run.l,s2=run.s2,C=tr.map((a,i)=>tr.map((b,j)=>Math.exp(-.5*((a.x-b.x)/l)**2)+(i===j?s2:0))),dC=tr.map(a=>tr.map(b=>Math.exp(-.5*((a.x-b.x)/l)**2)*(a.x-b.x)**2/l**3)),Ci=inv(C),t=tr.map(q=>q.y),al=Ci.map(r=>r.reduce((s,v,j)=>s+v*t[j],0));let tr1=0,quad=0;for(let i=0;i<tr.length;i++)for(let j=0;j<tr.length;j++){tr1+=Ci[i][j]*dC[j][i];quad+=al[i]*dC[i][j]*al[j]}const g=-.5*tr1+.5*quad,h=1e-5,num=(app.gpFitData(tr,l+h,s2).evidence-app.gpFitData(tr,l-h,s2).evidence)/(2*h);near(g,num,1e-5*(1+Math.abs(num)),'evidence gradient')}
 // Prior samples: L L^T reproduces K + jitter, and many samples have unit variance and correlation k at distance 0.1.
 for(const logell of [-2,-1,0]){const l=10**logell,K=app.GP_GRID.map((a,i)=>app.GP_GRID.map((b,j)=>app.gpK(a,b,l)+(i===j?app.GP_JITTER:0))),L=app.gpChol(K);let worst=0;for(let i=0;i<K.length;i+=7)for(let j=0;j<=i;j+=5){let s=0;for(let k=0;k<=j;k++)s+=L[i][k]*L[j][k];worst=Math.max(worst,Math.abs(s-K[i][j]))}assert(worst<1e-12,'cholesky '+logell);assert.strictEqual(app.gpPrior(l,42,5).length,5)}
 {const S=app.gpPrior(.1,42,400),i=40,j=45;let v=0,c=0;S.forEach(s=>{v+=s[i]*s[i];c+=s[i]*s[j]});v/=400;c/=400;assert(Math.abs(v-1)<.2,'prior variance '+v);assert(Math.abs(c-app.gpK(app.GP_GRID[i],app.GP_GRID[j],.1))<.15,'prior covariance '+c);near(app.GP_GRID[j]-app.GP_GRID[i],.1,1e-12,'grid spacing')}
 // Lesson numbers.
 const run=app.gpFit(base,42);assert.strictEqual(run.data.train.length,12);assert.strictEqual([run.train,run.valid].map(v=>v.toFixed(4)).join(),'0.0096,0.1121');near(run.evidence,-9.294,5e-4,'evidence default');
 assert.strictEqual([.1,.2,.3].map(d=>app.gpK(0,d,.1).toFixed(4)).join(),'0.6065,0.1353,0.0111');assert.strictEqual([.1,.3].map(l=>run.data.train.filter(q=>app.gpK(q.x,.5,l)>.5).length).join(),'2,8');
 const hand=app.gpFitData([{x:0,y:1},{x:.1,y:.5}],.1,.1);assert.strictEqual(Array.from(hand.a).map(v=>v.toFixed(3)).join(),'0.946,-0.067');near(hand.predict(.05).m,.776,5e-4,'hand y');near(app.gpK(.05,0,.1),.8825,5e-5,'k(.05)');
 const q5=run.predict(.5),q115=run.predict(1.15);assert.strictEqual([q5.m,Math.sqrt(q5.vt),q115.m,Math.sqrt(q115.vt),Math.sqrt(1+run.s2)].map(v=>v.toFixed(2)).join(),'-0.11,0.33,0.01,0.99,1.03');
 const rows=app.gpEvidenceCurve(base,42),best=rows.reduce((m,q)=>q.evidence>m.evidence?q:m),bestV=rows.reduce((m,q)=>q.valid<m.valid?q:m);near(best.lg,-.6,1e-9,'best l');near(best.evidence,-6.44,5e-3,'best evidence');near(best.valid,.072,5e-4,'best valid');near(bestV.lg,-.55,1e-9,'valid min l');near(bestV.valid,.071,5e-4,'valid min');near(10**bestV.lg,.28,5e-3,'0.28');
 const r05=app.gpEvidenceCurve({...base,logsn:Math.log10(.05)},42),b05=r05.reduce((m,q)=>q.evidence>m.evidence?q:m);near(10**b05.lg,.089,5e-4,'sigma .05 best l');near(b05.evidence,-9.54,5e-3,'sigma .05 best evidence');
 assert.strictEqual(app.quizBank.gp.map(q=>q.correct).join(),'0,1,3,2,0');assert.strictEqual(app.quizBank.gp[3].setup.x0,1.15);
}
// ---- Support vector machine module.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const base=app.defaults.svm;
 // Optimality certificate: box and equality constraints, KKT conditions and zero duality gap (independent of how the dual was solved).
 const kkt=(s,pts,kern,msg)=>{const C=s.C,eps=1e-6*Math.max(1,C);let eq=0;pts.forEach((q,n)=>{assert(s.a[n]>=-1e-12&&s.a[n]<=C*(1+1e-12),msg+' box');eq+=s.a[n]*q.t});near(eq,0,1e-9*Math.max(1,C),msg+' sum a t');
  pts.forEach((q,n)=>{const z=q.t*s.f(q);if(s.a[n]<=eps)assert(z>=1-1e-5,msg+' a=0 needs z>=1: '+z);else if(s.a[n]>=C-eps)assert(z<=1+1e-5,msg+' a=C needs z<=1: '+z);else near(z,1,1e-5,msg+' free on margin')});
  let ww=0;pts.forEach((q,n)=>pts.forEach((r,m)=>{ww+=s.a[n]*s.a[m]*q.t*r.t*kern(q,r)}));const primal=.5*ww+C*pts.reduce((v,q)=>v+Math.max(0,1-q.t*s.f(q)),0);near(primal,s.dual,1e-6*Math.max(1,primal)+1e-10*C*pts.length,msg+' duality gap')};
 for(const sep of [2.2,2.8,3.5,4.2,5])for(const seed of [42,139]){const h=app.svmHard({...base,sep},seed);kkt(h,h.pts,app.svmLinK,'hard '+sep);if(seed===42)assert(Math.min(...h.z)>=1-1e-6,'separable over slider range '+sep);
  let best=-1;for(let th=0;th<180;th+=.02)best=Math.max(best,app.svmDirMargin(h.pts,th).margin);assert(best<=h.margin+1e-9&&best>h.margin-1e-4,'max direction margin '+best+' vs '+h.margin);near(Array.from(h.a).reduce((a,b)=>a+b,0),h.nw*h.nw,1e-6,'sum a = |w|^2')}
 for(const logC of [-2,-1,0,1,2])for(const spread of [.4,.8,1.4]){const s=app.svmSoft({...base,logC,spread},42);kkt(s,s.pts,app.svmLinK,'soft '+logC);near(s.primal,s.dual,1e-6*Math.max(1,s.primal),'linear primal')}
 for(const logell of [-1,-.3,.5])for(const logC of [-2,0,2]){const k=app.svmKernel({...base,logell,logC},42);kkt(k,k.pts,app.svmRbfK(10**logell),'rbf '+logell+' '+logC)}
 // Removing a non-support vector leaves the solution unchanged.
 {const h=app.svmHard(base,42),i=h.pts.findIndex((_,n)=>!h.sv[n]),g=app.svmLinear(h.pts.filter((_,n)=>n!==i),app.SVM_HARD_C);near(g.w[0],h.w[0],1e-7,'w0');near(g.w[1],h.w[1],1e-7,'w1');near(g.b,h.b,1e-7,'b')}
 // Contour segments cross the zero level of the decision function.
 {const k=app.svmKernel(base,42),c=app.svmContour(k.f,0,40,32);assert(c.segs.length>20,'contour');for(const sg of c.segs.slice(0,30))for(const q of sg)assert(Math.abs(k.f({x:q[0],y:q[1]}))<.15,'contour level')}
 // Lesson numbers.
 const h=app.svmHard(base,42),f3=v=>v.toFixed(3);
 assert.strictEqual([0,60,90].map(th=>f3(app.svmDirMargin(h.pts,th).margin)).join(),'0.756,0.605,0.170');assert.strictEqual(f3(h.margin),'0.912');near((Math.atan2(h.w[1],h.w[0])*180/Math.PI),22.06,.01,'best angle');
 assert.strictEqual(h.pts.length,28);assert.strictEqual(h.pts.map((q,n)=>h.sv[n]?q.t+':'+f3(h.a[n]):'').filter(Boolean).join(),'1:0.260,1:0.342,-1:0.602');assert.strictEqual([h.nw,h.nw*h.nw].map(f3).join(),'1.097,1.203');
 const soft=c=>{const s=app.svmSoft({...base,logC:Math.log10(c)},42);return[f3(s.margin),s.sv.filter(Boolean).length,Array.from(s.a).filter(v=>v>s.C*(1-1e-8)).length,s.z.filter(v=>v>=0&&v<1-1e-6).length,s.z.filter(v=>v<0).length,s.xi.reduce((a,b)=>a+b,0).toFixed(2),s.z.filter(v=>v>=1-1e-6).length,f3(s.xi.reduce((a,b)=>a+b,0)/50)].join()};
 assert.strictEqual(soft(1),'0.479,12,9,7,2,6.04,41,0.121');assert.strictEqual(soft(.1).split(',').slice(0,2).join(),'0.989,22');assert.strictEqual(soft(10).split(',').slice(0,2).join(),'0.233,7');assert.strictEqual(soft(100).split(',').slice(0,2).join(),'0.151,6');
 assert.strictEqual([-1,0,1,2].map(z=>Math.max(0,1-z)+'/'+f3(Math.log1p(Math.exp(-z))/Math.LN2)).join(),'2/1.895,1/1.000,0/0.452,0/0.183');
 const k5=app.svmKernel(base,42),k1=app.svmKernel({...base,logell:-1},42);assert.strictEqual([k5.sv.filter(Boolean).length,(100*k5.train).toFixed(1),(100*k5.valid).toFixed(1),k1.sv.filter(Boolean).length,(100*k1.train).toFixed(1),(100*k1.valid).toFixed(1)].join(),'31,93.3,94.5,59,100.0,86.5');
 assert.strictEqual(app.quizBank.svm.map(q=>q.correct).join(),'1,2,3,0,1');
}
// ---- Variational inference module.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f3=v=>v.toFixed(3),f2=v=>v.toFixed(2);
 // Posterior and evidence against brute force on a fine grid: prior 0.6 N(-1.5, .25) + 0.4 N(1.5, .25), reading noise N(0, 1).
 const gp=(z,m,v)=>Math.exp(-(z-m)*(z-m)/(2*v))/Math.sqrt(2*Math.PI*v),h=1e-3,zs=[];for(let z=-12;z<=12+1e-9;z+=h)zs.push(z);
 const grid=x=>{const w=zs.map(z=>(.6*gp(z,-1.5,.25)+.4*gp(z,1.5,.25))*gp(x,z,1)),Z=w.reduce((s,v)=>s+v,0)*h;return{p:w.map(v=>v/Z),Z}};
 for(const x of[-1,.3,1.7]){const P=app.viPost(x),G=grid(x);near(P.lnpx,Math.log(G.Z),1e-9,'ln p(x) '+x);zs.forEach((z,i)=>{if(i%500===0)near(app.viPdf(P,z),G.p[i],1e-9,'posterior '+x+' '+z)});
  // KL(q || p) by quadrature against the fine grid, and the bound identity.
  for(const[m,s]of[[0,1],[-1,.5],[1.2,.3],[2,1.8]]){let kl=0;zs.forEach((z,i)=>{const q=gp(z,m,s*s);if(q>0&&G.p[i]>0)kl+=h*q*Math.log(q/G.p[i])});const b=app.viBound(x,m,s);near(b.kl,kl,1e-6*Math.max(1,kl),'KL '+x+' '+m+' '+s);assert(b.L<b.lnpx,'bound below evidence');near(b.L+b.kl,b.lnpx,1e-12,'identity')}
  // KL(p || q) over Gaussians is minimised by matching mean and variance.
  const pq=app.viFitPQ(x),klpq=(m,s)=>{let v=0;zs.forEach((z,i)=>{if(G.p[i]>1e-300)v+=h*G.p[i]*Math.log(G.p[i]/gp(z,m,s*s))});return v},k0=klpq(pq.m,pq.s);for(const[dm,ds]of[[.05,0],[-.05,0],[0,.05],[0,-.05]])assert(klpq(pq.m+dm,pq.s+ds)>k0,'KL(p||q) minimum')}
 // KL(q || p) has several local optima at x = 0.3; each fit is a stationary point and a local minimum.
 {const P=app.viPost(.3),fits=[[-1.5,.6],[2,1],[0,1]].map(([m,s])=>app.viFitQP(.3,m,s));
  for(const r of fits){const g=app.viKL(P,r.m,r.s);assert(Math.hypot(g.gm,g.gu)<1e-6,'stationary');for(const[dm,ds]of[[.02,0],[-.02,0],[0,.02],[0,-.02],[.02,.02],[-.02,.02]])assert(app.viKL(P,r.m+dm,r.s+ds).kl>r.kl,'local minimum')}
  assert.strictEqual(fits.map(r=>[f2(r.m),f2(r.s),f3(r.kl)].join('/')).join(),'-1.11/0.48/0.846,1.24/0.47/0.537,0.20/1.12/0.604');
  const pq=app.viFitPQ(.3),b0=app.viBound(.3,0,1),b1=app.viBound(.3,1.24,.47);assert.strictEqual([f2(pq.m),f2(pq.s),f3(pq.kl),f3(b0.lnpx),f3(b0.L),f3(b0.kl),f3(b1.L),f3(b1.kl)].join(),'0.25,1.27,0.671,-1.975,-2.640,0.665,-2.512,0.537');
  assert.strictEqual([P.w[0],P.w[1],P.m[0],P.m[1],Math.sqrt(P.v)].map(f2).join(),'0.42,0.58,-1.14,1.26,0.45')}
 // Mean field on the correlated Gaussian: KL never rises, each round shrinks m2 by rho^2, the limit is -ln(1 - rho^2)/2,
 // and among diagonal Gaussians centred at 0 the variance 1 - rho^2 minimises KL(q || p) (scan).
 for(const rho of[0,.3,.8,.95]){const mf=app.viMeanField(rho,400);for(let i=1;i<mf.kls.length;i++)assert(mf.kls[i]<=mf.kls[i-1]+1e-12,'KL monotone');for(let i=2;i<12;i+=2)if(rho)near(mf.path[i][1],rho*rho*mf.path[i-2][1],1e-12,'ratio');near(mf.kls[400],-.5*Math.log(1-rho*rho),1e-6,'limit '+rho);
  const klv=v=>.5*(2*v/(1-rho*rho)-2+Math.log(1-rho*rho)-2*Math.log(v));let best=[9,0];for(let v=.01;v<=1.5;v+=1e-4){const k=klv(v);if(k<best[0])best=[k,v]}near(best[1],1-rho*rho,2e-4,'optimal variance '+rho)}
 {const mf=app.viMeanField(.8,4);assert.strictEqual(mf.path.map(q=>q.map(f3).join('/')).join(),'-2.000/2.000,1.600/2.000,1.600/1.280,1.024/1.280,1.024/0.819');assert.strictEqual(mf.kls.slice(0,4).map(f2).join(),'20.51,2.51,1.79,1.33')}
 // Unknown mean and precision: exact normal-gamma posterior against a 2-D grid; the VB fixed point satisfies 10.26-10.30
 // with a_N = a0 + (N + 1)/2; it underestimates the spread of mu.
 for(const N of[3,10,50]){const st=app.viGaussStats(app.viGaussData(N,42)),E=app.viExact(st),vb=app.viVB(st,40).q,p0={mu0:0,l0:.1,a0:.1,b0:.1};
  let Z=0,Et=0,Em=0,Em2=0;const dm=Math.sqrt(E.b/(E.l*(E.a-1)))*80/1600,dt=(E.a/E.b+15*Math.sqrt(E.a)/E.b)/400;
  const lpf=(mu,tau)=>{let lp=(p0.a0-1)*Math.log(tau)-p0.b0*tau+.5*Math.log(tau)-p0.l0*tau*(mu-p0.mu0)**2/2;for(const x of st.x)lp+=.5*Math.log(tau)-tau*(x-mu)**2/2;return lp},lp0=lpf(E.mu,(E.a-.5)/E.b);
  for(let i=0;i<=1600;i++){const mu=E.mu-800*dm+i*dm;for(let j=1;j<=400;j++){const tau=j*dt,w=Math.exp(lpf(mu,tau)-lp0);Z+=w;Et+=w*tau;Em+=w*mu;Em2+=w*mu*mu}}
  Et/=Z;Em/=Z;const sdm=Math.sqrt(Em2/Z-Em*Em);near(Et,E.a/E.b,2e-3*Et,'exact E[tau] '+N);near(Em,E.mu,1e-4,'exact mean '+N);// For N = 3 the marginal of mu is a Student t with 3.2 degrees of freedom; its variance converges too slowly on a finite grid.
  if(N>3)near(sdm,Math.sqrt(E.b/(E.l*(E.a-1))),3e-3*sdm,'exact sd mu '+N);
  const Etq=vb.a/vb.b,lam=(p0.l0+N)*Etq;near(vb.lam,lam,1e-9*lam,'10.27');near(vb.mu,(p0.l0*p0.mu0+N*st.xb)/(p0.l0+N),1e-12,'10.26');near(vb.a,p0.a0+(N+1)/2,0,'10.29');
  let s=p0.l0*((vb.mu-p0.mu0)**2+1/vb.lam);for(const x of st.x)s+=(x-vb.mu)**2+1/vb.lam;near(vb.b,p0.b0+s/2,1e-9,'10.30');assert(1/Math.sqrt(vb.lam)<Math.sqrt(E.b/(E.l*(E.a-1))),'VB underestimates sd '+N)}
 {const st=app.viGaussStats(app.viGaussData(10,42)),E=app.viExact(st),h=app.viVB(st,12).hist,s50=app.viGaussStats(app.viGaussData(50,42)),E50=app.viExact(s50),q50=app.viVB(s50,40).q;
  assert.strictEqual([st.xb,h[1].mu,1/Math.sqrt(h[1].lam),h[2].a/h[2].b,h[4].a/h[4].b,h[8].a/h[8].b,1/Math.sqrt(h[8].lam),Math.sqrt(E.b/(E.l*(E.a-1)))].map(f3).join(),'1.297,1.284,0.091,3.968,3.744,3.724,0.163,0.182');
  assert.strictEqual([1/Math.sqrt(q50.lam),Math.sqrt(E50.b/(E50.l*(E50.a-1)))].map(f3).join(),'0.078,0.080')}
 assert.strictEqual(app.quizBank.vi.map(q=>q.correct).join(),'0,3,2,1,3');
}
// ---- Sampling and MCMC module.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f3=v=>v.toFixed(3),f2=v=>v.toFixed(2),f1=v=>v.toFixed(1);
 // Target, normaliser, moments and P(z > 0) against a fine grid.
 for(const d of[0,1,3,5]){const h=1e-3;let Z=0,m1=0,m2=0,R=0;for(let z=-10;z<=10;z+=h){const v=app.mcPt(z,d)*h;Z+=v;m1+=v*z;m2+=v*z*z;if(z>0)R+=v}
  near(Z,Math.sqrt(2*Math.PI)*.5,1e-9,'Z_p '+d);const mo=app.mcMoments(d);near(mo.mean,m1/Z,1e-9,'mean '+d);near(mo.v,m2/Z-(m1/Z)**2,1e-8,'var '+d);near(app.mcRightProb(d),R/Z,2e-3,'P(z>0) '+d)}
 // Direct sampling: 8 x 2000 samples average to E[z] within 4 standard errors.
 {const D=app.mcDirect(3,2000,8,42),all=D.flat(),mo=app.mcMoments(3);near(all.reduce((s,v)=>s+v,0)/all.length,mo.mean,4*Math.sqrt(mo.v/all.length),'direct mean');
  assert.strictEqual([10,100,1000,2000].map(L=>f2(app.mcRunning(D[0])[L-1])).join(),'-1.18,-0.41,-0.33,-0.32');assert.strictEqual(D.map(a=>app.mcRunning(a)[299]).map(f2).sort().join(),'-0.18,-0.23,-0.26,-0.27,-0.31,-0.32,-0.41,-0.44')}
 // Rejection: k q >= p~ everywhere, acceptance near Z_p / k, accepted samples follow p (mean, P(z > 0)).
 for(const sq of[1,1.5,2,4]){const R=app.mcReject(3,sq,4000,7);for(let z=-8;z<=8;z+=.01)assert(R.k*Math.exp(-z*z/(2*sq*sq))/(sq*Math.sqrt(2*Math.PI))>=app.mcPt(z,3)*(1-1e-9),'envelope '+sq);
  near(R.acc,R.rate,4*Math.sqrt(R.rate*(1-R.rate)/4000),'acceptance '+sq);const a=R.pts.filter(q=>q.acc).map(q=>q.z),mo=app.mcMoments(3);near(a.reduce((s,v)=>s+v,0)/a.length,mo.mean,4*Math.sqrt(mo.v/a.length),'accepted mean '+sq);const pr=a.filter(v=>v>0).length/a.length,p0=app.mcRightProb(3);near(pr,p0,4*Math.sqrt(p0*(1-p0)/a.length),'accepted P(z>0) '+sq)}
 {const r=[1,1.5,4].map(sq=>app.mcReject(3,sq,300,42));assert.strictEqual(r.map(x=>[f2(x.k),f1(100*x.rate)].join('/')).join(),'6.74/18.6,3.96/31.7,6.46/19.4');assert.strictEqual(r[1].pts.filter(q=>q.acc).length,91);near(1.01**1000,20959.16,.01,'1.01^1000')}
 // Metropolis and Gibbs on the correlated Gaussian: long runs recover mean 0, variance 1 and correlation rho; acceptance falls as h grows.
 for(const rho of[.5,.9]){const M=app.mcMetro2(rho,1,40000,[-2,-2],11),s=app.mcStats2(M.path.slice(2001));s.m.forEach(v=>near(v,0,.12,'MH mean '+rho));s.v.forEach(v=>near(v,1,.15,'MH var '+rho));near(s.r,rho,.04,'MH corr '+rho);
  const G=app.mcGibbs2(rho,20000,[-2,-2],11),g=app.mcStats2(G.full.slice(1001));g.m.forEach(v=>near(v,0,.1,'Gibbs mean '+rho));g.v.forEach(v=>near(v,1,.12,'Gibbs var '+rho));near(g.r,rho,.03,'Gibbs corr '+rho);
  // Each Gibbs half-step changes exactly one coordinate.
  for(let i=1;i<40;i++){const a=G.path[i-1],b=G.path[i];assert((a[0]===b[0])!==(a[1]===b[1]),'one coordinate')}}
 {const acc=[.1,.3,1,3].map(h=>app.mcMetro2(.9,h,300,[-2,-2],42));for(let i=1;i<4;i++)assert(acc[i].acc<acc[i-1].acc,'acceptance falls');
  assert.strictEqual(acc.map(m=>f1(100*m.acc)).join(),'88.3,70.0,29.3,6.7');assert.strictEqual(acc.map(m=>app.mcStats2(m.path.slice(1)).m.map(f2).join('/')).join(),'-1.71/-1.89,-0.46/-0.40,-0.01/-0.11,0.23/0.22');
  const g=app.mcGibbs2(.9,300,[-2,-2],42),gs=app.mcStats2(g.full.slice(1));assert.strictEqual([...gs.m.map(f2),f2(gs.r)].join(),'-0.16,-0.15,0.92')}
 // One-dimensional Metropolis: a long run with large steps recovers P(z > 0); small steps mix poorly.
 {const L=app.mcMetro1(3,2,60000,-2,11);near(L.right,app.mcRightProb(3),.03,'long-run P(z>0)');
  const r=[.3,1,2].map(h=>app.mcMetro1(3,h,2000,-2,42));assert.strictEqual(r.map(m=>[m.switches,f3(m.right)].join('/')).join(),'5/0.066,66/0.304,174/0.365');assert.strictEqual([r[0].acc,r[2].acc].map(v=>f1(100*v)).join(),'81.0,38.8');assert.strictEqual(f3(app.mcRightProb(3)),'0.400')}
 assert.strictEqual(app.quizBank.mcmc.map(q=>q.correct).join(),'1,2,1,2,3');
}
// ---- Combining models module.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f3=v=>v.toFixed(3),f4=v=>v.toFixed(4);
 // Committees: each prefix of the 50-model run is the run with fewer models; E_COM <= E_AV for every M (Cauchy-Schwarz);
 // E_COM recomputed from the stored predictions; with M = 1 both equal the single model's error.
 for(const boot of[0,1]){const B=app.ensBag(42,50,boot),S=app.ensBag(42,20,boot);assert.deepStrictEqual(S.curve,B.curve.slice(0,20),'prefix '+boot);
  B.curve.forEach(c=>assert(c.ecom<=c.eav+1e-15,'E_COM <= E_AV'));near(B.curve[0].ecom,B.curve[0].eav,1e-15,'M = 1');
  for(const M of[3,17,50]){const avg=app.ENS_GRID.map((_,i)=>B.Y.slice(0,M).reduce((s,y)=>s+y[i],0)/M);near(avg.reduce((s,v,i)=>s+(v-B.h[i])**2,0)/avg.length,B.curve[M-1].ecom,1e-12,'E_COM '+M)}
  if(boot)B.sets.forEach(s=>s.forEach(q=>assert(B.data.includes(q),'bootstrap draws from the data')));else assert.strictEqual(B.sets[0],B.data)}
 {const I=app.ensBag(42,50,0).curve,Bt=app.ensBag(42,50,1),Bc=Bt.curve;
  assert.strictEqual([Bc[19].eav,Bc[19].ecom,Bt.single,I[19].eav,I[19].ecom].map(f4).join(),'0.0712,0.0138,0.0130,0.0279,0.0039');
  assert.strictEqual([I[4].ecom,I[4].eav/5,I[49].ecom,I[49].eav/50,Bc[49].ecom,Bc[49].eav/50,Bc[9].ecom].map(f4).join(),'0.0044,0.0046,0.0022,0.0007,0.0117,0.0024,0.0119');
  near(1-(19/20)**20,.64,.005,'distinct fraction')}
 // Decision stumps: the search matches brute force over every threshold (all data values +- 0.01 and midpoints), both polarities, under random weights.
 {const pts=app.ensTrain(42,.05),r=(()=>{let x=7;return()=>(x=(x*48271)%2147483647)/2147483647})();
  for(let k=0;k<5;k++){const w=pts.map(()=>r()),st=app.ensStump(pts,w);let best=Infinity;
   for(const f of['x','y']){const v=[...new Set(pts.map(q=>q[f]))].sort((a,b)=>a-b),thr=[v[0]-.01,...v.slice(1).map((x,i)=>(x+v[i])/2),v[v.length-1]+.01];
    for(const t of thr)for(const s of[1,-1]){const e=pts.reduce((a,q,i)=>a+(((q[f]>t?1:-1)*s)!==q.t?w[i]:0),0);best=Math.min(best,e)}}
   near(st.err,best,1e-12,'stump '+k);near(pts.reduce((a,q,i)=>a+(((q[st.f]>st.thr?1:-1)*st.s)!==q.t?w[i]:0),0),st.err,1e-12,'stump error')}}
 // AdaBoost: eps < 1/2, alpha = ln((1 - eps)/eps), the weights are proportional to exp(-t f_m), each round multiplies the exponential
 // error by 2 sqrt(eps (1 - eps)), alpha_m minimises it along its direction, and the training error never exceeds it.
 for(const flip of[0,.05,.15]){const C=app.ensAdaCurve(42,150,flip),A=C.A,N=A.pts.length;let prev=1;
  A.rounds.forEach((R,m)=>{assert(R.eps<.5,'eps < 0.5');near(R.alpha,Math.log((1-R.eps)/R.eps),1e-12,'alpha');near(R.w.reduce((a,b)=>a+b,0),1,1e-12,'weights sum');
   const fm=A.pts.map(q=>{let s=0;for(let l=0;l<m;l++)s+=A.rounds[l].alpha*((q[A.rounds[l].f]>A.rounds[l].thr?1:-1)*A.rounds[l].s);return s/2}),ew=fm.map((v,i)=>Math.exp(-A.pts[i].t*v)),Z=ew.reduce((a,b)=>a+b,0);
   if(m%10===0)R.w.forEach((v,i)=>near(v,ew[i]/Z,1e-12,'w ~ exp(-t f)'));
   const o=C.out[m];near(o.exp/prev,2*Math.sqrt(R.eps*(1-R.eps)),1e-9,'factor '+m);assert(o.train<=o.exp,'0-1 <= exp');prev=o.exp;
   if(m<20){const y=A.pts.map(q=>(q[R.f]>R.thr?1:-1)*R.s),E=a=>A.pts.reduce((s,q,i)=>s+ew[i]*Math.exp(-q.t*a*y[i]/2),0);for(const d of[.01,-.01])assert(E(R.alpha+d)>E(R.alpha),'alpha optimal')}});
  for(let m=1;m<150;m++)assert(C.out[m].exp<C.out[m-1].exp,'exp error decreases')}
 {const C=app.ensAdaCurve(42,150,.05),A=C.A,o=m=>C.out[m-1],R=m=>A.rounds[m-1];
  assert.strictEqual([A.pts.filter(q=>q.t>0).length,A.pts.filter(q=>(q.x*q.x+q.y*q.y<1.6?1:-1)!==q.t).length].join(),'38,7');
  assert.strictEqual([R(1).eps,R(1).alpha,Math.exp(R(1).alpha),R(2).thr,o(10).train,o(10).test,o(10).exp,o(150).train,o(150).test,o(150).exp].map(f3).join(),'0.317,0.769,2.158,0.878,0.133,0.221,0.614,0.025,0.196,0.179');
  assert.strictEqual([R(1).f,R(2).f,R(2).s].join(),'x,y,-1');near(R(1).eps,38/120,1e-12,'first stump misses the 38 positives');
  const t=C.out.map(q=>q.test),mn=Math.min(...t);assert.strictEqual([t.indexOf(mn)+1,f3(mn)].join(),'29,0.158');
  const w=R(150).w,i=w.indexOf(Math.max(...w)),q=A.pts[i];assert.strictEqual([f3(w[i]*120),q.x.toFixed(2),q.y.toFixed(2),q.t].join(),'6.286,0.02,0.59,-1');
  const z=app.ensAdaCurve(42,150,0).out[149],h=app.ensAdaCurve(42,150,.15).out[149];assert.strictEqual([z.train,z.test,h.test].map(f3).join(),'0.000,0.072,0.310')}
 // Classification trees: the first split is the best of all axis splits by weighted Gini; leaves tile the square; every
 // training point lies in its leaf box; a split never raises the weighted Gini.
 {const gini=app.ensGini;
  for(const d of[1,2,3,4,5,6,8]){const E=app.ensTreeEval(42,d,.05);near(E.leaves.reduce((s,L)=>s+(L.box[1]-L.box[0])*(L.box[3]-L.box[2]),0),16,1e-9,'tiling '+d);
   E.tr.forEach(q=>{const L=E.leaves.find(L=>q.x>L.box[0]-1e-12&&q.x<=L.box[1]+1e-12&&q.y>L.box[2]-1e-12&&q.y<=L.box[3]+1e-12);assert(L,'point in a leaf')});
   assert.strictEqual(E.leaves.reduce((s,L)=>s+L.n,0),120,'leaf counts')}
  const tr=app.ensTrain(42,.05);let best=Infinity;for(const f of['x','y']){const s=tr.slice().sort((a,b)=>a[f]-b[f]);for(let k=1;k<s.length;k++)best=Math.min(best,(k*gini(s.slice(0,k))+(s.length-k)*gini(s.slice(k)))/s.length)}
  const T=app.ensTree(tr,1);near(gini(tr)-T.gain,best,1e-12,'best first split');
  const rows=[1,2,3,4,5,6,8].map(d=>{const E=app.ensTreeEval(42,d,.05);return[E.leaves.length,f3(E.train),f3(E.test)].join('/')});
  assert.strictEqual(rows.join(),'2/0.683/0.676,4/0.742/0.670,6/0.875/0.798,9/0.917/0.859,14/0.942/0.848,18/0.983/0.843,21/1.000/0.841');
  assert.strictEqual([gini(tr),gini(tr)-T.gain,T.thr].map(f3).join()+','+T.f,'0.433,0.371,0.878,y');
  // The loan table of the notes (p965): Gini(D, A = v) for every feature value, rounded to two decimals as in the notes.
  const D=[[1,2,2,3,0],[1,2,2,2,0],[1,1,2,2,1],[1,1,1,3,1],[1,2,2,3,0],[2,2,2,3,0],[2,2,2,2,0],[2,1,1,2,1],[2,2,1,1,1],[2,2,1,1,1],[3,2,1,1,1],[3,2,1,2,1],[3,1,2,2,1],[3,1,2,1,1],[3,2,2,3,0]].map(r=>({a:r.slice(0,4),t:r[4]?1:-1}));
  const gA=(k,v)=>{const L=D.filter(q=>q.a[k]===v),R=D.filter(q=>q.a[k]!==v);return(L.length*gini(L)+R.length*gini(R))/D.length};
  assert.strictEqual([gA(0,1),gA(0,2),gA(0,3),gA(1,1),gA(2,1),gA(3,1),gA(3,2),gA(3,3)].map(v=>v.toFixed(2)).join(),'0.44,0.48,0.44,0.32,0.27,0.36,0.47,0.32')}
 assert.strictEqual(app.quizBank.ens.map(q=>q.correct).join(),'1,2,3,0,2');
}
// ---- Learning theory module.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f3=v=>v.toFixed(3);
 // A fixed classifier: running error rates are binomial frequencies; the pooled mean is within 4 standard errors of 0.2; Hoeffding's
 // band leaves at most a fraction delta (plus sampling slack) of the 200 runs outside, at every checked l and delta.
 {const R=app.ltRuns(42,200,2000);R.forEach(a=>[9,99,1999].forEach(i=>near(a[i]*(i+1),Math.round(a[i]*(i+1)),1e-9,'counts')));
  near(R.reduce((s,a)=>s+a[1999],0)/200,.2,4*Math.sqrt(.16/400000),'pooled mean');
  for(const d of[.01,.05,.2,.5])for(const l of[10,50,200,1000,2000]){const e=app.ltHoeff(l,d),out=R.filter(a=>Math.abs(a[l-1]-.2)>=e).length/200;assert(out<=d+3*Math.sqrt(d/200),'Hoeffding '+d+' '+l)}
  near(app.ltHoeff(200,.05),Math.sqrt(Math.log(40)/400),1e-15,'band');assert(app.ltHoeff(200,.05,100)>app.ltHoeff(200,.05),'union widens');
  const e=app.ltHoeff(200,.05);assert.strictEqual([e,R.filter(a=>Math.abs(a[199]-.2)>=e).length,Math.ceil(Math.log(40)/(2*.05*.05))].map(String).join(),e+',0,738')}
 // Guessing models: the mean training error is 1/2; with N = 100 and 1000 the best one stays above 1/2 - eps_N; lesson numbers.
 {const G=app.ltGuessers(42,2000,200);near(G.reduce((a,b)=>a+b,0)/2000,.5,4*Math.sqrt(.25/400000),'mean 1/2');
  const best=(N,l)=>Math.min(...app.ltGuessers(42,N,l));for(const N of[1,10,100,1000])assert(best(N,200)>=.5-app.ltHoeff(200,.05,N),'union bound '+N);
  assert.strictEqual([best(100,200),best(1000,200),best(100,50),best(100,2000),app.ltHoeff(200,.05),app.ltHoeff(200,.05,100),app.ltHoeff(200,.05,1000)].map(f3).join(),'0.405,0.375,0.320,0.466,0.096,0.144,0.163')}
 // Linear separability against an independent test: two point sets can be split by a line iff their convex hulls are disjoint, and for
 // these small sets the hulls meet iff a point of one set lies in a triangle, on a segment, or at a point of the other, or two segments cross.
 {const cr=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]),onSeg=(p,a,b)=>Math.abs(cr(a,b,p))<1e-12&&Math.min(a[0],b[0])-1e-12<=p[0]&&p[0]<=Math.max(a[0],b[0])+1e-12&&Math.min(a[1],b[1])-1e-12<=p[1]&&p[1]<=Math.max(a[1],b[1])+1e-12;
  const inTri=(p,a,b,c)=>{const d1=cr(a,b,p),d2=cr(b,c,p),d3=cr(c,a,p);return!((d1<-1e-12||d2<-1e-12||d3<-1e-12)&&(d1>1e-12||d2>1e-12||d3>1e-12))};
  const inHull=(p,S)=>S.some(q=>Math.hypot(p[0]-q[0],p[1]-q[1])<1e-12)||S.some((a,i)=>S.some((b,j)=>j>i&&onSeg(p,a,b)))||S.some((a,i)=>S.some((b,j)=>j>i&&S.some((c,k)=>k>j&&Math.abs(cr(a,b,c))>1e-12&&inTri(p,a,b,c))));
  const segX=(a,b,c,d)=>{const d1=cr(c,d,a),d2=cr(c,d,b),d3=cr(a,b,c),d4=cr(a,b,d);return(d1*d2<0&&d3*d4<0)||onSeg(a,c,d)||onSeg(b,c,d)||onSeg(c,a,b)||onSeg(d,a,b)};
  const meet=(P,Q)=>P.some(p=>inHull(p,Q))||Q.some(q=>inHull(q,P))||P.some((a,i)=>P.some((b,j)=>j>i&&Q.some((c,k)=>Q.some((d,m)=>m>k&&segX(a,b,c,d)))));
  const counts=[];for(const lay of[0,1])for(let n=1;n<=5;n++){const D=app.ltDichotomies(n,lay);D.all.forEach(o=>{const P=D.pts.filter((_,i)=>o.lab[i]),Q=D.pts.filter((_,i)=>!o.lab[i]);assert.strictEqual(o.ok,!P.length||!Q.length||!meet(P,Q),'separable '+n+' '+lay);
    if(o.ok&&o.w)D.pts.forEach((q,i)=>assert((o.w[0]*q[0]+o.w[1]*q[1]-o.c)*(o.lab[i]?1:-1)>0,'line separates'))});counts.push(D.count)}
  assert.strictEqual(counts.join(),'2,4,8,14,22,2,4,6,14,18');for(let n=1;n<=5;n++)assert.strictEqual(app.ltDichotomies(n,0).count,n*n-n+2,'general position')}
 // Growth functions: Cover's count for VC dimension 3 is l^2 - l + 2; Cover <= Sauer <= 2^l, equal to 2^l up to l = h; ln Sauer <= h(ln(l/h) + 1) for l > h.
 for(let hh=2;hh<=10;hh++)for(let l=1;l<=60;l++){const c=app.ltCover(l,hh),s=app.ltSauer(l,hh);if(hh===3)assert.strictEqual(c,l*l-l+2);assert(c<=s+1e-6&&s<=2**l+1e-6,'order');if(l<=hh)assert.strictEqual(c,2**l);else assert(Math.log(s)<=app.ltLogBound(l,hh)+1e-12,'Sauer bound')}
 assert.strictEqual([app.ltChoose(39,2),app.ltCover(40,3),Math.log(app.ltCover(40,3)),app.ltLogBound(40,3)].map(v=>v.toFixed(2)).join(),'741.00,1562.00,7.35,10.77');
 // The PAC sample size of the slides: the fixed point satisfies the equation; the bound values printed on slide 127; N for d = 3, 4, 5.
 {const g=(N,d)=>800*Math.log(4*(Math.pow(2*N,d)+1)/.1);for(const d of[3,4,5]){const N=app.ltPacN(d,.1,.1);near(g(N,d),N,1e-6,'fixed point')}
  assert.strictEqual([1000,10000,20000,30000].map(N=>g(N,3).toFixed(0)).join(),'21193,26719,28383,29356');assert.strictEqual([3,4,5].map(d=>app.ltPacN(d,.1,.1).toFixed(0)).join(),'29299,38997,48915')}
 // At most k change points: k + 1 points are shattered and k + 2 are not (VC dimension k + 1); the dynamic programme matches brute force
 // over all labellings of 10 points; the predictor reproduces its labels; training error never rises with k; the bound formula.
 {const changes=b=>b.reduce((s,v,i)=>s+(i&&v!==b[i-1]?1:0),0),labs=n=>Array.from({length:1<<n},(_,m)=>Array.from({length:n},(_,i)=>m>>i&1));
  for(let k=0;k<=5;k++){assert(labs(k+1).every(b=>changes(b)<=k),'shatter '+k);assert(labs(k+2).some(b=>changes(b)>k),'not shatter '+k)}
  for(const seed of[1,2,3]){const d=app.ltLineData(seed,10,3301);for(let k=0;k<=4;k++){const M=app.ltErm(d,k),bf=Math.min(...labs(10).filter(b=>changes(b)<=k).map(b=>b.reduce((s,v,i)=>s+((v?1:-1)!==d[i].t?1:0),0)));near(M.err*10,bf,1e-12,'ERM '+seed+' '+k);d.forEach((q,i)=>assert.strictEqual(app.ltPredict(M,q.x),M.lab[i]))}}
  const v=app.ltVapnik(.1,5,2000,.05),E=4*(5*(Math.log(800)+1)-Math.log(.0125))/2000;near(v.E,E,1e-15,'E');near(v.bound,.1+E/2*(1+Math.sqrt(1+.4/E)),1e-15,'bound');
  for(const l of[200,2000]){const S=app.ltSrm(42,l,.05);for(let k=1;k<S.length;k++)assert(S[k].train<=S[k-1].train+1e-15,'train monotone');S.forEach(o=>assert(o.bound>o.train,'bound above'))}
  const pick=(l,key)=>{const S=app.ltSrm(42,l,.05);return S.reduce((a,b)=>b[key]<a[key]?b:a)},S2=app.ltSrm(42,200,.05);
  assert.strictEqual([pick(200,'bound').k,f3(pick(200,'bound').bound),pick(200,'test').k,f3(pick(200,'test').test),f3(S2[16].train),f3(S2[16].test),S2.findIndex(o=>o.bound>1),pick(2000,'bound').k,f3(pick(2000,'bound').bound),pick(2000,'test').k].join(),'3,0.713,4,0.116,0.035,0.141,7,4,0.236,4')}
 assert.strictEqual(app.quizBank.lt.map(q=>q.correct).join(),'2,1,3,1,3');
}
// ---- Reinforcement learning module (unchecked against the materials; checked here for internal consistency).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f3=v=>v.toFixed(3),S=app.rlStates(),NT=S.filter(s=>!app.rlTerminal(s));
 // Transitions: probabilities are non-negative and sum to 1, never enter the wall (cell 14), and a simulated step matches them.
 for(const sl of[0,.2,.5])for(const s of NT)for(let a=0;a<4;a++){const T=app.rlTrans(s,a,sl);near(T.reduce((q,[p])=>q+p,0),1,1e-15,'sum');T.forEach(([p,t])=>{assert(p>=0&&t!==14&&t>=0&&t<24,'transition')})}
 {const r=(()=>{let x=11;return()=>(x=(x*48271)%2147483647)/2147483647})(),cnt=new Map(),n=100000;for(let i=0;i<n;i++){const t=app.rlStep(7,1,.2,r);cnt.set(t,(cnt.get(t)||0)+1)}
  app.rlTrans(7,1,.2).forEach(([p,t])=>near((cnt.get(t)||0)/n,p,4*Math.sqrt(p*(1-p)/n),'simulated step'))}
 // Random policy: after 200 sweeps V satisfies the Bellman expectation equation; each sweep shrinks the change by at least gamma.
 for(const g of[.5,.9,.99])for(const sl of[0,.2,.4]){const E=app.rlEvalRandom(g,sl,200),V=E.hist[200];if(g<.99)NT.forEach(s=>near(V[s],[0,1,2,3].reduce((q,a)=>q+app.rlQ(V,s,a,g,sl)/4,0),1e-9,'Bellman expectation'));
  for(let k=2;k<=200;k++)assert(E.delta[k]<=g*E.delta[k-1]+1e-12,'contraction');
  // Value iteration: V* satisfies the optimality equation, its greedy policy (solved exactly) attains V*, and 300 random deterministic
  // policies never beat it.
  const VI=app.rlValueIter(g,sl,200),Vs=VI.hist[200];if(g<.99){NT.forEach(s=>near(Vs[s],Math.max(...[0,1,2,3].map(a=>app.rlQ(Vs,s,a,g,sl))),1e-9,'Bellman optimality'));const Vp=app.rlEvalPolicy(app.rlPolicyOf(Vs,g,sl),g,sl);NT.forEach(s=>near(Vp[s],Vs[s],1e-8,'greedy attains V*'))}
  for(let k=2;k<=200;k++)assert(VI.delta[k]<=g*VI.delta[k-1]+1e-12,'VI contraction');
  if(sl===0)near(Vs[0],-.4*(1-g**6)/(1-g)+10*g**6,1e-9,'shortest safe route '+g)}
 {const g=.9,sl=.2,Vs=app.rlValueIter(g,sl,300).hist[300],r=(()=>{let x=5;return()=>(x=(x*48271)%2147483647)/2147483647})();
  for(let i=0;i<300;i++){const pi=Array.from({length:24},()=>Math.floor(r()*4)),V=app.rlEvalPolicy(pi,g,sl);NT.forEach(s=>assert(V[s]<=Vs[s]+1e-9,'V* is optimal'));NT.forEach(s=>near(V[s],app.rlQ(V,s,pi[s],g,sl),1e-9,'linear solve'))}}
 // Episodes: the return recursion G_t = r + gamma G_{t+1}; 20000 random-policy episodes average close to V(S) (60-move cap adds < 0.02).
 {const E=app.rlEpisode(43,.2);let G=0;for(let t=E.rew.length-1;t>=0;t--)G=E.rew[t]+.9*G;near(G,app.rlReturn(E.rew,.9),1e-12,'recursion');
  let s=0,s2=0;const n=20000;for(let i=0;i<n;i++){const v=app.rlReturn(app.rlEpisode(1000+i,.2).rew,.9);s+=v;s2+=v*v}const m=s/n,sd=Math.sqrt(s2/n-m*m);near(m,app.rlEvalRandom(.9,.2,200).hist[200][0],4*sd/Math.sqrt(n)+.02,'Monte Carlo V(S)')}
 // Q-learning without slip reaches the optimal greedy policy for each epsilon; lesson numbers.
 for(const e of[.05,.2,.5]){const C=app.rlCurve(app.rlQLearn(42,.9,0,e,.1,2000),.9,0);near(C[200],3.4402,1e-4,'Q-learning slip 0 '+e)}
 {const ep=n=>{const x=app.rlEpisode(n,.2);return[x.rew.length,f3(app.rlReturn(x.rew,.9)),f3(x.rew.reduce((a,b)=>a+b,0))].join('/')};assert.strictEqual([ep(42),ep(44)].join(),'60/-3.993/-24.000,12/-5.883/-14.400');
  const R=app.rlEvalRandom(.9,.2,200);assert.strictEqual([R.hist[1][0],R.hist[2][0],R.hist[10][0],R.hist[200][0],R.hist[200][11],R.hist[200][8],R.hist[200][9],R.hist[200][23]].map(f3).join()+','+R.delta.findIndex((d,i)=>i>0&&d<1e-3),'-0.400,-1.300,-4.571,-5.722,1.716,-6.987,-5.807,-2.768,50');
  const vi=sl=>{const V=app.rlValueIter(.9,sl,200);return[f3(V.hist[200][0]),V.delta.findIndex((d,i)=>i>0&&d<1e-3)].join('/')};assert.strictEqual([vi(0),vi(.2),vi(.4)].join(),'3.440/9,0.025/25,-1.708/36');
  const V2=app.rlValueIter(.9,.2,200).hist[200],V4=app.rlValueIter(.9,.4,200).hist[200];assert.strictEqual([app.rlEvalPolicy(app.rlPolicyOf(V2,.9,.2),.9,.4)[0],app.rlEvalPolicy(app.rlPolicyOf(V4,.9,.4),.9,.2)[0]].map(f3).join(),'-2.290,-0.334');
  const L=app.rlQLearn(42,.9,.2,.1,.1,2000),pis=app.rlPolicyOf(V2,.9,.2),row=n=>{const pi=app.rlQPolicy(L.snaps[n/10]);return[f3(app.rlEvalPolicy(pi,.9,.2)[0]),NT.filter(s=>pi[s]===pis[s]).length].join('/')},ma=n=>f3(L.rets.slice(n-100,n).reduce((a,b)=>a+b,0)/100);
  assert.strictEqual([row(100),row(300),row(2000),ma(100),ma(1000)].join(),'-0.277/16,-0.277/16,-0.350/16,-2.497,-0.863');
  const curves=[.05,.2,.5].map(e=>{const Q=app.rlQLearn(42,.9,.2,e,.1,2000),C=app.rlCurve(Q,.9,.2);return[f3(C[200]),f3(Q.rets.slice(1900).reduce((a,b)=>a+b,0)/100),f3(C[100])].join('/')});assert.strictEqual(curves.join(),'-0.409/-0.548/-0.387,-0.358/-1.345/-0.380,-0.318/-3.528/0.005')}
 assert.strictEqual(app.quizBank.rl.map(q=>q.correct).join(),'1,2,0,1,2');
}
// ---- Diffusion model module (DDPM slides).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const B=app.DD_BETA,A=app.DD_ABAR,T=1000,f=(v,d)=>v.toFixed(d);
 // Schedule (slide 41): beta linear from 1e-4 to 0.02 over T = 1000 steps; abar is the running product of 1 - beta.
 near(B[1],1e-4,1e-15,'beta_1');near(B[T],.02,1e-15,'beta_T');for(let t=2;t<=T;t++)near(B[t]-B[t-1],(.02-1e-4)/999,1e-12,'linear');
 {let p=1;for(let t=1;t<=T;t++){p*=1-B[t];near(A[t],p,1e-15,'abar')}}
 // One-shot formula (slides 17-19): step-by-step simulation from a fixed x0 matches mean sqrt(abar) x0 and std sqrt(1 - abar).
 for(const t of[2,10,200,1000]){const v=app.ddNoise1d(42,t),m=v.length;let s=0,q=0;for(const x of v){s+=x;q+=x*x}const mu=s/m,sd=Math.sqrt(q/m-mu*mu),tsd=Math.sqrt(1-A[t]);
  near(mu,0,4*tsd/Math.sqrt(m),'noise mean t='+t);near(sd,tsd,4*tsd/Math.sqrt(2*m),'noise std t='+t)}
 // Slide 20: the wrong merge of two steps gives sqrt(alpha_2 (1 - alpha_1)) + sqrt(1 - alpha_2); the right variance is 1 - alpha_1 alpha_2.
 {const a1=1-B[1],a2=1-B[2];near(app.ddWrongStd(2),Math.sqrt(a2*(1-a1))+Math.sqrt(1-a2),1e-12,'wrong merge');near(1-A[2],1-a1*a2,1e-12,'right merge')}
 // Forward chain: starts at the data, ends with per-coordinate mean near 0 and variance near 1.
 {const F=app.ddForward(42),n=F.n,D=F.D;D.forEach((d,i)=>{near(F.X[2*i],d.x[0],1e-6,'x0');near(F.X[2*i+1],d.x[1],1e-6,'x0')});let s=0,q=0;for(let j=0;j<2*n;j++){const x=F.X[T*n*2+j];s+=x;q+=x*x}near(s/(2*n),0,.15,'x_T mean');near(q/(2*n),1,.15,'x_T var')}
 // Posterior (slides 21-24): matches the product of q(x_t | x_{t-1}) and q(x_{t-1} | x_0) computed directly; the noise form (slide 29) agrees.
 for(const t of[2,5,50,200,999])for(const [x0,e] of[[.5,1],[-.3,-1.7],[.9,.2]]){const a=1-B[t],xt=Math.sqrt(A[t])*x0+Math.sqrt(1-A[t])*e,P=app.ddPost(t,xt,x0),prec=a/B[t]+1/(1-A[t-1]),mu=(Math.sqrt(a)*xt/B[t]+Math.sqrt(A[t-1])*x0/(1-A[t-1]))/prec;
  near(P.v,1/prec,1e-12*P.v+1e-18,'beta tilde');near(P.mu,mu,1e-9,'mu tilde');near(P.mu,(xt-B[t]/Math.sqrt(1-A[t])*e)/Math.sqrt(a),1e-9,'mu tilde in eps')}
 {const P=app.ddPost(1,.51,.5);assert(P.v===0,'t = 1 variance');near(P.mu,.5,1e-12,'t = 1 mean')}
 // Ideal network: E[x0 | x_t] agrees with importance sampling from the mixture.
 {const r=(()=>{let x=7;return()=>(x=(x*48271)%2147483647)/2147483647})(),nrm=()=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
  for(const [x,t] of[[[.6,-.2],200],[[-1,.8],100]]){const sa=Math.sqrt(A[t]),v=1-A[t];let W=0,m0=0,m1=0;for(let i=0;i<200000;i++){const k=Math.floor(r()*40),mu=app.DD_MU[k],z=[mu[0]+.05*nrm(),mu[1]+.05*nrm()],w=Math.exp(-((x[0]-sa*z[0])**2+(x[1]-sa*z[1])**2)/(2*v));W+=w;m0+=w*z[0];m1+=w*z[1]}
   const m=app.ddPostMean(x,t);near(m[0],m0/W,.01,'posterior mean x');near(m[1],m1/W,.01,'posterior mean y')}}
 // Training view: the ideal loss falls with t and is 0 at t = T; lesson numbers.
 {const rows=[1,10,200,1000].map(t=>app.ddTrain(42,t)),e0=rows[0].P.reduce((s,q)=>s+q.e[0]**2+q.e[1]**2,0)/rows[0].P.length;for(let i=1;i<4;i++)assert(rows[i].loss<rows[i-1].loss,'loss falls');
  assert.strictEqual(rows.map(R=>f(R.loss,3)+'/'+f(R.err,3)).join()+','+f(e0,3),'1.886/0.012,1.481/0.047,0.582/0.503,0.000/0.596,1.942')}
 // Reverse sampling (slides 32, 42) with the ideal network: lesson numbers for lambda = 1, 0, 0.5, 1.5.
 {const row=lam=>{const S=app.ddSample(42,lam),c=new Set();for(let i=0;i<S.n;i++)c.add(app.ddNearest([S.X[2*i],S.X[2*i+1]]).k);return f(app.ddSpread(S.X,S.n,0),3)+'/'+c.size};
  assert.strictEqual([1,0,.5,1.5].map(row).join(),'0.059/40,0.035/2,0.040/38,0.078/40');
  const D=app.ddData(42),X=new Float32Array(D.length*2);D.forEach((d,i)=>{X[2*i]=d.x[0];X[2*i+1]=d.x[1]});assert.strictEqual(f(app.ddSpread(X,D.length,0),3),'0.062')}
 // Other lesson numbers: schedule, the one-shot example, the wrong merge and the posterior example.
 assert.strictEqual([f(B[200],4),f(A[200],3),f(Math.sqrt(A[200]),2),f(Math.sqrt(1-A[200]),2),f(Math.sqrt(A[T]),4),f(A[T],5)].join(),'0.0041,0.659,0.81,0.58,0.0064,0.00004');
 {const v=app.ddNoise1d(42,200);let s=0,q=0;for(const x of v){s+=x;q+=x*x}const mu=s/v.length;assert.strictEqual([f(Math.sqrt(A[200])*.5,3),f(Math.sqrt(1-A[200]),3),f(Math.sqrt(A[200])*.5+mu,3),f(Math.sqrt(q/v.length-mu*mu),3),f(app.ddWrongStd(200),2)].join(),'0.406,0.584,0.398,0.577,7.72')}
 assert.strictEqual([(1-A[2]).toExponential(2),(app.ddWrongStd(2)**2).toExponential(2)].join(),'2.20e-4,4.39e-4');
 {const xt=Math.sqrt(A[5])*.5+Math.sqrt(1-A[5]),P=app.ddPost(5,xt,.5),P2=app.ddPost(200,Math.sqrt(A[200])*.5+Math.sqrt(1-A[200]),.5);
  assert.strictEqual([f(xt,3),f(Math.sqrt(1-A[4]),3),f(Math.sqrt(B[5]/(1-B[5])),3),f(P.ct,3),f(P.c0,3),f(P.mu,3),f(Math.sqrt(P.v),3),f(P.v/B[5],2),f(P2.c0,3),f(P2.v/B[200],2)].join(),'0.526,0.023,0.013,0.743,0.257,0.520,0.012,0.74,0.010,0.99')}
 assert.strictEqual(app.quizBank.ddpm.map(q=>q.correct).join(),'2,1,0,3,1');
}
// ---- Bayesian linear regression module (notes 3-020 to 3-049).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d),L=app.blrData(42,'line',25);
 // Notes 3-021 (pages 161-164): the two points of figure 3.7 with alpha = 2, beta = 25.
 {let P=app.blrPost(L.slice(0,1),'line',2,25);assert.strictEqual(P.A.flat().map(v=>+v.toFixed(10)).join(),'27,22.5,22.5,22.25');
  assert.strictEqual(P.S.flat().map(v=>f(v,4)).join()+'/'+P.m.map(v=>f(v,3)).join(),'0.2354,-0.2381,-0.2381,0.2857/0.053,0.048');
  P=app.blrPost(L.slice(0,2),'line',2,25);assert.strictEqual(P.A.flat().map(v=>+v.toFixed(10)).join(),'52,5,5,34.5');
  assert.strictEqual(P.S.flat().map(v=>f(v,4)).join()+'/'+P.m.map(v=>f(v,3)).join(),'0.0195,-0.0028,-0.0028,0.0294/-0.387,0.527')}
 // Sequential updating (prior = previous posterior) gives the batch posterior.
 {let m=[0,0],Sinv=[[2,0],[0,2]];for(const d of L.slice(0,10)){const phi=[1,d.x],S0=Sinv.map(r=>r.slice()),b0=[S0[0][0]*m[0]+S0[0][1]*m[1],S0[1][0]*m[0]+S0[1][1]*m[1]];Sinv=S0.map((r,i)=>r.map((v,j)=>v+25*phi[i]*phi[j]));const det=Sinv[0][0]*Sinv[1][1]-Sinv[0][1]**2,S=[[Sinv[1][1]/det,-Sinv[0][1]/det],[-Sinv[0][1]/det,Sinv[0][0]/det]],b=[b0[0]+25*d.t,b0[1]+25*d.t*d.x];m=[S[0][0]*b[0]+S[0][1]*b[1],S[1][0]*b[0]+S[1][1]*b[1]]}
  const P=app.blrPost(L.slice(0,10),'line',2,25);near(m[0],P.m[0],1e-12,'sequential w0');near(m[1],P.m[1],1e-12,'sequential w1')}
 // Jacobi eigenvalues: trace and determinant of a 3 x 3 matrix, and a known 2 x 2 case.
 {assert.strictEqual(app.blrEig([[2,1],[1,2]]).map(v=>+v.toFixed(12)).join(),'1,3');const A=[[4,1,.5],[1,3,.2],[.5,.2,1]],e=app.blrEig(A);near(e[0]+e[1]+e[2],8,1e-12,'trace');
  const det=4*(3*1-.04)-1*(1-.1)+.5*(.2-1.5);near(e[0]*e[1]*e[2],det,1e-12,'det')}
 // Log evidence (3.86) equals the Gaussian marginal t ~ N(0, I / beta + Phi Phi^T / alpha) computed directly.
 {const direct=(D,kind,a,b)=>{const F=D.map(d=>app.blrPhi(d.x,kind)),N=D.length,C=F.map((u,i)=>F.map((v,j)=>u.reduce((s,x,k)=>s+x*v[k],0)/a+(i===j?1/b:0)));
   const Lc=[];for(let i=0;i<N;i++){Lc.push(new Array(N).fill(0));for(let j=0;j<=i;j++){let s=C[i][j];for(let k=0;k<j;k++)s-=Lc[i][k]*Lc[j][k];Lc[i][j]=i===j?Math.sqrt(s):s/Lc[j][j]}}
   const y=[];for(let i=0;i<N;i++){let s=D[i].t;for(let k=0;k<i;k++)s-=Lc[i][k]*y[k];y.push(s/Lc[i][i])}return -N/2*Math.log(2*Math.PI)-Lc.reduce((s,r,i)=>s+Math.log(r[i]),0)-y.reduce((s,v)=>s+v*v,0)/2};
  const G=app.blrData(42,'grid',10),S=app.blrData(42,'sin',25);for(const M of[0,3,9])near(app.blrEvidence(G,M,5e-3,11.1).lnEv,direct(G,M,5e-3,11.1),1e-8,'evidence M='+M);
  for(const a of[.01,1,50])near(app.blrEvidence(S,'gauss',a,25).lnEv,direct(S,'gauss',a,25),1e-8,'evidence gauss');near(app.blrEvidence(L.slice(0,5),'line',2,25).lnEv,direct(L.slice(0,5),'line',2,25),1e-10,'evidence line')}
 // Predictive variance never grows as points are added (notes 3-024); far from the Gaussian centres it is the noise 1/beta.
 {const S=app.blrData(42,'sin',25);for(const x of[-.2,.1,.5,.93,1.2]){let prev=Infinity;for(let n=0;n<=25;n++){const v=app.blrPredict(app.blrPost(S.slice(0,n),'gauss',2,25),x).v;assert(v<=prev+1e-15,'variance grows at '+x);assert(v>=.04,'below noise');prev=v}}
  near(app.blrPredict(app.blrPost(S,'gauss',2,25),2).v,.04,1e-12,'far variance')}
 // Equivalent kernel: sum_n k(x, x_n) t_n is the predictive mean; with the bias term the weights sum to 1 as alpha -> 0 (notes 3-030).
 {const S=app.blrData(42,'sin',25);for(const [a,tol] of[[2,null],[1e-9,1e-5]]){const P=app.blrPost(S,'gaussb',a,25);for(const x of[0,.37,.5,1]){const k=S.map(d=>app.blrKernel(P,x,d.x));near(k.reduce((s,v,i)=>s+v*S[i].t,0),app.blrPredict(P,x).mean,1e-10,'kernel mean');if(tol)near(k.reduce((s,v)=>s+v,0),1,tol,'kernel sum')}}}
 // Alpha re-estimation converges to the stationary point of the evidence.
 {const C=app.blrAlphaCurve(42,25,25),S=C.D,e=la=>app.blrEvidence(S,'gauss',Math.exp(la),25).lnEv,l=Math.log(C.alpha);near((e(l+1e-4)-e(l-1e-4))/2e-4,0,1e-5,'evidence stationary');assert(e(l)>e(l+.3)&&e(l)>e(l-.3),'evidence maximum')
  const R=app.blrEvidence(S,'gauss',C.alpha,25);near(C.alpha*R.mm,R.gamma,1e-8,'gamma = 2 alpha E_W');
  assert.strictEqual([f(l,2),C.path.length-1,f(R.gamma,2),f(app.blrRms(R.P,C.T),3)].join(),'1.06,17,6.97,0.247');
  const bt=C.rows.reduce((u,v)=>v.rms<u.rms?v:u),be=C.rows.reduce((u,v)=>v.lnEv>u.lnEv?v:u),row=la=>C.rows.find(q=>Math.abs(q.la-la)<1e-9);
  assert.strictEqual([f(bt.la,1),f(bt.rms,3),f(be.la,1),f(row(-6).rms,3),f(row(6).rms,3)].join(),'2.9,0.232,1.1,0.290,0.475')}
 // Lesson numbers.
 {const row=n=>{const P=app.blrPost(L.slice(0,n),'line',2,25),s0=Math.sqrt(P.S[0][0]),s1=Math.sqrt(P.S[1][1]);return[f(s0,3),f(s1,3),f(P.S[0][1]/(s0*s1),2)].join('/')};assert.strictEqual(row(1)+','+row(2),'0.485/0.535/-0.92,0.140/0.171/-0.12');
  const S=app.blrData(42,'sin',25),sd=(n,x)=>f(Math.sqrt(app.blrPredict(app.blrPost(S.slice(0,n),'gauss',2,25),x).v),3);
  assert.strictEqual([0,4,25].map(n=>sd(n,.5)).join()+'/'+[0,4,25].map(n=>sd(n,1.25)).join(),'0.867,0.348,0.229/0.202,0.202,0.201');
  const kr=n=>{const D=S.slice(0,n),P=app.blrPost(D,'gaussb',2,25),k=D.map(d=>app.blrKernel(P,.5,d.x));return[f(k.reduce((a,b)=>a+b,0),3),f(Math.min(...k),3),f(app.blrPredict(P,.5).mean,3)].join('/')};
  assert.strictEqual(kr(25)+','+kr(4).split('/')[0],'0.998/-0.065/-0.246,0.978');
  const G=app.blrData(42,'grid',10),ev=Array.from({length:10},(_,M)=>app.blrEvidence(G,M,5e-3,11.1));
  assert.strictEqual(ev.map(R=>f(R.lnEv,2)).join(),'-21.88,-18.82,-21.22,-17.35,-17.89,-18.61,-19.13,-19.56,-19.98,-20.38');
  assert.strictEqual([0,3,9].map(M=>f(ev[M].fit,2)+'/'+f(ev[M].pen,2)).join(),'-16.87/-5.00,-3.32/-14.04,-3.13/-17.26');
  for(let M=1;M<10;M++)assert(ev[M].pen<ev[M-1].pen,'Occam term falls');
  // Page experiment: which order wins over 500 datasets.
  const cnt=new Array(10).fill(0);for(let s=1;s<=500;s++){const D=app.blrData(s,'grid',10);let b=0,bv=-Infinity;for(let M=0;M<10;M++){const v=app.blrEvidence(D,M,5e-3,11.1).lnEv;if(v>bv){bv=v;b=M}}cnt[b]++}
  assert.strictEqual(cnt.join(' '),'0 6 0 80 356 34 0 0 0 24')}
 assert.strictEqual(app.quizBank.blr.map(q=>q.correct).join(),'1,2,3,0,1');
}
// ---- Information theory module (notes 1-055 to 1-070).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d),L2=Math.LN2,len=(p,c)=>p.reduce((s,v,i)=>s+v*c[i].length,0);
 // Book example of section 1.6: 2 bits of entropy, and the Huffman code gives the book's code words with average length 2.
 {const c=app.infoHuffman(app.INFO_Q);assert.strictEqual(c.join(),'0,10,110,1110,111100,111101,111110,111111');near(app.infoH(app.INFO_Q)/L2,2,1e-12,'2 bits');near(len(app.INFO_Q,c),2,1e-12,'length 2');
  const u=new Array(8).fill(1/8);near(app.infoH(u)/L2,3,1e-12,'3 bits');assert(app.infoHuffman(u).every(w=>w.length===3),'uniform code')}
 // Huffman codes: prefix-free, Kraft sum 1, and H <= average length < H + 1 for flattened distributions.
 for(let lt=-1.5;lt<=3;lt+=.1){const p=app.infoFlat(app.INFO_Q,Math.exp(lt)),c=app.infoHuffman(p),H=app.infoH(p)/L2,Lc=len(p,c);near(p.reduce((a,b)=>a+b,0),1,1e-12,'normalised');
  assert(H<=Lc+1e-12&&Lc<H+1,'coding bound');near(c.reduce((s,w)=>s+2**-w.length,0),1,1e-12,'Kraft');for(let i=0;i<8;i++)for(let j=0;j<8;j++)if(i!==j)assert(!c[j].startsWith(c[i]),'prefix-free')}
 // Maximum entropy: random distributions on 30 bins never exceed ln 30; the uniform one reaches it; flattening raises the entropy.
 {let x=11;const r=()=>(x=(x*48271)%2147483647)/2147483647;for(let k=0;k<200;k++){const w=Array.from({length:30},()=>r()**3),s=w.reduce((a,b)=>a+b,0);assert(app.infoH(w.map(v=>v/s))<=Math.log(30)+1e-12,'max entropy')}
  near(app.infoH(new Array(30).fill(1/30)),Math.log(30),1e-12,'uniform');let prev=-1;for(let lt=-1.5;lt<=3;lt+=.25){const H=app.infoH(app.infoFlat(app.INFO_B30,Math.exp(lt)));assert(H>prev,'flattening');prev=H}}
 // Multiplicity (note 1-060): 7 objects in boxes of 2, 3, 2 give W = 7!/(2!3!2!) = 210; (1/N) ln W approaches H as N grows.
 near(app.infoMult([2/7,3/7,2/7],7),Math.log(210)/7,1e-12,'W = 210');
 {const p=app.infoFlat(app.INFO_B30,1),H=app.infoH(p),d=[30,100,1000,10000,100000].map(N=>H-app.infoMult(p,N));for(let i=1;i<d.length;i++)assert(d[i]<d[i-1]&&d[i]>0,'multiplicity converges');assert(d[4]<1e-3,'close at 1e5')}
 // Differential entropy: numeric integral of -p ln p for the Gaussian; binned entropy tends to h - ln Delta and stays non-negative.
 for(const s of[.1,.5,1,2.5]){let h=0;const n=20000,a=-12*s,dx=24*s/n;for(let i=0;i<n;i++){const x=a+(i+.5)*dx,p=Math.exp(-x*x/(2*s*s))/(Math.sqrt(2*Math.PI)*s);if(p>0)h-=p*Math.log(p)*dx}near(h,app.infoGaussH(s),1e-9,'gauss entropy');
  assert(app.infoGaussH(s)>app.infoLapH(s)&&app.infoLapH(s)>app.infoUnifH(s),'gauss largest');for(const dl of[1,.5,.2]){const B=app.infoBinned(s,dl*s);near(B.tot,1,1e-6,'bins sum');assert(B.H>=0,'binned non-negative')}near(app.infoBinned(s,.02*s).H,app.infoGaussH(s)-Math.log(.02*s),2e-4,'binned limit')}
 near(1/Math.sqrt(2*Math.PI*Math.E),.242,5e-4,'zero entropy sigma');assert(app.infoGaussH(.24)<0&&app.infoGaussH(.245)>0,'sign change');
 // KL divergence: non-negative; the moment-matched q minimises KL(p||q); the golden-section result for KL(q||p) agrees with a grid search.
 {for(const [mu,s] of[[0,1],[1,.5],[-2,.6],[3,2]]){const K=app.infoKL(mu,s);assert(K.pq>0&&K.qp>0,'KL positive')}
  const B=app.infoBestQ();for(const [dm,ds] of[[.1,0],[-.1,0],[0,.05],[0,-.05]])assert(app.infoKL(B.pq.mu+dm,B.pq.s+ds).pq>B.pq.v,'moment matching');
  let g={v:Infinity};for(let i=30;i<=50;i++)for(let j=50;j<=70;j++){const v=app.infoKL(i*.05,j*.01).qp;if(v<g.v)g={v,mu:i*.05,s:j*.01}}near(B.qp.mu,g.mu,.05,'qp mu');near(B.qp.s,g.s,.01,'qp s');assert(B.qp.v<=g.v+1e-9,'qp minimum');near(B.qp.v,Math.LN2,.002,'about ln 2')}
 // Binary channel: H[x,y] = H[x] + H[y|x]; I equals KL(p(x,y) || p(x)p(y)); limits at eps = 0 and 0.5.
 for(const a of[.2,.5,.9])for(const e of[0,.1,.3,.5]){const C=app.infoChannel(a,e),px=[1-a,a],py=[C.J[0][0]+C.J[1][0],C.J[0][1]+C.J[1][1]];let kl=0;for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(C.J[i][j]>0)kl+=C.J[i][j]*Math.log2(C.J[i][j]/(px[i]*py[j]));
  near(C.I,kl,1e-12,'I = KL');assert(C.I>=-1e-12,'I non-negative');near(C.Hxy,C.Hx+C.HyGx,1e-12,'chain rule');if(e===0)near(C.I,C.Hx,1e-12,'noiseless');if(e===.5)near(C.I,0,1e-12,'independent')}
 // Lesson numbers.
 {const row=lt=>{const p=app.infoFlat(app.INFO_Q,Math.exp(lt));return f(app.infoH(p)/L2,3)+'/'+f(len(p,app.infoHuffman(p)),3)};assert.strictEqual([1,-1].map(row).join(),'2.818/2.834,0.722/1.178');near(1/L2,1.44,.005,'nat in bits');
  const b=lt=>app.infoFlat(app.INFO_B30,Math.exp(lt));assert.strictEqual([f(app.infoH(b(0)),3),f(app.infoMult(b(0),1000),3),f(app.infoMult(b(0),10000),3),f(app.infoH(b(3)),3),f(Math.log(30),2)].join(),'2.112,2.080,2.107,3.332,3.40');
  assert.strictEqual([f(app.infoGaussH(1),3),f(app.infoLapH(1),3),f(app.infoUnifH(1),3),f(app.infoBinned(1,.5).H,3),f(app.infoGaussH(1)-Math.log(.5),3),f(app.infoBinned(1,.1).H,3),f(app.infoGaussH(1)-Math.log(.1),3),f(app.infoGaussH(.1),3)].join(),'1.419,1.347,1.242,2.122,2.112,3.722,3.722,-0.884');
  const K=app.infoKL(0,1),B=app.infoBestQ();assert.strictEqual([f(K.pq,3),f(K.qp,3),f(B.pq.s,2),f(B.pq.v,3),f(B.qp.mu,2),f(B.qp.s,2),f(B.qp.v,3)].join(),'1.499,2.136,2.09,0.555,2.00,0.60,0.692');
  const C=app.infoChannel(.5,.1);assert.strictEqual([C.Hx,C.HxGy,C.I,C.Hxy].map(v=>f(v,3)).join(),'1.000,0.469,0.531,1.469')}
 assert.strictEqual(app.quizBank.info.map(q=>q.correct).join(),'2,1,3,0,1');
}
// ---- Beta, Dirichlet and exponential family module (notes 2-002 to 2-013, 2-051 to 2-057).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d);
 // ln Gamma: factorials, Gamma(1/2) = sqrt(pi), and the recurrence Gamma(x + 1) = x Gamma(x).
 for(let n=1;n<=20;n++){let lf=0;for(let k=2;k<n;k++)lf+=Math.log(k);near(app.betaLnGamma(n),lf,1e-11,'Gamma('+n+')')}
 near(app.betaLnGamma(.5),Math.log(Math.sqrt(Math.PI)),1e-13,'Gamma(1/2)');for(const x of[.1,.37,1.7,4.2,12.5])near(app.betaLnGamma(x+1)-app.betaLnGamma(x),Math.log(x),1e-12,'recurrence');
 // Beta density integrates to 1 and has mean a / (a + b) and variance ab / ((a + b)^2 (a + b + 1)) (2.15-2.16).
 for(const [a,b] of[[2,2],[3,2],[.5,.5],[7,1.5]]){const n=200000;let s=0,s1=0,s2=0;for(let i=0;i<n;i++){const m=(i+.5)/n,p=app.betaPdf(m,a,b)/n;s+=p;s1+=p*m;s2+=p*m*m}const tol=a<1?3e-3:1e-6;near(s,1,tol,'Beta normalised');near(s1,a/(a+b),tol,'Beta mean');near(s2-s1*s1,a*b/((a+b)**2*(a+b+1)),tol,'Beta variance')}
 // Conjugate update: posterior = prior x likelihood normalised; sequential updating equals the batch result.
 {const x=app.betaTosses(42,30),P=app.betaPost(2,2,x),n=4000;let Z=0;const dens=[];for(let i=0;i<n;i++){const m=(i+.5)/n,v=app.betaPdf(m,2,2)*m**P.m*(1-m)**P.l;dens.push(v);Z+=v/n}
  for(const i of[400,1600,2800,3600])near(dens[i]/Z,app.betaPdf((i+.5)/n,P.A,P.B),1e-6,'posterior shape');let A=2,B=2;x.forEach(v=>{A+=v;B+=1-v});assert(A===P.A&&B===P.B,'sequential')}
 // Variance decomposition (2.24) and E_D[E[theta | D]] = E[theta], by exact sums; the beta-binomial probabilities sum to 1.
 for(const [a,b,N] of[[2,2,10],[1,9,1],[1,9,10],[.5,.5,5],[3.5,1,40]]){const D=app.betaDecomp(a,b,N);near(D.rows.reduce((s,q)=>s+q.P,0),1,1e-12,'P(m) sums to 1');near(D.prior,D.Ev+D.Vm,1e-14,'decomposition');near(D.Em,a/(a+b),1e-13,'mean preserved')}
 // Dirichlet: density 2 everywhere for alpha = (1, 1, 1); integrates to 1 on the simplex; posterior mean (alpha + m) / (alpha_0 + N).
 {near(Math.exp(app.dirLnPdf([.2,.3,.5],[1,1,1])),2,1e-12,'Dir(1,1,1) = 2');for(const al of[[2,3,4],[1.5,1.5,1.5],[10,10,10]]){const K=600;let s=0,s1=0;for(let i=0;i<K;i++)for(let j=0;j<K-i;j++)for(const o of j<K-i-1?[1/3,2/3]:[1/3]){const u=(i+o)/K,v=(j+o)/K,w=1-u-v,p=Math.exp(app.dirLnPdf([u,v,w],al))/(2*K*K);s+=p;s1+=p*u}
   near(s,1,3e-3,'Dir normalised');near(s1/s,al[0]/(al[0]+al[1]+al[2]),3e-3,'Dir mean')}}
 // Bernoulli in exponential-family form: mu^x (1 - mu)^(1 - x) = g(eta) exp(eta x); -d ln g / d eta = mu and the second derivative is mu (1 - mu).
 for(const mu of[.02,.3,.5,.7,.98]){const eta=Math.log(mu/(1-mu));near(app.betaSig(eta),mu,1e-14,'sigmoid');for(const x of[0,1])near(app.betaSig(-eta)*Math.exp(eta*x),mu**x*(1-mu)**(1-x),1e-14,'exp family form');
  const d=1e-4,A=app.betaSoftplus;near((A(eta+d)-A(eta-d))/(2*d),mu,1e-8,'first derivative');near((A(eta+d)-2*A(eta)+A(eta-d))/(d*d),mu*(1-mu),1e-6,'second derivative')}
 // Change of variables to the log-odds: the induced density integrates to 1; Haldane's Beta(0, 0) is flat in theta.
 for(const [a,b] of[[1,1],[2,2],[.5,.5],[3,1]]){let s=0;const n=40000;for(let i=0;i<n;i++){const t=-40+80*(i+.5)/n;s+=app.betaLogitDens(t,a,b)*80/n}near(s,1,1e-6,'logit density')}
 for(const t of[-5,-1,0,2,7])near(app.betaLogitDens(t,0,0),1,1e-15,'Haldane flat');
 // Lesson numbers.
 {const x=app.betaTosses(42,30),row=n=>{const P=app.betaPost(2,2,x.slice(0,n));return P.m+'/'+P.l+'/'+f(P.mean,3)+'/'+f(Math.sqrt(P.v),3)};assert.strictEqual([10,30].map(row).join(),'5/5/0.500/0.129,19/11/0.618/0.082');near(19/30,.633,5e-4,'ML at 30');
  const P1=app.betaPost(2,2,[1]);assert(P1.A===3&&P1.B===2&&P1.mean===.6,'figure 2.3');
  const D1=app.betaDecomp(1,9,1),D2=app.betaDecomp(2,2,10);assert.strictEqual([f(D1.prior,5),f(D1.rows[1].v,4),f(D1.rows[1].P,1),f(D1.Ev,5),f(D1.Vm,5),f(D2.prior,5),f(D2.Ev,5),f(D2.Vm,5)].join(),'0.00818,0.0124,0.1,0.00744,0.00074,0.05000,0.01429,0.03571');assert(D2.rows.every(q=>q.v<D2.prior),'all smaller');
  const pm=n=>{const c=app.dirCounts(42,n),a0=n+3;return c.join(',')+'/'+c.map(v=>f((v+1)/a0,3)).join(',')};assert.strictEqual(pm(20)+';'+pm(100),'13,4,3/0.609,0.217,0.174;44,35,21/0.437,0.350,0.214');
  assert.strictEqual([f(Math.log(.7/.3),3),f(.7*.3,2),f(app.betaSig(2)-app.betaSig(-2),3)].join(),'0.847,0.21,0.762');
  let s=0;const k=40000;for(let i=0;i<k;i++){const t=-2+4*(i+.5)/k;s+=app.betaLogitDens(t,2,2)*4/k}assert.strictEqual(f(s,3),'0.922')}
 assert.strictEqual(app.quizBank.beta.map(q=>q.correct).join(),'1,1,3,0,2');
}
// ---- Nonparametric density module (notes 2-060 to 2-068).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d),integ=(fn,a,b,n)=>{let s=0;const dx=(b-a)/n;for(let i=0;i<n;i++)s+=fn(a+(i+.5)*dx)*dx;return s};
 // The true density integrates to 1 and its CDF matches the integral.
 near(integ(app.kdeTrue,-1,2,30000),1,1e-9,'true density');near(integ(app.kdeTrue,-1,.42,30000),app.kdeTrueCdf(.42),1e-6,'true CDF');
 const D=app.kdeData(42,50);assert.strictEqual(app.kdeData(42,10).join(),D.slice(0,10).join(),'data prefix');
 // Histogram (2.241): bin areas sum to 1 for any width and offset; the step function integrates to 1.
 for(const [dl,off] of[[.005,0],[.04,.5],[.0794,.3],[.25,0]]){const B=app.kdeHist(D,dl,off);near(B.reduce((s,b)=>s+b.p*(b.b-b.a),0),1,1e-12,'hist areas');near(integ(x=>app.kdeHistAt(B,x),-1,2,300000),1,2e-3,'hist integral');assert(B.every(b=>Math.abs(b.b-b.a-dl)<1e-12&&Math.abs((b.a-off*dl)/dl-Math.round((b.a-off*dl)/dl))<1e-6),'bin edges')}
 // Parzen box (2.249) and Gaussian kernel (2.250) estimates integrate to 1; the box value counts points within h / 2.
 for(const h of[.01,.07,.2]){near(integ(x=>app.kdeBox(D,h,x),-1,2,300000),1,2e-3,'box integral');near(integ(x=>app.kdeGauss(D,h,x),-2,3,100000),1,1e-9,'gauss integral')}
 near(app.kdeBox(D,.1,.3),D.filter(v=>Math.abs(v-.3)<=.05).length/(50*.1),1e-12,'box count');
 // Leave-one-out likelihood equals the explicit refit without each point.
 {const S=D.slice(0,12),h=.06;let s=0;S.forEach((v,i)=>{s+=Math.log(app.kdeGauss(S.filter((_,j)=>j!==i),h,v))});near(app.kdeLoo(S,h),s/12,1e-12,'LOO')}
 // Counting in R (2.242-2.246): K ~ Bin(N, P); E[K/(NV)] = P / V and sd = sqrt(P(1 - P) / N) / V by exact sums.
 for(const [x0,V,N] of[[.3,.01,50],[.5,.04,50],[.7,.2,1000]]){const R=app.kdeRegion(x0,V,N);near(R.pk.reduce((s,p)=>s+p,0),1,1e-10,'binomial sums');const m=R.pk.reduce((s,p,k)=>s+p*k/(N*V),0),v=R.pk.reduce((s,p,k)=>s+p*(k/(N*V)-m)**2,0);near(m,R.mean,1e-9,'mean');near(Math.sqrt(v),R.sd,1e-9,'sd');near(R.P,integ(app.kdeTrue,x0-V/2,x0+V/2,4000),1e-6,'P')}
 // K nearest neighbours: the window of half-width r_K holds exactly K points; the classifier agrees with a full sort.
 for(const [K,x] of[[1,.31],[5,.5],[20,.9]]){const p=app.kdeKnn(D,K,x),r=K/(50*2*p);assert.strictEqual(D.filter(v=>Math.abs(v-x)<=r+1e-12).length,K,'K inside')}
 {const Tr=app.knnData(42,200),Q=app.knnData(42,60,9001);for(const K of[1,4,7,25])for(const q of Q){const s=Tr.map(t=>({d:(t.x[0]-q.x[0])**2+(t.x[1]-q.x[1])**2,c:t.c})).sort((a,b)=>a.d-b.d).slice(0,K),v=s.reduce((a,b)=>a+b.c,0),c=2*v===K?s[0].c:2*v>K?1:0;assert.strictEqual(app.knnClass(Tr,K,q.x),c,'knn vote')}}
 // Bayes error for two equal-covariance Gaussians with equal priors: Phi(-d / 2).
 near(app.knnBayes(),1-app.normCdf(Math.hypot(1,.4)/.6/2),1e-12,'Bayes error');
 // Lesson numbers.
 {const L=lw=>10**lw,H=(lw,o)=>{const B=app.kdeHist(D,L(lw),o);return B.length+'/'+f(app.kdeIse(x=>app.kdeHistAt(B,x)),2)};assert.strictEqual([H(-2.3,0),H(-1.4,0),H(-1.4,.5),H(-1.1,0),H(-.6,0),H(-.6,.5)].join(),'40/4.24,15/0.50,16/0.65,9/0.31,5/0.52,4/0.40');
  assert.strictEqual(f(Math.max(...app.kdeHist(D,L(-2.3),0).map(b=>b.p)),0),'12');
  const R=(lw,N,x0=.3)=>{const r=app.kdeRegion(x0,L(lw),N);return f(r.mean,3)+'/'+f(r.sd,3)};assert.strictEqual([R(-2,50),R(-.7,50),R(-1.4,50),R(-1.4,1000),R(-1.4,50,.5)].join(),'2.279/2.110,1.700/0.336,2.250/1.014,2.250/0.227,0.373/0.429');
  assert.strictEqual([f(app.kdeRegion(.3,.01,50).P,4),f(app.kdeTrue(.3),2),f(app.kdeTrue(.5),3)].join(),'0.0228,2.28,0.362');
  const G=lw=>f(app.kdeIse(x=>app.kdeGauss(D,L(lw),x)),3),Bx=lw=>f(app.kdeIse(x=>app.kdeBox(D,L(lw),x)),3);assert.strictEqual([G(-2.3),G(-1.4),G(-1.15),G(-.7),Bx(-1.4),Bx(-.7),f(app.kdeGauss(D,L(-1.4),.3),3)].join(),'1.071,0.156,0.168,0.521,0.524,0.152,2.230');
  const best=n=>{const S=app.kdeData(42,n);let bi={v:1e9},bl={v:-1e9};for(let i=0;i<=44;i++){const h=10**(-2.5+i*.05),e=app.kdeIse(x=>app.kdeGauss(S,h,x)),l=app.kdeLoo(S,h);if(e<bi.v)bi={v:e,h};if(l>bl.v)bl={v:l,h,e}}return f(bi.h,3)+'/'+f(bi.v,3)+'/'+f(bl.h,3)+'/'+f(bl.e,3)};
  assert.strictEqual([best(50),best(200),best(1000)].join(),'0.050/0.140/0.063/0.151,0.040/0.049/0.035/0.051,0.022/0.016/0.025/0.016');
  const xs=Array.from({length:481},(_,i)=>-.1+1.2*i/480),KI=K=>{const k=xs.map(x=>app.kdeKnn(D,K,x));let s=0;for(let i=0;i<480;i++)s+=Math.min(1e6,(k[i]+k[i+1])/2)*1.2/480;return f(s,K===1?1:2)};assert.strictEqual([KI(1),KI(5),KI(20)].join(),'28.6,1.43,1.30');
  const Tr=app.knnData(42,200),Te=app.knnData(42,2000,8503),E=K=>f(Te.reduce((s,t)=>s+(app.knnClass(Tr,K,t.x)!==t.c?1:0),0)/2000,3);assert.strictEqual([E(1),E(5),E(15),E(50),f(app.knnBayes(),3)].join(),'0.289,0.222,0.203,0.193,0.185')}
 assert.strictEqual(app.quizBank.kde.map(q=>q.correct).join(),'1,1,1,2,1');
}
// ---- Linear discriminants, perceptron and Laplace module (notes 4-009 to 4-021, 4-046 to 4-047).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d);
 // Linear solve against a known system.
 {const x=app.lcSolve([[2,1,0],[1,3,1],[0,1,4]],[3,10.25,17]);near(x[0],0.5,1e-12,'solve');near(x[1],2,1e-12,'solve');near(x[2],3.75,1e-12,'solve')}
 // Least squares: the normal equations hold (gradient zero); with equal class sizes and +-1 targets the direction equals Fisher's (note 4-015).
 for(const out of[0,7,20]){const D=app.lcLsData(42,out),w=app.lcLeastSq(D),g=[0,0,0];D.forEach(p=>{const y=w[0]+w[1]*p.x[0]+w[2]*p.x[1],e=y-(p.c?1:-1);g[0]+=e;g[1]+=e*p.x[0];g[2]+=e*p.x[1]});g.forEach(v=>near(v,0,1e-9,'LS normal equations'))}
 {const D=app.lcLsData(42,0),w=app.lcLeastSq(D),F=app.lcFisher(D);near(w[1]/w[2],F.w[0]/F.w[1],1e-9,'LS equals Fisher')}
 // Logistic regression: the penalised gradient is zero at the answer.
 for(const out of[0,20]){const D=app.lcLsData(42,out),w=app.lcLogistic(D),g=[0,.01*w[1],.01*w[2]];D.forEach(p=>{const y=1/(1+Math.exp(-(w[0]+w[1]*p.x[0]+w[2]*p.x[1])));g[0]+=y-p.c;g[1]+=(y-p.c)*p.x[0];g[2]+=(y-p.c)*p.x[1]});g.forEach(v=>near(v,0,1e-9,'logistic gradient'))}
 // Fisher: the closed-form direction maximises J over a fine angle scan; J is scale-free.
 {const D=app.lcFiData(42),F=app.lcFisher(D),af=app.lcAng(F.w),Jf=app.lcJ(D,F,af).J;for(let th=-90;th<90;th+=.25)assert(app.lcJ(D,F,th).J<=Jf+1e-12,'Fisher maximum at '+th);
  const w=[3*Math.cos(.4),3*Math.sin(.4)],a=w[0]*F.dm[0]+w[1]*F.dm[1],s=w[0]*(F.S[0][0]*w[0]+F.S[0][1]*w[1])+w[1]*(F.S[1][0]*w[0]+F.S[1][1]*w[1]);near(a*a/s,app.lcJ(D,F,.4*180/Math.PI).J,1e-12,'J scale free')}
 // Perceptron: each update adds t_n phi_n for a misclassified point; on separable data it ends with no errors, within the Novikoff bound.
 {const D=app.lcPcData(42);assert(D.every(p=>Math.abs((p.x[1]-.6*p.x[0]-.3)/Math.hypot(.6,1))>=.25),'margin data');const P=app.lcPerceptron(D,[0,1,0],1000),N=app.lcNovikoff(D);assert(P.converged&&P.hist[P.hist.length-1].err===0,'converged');
  for(let i=1;i<P.hist.length;i++){const q=D[P.hist[i].n],t=q.c?1:-1,w=P.hist[i-1].w,ph=[1,q.x[0],q.x[1]];assert((w[0]+w[1]*q.x[0]+w[2]*q.x[1])*t<=0,'update on an error');P.hist[i].w.forEach((v,k)=>near(v,w[k]+t*ph[k],1e-12,'update rule'))}
  assert(P.hist.length-1<=N.bound,'Novikoff bound');assert(N.gamma>0,'separable');
  for(const w0 of[[0,0,0],[-1,1,1],[2,-1,.5]]){const Q=app.lcPerceptron(D,w0,1000);assert(Q.converged&&Q.hist.length-1<=N.bound,'bound for other starts')}}
 // XOR: no line separates the four clusters (raw perceptron never reaches zero errors in 2000 updates); with x1 x2 it converges.
 {const D=app.lcXorData(42),P=app.lcPerceptron(D,[0,0,0],2000);assert(!P.converged&&Math.min(...P.hist.map(h=>h.err))>0,'XOR not separable');assert(app.lcPerceptron(D,[0,0,0,0],2000,true).converged,'XOR with product')}
 // Laplace: the mode is a stationary point of ln f, A matches a numerical second derivative, k = 0 is exact.
 for(const k of[0,5,20,40]){const L=app.lcLaplace(k),d=1e-4,e=1e-6,F=z=>app.lcLnF(z,k);near((F(L.z0+e)-F(L.z0-e))/(2*e),0,1e-6,'stationary');near(-(F(L.z0+d)-2*F(L.z0)+F(L.z0-d))/(d*d),L.A,1e-3,'curvature');near(L.ZL,Math.exp(F(L.z0))*Math.sqrt(2*Math.PI/L.A),1e-12,'Z formula')}
 {const L=app.lcLaplace(0);near(L.ZL,L.Z,1e-9,'exact for k = 0');near(L.Z,Math.sqrt(2*Math.PI)/(1+Math.exp(-4)),1e-9,'Z for k = 0')}
 // Lesson numbers.
 {const row=out=>{const D=app.lcLsData(42,out),a=app.lcLeastSq(D),b=app.lcLogistic(D);return app.lcErrs(D,a)+'/'+app.lcErrs(D,b)+'/'+f(app.lcAng([a[1],a[2]]),1)+'/'+f(app.lcAng([b[1],b[2]]),1)};assert.strictEqual([0,5,20].map(row).join(),'1/1/-49.8/-52.2,5/1/-72.2/-52.2,10/1/-81.0/-52.2');
  const D=app.lcFiData(42),F=app.lcFisher(D),af=app.lcAng(F.w),J=th=>{const q=app.lcJ(D,F,th);return f(q.J,3)+'/'+q.err};assert.strictEqual([f(app.lcAng(F.dm),1),f(af,1),J(-12),J(af),J(0),J(45)].join(),'-11.6,-44.1,0.024/20,0.471/0,0.014/25,0.002/37');
  const Dp=app.lcPcData(42),P=app.lcPerceptron(Dp,[0,1,0],1000),N=app.lcNovikoff(Dp);assert.strictEqual(P.hist.map(h=>h.err).join()+'/'+[f(N.R,2),f(N.gamma,3),f(N.bound,1)].join(),'26,15,3,9,5,5,0/3.35,0.370,81.9');
  const X=app.lcXorData(42),R=app.lcPerceptron(X,[0,0,0],60),S=app.lcPerceptron(X,[0,0,0,0],60,true),re=R.hist.slice(1).map(h=>h.err);assert.strictEqual([Math.min(...re),Math.max(...re),S.hist.map(h=>h.err).join(' ')].join(),'11,30,40 7 8 2 1 1 0');
  const L=k=>{const q=app.lcLaplace(k);return[q.z0,q.mean,1/Math.sqrt(q.A),q.sd,q.ZL,q.Z].map(v=>f(v,3)).join(' ')};assert.strictEqual([L(20),L(5),f(app.lcLaplace(0).Z,3)].join(),'0.077 0.673 0.627 0.643 1.561 1.451,0.065 0.365 0.870 0.779 2.147 1.941,2.462')}
 assert.strictEqual(app.quizBank.lincls.map(q=>q.correct).join(),'1,2,1,1,1');
}
// ---- Relevance vector machine module (notes 7-031 to 7-044).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d);
 const D=app.rvmData(42),Phi=D.map(d=>app.rvmBasis(D,.15,d.x)),t=D.map(d=>d.t);
 // Inverse and log determinant from the Cholesky factor.
 {const A=[[4,1,0],[1,3,1],[0,1,2]],R=app.rvmInv(A);for(let i=0;i<3;i++)for(let j=0;j<3;j++){let s=0;for(let k=0;k<3;k++)s+=A[i][k]*R.I[k][j];near(s,i===j?1:0,1e-12,'inverse')}near(R.ld,Math.log(4*(3*2-1)-1*(1*2-0)),1e-12,'log det')}
 // Posterior mean solves (A + beta Phi^T Phi) m = beta Phi^T t; the log evidence equals ln N(t | 0, C) computed directly (7.85).
 {const al=Phi[0].map((_,i)=>i%3?2:Infinity),be=15,P=app.rvmPost(Phi,t,al,be),act=P.act;assert.strictEqual(act.length,20,'active count');act.forEach((k,i)=>{let s=al[k]*P.m[i];for(let n=0;n<30;n++){let y=0;act.forEach((k2,j)=>{y+=Phi[n][k2]*P.m[j]});s+=be*Phi[n][k]*(y-t[n])}near(s,0,1e-9,'posterior mean equation')});
  const C=t.map((_,n)=>t.map((_,m)=>(n===m?1/be:0)+act.reduce((s,k)=>s+Phi[n][k]*Phi[m][k]/al[k],0))),R=app.rvmInv(C),q=t.reduce((s,a,n)=>s+a*t.reduce((u,b,m)=>u+R.I[n][m]*b,0),0);near(P.lnEv,-.5*(30*Math.log(2*Math.PI)+R.ld+q),1e-8,'log evidence')}
 // Re-estimation: the converged state is a fixed point of (7.87)-(7.88), the evidence never falls over the iterations, and pruned alphas stay infinite.
 {const F=app.rvmFit(D,.15),L=F.last,P=app.rvmPost(Phi,t,L.alpha,L.beta);let g=0;P.act.forEach((k,i)=>{const gi=1-L.alpha[k]*P.S[i][i];g+=gi;near(Math.log(gi/(P.m[i]**2)),Math.log(L.alpha[k]),1e-5,'alpha fixed point')});near(Math.log((30-g)/P.E),Math.log(L.beta),1e-5,'beta fixed point');
  for(let i=1;i<F.hist.length;i++){assert(F.hist[i].lnEv>=F.hist[i-1].lnEv-1e-9,'evidence rises at '+i);F.hist[i-1].alpha.forEach((a,k)=>{if(!Number.isFinite(a))assert(!Number.isFinite(F.hist[i].alpha[k]),'pruned stays pruned')})}}
 // Predictive variance far from the data tends to 1 / beta (7.91); the GP variance tends to 1 + 1 / beta.
 {const L=app.rvmFit(D,.15).last,p=app.rvmPredict(D,.15,L,5);near(p.v,1/L.beta+(L.actIdx[0]===0?L.S[0][0]:0),1e-12,'far variance');near(app.rvmGp(D,.15,L.beta,[5])[0].v,1+1/L.beta,1e-9,'GP far variance')}
 // Two data points: ln N(t | 0, C) matches a direct evaluation; the optimum alpha maximises it; s and q follow (7.98)-(7.99) with C_-i = I / beta.
 for(const th of[23,60,120,150]){const Q=app.rvmTwo(th,0);if(Number.isFinite(Q.aOpt)){const lo=Math.log(Q.aOpt),v=la=>app.rvmTwo(th,la).lnC;assert(v(lo)>=v(lo+.05)&&v(lo)>=v(lo-.05),'optimum alpha');near(app.rvmTwo(th,lo).lnC-Q.lnC0,app.rvmLambda(Q.aOpt,Q.q*Q.q,Q.s),1e-12,'lambda equals evidence change')}else for(const la of[-3,0,3,6])assert(app.rvmTwo(th,la).lnC<Q.lnC0,'prune: any finite alpha is worse')}
 // lambda(alpha): maximum at s^2 / (q^2 - s) when q^2 > s, increasing towards 0 otherwise.
 for(const [q2,s] of[[4,1],[2,1],[3,.5]]){const a=app.rvmAlphaOpt(q2,s),d=1e-6;near((app.rvmLambda(a*(1+d),q2,s)-app.rvmLambda(a*(1-d),q2,s))/(2*a*d),0,1e-6,'stationary')}
 for(const [q2,s] of[[1,2],[2,2],[0,1]]){assert(!Number.isFinite(app.rvmAlphaOpt(q2,s)),'infinite');let prev=-Infinity;for(let l=-5;l<=12;l+=.5){const v=app.rvmLambda(Math.exp(l),q2,s);assert(v>prev&&v<=1e-15,'increasing to 0');prev=v}}
 // Lesson numbers.
 {const row=ell=>{const L=app.rvmFit(D,ell).last;return L.actIdx.filter(i=>i>0).length+'/'+f(L.lnEv,3)};assert.strictEqual([.05,.15,.3].map(row).join(),'8/-7.863,4/-3.063,4/-8.257');
  const F=app.rvmFit(D,.15),L=F.last;assert.strictEqual([L.act,f(L.beta,2),L.actIdx.map(i=>i?f(D[i-1].x,3):'b').join(' '),F.hist.length-1].join(),'4,20.48,0.003 0.248 0.733 0.999,937');
  assert.strictEqual([0,5,10,30,100,300].map(k=>F.hist[k].act).join()+'/'+[0,10,30].map(k=>f(F.hist[k].lnEv,2)).join(),'31,23,15,8,6,5/-12.11,-4.16,-3.07');
  const v=x=>f(app.rvmPredict(D,.15,L,x).v,4),g=x=>f(app.rvmGp(D,.15,L.beta,[x])[0].v,4);assert.strictEqual([v(.5),g(.5),v(1.5),g(1.5),f(1/L.beta,4)].join(),'0.0502,0.0588,0.0488,1.0488,0.0488');
  const T=(th,la)=>f(app.rvmTwo(th,la).lnC,3);assert.strictEqual([T(120,0),T(120,3),f(app.rvmTwo(0,0).lnC0,3),T(23,0),f(Math.log(app.rvmTwo(23,0).aOpt),3),f(Math.log(app.rvmTwo(60,0).aOpt),3),f(app.rvmTwo(22.62,0).q**2,2)].join(),'-3.365,-2.880,-2.835,-2.257,-0.174,0.567,6.76');
  assert.strictEqual([f(Math.log(app.rvmAlphaOpt(4,1)),4),f(app.rvmLambda(1/3,4,1),4),f(app.rvmLambda(1,1,2),3),f(app.rvmLambda(Math.exp(5),1,2),4)].join(),'-1.0986,0.8069,-0.383,-0.0034')}
 assert.strictEqual(app.quizBank.rvm.map(q=>q.correct).join(),'1,0,1,1,1');
}
// ---- Sum-product and max-sum module (notes 8-050 to 8-072).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d),row=q=>q.map(v=>f(v,2)).join('/');
 const y=app.spData(42);
 // Chain messages give the same Z and marginals as summing over all 3^8 configurations, with and without a clamped node, for several couplings.
 for(const J of[0,.7,1.5,3])for(const cl of[null,[3,3],[0,1],[7,2]]){const C=app.spChain(y,J,cl),B=app.spBrute(y,J,cl);near(C.Z/B.Z,1,1e-12,'Z');C.marg.forEach((q,n)=>q.forEach((v,k)=>near(v,B.marg[n][k],1e-12,'chain marginal')));C.marg.forEach(q=>near(q.reduce((s,v)=>s+v,0),1,1e-12,'sums to 1'))}
 // A clamped node puts all its mass on the clamped state.
 {const C=app.spChain(y,1.5,[3,3]);assert.strictEqual(row(C.marg[3]),'0.00/0.00/1.00')}
 // Max-sum with back-tracking finds the brute-force most probable configuration, and its value is ln p~ of that path.
 for(const J of[0,.5,1.5,3]){const V=app.spViterbi(y,J),B=app.spBrute(y,J,null);assert.strictEqual(V.path.join(''),B.arg.join(''),'viterbi = argmax');near(V.lmax,app.spLogP(y,J,V.path),1e-12,'max value');near(Math.exp(V.lmax)/B.Z,B.pmax,1e-12,'pmax')}
 // Tree messages give the brute-force Z and marginals of all four variables.
 {const t=app.spTree(),B=app.spTreeBrute();near(t.Z,B.Z,1e-12,'tree Z');t.marg.forEach((q,i)=>q.forEach((v,k)=>near(v,B.marg[i][k],1e-12,'tree marginal')));t.un.forEach(u=>near(u[0]+u[1],t.Z,1e-12,'every node gives Z'))}
 // Table 8.1 family: the separate maxima give (0, 0) with p = 0.3 while the joint maximum is (1, 0) with 0.4 at q = 0.
 {const r=q=>{const t=app.spTable(q);return[t.xs,t.ys,t.bi,t.bj].join('')};assert.strictEqual([0,.05,.15,.25].map(r).join(),'0010,0010,0000,0100');const t=app.spTable(0);near(t.p[0][0]+t.p[0][1],t.px[0],1e-12,'px');near(t.p[0][0]+t.p[1][0],t.py[0],1e-12,'py')}
 // Lesson numbers.
 {assert.strictEqual(y.map(v=>f(v,2)).join(' '),'1.37 2.14 1.68 2.20 2.59 3.63 1.80 0.13');
  const C=app.spChain(y,1.5,null),K=app.spChain(y,1.5,[3,3]);assert.strictEqual([f(C.Z,2),C.marg[3].map(v=>f(v,3)).join(),row(app.spChain(y,0,null).marg[0]),row(C.marg[0])].join(' '),'440.35 0.031,0.744,0.226 0.58/0.40/0.02 0.31/0.68/0.01');
  assert.strictEqual([4,2,7].map(n=>row(C.marg[n])+'>'+row(K.marg[n])).join(' '),'0.00/0.39/0.60>0.00/0.05/0.95 0.10/0.87/0.04>0.18/0.69/0.13 0.96/0.04/0.00>0.97/0.03/0.00');
  const t=app.spTree();assert.strictEqual(Object.entries(t.M).map(([k,v])=>k+':'+v.join('/')).join(' ')+' '+t.Z+' '+t.marg.map(m=>f(m[1],4)).join(),'x1fa:1/1 x4fc:1/1 fax2:4/3 fcx2:3/5 x2fb:12/15 fbx3:57/39 x3fb:1/1 fbx2:3/4 x2fa:9/20 x2fc:12/12 fax1:47/49 fcx4:36/60 96 0.5104,0.6250,0.4063,0.6250');
  const P=J=>{const V=app.spViterbi(y,J),mm=app.spChain(y,J,null).marg.map(q=>q.indexOf(Math.max(...q))+1);return[V.path.join(''),mm.join(''),f(app.spLogP(y,J,V.path),3),f(app.spLogP(y,J,mm),3),f(Math.exp(app.spLogP(y,J,V.path)-app.spLogP(y,J,mm)),2),f(app.spBrute(y,J,null).pmax,4)].join()};
  assert.strictEqual([P(3),P(1.5),P(.5)].join(' '),'22222221,22222311,11.911,11.227,1.98,0.2133 22223311,22223311,3.980,3.980,1.00,0.1216 22223321,12223321,-0.691,-0.821,1.14,0.0544')}
 assert.strictEqual(app.quizBank.sumprod.map(q=>q.correct).join(),'1,1,0,1,1');
}

// ---- Slice sampling and Hamiltonian Monte Carlo module (notes 11-043 to 11-061).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d),frac=zs=>zs.filter(z=>z>app.HMC_NORM.zb).length/zs.length;
 // Gradient of E matches finite differences; the normaliser matches a coarser Simpson rule.
 for(const z of[-2.3,-1,0,.4,1.5,2.7]){const e=1e-6;near(app.hmcdE(z),(app.hmcE(z+e)-app.hmcE(z-e))/(2*e),1e-6,'dE')}
 {let s=0;const h=.01;for(let i=0;i<=1200;i++){const z=-6+i*h;s+=(i===0||i===1200?1:i%2?4:2)*app.hmcPt(z)}near(s*h/3,app.HMC_NORM.Z,1e-6,'Z');near(app.HMC_NORM.Z,Math.sqrt(2*Math.PI)*(.55+.7*.45),1e-9,'Z closed form')}
 // Slice sampling: every accepted point lies in the slice, rejected points lie outside, the stepped-out ends lie outside, and the interval contains z.
 {const S=app.hmcSliceChain(42,1,400);S.rec.forEach(q=>{assert(q.u>=0&&q.u<=app.hmcPt(q.z0),'u range');assert(app.hmcPt(q.out[0])<=q.u&&app.hmcPt(q.out[1])<=q.u,'stepped out');assert(q.out[0]<=q.z0&&q.z0<=q.out[1],'contains z');q.props.forEach(([z,ok])=>assert(ok===(app.hmcPt(z)>=q.u),'in slice'));assert(q.props[q.props.length-1][1],'ends accepted')});
  const set=app.hmcSliceSet(.65);assert.strictEqual(set.length,2,'two pieces');set.forEach(s=>s.forEach(z=>near(app.hmcPt(z),.65,1e-9,'slice end')))}
 // Long runs reproduce the target's mass on the right of the barrier and its mean.
 {const tm=(()=>{let s=0;for(let i=0;i<=12000;i++){const z=-6+i*.001;s+=(i%12000?1:.5)*.001*z*app.hmcPt(z)}return s/app.HMC_NORM.Z})();const S=app.hmcSliceChain(7,1,20000).zs;near(frac(S),app.HMC_NORM.right,.02,'slice mass');near(S.reduce((a,b)=>a+b,0)/S.length,tm,.05,'slice mean');
  const H=app.hmc1d(7,.5,20,20000).zs;near(frac(H),app.HMC_NORM.right,.03,'hmc mass');near(H.reduce((a,b)=>a+b,0)/H.length,tm,.06,'hmc mean')}
 // Leapfrog is time reversible and its error in H shrinks like eps^2.
 {const T=app.hmcLeap([.3],[1.1],.2,25,q=>[app.hmcdE(q[0])]),B=app.hmcLeap(T.z,[-T.r[0]],.2,25,q=>[app.hmcdE(q[0])]);near(B.z[0],.3,1e-9,'reversible z');near(-B.r[0],1.1,1e-9,'reversible r');
  const dH=e=>{const L=Math.round(2/e),T=app.hmcLeap([.3],[1.1],e,L,q=>[app.hmcdE(q[0])]);return Math.abs(app.hmcE(T.z[0])+T.r[0]**2/2-app.hmcE(.3)-1.1**2/2)};const ratio=dH(.04)/dH(.02);assert(ratio>3&&ratio<5,'second order: '+ratio)}
 // On H = (z^2 + r^2) / 2 leapfrog is stable below eps = 2 and blows up above.
 {const big=e=>Math.max(...app.hmcIntegrators(e,200).lf.map(q=>(q[0]**2+q[1]**2)/2));assert(big(1.9)<10&&big(2.05)>1e6,'stability')}
 // The 2-D Gaussian gradient matches finite differences; the stationary acceptance curve falls to 0 above 2 sigma_min.
 {const G=app.hmcG2(.15),z=[.4,-.7],e=1e-6,g=G.grad(z);near(g[0],(G.E([z[0]+e,z[1]])-G.E([z[0]-e,z[1]]))/(2*e),1e-5,'g0');near(g[1],(G.E([z[0],z[1]+e])-G.E([z[0],z[1]-e]))/(2*e),1e-5,'g1');
  const C=app.hmcAccCurve(42,20,.15,[.05,.35],100);assert(C[0]>.97&&C[1]<.01,'acceptance curve')}
 // Chaining: E_alpha is the stated Gaussian, and with very many samples both estimators reach ln 0.4.
 {const P=app.hmcAlpha(.3,3),E=z=>.7*z*z/2+.3*(z-3)**2/(2*.16);near((E(1.2)-E(.4))-(P.lam*((1.2-P.m)**2-(.4-P.m)**2)/2),0,1e-9,'E_alpha quadratic');
  const r=app.hmcChainRuns(5,1,1,200000,1)[0],c=app.hmcChainRuns(5,3,10,200000,1)[0];near(r,Math.log(.4),.02,'direct');near(c,Math.log(.4),.02,'chained')}
 // Lesson numbers.
 {const S=app.hmcSliceChain(42,1,4000),q=S.rec[3];assert.strictEqual([f(q.z0,2),f(q.u,3),app.hmcSliceSet(q.u).map(s=>s.map(v=>f(v,2)).join('~')).join(' '),q.w0.map(v=>f(v,2)).join('~'),q.out.map(v=>f(v,2)).join('~'),q.props.map(p=>f(p[0],2)+(p[1]?'y':'n')).join(' ')].join(),'-1.40,0.650,-1.51~-0.49 1.33~1.67,-1.83~-0.83,-1.83~0.17,-0.02n -0.94y');
  assert.strictEqual([f(S.rec[0].u,3),app.hmcSliceSet(S.rec[0].u).map(s=>s.map(v=>f(v,2)).join('~')).join(' '),f(frac(S.zs),3),f(app.HMC_NORM.right,3)].join(),'0.057,-2.31~2.51,0.356,0.365');
  const ev=w=>f(app.hmcSliceChain(42,w,4000).rec.reduce((s,t)=>s+t.evals,0)/4000,2);assert.strictEqual([ev(1),ev(.2)].join(),'5.84,13.49');
  const H=app.hmc1d(42,.2,20,5000);assert.strictEqual([f(H.its[0].p0,2),f(H.its[0].H0,3),f(H.its[0].H1,3),f(H.acc,3),f(frac(H.zs),3),f(frac(app.hmc1d(42,.5,20,5000).zs),3),f(frac(app.hmc1d(42,.2,20,20000).zs),3),f(app.hmcE(app.HMC_NORM.zb),1)].join(),'1.12,0.631,0.647,0.990,0.314,0.386,0.347,2.6');
  const I=(e,L)=>{const R=app.hmcIntegrators(e,L);return[R.eu,R.me,R.lf].map(p=>f(R.H(p[p.length-1]),3)).join('/')};assert.strictEqual([I(.3,20),I(.2,20),I(1.2,5),f(Math.max(...app.hmcIntegrators(1.2,5).lf.map(q=>(q[0]**2+q[1]**2)/2)),3)].join(),'2.802/0.464/0.501,1.096/0.555/0.503,43.243/0.625/0.506,0.759');
  assert(app.hmcIntegrators(2.05,20).lf.slice(-1).map(q=>(q[0]**2+q[1]**2)/2)[0]>1e8,'eps 2.05 diverges');
  const R=app.hmc2d(42,.2,20,.15,200),R2=app.hmc2d(42,.32,20,.15,200),R3=app.hmc2d(42,.3,20,.25,200);assert.strictEqual([f(R.acc,2),f(R.macc,2),f(R.hj,2),f(R.mj,2),f(R2.acc,2),f(R3.acc,2),f(R3.hj,2)].join(),'0.87,0.70,1.08,0.44,0.00,0.93,0.19');
  const st=a=>{const m=a.reduce((s,v)=>s+v,0)/a.length;return f(m,3)+'±'+f(Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/(a.length-1)),3)};assert.strictEqual([st(app.hmcChainRuns(42,3,1,1000,40)),st(app.hmcChainRuns(42,3,10,1000,40)),st(app.hmcChainRuns(42,4,1,1000,40)),st(app.hmcChainRuns(42,4,20,1000,40)),st(app.hmcChainRuns(42,0,1,1000,40)),st(app.hmcChainRuns(42,0,10,1000,40))].join(),'-1.016±0.535,-0.853±0.164,-3.160±2.108,-0.962±0.232,-0.921±0.027,-0.921±0.044')}
 assert.strictEqual(app.quizBank.hmc.map(q=>q.correct).join(),'1,1,2,1,1');
}

// ---- Probabilistic PCA and kernel PCA module (notes 12-018 to 12-053).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d);
 // The ML solution maximises the likelihood (12.44): perturbing W or sigma^2 lowers it, flipping W (R = -1) does not change it; C equals S when D = 2, M = 1.
 for(const sig of[.2,.4,1]){const X=app.ppData(42,sig).map(d=>d.x),M=app.ppML(X),L0=app.ppLogLik(X,M.W,M.s2);near(app.ppLogLik(X,M.W.map(v=>-v),M.s2),L0,1e-9,'rotation');
  for(const [dw,ds,th] of[[1.03,1,0],[.97,1,0],[1,1.05,0],[1,.95,0],[1,1,.05],[1,1,-.05]]){const c=Math.cos(th),s=Math.sin(th),W=[dw*(c*M.W[0]-s*M.W[1]),dw*(s*M.W[0]+c*M.W[1])];assert(app.ppLogLik(X,W,M.s2*ds)<L0,'ML is a maximum')}
  const C=[[M.W[0]**2+M.s2,M.W[0]*M.W[1]],[M.W[0]*M.W[1],M.W[1]**2+M.s2]];[[0,0],[0,1],[1,1]].forEach(([i,j])=>near(C[i][j],M.S[i][j],1e-12,'C = S'))}
 // Posterior mean shrinks the PCA projection by |W|^2 / (|W|^2 + s2) and tends to it as s2 -> 0; posterior variance is s2 / M.
 {const X=app.ppData(42,.4).map(d=>d.x),M=app.ppML(X),u=M.W.map(v=>v/Math.hypot(...M.W)),x=X[3],t=(x[0]-M.m[0])*u[0]+(x[1]-M.m[1])*u[1],P=app.ppPost(M.W,M.s2,M.m,x),w2=M.W[0]**2+M.W[1]**2;near(P.m*Math.sqrt(w2),t*w2/(w2+M.s2),1e-12,'shrink');near(P.v,M.s2/(w2+M.s2),1e-12,'post var');near(app.ppPost(M.W,1e-12,M.m,x).m*Math.sqrt(w2),t,1e-9,'sigma to 0')}
 // EM (12.58)-(12.59) converges to the first principal axis and the error to lambda_2, decreasing every step.
 for(const sig of[.2,.4,1]){const X=app.ppData(42,sig).map(d=>d.x),s=app.ppStats(X),th=Math.atan2(s.u2[1],s.u2[0])+.17,E=app.ppEM(X,[Math.cos(th),Math.sin(th)],40),H=E.hist;near(app.ppAngle(H[40].W,s.u1),0,1e-6,'EM axis');near(H[40].err,s.l2,1e-9,'EM error');for(let i=1;i<H.length;i++)assert(H[i].err<=H[i-1].err+1e-12,'EM decreases')}
 // Kernel PCA: the Jacobi solver reproduces A v = lambda v; centred kernel rows sum to 0; projections of training points equal the scaled eigenvectors, have variance lambda and are uncorrelated.
 {const D=app.kpData(42),F=app.kpFit(D,.1,8);F.Kc.forEach(r=>near(r.reduce((a,b)=>a+b,0),0,1e-10,'centred'));const E=app.kpEig(F.Kc);for(let i=0;i<3;i++){const v=E.vecs[i];F.Kc.forEach((r,n)=>near(r.reduce((a,b,m)=>a+b*v[m],0),E.vals[i]*v[n],1e-9,'eigen'))}
  const Y=[0,1,2].map(i=>D.map(q=>app.kpProj(F,q.x,i)));Y.forEach((y,i)=>{near(y.reduce((a,b)=>a+b,0),0,1e-9,'mean 0');near(y.reduce((a,b)=>a+b*b,0)/90,F.lam[i],1e-9,'variance = lambda');y.forEach((v,n)=>near(v,F.lam[i]*90*F.A[i][n],1e-9,'projection'))});near(Y[0].reduce((a,b,n)=>a+b*Y[1][n],0),0,1e-9,'uncorrelated');
  const A=[[4,1,0],[1,3,1],[0,1,2]],Q=app.kpEig(A);near(Q.vals.reduce((a,b)=>a+b,0),9,1e-12,'trace')}
 // Lesson numbers.
 {const row=sig=>{const X=app.ppData(42,sig).map(d=>d.x),M=app.ppML(X);return[f(M.l1,3),f(M.l2,3),M.W.map(v=>f(v,3)).join('/'),f(M.W[0]**2+M.W[1]**2,3),f((M.l1-M.l2)/M.l1,3)].join(' ')};assert.strictEqual([row(.4),row(1)].join(),'2.152 0.141 1.239/0.691 2.011 0.935,3.096 0.882 1.309/0.708 2.214 0.715');
  const em=(sig,n)=>{const X=app.ppData(42,sig).map(d=>d.x),s=app.ppStats(X),th=Math.atan2(s.u2[1],s.u2[0])+10*Math.PI/180,E=app.ppEM(X,[Math.cos(th),Math.sin(th)],8);return E.hist.slice(0,n).map(h=>f(app.ppAngle(h.W,s.u1),2)+'/'+f(h.err,4)).join(' ')+' '+f(s.l2,4)};assert.strictEqual(em(.4,4),'80.00/2.0913 20.35/0.3840 1.39/0.1419 0.09/0.1407 0.1407');assert.strictEqual(em(1,5).split(' ')[4].split('/')[0],'2.14');
  const D=app.kpData(42),kp=c=>{const F=app.kpFit(D,c,8),tot=F.lam.reduce((s,v)=>s+Math.max(0,v),0);return[f((F.lam[0]+F.lam[1])/tot,3),F.lam.filter(v=>v>F.lam[0]*.01).length].join('/')},F=app.kpFit(D,.1,8);
  assert.strictEqual(F.lam.slice(0,4).map(v=>f(v,4)).join(' ')+' '+[kp(.1),kp(.5),kp(.02)].join(' '),'0.2320 0.2246 0.0474 0.0450 0.588/16 0.860/8 0.255/43');
  const ym=k=>[0,1,2].map(g=>{const v=D.filter(q=>q.k===g).map(q=>app.kpProj(F,q.x,k));return f(v.reduce((s,x)=>s+x,0)/v.length,2)}).join('/');assert.strictEqual([ym(0),ym(1)].join(' '),'-0.49/-0.16/0.64 0.46/-0.64/0.18');[2,3,4].forEach(k=>ym(k).split('/').forEach(v=>assert(Math.abs(+v)<.03,'later components centred')))}
 assert.strictEqual(app.quizBank.ppca.map(q=>q.correct).join(),'1,1,2,1,1');
}

// ---- Hidden Markov model module (notes 13-001 to 13-040).
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const f=(v,d)=>v.toFixed(d);
 // Brute force over all 3^7 state paths of a short sequence: p(X), gamma, xi and the most probable path match forward-backward and Viterbi.
 for(const [a,sd] of[[.8,.7],[.6,.5],[.95,1]]){const P=app.hmmModel(a,sd),X=app.hmmData(42,a,sd,7).x,F=app.hmmFB(X,P),V=app.hmmViterbi(X,P),N=7;let Z=0,best=-Infinity,arg=null;const g=X.map(()=>[0,0,0]),xi=X.slice(1).map(()=>[[0,0,0],[0,0,0],[0,0,0]]);
  for(let c=0;c<3**N;c++){let t=c;const z=[];for(let n=0;n<N;n++){z.push(t%3);t=Math.floor(t/3)}const l=app.hmmLogJoint(X,z,P);if(!Number.isFinite(l))continue;const p=Math.exp(l);Z+=p;z.forEach((k,n)=>{g[n][k]+=p;if(n)xi[n-1][z[n-1]][k]+=p});if(l>best){best=l;arg=z.join('')}}
  near(F.lnp,Math.log(Z),1e-10,'ln p(X)');F.g.forEach((q,n)=>q.forEach((v,k)=>near(v,g[n][k]/Z,1e-10,'gamma')));F.xi.forEach((m,n)=>m.forEach((r,j)=>r.forEach((v,k)=>near(v,xi[n][j][k]/Z,1e-10,'xi'))));assert.strictEqual(V.path.join(''),arg,'viterbi');near(V.lmax,best,1e-10,'viterbi value')}
 // Scaled quantities: alpha-hat sums to 1, gamma sums to 1, the sum of ln c_n equals ln of the unscaled sum while it is representable.
 {const P=app.hmmModel(.8,.7),X=app.hmmData(42,.8,.7,60).x,F=app.hmmFB(X,P),NV=app.hmmNaive(X,P);F.ah.forEach(q=>near(q.reduce((a,b)=>a+b,0),1,1e-12,'alpha-hat'));F.g.forEach(q=>near(q.reduce((a,b)=>a+b,0),1,1e-12,'gamma'));let s=0;F.c.forEach((c,n)=>{s+=Math.log(c);near(Math.log(NV[n]),s,1e-9,'sum ln c')});
  F.g.forEach((q,n)=>{if(n)for(let k=0;k<3;k++)near(F.xi[n-1].reduce((a,r)=>a+r[k],0),q[k],1e-10,'xi marginal')})}
 // Baum-Welch never lowers the likelihood; rows of A sum to 1; a transition started at 0 stays 0.
 {const X=app.hmmData(42,.8,.7,200).x,H=app.hmmEM(X,app.hmmInit(X),40);for(let i=1;i<H.length;i++)assert(H[i].lnp>=H[i-1].lnp-1e-9,'EM monotone');H[40].P.A.forEach(r=>near(r.reduce((a,b)=>a+b,0),1,1e-12,'row sum'));
  const P0=app.hmmInit(X);P0.A=[[.6,.4,0],[.25,.5,.25],[0,.4,.6]];const H2=app.hmmEM(X,P0,15);assert(H2[15].P.A[0][2]===0&&H2[15].P.A[2][0]===0,'zeros stay')}
 // Lesson numbers.
 {const P=app.hmmModel(.8,.7),D=app.hmmData(42,.8,.7,60),F=app.hmmFB(D.x,P),V=app.hmmViterbi(D.x,P),gp=F.g.map(g=>g.indexOf(Math.max(...g)));
  assert.strictEqual([D.z.filter((k,n)=>n&&k!==D.z[n-1]).length,[0,1,2].map(k=>D.z.filter(z=>z===k).length).join('/')].join(),'11,26/30/4');
  assert.strictEqual([12,13,0].map(n=>f(D.x[n],2)+'|'+(D.z[n]+1)+'|'+F.ah[n].map(v=>f(v,3)).join('/')+'|'+F.g[n].map(v=>f(v,3)).join('/')).join(' ')+' '+f(F.lnp,3),'0.46|2|0.893/0.107/0.000|0.238/0.762/0.000 3.18|2|0.001/0.587/0.412|0.000/0.351/0.649 2.68|3|0.001/0.209/0.790|0.000/0.460/0.540 -81.895');
  const err=q=>q.reduce((s,k,n)=>s+(k!==D.z[n]),0),diff=gp.map((k,n)=>k!==V.path[n]?(n+1)+':'+(V.path[n]+1)+(k+1):'').filter(Boolean).join(' ');assert.strictEqual([err(V.path),err(gp),diff,f(V.lmax,3),f(app.hmmLogJoint(D.x,gp,P),3)].join(),'5,5,1:23 6:23,-89.126,-91.311');
  let forb=0;for(let n=1;n<60;n++)if(Math.abs(gp[n]-gp[n-1])===2)forb++;assert.strictEqual(forb,0,'no forbidden jump in this sample');
  const DL=app.hmmData(42,.8,.7,800),FL=app.hmmFB(DL.x,P),NV=app.hmmNaive(DL.x,P),z0=NV.findIndex(v=>v===0);assert.strictEqual([z0+1,NV[z0-1],f(FL.lnp/Math.LN10,1),f(Math.min(...FL.c),3),f(Math.max(...FL.c),3)].join(),'521,5e-324,-495.6,0.002,0.468');
  const X2=app.hmmData(42,.8,.7,200).x,H=app.hmmEM(X2,app.hmmInit(X2),40);assert.strictEqual([0,1,5,40].map(i=>f(H[i].lnp,2)).join(' ')+' '+H[40].P.mu.map(v=>f(v,2)).join('/')+' '+H[40].P.A.map((q,k)=>f(q[k],2)).join('/')+' '+f(app.hmmFB(X2,P).lnp,2)+' '+f(H[40].P.A[0][2],3),'-371.91 -306.06 -269.28 -265.14 0.08/1.78/3.18 0.87/0.84/0.75 -273.52 0.032')}
 assert.strictEqual(app.quizBank.hmm.map(q=>q.correct).join(),'1,0,1,1,1');
}

// ---- Graphical models module.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const base=app.defaults.pgm,f3=v=>v.toFixed(3);
 // Fuel system numbers of PRML 8.30-8.33 as quoted in the notes (page 500).
 {const J=app.pgmJoint(base);let tot=0,g0=0,g0f0=0;for(const b of[0,1])for(const f of[0,1])for(const g of[0,1]){tot+=J[b][f][g];if(!g){g0+=J[b][f][g];if(!f)g0f0+=J[b][f][g]}}near(tot,1,1e-12,'joint sums to 1');
  assert.strictEqual([g0,g0f0/.1,app.pgmFuel(base),app.pgmFuel(base,{g:0}),app.pgmFuel(base,{g:0,b:0}),app.pgmFuel(base,{g:0,b:1})].map(f3).join(),'0.315,0.810,0.100,0.257,0.111,0.308');
  // B and F are independent a priori (no edge), dependent once G is observed.
  near(app.pgmFuel(base,{b:0}),app.pgmFuel(base),1e-12,'B, F independent');for(const pB of[.3,.6,.9])assert(app.pgmFuel({...base,pB},{g:0,b:0})<app.pgmFuel({...base,pB},{g:0}),'explaining away '+pB)}
 // Junctions: independence exactly where d-separation says, clear dependence elsewhere.
 assert.strictEqual(['tt','ht','hh'].map(k=>[0,1].map(o=>f3(app.pgmJunction(k,o))).join('/')).join(),'0.375/0.000,0.409/0.000,0.000/0.428');
 for(const k of['tt','ht'])assert(app.pgmJunction(k,1)<1e-15&&app.pgmJunction(k,0)>.1,k);assert(app.pgmJunction('hh',0)<1e-15&&app.pgmJunction('hh',1)>.1,'hh');
 // Chain: messages equal brute-force enumeration of all 3^8 configurations.
 for(const J of[0,.5,1,2,3.3,5]){const c=app.pgmChain(J),b=app.pgmChainBrute(J);near(c.Z,b.Z,1e-12*b.Z,'Z '+J);c.marg.forEach((r,n)=>r.forEach((v,k)=>near(v,b.marg[n][k],1e-13,'marginal '+J+' '+n+' '+k)))}
 {const c=app.pgmChain(2),c0=app.pgmChain(0);assert.strictEqual([1,3].map(n=>c.marg[n].map(v=>v.toFixed(2)).join('/')).join(),'0.76/0.10/0.14,0.46/0.19/0.35');assert(c0.marg.slice(1,-1).every(r=>r.every(v=>Math.abs(v-1/3)<1e-12)),'J = 0 uniform');assert.strictEqual(app.PGM_K**app.PGM_N,6561)}
 // ICM: energy never rises, the result is a local minimum (no single flip lowers E), and beta <= eta/4 changes nothing.
 for(const beta of[.3,1,2,3])for(const eta of[.5,2.1])for(const noise of[.05,.1,.3]){const d=app.pgmDenoise({...base,beta,eta,noise},42),x=d.x.slice();assert(d.eX<=d.eY+1e-9,'energy');for(let k=0;k<x.length;k+=7){x[k]=-x[k];assert(app.pgmEnergy(x,d.y,beta,eta)>=d.eX-1e-9,'local minimum');x[k]=-x[k]}if(4*beta<=eta)assert.strictEqual(d.errX,d.errY,'no change below threshold')}
 {const d=app.pgmDenoise(base,42),d2=app.pgmDenoise({...base,beta:2},42),d5=app.pgmDenoise({...base,beta:.5},42),d55=app.pgmDenoise({...base,beta:.55},42);assert.strictEqual([d.errY,d.errX,d2.errX].map(v=>(100*v).toFixed(1)).join(),'9.3,4.0,1.7');assert.strictEqual(d.sweeps,2);assert.strictEqual(d5.errX,d5.errY);assert(d55.errX<d55.errY,'beta .55 changes')}
 assert.strictEqual(app.quizBank.pgm.map(q=>q.correct).join(),'0,2,3,1,2');
}
// ---- Kalman filter module.
{
 const near=(a,b,tol,msg)=>assert(Math.abs(a-b)<=tol,msg+': '+a+' vs '+b);
 const base=app.defaults.kalman;
 // Filtered mean and variance equal the posterior of z_n given x_1..x_n from the full joint Gaussian (independent of the recursion).
 for(const q of [.2,1,3])for(const r of [.5,3,10])for(const s0 of [.5,10])for(const lf of [-1,0,1]){
  const p={...base,q,r,s0,logqf:lf},run=app.kfRun(p,42),x=run.data.x,g=run.gammaF,S=r*r,V0=s0*s0;
  for(const n of [1,2,7,25,40]){const cz=(i,j)=>V0+(Math.min(i,j)-1)*g,Cx=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>cz(i+1,j+1)+(i===j?S:0))),L=app.gpChol(Cx),kz=Array.from({length:n},(_,i)=>cz(n,i+1)),a=app.gpBack(L,app.gpForward(L,x.slice(0,n))),b=app.gpForward(L,kz);
   const m=kz.reduce((s,v,i)=>s+v*a[i],0),v=cz(n,n)-b.reduce((s,t)=>s+t*t,0),row=run.rows[n-1];near(row.mu,m,1e-8*(1+Math.abs(m)),'joint mean');near(row.V,v,1e-8*(1+v),'joint variance');
   near(1/row.V,1/row.P+1/S,1e-9/row.V,'precision adds')}
 }
 // Steady state: the recursion converges to the closed form, E(K) at K_inf equals V_inf and is the minimum over K.
 for(const g of [.01,.3,1,9,25])for(const S of [.04,1,9,100]){const st=app.kfSteady(g,S);let V=1e3;for(let i=0;i<5000;i++){const P=V+g;V=P*S/(P+S)}near(V,st.V,1e-9*(1+st.V),'steady V');near(st.P,st.V+g,1e-9*(1+st.P),'steady P');near(app.kfErrVar(st.K,g,S),st.V,1e-9*(1+st.V),'E at K_inf');
  for(const d of [-.01,.01]){const K=Math.min(1,Math.max(1e-6,st.K+d));assert(app.kfErrVar(K,g,S)>=st.V-1e-12,'E minimum')}}
 // E(K) against a long simulation with a fixed gain.
 {const rr=(x=>()=>{x=x+0x6D2B79F5|0;let t=Math.imul(x^x>>>15,1|x);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296})(7),nrm=()=>Math.sqrt(-2*Math.log(1-rr()))*Math.cos(2*Math.PI*rr());for(const K of [.033,.282,.923]){let e=0,acc=0;const N=1000000;for(let i=0;i<N;i++){e=(1-K)*(e+nrm())-K*3*nrm();if(i>1000)acc+=e*e}const E=acc/(N-1001);assert(Math.abs(E/app.kfErrVar(K,1,9)-1)<.03,'simulated E '+K+' '+E)}}
 // Raw readings: scaling a noise level keeps the random shapes (same standard normals).
 {const a=app.kfData(base,42),b=app.kfData({...base,r:6},42);a.x.forEach((v,i)=>near(b.x[i]-a.z[i],2*(v-a.z[i]),1e-12,'noise scales'));assert.strictEqual(a.z.length,app.KF_N)}
 // Lesson numbers.
 const run=app.kfRun(base,42),{z,x}=run.data,R=run.rows,f2=v=>v.toFixed(2),mean=x.reduce((s,v)=>s+v,0)/x.length;
 assert.strictEqual([z[0],z[39],mean,run.rawRms].map(f2).join(),'0.27,-4.13,-2.45,2.99');
 assert.strictEqual([R[8].mu,R[8].V,R[9].P,Math.sqrt(R[8].V),Math.sqrt(R[9].P)].map(f2).join(),'1.98,2.56,3.56,1.60,1.89');
 assert.strictEqual([R[9].K.toFixed(3),f2(x[9]),f2(R[9].innov),f2(R[9].mu),f2(R[9].V),f2(z[9])].join(),'0.283,3.00,1.02,2.27,2.55,2.81');
 const st=app.kfSteady(1,9);assert.strictEqual([R[0].K,R[1].K,R[2].K,st.K].map(v=>v.toFixed(3)).join(),'0.917,0.507,0.382,0.282');near((1-st.K)**10,.036,5e-4,'weight 10 steps');
 assert.strictEqual([run.filtRms,Math.sqrt(st.V)].map(f2).join(),'1.59,1.59');
 const lo=app.kfSteady(.01,9),hi=app.kfSteady(100,9);assert.strictEqual([lo.K.toFixed(3),f2(Math.sqrt(app.kfErrVar(lo.K,1,9))),f2(Math.sqrt(lo.V)),hi.K.toFixed(3),f2(Math.sqrt(app.kfErrVar(hi.K,1,9)))].join(),'0.033,3.83,0.54,0.923,2.78');
 const tune=app.kfTuneCurve(base,42);assert.strictEqual([tune[0].rms,tune[40].rms,tune[80].rms].map(f2).join(),'2.70,1.59,2.76');near(tune[40].lf,0,1e-12,'tune grid');assert.strictEqual(tune.reduce((m,q)=>q.theory<m.theory?q:m).lf,tune[40].lf);
 // Expected error over a 40-step run with a too-small assumed Gamma stays below the long-run value (lesson 5 note).
 {const g=.01;let V=100,E=0,acc=0;for(let n=0;n<40;n++){const P=n===0?100:V+g,k=P/(P+9);E=n===0?(1-k)**2*9+k*k*9:(1-k)**2*(E+1)+k*k*9;V=(1-k)*P;acc+=E}assert(Math.sqrt(acc/40)<Math.sqrt(app.kfErrVar(app.kfSteady(g,9).K,1,9))-1,'40-step transient')}
 assert.strictEqual(app.quizBank.kalman.map(q=>q.correct).join(),'1,2,0,3,1');
}
// ---- Beginner aids: structure for every aid, then the numbers each tour sentence quotes.
{
 const lv={'难':0,'中':0};
 for(const m of modules){const A=app.aids[m]||[];assert(A.length<=5,m);A.forEach((a,s)=>{if(!a)return;lv[a.level]++;assert(a.gist&&a.gist.length>20,m+s);
  (a.pre||[]).forEach(k=>{const q=app.prereqs[k];assert(q,k);if(q.go){assert(app.topics[q.go[0]]&&q.go[1]>=0&&q.go[1]<5,k)}});
  if(a.level==='难')assert(a.tour&&a.tour.length>=3&&a.analogy&&a.myth,m+s+' hard steps need tour, analogy and myth');
  (a.tour||[]).forEach(t=>Object.keys(t.setup).forEach(k=>assert(k in app.defaults[m],m+s+' setup key '+k)));
  app.selectStep(m,s);assert($('learn-pane').innerHTML.includes('class="aid"'));
  if(a.tour){for(let i=0;i<a.tour.length;i++){app.tourGo(i);assert.strictEqual(app.state.aid.i,i);(a.tour[i].expect||[]).forEach(e=>assert($('readouts').innerHTML.includes(e),m+s+' tour '+i+' readouts should show '+e));for(const [k,v] of Object.entries(a.tour[i].setup))assert.strictEqual(app.state.params[m][k],v)}app.tourGo(a.tour.length);assert.strictEqual(app.state.aid.i,-1)}
  if(a.calc){const c=a.calc(app.state.params[m]);assert(c.rows.length>0&&c.rows.every(r=>r.length===c.head.length),m+s)}
 })}
 assert.strictEqual(lv['难']+'/'+lv['中'],'47/57','47 hard steps and 57 medium steps have aids');
 assert.strictEqual(['tt','ht','hh'].map(k=>app.pgmJunction(k,false).toFixed(3)+'/'+app.pgmJunction(k,true).toFixed(3)).join(),'0.375/0.000,0.409/0.000,0.000/0.428');
 {const G=(sx,sy,rho)=>{const g=app.gaussianGeometry({mx:0,my:0,sx,sy,rho});return [g.axes[0].std,g.axes[1].std].map(v=>v.toFixed(3)).join('/')+'@'+(g.axes[0].angle*180/Math.PI).toFixed(1)+'/'+[g.axes[0].half,g.axes[1].half].map(v=>v.toFixed(3)).join('/')};
  assert.strictEqual([G(2,1,0),G(2,1,.5),G(2,1,.9),G(1,1,.8)].join(' '),'2.000/1.000@0.0/4.895/2.448 2.074/0.835@16.8/5.077/2.044 2.201/0.396@25.1/5.387/0.970 1.342/0.447@45.0/3.284/1.095')}
 assert.strictEqual([1,.5,.1].map(d=>app.infoBinned(1,d).H.toFixed(3)+'/'+(app.infoGaussH(1)-Math.log(d)).toFixed(3)).join(),'1.459/1.419,2.122/2.112,3.722/3.722');
 assert.strictEqual(app.infoGaussH(.1).toFixed(3)+'/'+app.infoBinned(.1,.05).H.toFixed(3),'-0.884/2.122');
 assert.strictEqual([[0,1],[2,.6],[0,2.09],[-2,.6]].map(([m,s])=>{const k=app.infoKL(m,s);return k.pq.toFixed(3)+'/'+k.qp.toFixed(3)}).join(),'1.499/2.136,10.419/0.692,0.555/1.275,10.419/0.692');
 assert.strictEqual([[.5,0],[.5,.1],[.5,.25],[.5,.5],[.9,.1]].map(([a,e])=>{const c=app.infoChannel(a,e);return c.HxGy.toFixed(3)+'/'+c.I.toFixed(3)}).join(),'0.000/1.000,0.469/0.531,0.811/0.189,1.000/0.000,0.258/0.211');
 assert.strictEqual(app.infoChannel(.9,.1).Hx.toFixed(3),'0.469');
 assert.strictEqual([20,100].map(n=>{const c=app.dirCounts(42,n),A=c.map(v=>v+1),s=A.reduce((x,y)=>x+y,0);return c.join()+'|'+A.map(v=>(v/s).toFixed(3)).join()}).join(' '),'13,4,3|0.609,0.217,0.174 44,35,21|0.437,0.350,0.214');
 assert.strictEqual([.5,.7,.95,.05].map(m=>Math.log(m/(1-m)).toFixed(3)+'/'+(m*(1-m)).toFixed(4)).join(),'0.000/0.2500,0.847/0.2100,2.944/0.0475,-2.944/0.0475');
 {const P=(A,B)=>{let s=0,n=20000;const lo=app.betaSig(-2),hi=app.betaSig(2);for(let i=0;i<n;i++)s+=app.betaPdf(lo+(hi-lo)*(i+.5)/n,A,B);return(s*(hi-lo)/n).toFixed(3)};assert.strictEqual(P(1,1)+'/'+P(2,2),'0.762/0.922')}
 {const R=n=>{const D=app.blrData(42,'line',Math.max(n,1)).slice(0,n),P=app.blrPost(D,'line',2,25),d=[-.3-P.m[0],.5-P.m[1]],S=P.S,det=S[0][0]*S[1][1]-S[0][1]**2;return P.m.map(v=>v.toFixed(3)).join()+'/'+[Math.sqrt(S[0][0]),Math.sqrt(S[1][1])].map(v=>v.toFixed(3)).join()+'/'+(S[0][1]/Math.sqrt(S[0][0]*S[1][1])).toFixed(2)+'/'+Math.sqrt((d[0]*d[0]*S[1][1]-2*d[0]*d[1]*S[0][1]+d[1]*d[1]*S[0][0])/det).toFixed(1)};
  assert.strictEqual([0,1,2,5,20].map(R).join(' '),'0.000,0.000/0.707,0.707/0.00/0.8 0.053,0.048/0.485,0.535/-0.92/0.9 -0.387,0.527/0.140,0.171/-0.12/0.6 -0.268,0.358/0.091,0.153/0.20/1.1 -0.217,0.364/0.045,0.073/0.07/2.7')}
 {const K=(n,x0)=>{const D=app.blrData(42,'sin',n).slice(0,n),P=app.blrPost(D,'gaussb',2,25),k=D.map(d=>app.blrKernel(P,x0,d.x)),mx=Math.max(...k);return [k.reduce((a,b)=>a+b,0),Math.min(...k),app.blrPredict(P,x0).mean,mx].map(v=>v.toFixed(3)).join()+'/'+D[k.indexOf(mx)].x.toFixed(2)+'/'+k.filter(v=>v<0).length};
  assert.strictEqual([K(25,.5),K(25,.1),K(25,.9),K(4,.5)].join(' '),'0.998,-0.065,-0.246,0.298/0.53/8 1.003,-0.057,0.670,0.212/0.08/10 0.998,-0.054,-0.555,0.445/0.89/13 0.978,-0.051,-0.287,0.928/0.46/1')}
 {const D=app.blrData(42,'grid',10);assert.strictEqual([0,1,3,9].map(M=>{const R=app.blrEvidence(D,M,5e-3,11.1);return [R.lnEv,R.fit,R.pen].map(v=>v.toFixed(2)).join()}).join(' '),'-21.88,-16.87,-5.00 -18.82,-9.95,-8.87 -17.35,-3.32,-14.04 -20.38,-3.13,-17.26')}
 {const C=app.blrAlphaCurve(42,25,25),row=la=>C.rows.find(r=>Math.abs(r.la-la)<1e-9);assert.strictEqual([-6,6,1.1,2.9].map(la=>row(la).gamma.toFixed(2)+'/'+row(la).rms.toFixed(3)).join(),'8.99/0.290,1.43/0.475,6.94/0.247,5.20/0.232');assert.strictEqual(Math.log(C.alpha).toFixed(2)+'/'+(C.path.length-1),'1.06/17')}
 assert.strictEqual([0,5,20,40].map(k=>{const L=app.lcLaplace(k);return [L.z0,L.mean,1/Math.sqrt(L.A),L.sd,L.ZL,L.Z].map(v=>v.toFixed(3)).join()}).join(' '),'0.000,-0.000,1.000,1.000,2.462,2.462 0.065,0.365,0.870,0.779,2.147,1.941 0.077,0.673,0.627,0.643,1.561,1.451 0.062,0.735,0.537,0.622,1.341,1.353');
 assert.strictEqual([0,.5,1,2].map(xb=>{const g=app.descentGeometry({xbar:xb});return [g.l1,g.l2].map(v=>v.toFixed(3)).join()+'/'+Math.sqrt(g.l1/g.l2).toFixed(2)+'/'+(g.angle*180/Math.PI).toFixed(1)}).join(' '),'1.000,0.250/2.00/0.0 1.309,0.191/2.62/31.7 2.133,0.117/4.27/48.6 5.202,0.048/10.40/64.5');
 {app.selectStep('nn',2);const ex=[];for(const i of [0,1,2]){app.tourGo(i);ex.push(($('readouts').innerHTML.match(/中心 }([\d.]+\\times10\^\{-\d\}),\\ \\text\{前向 }([\d.]+\\times10\^\{-\d\})/)||[]).slice(1).join('|'))}
  assert.strictEqual(ex.join(' '),'1.3\\times10^{-7}|1.7\\times10^{-3} 1.3\\times10^{-3}|1.7\\times10^{-1} 1.4\\times10^{-8}|2.1\\times10^{-8}');assert($('readouts').innerHTML.includes('-0.06658'))}
 const f=v=>v.toFixed(3),B=(m,s)=>app.viBound(.3,m,s);
 assert.strictEqual([B(-2,.5).L,B(-2,.5).lnpx,B(0,1).kl,B(0,1).L,B(1.24,.47).kl,B(1.24,.47).L].map(f).join(),'-4.700,-1.975,0.665,-2.640,0.537,-2.512');
 assert.strictEqual([[-1.5,.6],[1.5,.6],[0,1]].map(([m,s])=>{const q=app.viFitQP(.3,m,s);return q.m.toFixed(2)+'/'+q.s.toFixed(2)}).join(),'-1.11/0.48,1.24/0.47,0.20/1.12');
 {const q=app.viFitPQ(.3);assert.strictEqual(q.m.toFixed(2)+'/'+q.s.toFixed(2),'0.25/1.27')}
 assert.strictEqual([.5,.8,.95].map(r=>Math.sqrt(1-r*r).toFixed(3)).join(),'0.866,0.600,0.312');assert.strictEqual(Math.sqrt(1.8).toFixed(2),'1.34');
 {const st=app.viGaussStats(app.viGaussData(10,42)),H=app.viVB(st,8).hist,ex=app.viExact(st);
  assert.strictEqual([H[1].mu,1/Math.sqrt(H[1].lam),H[2].a/H[2].b,H[8].a/H[8].b,1/Math.sqrt(H[8].lam)].map((v,i)=>v.toFixed(i===2?2:3)).join(),'1.284,0.091,3.97,3.724,0.163');
  assert.strictEqual((ex.a/ex.b).toFixed(2)+'/'+Math.sqrt(ex.b/(ex.a-1)/ex.l).toFixed(3),'3.72/0.182')}
}
// ---- Usability pass (2026-11-11): grouped contents, per-step sliders, footnoted sources.
{
 // Contents groups list every topic once, in navigation order; reading suggestions point to earlier topics only.
 assert.strictEqual(app.NAV_GROUPS.flatMap(g=>g[1]).join(),modules.join(),'NAV_GROUPS covers the topics in order');
 for(const [m,pre] of Object.entries(app.TOPIC_PRE)){assert(modules.includes(m),m);for(const k of pre)assert(modules.indexOf(k)>=0&&modules.indexOf(k)<modules.indexOf(m),m+' <- '+k)}
 // Per-step slider table: known keys only, original order, five steps per module; unlisted modules show every slider.
 let hiddenPairs=0;
 for(const m of modules){const keys=app.controlSpecs[m].map(c=>c[0]);if(app.STEP_CONTROLS[m])assert.strictEqual(app.STEP_CONTROLS[m].length,5,m);
  for(let s=0;s<5;s++){const keep=app.stepKeys(m,s);for(const k of keep)assert(keys.includes(k),m+s+' '+k);hiddenPairs+=keys.length-keep.length;
   app.selectStep(m,s);const shown=[...($('basic-controls').innerHTML+$('advanced-controls').innerHTML).matchAll(/data-param="([^"]+)"/g)].map(x=>x[1]);
   assert.strictEqual(shown.join(),keys.filter(k=>keep.includes(k)).join(),m+s+' sliders');assert.strictEqual($('advanced').hidden,!/data-param/.test($('advanced-controls').innerHTML),m+s+' more-parameters');
   // a tour may only move sliders that this step shows, otherwise the sentence would describe something invisible
   const a=app.aidOf(m,s);if(a&&a.tour)for(const t of a.tour)for(const k of Object.keys(t.setup||{}))if(keys.includes(k)&&t.setup[k]!==app.defaults[m][k])assert(keep.includes(k),m+' step '+(s+1)+' tour moves hidden slider '+k)}}
 assert.strictEqual(hiddenPairs,323,'number of hidden slider/step pairs (re-measure with scripts/probe-controls.cjs after changing a chart)');
 assert(!/sigma|epsilon|mathbf/.test(app.rich(app.controlSpecs.hmc[0][1]+app.controlSpecs.ppca[3][1]+app.controlSpecs.hmm[3][1]).replace(/<annotation[^>]*>[^<]*<\/annotation>/g,'').replace(/<[^>]+>/g,'')),'slider labels render Greek letters');
 // Source references move out of the sentence; numbering follows reading order; repeated sources share a number.
 const cite=(t,n=[])=>[app.citeOut(t,n).replace(/(\d+)/g,'[$1]'),n];
 assert.deepStrictEqual(cite('极大似然给出 $\\mu=m/N$（笔记 2-003，第 52 页）；但不可靠。'),['极大似然给出 $\\mu=m/N$[1]；但不可靠。',['笔记 2-003，第 52 页']]);
 assert.deepStrictEqual(cite('笔记 2-006（第 55 页）：先验乘以似然。'),['笔记[1]：先验乘以似然。',['笔记 2-006（第 55 页）']]);
 assert.deepStrictEqual(cite('笔记第 924 页说的权重；近似长时间平均（笔记第 928 页）。再看笔记第 924 页。'),['笔记[1]说的权重；近似长时间平均[2]。再看笔记[1]。',['笔记第 924 页','笔记第 928 页']]);
 assert.deepStrictEqual(cite('牵着走（笔记第 961–962 页：更容易受离群点影响）。'),['牵着走（笔记[1]：更容易受离群点影响）。',['笔记第 961–962 页']]);
 assert.deepStrictEqual(cite('笔记 8-054（第 528 页）和 8-067（第 539 页）：只需固定。'),['笔记[1]：只需固定。',['笔记 8-054（第 528 页）和 8-067（第 539 页）']]);
 assert.deepStrictEqual(cite('笔记指出书中漏了系数。'),['笔记指出书中漏了系数。',[]]);
 assert.deepStrictEqual(cite('最大值（笔记 1-061 用拉格朗日乘子法证明，1-062 用琴生不等式再证一次）。'),['最大值（笔记[1]用拉格朗日乘子法证明，笔记[2]用琴生不等式再证一次）。',['笔记 1-061','笔记 1-062']]);
 app.selectStep('beta',0);const pane=$('learn-pane').innerHTML;assert(pane.includes('class="lesson-cites"')&&pane.includes('<sup class="cite"')&&!/笔记 2-00\d[（，]/.test(pane.split('class="symbols"')[0].replace(/<[^>]+>/g,'')),'beta step 1 uses footnotes');
 app.selectStep('gaussian',0);
}
assert.strictEqual(app.mathErrors.length,0);
console.log(JSON.stringify({status:'PASS',quizChoices:count,lessons:Object.values(app.lessons).flat().length,assemblyScenarios:Object.values(app.assemblyConnections).flat().length,assemblyExtensions:Object.values(app.assemblyConnections).flat().reduce((n,a)=>n+a.more.length,0),chartSizes:3,parameterCases,endpointChecks,maxBoundaryError,syntheticCoverage:inside,mathErrors:app.mathErrors.length,embeddedFonts:20,katex:context.katex.version,bytes:Buffer.byteLength(html)}));
