// Code tab programs, one per topic (inserted into src/app.js at the CODES_JS marker by scripts/build.cjs).
// CODES[module](params) returns sections [step, text]; step -1 belongs to every step, otherwise the section is highlighted on that step.
// Every print line ends with a comment. "# = ..." states the exact output (format numbers with pyFix, which rounds like NumPy).
// "# 接近 ..." marks output that depends on random numbers; CODE_NEAR[module](params) gives, for each such print in order,
// bounds [lo, hi] for its numbers (the last bound repeats for the remaining numbers).
// tests/browser.cjs runs every program with Python + NumPy and checks both kinds of comment.
const pyNum=v=>{const t=String(+(+v).toFixed(6));return /[.e]/.test(t)?t:t+'.0'};
// Like fmt, but an exact tie rounds to even, as NumPy and Python print it (0.5625 -> 0.562).
const pyFix=(x,d=3)=>{const s=fmt(x,d),e=Math.abs(x).toFixed(100),i=e.indexOf('.')+1+d;if(!/^50*$/.test(e.slice(i))||+e[i-1-(d?0:1)]%2)return s;return(x<0?'-':'')+e.slice(0,d?i:i-1)};
const CODES={},CODE_NEAR={};
// Helpers: F(x) formats like Python's f"{x:.3f}"; A([..]) like a NumPy array printed with 3 decimals; L([..]) writes numbers as a Python list.
const F=(x,d=3)=>pyFix(x,d),A=(xs,d=3)=>'('+xs.map(x=>pyFix(x,d)).join(', ')+')',L=xs=>'['+xs.map(pyNum).join(', ')+']',r4=x=>+(+x).toFixed(4);
// Bounds for "接近" prints: run the page's own model with many seeds; f(seed) returns the printed numbers.
const simBounds=(f,reps=300,k=6)=>{const runs=Array.from({length:reps},(_,i)=>f(5000+i));return runs[0].map((_,j)=>{const xs=runs.map(r=>r[j]).filter(Number.isFinite),mu=xs.reduce((a,b)=>a+b,0)/xs.length,sd=Math.sqrt(xs.reduce((a,b)=>a+(b-mu)**2,0)/Math.max(1,xs.length-1));return[Math.min(Math.min(...xs),mu-k*sd)-1e-3,Math.max(Math.max(...xs),mu+k*sd)+1e-3]})};
CODES.gaussian=p=>{const g=gaussianGeometry(p),N=pyNum,s=g.axes.map(a=>pyFix(a.std,3)),h=g.axes.map(a=>pyFix(a.half,3));return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(42)

# 本页参数（随滑块变化）
mu = np.array([${N(p.mx)}, ${N(p.my)}])   # 总体均值 μ / mm
sx, sy, rho = ${N(p.sx)}, ${N(p.sy)}, ${N(p.rho)}   # 标准差 σx、σy / mm，相关系数 ρ
n = ${p.n}   # 样本数`],
[0,`# 第 1 步：抽 n 个二维样本 x ~ N(μ, Σ)（公式推演 1）
a, b = rng.standard_normal((2, n))   # 两组互相独立的标准正态数
x = mu[0] + sx * a
y = mu[1] + sy * (rho * a + np.sqrt(1 - rho**2) * b)   # 混入 a，让 y 和 x 相关
X = np.column_stack([x, y])   # n 行 2 列，每行一个样本
print(X.shape)   # = (${p.n}, 2)`],
[1,`# 第 2 步：样本均值 x̄ = (x₁ + … + xₙ) / n
xbar = X.mean(axis=0)
print(xbar)   # 接近 μ = (${pyFix(p.mx,3)}, ${pyFix(p.my,3)})；样本是随机的，和页面上的样本均值不会完全一样`],
[2,`# 第 3 步：协方差矩阵 Σ（公式推演 2）
Sigma = np.array([[sx**2,         rho * sx * sy],
                  [rho * sx * sy, sy**2        ]])
print(Sigma)   # = [[${pyFix(p.sx*p.sx,3)}, ${pyFix(p.rho*p.sx*p.sy,3)}], [${pyFix(p.rho*p.sx*p.sy,3)}, ${pyFix(p.sy*p.sy,3)}]]；右上角就是 cov(x, y) = ρ σx σy
print(np.cov(X.T))   # 接近 Σ：用样本估计的协方差`],
[3,`# 第 4 步：特征分解 Σ = U Λ Uᵀ，看椭圆的主方向（公式推演 3）
lam, U = np.linalg.eigh(Sigma)   # 特征值从小到大排
lam, U = lam[::-1], U[:, ::-1]   # 改成从大到小
q = -2 * np.log(0.05)   # = 5.991：二维高斯 95% 区域的边界
print(np.sqrt(lam))   # = (${s[0]}, ${s[1]})：主方向标准差 σ₁、σ₂
print(np.sqrt(q * lam))   # = (${h[0]}, ${h[1]})：95% 椭圆的半轴长 a₁、a₂`],
[4,`# 第 5 步：有多少样本落在 95% 椭圆里（公式推演 4）
D = X - mu
d2 = np.sum(D @ np.linalg.inv(Sigma) * D, axis=1)   # 每个样本的 (x-μ)ᵀ Σ⁻¹ (x-μ)
print(f"{np.mean(d2 <= q):.3f}")   # 接近 0.95`]]};
CODE_NEAR.gaussian=p=>{const e=k=>5*k/Math.sqrt(p.n);return[[[p.mx-e(p.sx),p.mx+e(p.sx)],[p.my-e(p.sy),p.my+e(p.sy)]],[[-1e9,1e9]],[[.95-5*Math.sqrt(.0475/p.n)-1/p.n,.95+5*Math.sqrt(.0475/p.n)+1/p.n]]]};
CODES.bayes=p=>{const y=bayesHistory(p,state.seed).slice(1,p.n+1).map(r=>r4(r.y)),s2=p.sn*p.sn,v0=p.s0*p.s0;let m=p.m0,v=v0;for(const yn of y){const K=v/(v+s2);m=m+K*(yn-m);v=(1-K)*v}
 const vb=1/(1/v0+y.length/s2),sd=Math.sqrt(v);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
m0, s0 = ${pyNum(p.m0)}, ${pyNum(p.s0)}   # 先验均值 m₀、先验标准差 √v₀ / mm
v0 = s0 * s0   # 先验方差 v₀
sigma = ${pyNum(p.sn)}   # 观测噪声的标准差 σ / mm
y = np.array(${L(y)})   # 页面上的前 n = ${p.n} 条观测 / mm（真实孔位 1.2 mm 加上噪声）`],
[0,`# 第 1 步：先验 θ ~ N(m₀, v₀)：还没测量时，对孔位的判断（公式推演 1）
print(f"{m0:.3f} {s0:.3f}")   # = ${F(p.m0)} ${F(p.s0)}：先验均值和标准差`],
[1,`# 第 2 步：融合一条观测：按“谁更可靠”加权（公式推演 2、3、4）
def update(m, v, yn):
    K = v / (v + sigma * sigma)   # 信息权重 K：先验越不确定，越听观测的
    return m + K * (yn - m), (1 - K) * v   # 均值往观测移动 K 倍的差距；方差缩小`],
[2,`# 第 3 步：逐条更新：每来一条观测，只用上一步的结果，不必从头算
m, v = m0, v0
for yn in y:
    m, v = update(m, v, yn)
print(f"{m:.3f} {np.sqrt(v):.3f}")   # = ${F(m)} ${F(sd)}：后验均值 mₙ 和标准差 √vₙ`],
[3,`# 第 4 步：批量公式核对：后验方差只取决于观测个数 n，和观测值无关（公式推演 5）
v_batch = 1 / (1 / v0 + len(y) / (sigma * sigma))
print(f"{np.sqrt(v_batch):.3f}")   # = ${F(Math.sqrt(vb))}：和逐条更新得到的 √vₙ 一样`],
[4,`# 第 5 步：95% 区间：很窄也可能没盖住真实孔位 1.2 mm
lo, hi = m - 1.96 * np.sqrt(v), m + 1.96 * np.sqrt(v)
print(f"{lo:.3f} {hi:.3f}")   # = ${F(m-1.96*sd)} ${F(m+1.96*sd)}：后验 95% 区间 / mm`]]};
CODES.regression=p=>{const lam=lambdaValue(p),d=regressionData(p,state.seed),w=fit(d.train,p.degree,lam),ss=w.slice(1).reduce((a,b)=>a+b*b,0);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
M = ${p.degree}   # 多项式阶数
N = ${p.n}   # 训练样本数
sigma = ${pyNum(p.noise)}   # 噪声标准差 σ
lam = ${lam?pyNum(lam):'0.0'}   # 正则化 λ${lam?'':'（滑块在最左端：不加正则化）'}`],
[0,`# 第 1 步：训练数据用来拟合，另取 100 个没见过的点做验证
x = (np.arange(N) + 0.1 + 0.8 * rng.random(N)) / N   # 每个小区间里取一个 x
t = np.sin(2 * np.pi * x) + sigma * rng.standard_normal(N)   # 真实规律 sin(2πx) 加噪声
xv = rng.random(100)
tv = np.sin(2 * np.pi * xv) + sigma * rng.standard_normal(100)
def mse(w, x, t):   # 均方误差（公式推演 5）
    return np.mean((design(x) @ w - t) ** 2)`],
[1,`# 第 2 步：模型能画什么，由基函数决定：φⱼ(x) = (2x − 1)ʲ，j = 0…M（公式推演 1）
def design(x):
    return np.vander(2 * x - 1, M + 1, increasing=True)   # 每列一个基函数
print(design(x).shape)   # = (${p.n}, ${p.degree+1})：N 行数据，M + 1 个系数`],
[2,`# 第 3 步：最小二乘拟合，再分别看训练误差和验证误差（公式推演 2、4）
Phi = design(x)
D = np.eye(M + 1)[1:]   # 正则化不惩罚常数项 w₀
A = np.vstack([Phi, np.sqrt(lam) * D])
b = np.concatenate([t, np.zeros(M)])
w = np.linalg.lstsq(A, b, rcond=None)[0]   # 用稳定的方法解，不直接求逆
print(f"{mse(w, x, t):.4f} {mse(w, xv, tv):.4f}")   # 接近 页面上的 ${F(mse(d.train,w),4)} 和 ${F(mse(d.valid,w),4)}（训练、验证）；随机数据不同，数值会有出入`],
[3,`# 第 4 步：训练误差比噪声本身还小，说明把噪声也学进去了
print(f"{sigma ** 2:.4f}")   # = ${F(p.noise**2,4)}：噪声方差 σ²，和上面的训练误差比一比`],
[4,`# 第 5 步：正则化给大系数加代价，系数被压小（公式推演 3）
print(f"{np.sum(w[1:] ** 2):.3f}")   # 接近 页面上的 ${F(ss)}：w₁…w_M 的平方和`]]};
CODE_NEAR.regression=p=>{const lam=lambdaValue(p);const b=simBounds(s=>{const d=regressionData(p,s),w=fit(d.train,p.degree,lam);return[mse(d.train,w),mse(d.valid,w),w.slice(1).reduce((a,b)=>a+b*b,0)]});return[[b[0],b[1]],[b[2]]]};
CODES.info=p=>{const tau=Math.exp(p.lt),q8=infoFlat(INFO_Q,tau),Hb=-q8.reduce((s,v)=>s+(v>0?v*Math.log2(v):0),0),q30=infoFlat(INFO_B30,tau),Hn=infoH(q30),B=infoBinned(p.sig,p.dl),hg=.5*(1+Math.log(2*PI*p.sig*p.sig)),K=infoKL(p.mu,p.sig),C=infoChannel(p.a,p.eps);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
tau = np.exp(${pyNum(p.lt)})   # 把分布拉平的程度 τ = e^(ln τ)
sigma = ${pyNum(p.sig)}   # 高斯（或 q）的标准差
mu = ${pyNum(p.mu)}   # q 的均值
delta = ${pyNum(p.dl)}   # 区间宽度 Δ
a, eps = ${pyNum(p.a)}, ${pyNum(p.eps)}   # p(x = 1) 和翻转概率 ε

def flatten(q, tau):   # 每个概率开 τ 次方再归一化：τ 越大越接近均匀
    w = q ** (1 / tau)
    return w / w.sum()`],
[0,`# 第 1 步：熵 = 平均信息量；按 −log₂ pᵢ 分配码长，平均码长接近熵
p = flatten(np.array([1/2, 1/4, 1/8, 1/16, 1/64, 1/64, 1/64, 1/64]), tau)
H_bits = -np.sum(p * np.log2(p))
print(f"{H_bits:.3f}")   # = ${F(Hb)}：熵（位）
print(-np.log2(p))   # = ${A(q8.map(v=>-Math.log2(v)))}：每个状态的信息量 −log₂ pᵢ`],
[1,`# 第 2 步：30 个格子的分布，均匀时熵最大，等于 ln 30（公式推演 1）
i = np.arange(30)
w = np.exp(-(i - 14.5) ** 2 / 8)
p30 = flatten(w / w.sum(), tau)
print(f"{-np.sum(p30 * np.log(p30)):.3f} {np.log(30):.3f}")   # = ${F(Hn)} ${F(Math.log(30))}：熵（奈特）和上限 ln 30`],
[2,`# 第 3 步：连续变量：把高斯切成宽 Δ 的小区间，熵 ≈ 微分熵 h − ln Δ（公式推演 3、4）
from math import erf, sqrt, ceil
Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))   # 标准正态的累积分布
K = ceil(10 * sigma / delta + 1)
k = np.arange(-K, K + 1)
pk = Phi((k + 0.5) * delta / sigma) - Phi((k - 0.5) * delta / sigma)   # 每个区间的概率
pk = pk[pk > 0]
h = 0.5 * (1 + np.log(2 * np.pi * sigma ** 2))   # 高斯的微分熵
print(f"{-np.sum(pk * np.log(pk)):.3f} {h - np.log(delta):.3f} {h:.3f}")   # = ${F(B.H)} ${F(hg-Math.log(p.dl))} ${F(hg)}：H_Δ、h − ln Δ、h`],
[3,`# 第 4 步：KL 散度：p 是两个峰的混合，q 是单个高斯；两个方向的 KL 不一样
x = -12 + (np.arange(4800) + 0.5) * 24 / 4800   # 在 [−12, 12] 上数值积分
dx = 24 / 4800
def log_normal(x, m, s):
    return -(x - m) ** 2 / (2 * s * s) - np.log(np.sqrt(2 * np.pi) * s)
lp = np.logaddexp(log_normal(x, -2, 0.6), log_normal(x, 2, 0.6)) + np.log(0.5)   # ln p(x)
lq = log_normal(x, mu, sigma)   # ln q(x)
kl_pq = np.sum(np.exp(lp) * (lp - lq)) * dx
kl_qp = np.sum(np.exp(lq) * (lq - lp)) * dx
print(f"{kl_pq:.3f} {kl_qp:.3f}")   # = ${F(K.pq)} ${F(K.qp)}：KL(p‖q) 和 KL(q‖p)，都不小于 0（公式推演 5）`],
[4,`# 第 5 步：x 经过一个会翻转的信道变成 y：条件熵和互信息（单位：位）
J = np.array([[(1 - a) * (1 - eps), (1 - a) * eps],
              [a * eps,             a * (1 - eps)]])   # 联合分布 p(x, y)，行是 x，列是 y
def H(probs):
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))
Hx, Hy, Hxy = H(J.sum(axis=1)), H(J.sum(axis=0)), H(J.ravel())
print(f"{Hx:.3f} {Hxy - Hy:.3f} {Hx + Hy - Hxy:.3f}")   # = ${F(C.Hx)} ${F(C.HxGy)} ${F(C.I)}：H[x]、H[x|y]、互信息 I[x, y]`]]};
CODES.beta=p=>{const a=p.a,b=p.b,n=p.n,P=betaPost(a,b,betaTosses(state.seed,n)),ok=P.A>0&&P.B>0,N=Math.max(1,n),D=betaDecomp(a,b,N),above=D.rows.filter(q=>q.v>D.prior+1e-15).reduce((s,q)=>s+q.P,0),
 al=10**p.al,c=dirCounts(state.seed,n),Ad=c.map(v=>v+al),a0=Ad.reduce((s,v)=>s+v,0),mu=p.mu,eta=Math.log(mu/(1-mu)),proper=a>0&&b>0,sg=t=>1/(1+Math.exp(-t));
 let P2=0;if(proper){const lo=sg(-2),hi=sg(2),K=20000,h=(hi-lo)/K,lB=betaLnGamma(a)+betaLnGamma(b)-betaLnGamma(a+b);for(let i=0;i<K;i++){const x=lo+(i+.5)*h;P2+=Math.exp((a-1)*Math.log(x)+(b-1)*Math.log(1-x)-lB)*h}}
 const sp=t=>Math.log1p(Math.exp(t)),d=1e-4,d1=(sp(eta+d)-sp(eta-d))/(2*d),d2=(sp(eta+d)-2*sp(eta)+sp(eta-d))/(d*d);return[
[-1,`import numpy as np
from math import lgamma, exp, log
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
a, b = ${pyNum(a)}, ${pyNum(b)}   # Beta 先验参数
N = ${n}   # 试验次数
alpha = 10 ** ${pyNum(p.al)}   # Dirichlet 参数（三个相同）
mu = ${pyNum(mu)}   # 伯努利参数 μ`],
[0,`# 第 1 步：抛硬币：后验只取决于正面次数 m 和反面次数 l（公式推演 1）
m, l = ${P.m}, ${P.l}   # 页面上这 N 次抛掷的结果
A, B = a + m, b + l   # 后验 Beta(a + m, b + l)
${ok?`print(f"{A / (A + B):.3f} {np.sqrt(A * B / ((A + B) ** 2 * (A + B + 1))):.3f}")   # = ${F(P.mean)} ${F(Math.sqrt(P.v))}：后验均值和标准差`:`print(A, B)   # = ${pyNum(P.A)} ${pyNum(P.B)}：有一个参数是 0，后验无法归一化`}`],
[1,`# 第 2 步：对所有可能的数据求平均：先验方差 = 后验方差的平均 + 后验均值的方差（公式推演 2）
def log_beta(x, y):
    return lgamma(x) + lgamma(y) - lgamma(x + y)
${proper?`Nd = ${N}   # 试验次数（至少 1 次）
E_var = E_mean = E_mean2 = 0.0
over = 0.0   # 后验方差比先验还大的概率
prior_var = a * b / ((a + b) ** 2 * (a + b + 1))
for k in range(Nd + 1):   # k 次正面的概率（Beta-二项分布）
    P = exp(lgamma(Nd + 1) - lgamma(k + 1) - lgamma(Nd - k + 1) + log_beta(k + a, Nd - k + b) - log_beta(a, b))
    Ak, Bk = a + k, b + Nd - k
    mean, var = Ak / (Ak + Bk), Ak * Bk / ((Ak + Bk) ** 2 * (Ak + Bk + 1))
    E_var, E_mean, E_mean2 = E_var + P * var, E_mean + P * mean, E_mean2 + P * mean * mean
    over += P if var > prior_var + 1e-15 else 0.0
print(f"{prior_var:.5f} {E_var:.5f} {E_mean2 - E_mean ** 2:.5f} {over:.3f}")   # = ${F(D.prior,5)} ${F(D.Ev,5)} ${F(D.Vm,5)} ${F(above)}：前三个满足 先验 = 平均 + 方差`:`print(a, b)   # = ${pyNum(a)} ${pyNum(b)}：反常先验（a 或 b 为 0）的方差没有定义，这一步需要 a、b 都大于 0`}`],
[2,`# 第 3 步：三面骰子：Dirichlet 先验加上计数，就是后验（公式推演 3）
counts = np.array(${L(c)})   # 页面上这 N 次投掷，三个面各出现几次
post = counts + alpha
print(post / post.sum())   # = ${A(Ad.map(v=>v/a0))}：后验均值`],
[3,`# 第 4 步：伯努利写成指数族：自然参数 η，对 A(η) = ln(1 + e^η) 求导得到均值和方差（公式推演 4、5）
eta = log(mu / (1 - mu))
A_eta = lambda t: np.log1p(np.exp(t))
d = 1e-4   # 数值求导的步长
d1 = (A_eta(eta + d) - A_eta(eta - d)) / (2 * d)
d2 = (A_eta(eta + d) - 2 * A_eta(eta) + A_eta(eta - d)) / (d * d)
print(f"{eta:.3f} {d1:.4f} {d2:.4f}")   # = ${F(eta)} ${F(d1,4)} ${F(d2,4)}：η、一阶导 ≈ μ、二阶导 ≈ μ(1 − μ)`],
[4,`# 第 5 步：换参数 θ = ln(μ / (1 − μ)) 以后，“均匀”的先验不再均匀
${proper?`lo, hi = 1 / (1 + exp(2)), 1 / (1 + exp(-2))   # θ ∈ [−2, 2] 对应的 μ 区间
K = 20000
x = lo + (np.arange(K) + 0.5) * (hi - lo) / K   # 数值积分：中点法
pdf = np.exp((a - 1) * np.log(x) + (b - 1) * np.log(1 - x) - log_beta(a, b))
print(f"{np.sum(pdf) * (hi - lo) / K:.3f}")   # = ${F(P2)}：θ 落在 [−2, 2] 的概率`:`print(a, b)   # = ${pyNum(a)} ${pyNum(b)}：反常先验（a 或 b 为 0），无法归一化，也就算不出概率`}`]]};
const kdeStats=(D,w,K,off)=>{const H=kdeHist(D,w,off),hist=x=>{const b=H.find(q=>x>=q.a&&x<q.b);return b?b.p:0},xs=Array.from({length:481},(_,i)=>-.1+1.2*i/480),kn=xs.map(x=>kdeKnn(D,K,x));let integ=0;for(let i=0;i<480;i++)integ+=Math.min(1e6,(kn[i]+kn[i+1])/2)*1.2/480;
 return[H.length,kdeIse(hist),kdeIse(x=>kdeGauss(D,w,x)),kdeIse(x=>kdeBox(D,w,x)),kdeGauss(D,w,.3),kdeLoo(D,w),integ]};
CODES.kde=p=>{const n=Math.round(p.n),w=10**p.lw,K=Math.round(p.K),R=kdeRegion(p.x0,w,n),st=kdeStats(kdeData(state.seed,n),w,K,p.off);return[
[-1,`import numpy as np
from math import erf, sqrt
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
w = 10 ** ${pyNum(p.lw)}   # 平滑参数：直方图的 Δ、区域宽度 V、核宽度 h 都用它
N, K = ${n}, ${K}   # 样本数、近邻数
off = ${pyNum(p.off)}   # 直方图起点偏移（占 Δ 的比例）
x0 = ${pyNum(p.x0)}   # 估计位置

def p_true(x):   # 真实密度：两个高斯的混合（实际中不知道，这里用来打分）
    g = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (np.sqrt(2 * np.pi) * s)
    return 0.4 * g(x, 0.3, 0.07) + 0.6 * g(x, 0.7, 0.1)
first = rng.random(N) < 0.4   # 从真实密度抽 N 个样本
D = np.where(first, 0.3 + 0.07 * rng.standard_normal(N), 0.7 + 0.1 * rng.standard_normal(N))
grid = -0.3 + (np.arange(800) + 0.5) * 1.6 / 800
def ise(f):   # 积分平方误差 ∫(估计 − 真实)² dx
    return np.sum((f(grid) - p_true(grid)) ** 2) * 1.6 / 800`],
[0,`# 第 1 步：直方图：每个区间的密度 = 落入的个数 / (N Δ)（公式推演 1）
bins, counts = np.unique(np.floor((D - off * w) / w), return_counts=True)
def hist(x):
    j = np.floor((x - off * w) / w)
    return np.array([counts[bins == v].sum() for v in j]) / (N * w)
print(len(bins), f"{ise(hist):.3f}")   # 接近 页面上的 ${st[0]} ${F(st[1])}：有数据的区间数、积分平方误差`],
[1,`# 第 2 步：数点：宽 V 的区域里落入的比例 K/N 有多稳定（公式推演 2、3）
Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))
cdf_true = lambda x: 0.4 * Phi((x - 0.3) / 0.07) + 0.6 * Phi((x - 0.7) / 0.1)
V = w
P = cdf_true(x0 + V / 2) - cdf_true(x0 - V / 2)   # 落入区域的概率
print(f"{P:.4f} {P / V:.3f} {p_true(x0):.3f} {np.sqrt(P * (1 - P) / N) / V:.3f}")   # = ${F(R.P,4)} ${F(R.mean)} ${F(kdeTrue(p.x0))} ${F(R.sd)}：P、P/V、真实 p(x₀)、估计的标准差`],
[2,`# 第 3 步：Parzen 窗（方块核）和高斯核（公式推演 4）
def kde_gauss(x, h=w):
    return np.exp(-(x[:, None] - D) ** 2 / (2 * h * h)).sum(axis=1) / (N * np.sqrt(2 * np.pi) * h)
def parzen(x, h=w):
    return (np.abs(x[:, None] - D) <= h / 2).sum(axis=1) / (N * h)
print(f"{ise(kde_gauss):.3f} {ise(parzen):.3f} {kde_gauss(np.array([0.3]))[0]:.3f}")   # 接近 页面上的 ${F(st[2])} ${F(st[3])} ${F(st[4])}：两种核的误差、高斯核在 x = 0.3 处的值`],
[3,`# 第 4 步：不知道真实密度时，用留一法选 h：每个点用其余 N − 1 个点来估计
Kmat = np.exp(-(D[:, None] - D) ** 2 / (2 * w * w))
np.fill_diagonal(Kmat, 0)   # 去掉自己
loo = np.mean(np.log(np.maximum(Kmat.sum(axis=1) / ((N - 1) * np.sqrt(2 * np.pi) * w), 1e-300)))
print(f"{loo:.3f}")   # 接近 页面上的 ${F(st[5])}：当前 h 的留一法平均对数似然；换几个 h，取最大的那个`],
[4,`# 第 5 步：K 近邻密度：包住 K 个点的区间宽度当作 V（公式推演 3、5）
xs = -0.1 + 1.2 * np.arange(481) / 480
r = np.sort(np.abs(xs[:, None] - D), axis=1)[:, min(K, N) - 1]   # 到第 K 近的样本的距离
with np.errstate(divide='ignore'):
    knn = K / (N * 2 * r)
integ = np.sum(np.minimum(1e6, (knn[:-1] + knn[1:]) / 2)) * 1.2 / 480
print(f"{integ:.2f}")   # 接近 页面上的 ${F(st[6],2)}：积分不等于 1，K 近邻密度不是真正的概率密度`]]};
CODE_NEAR.kde=p=>{const n=Math.round(p.n),w=10**p.lw,K=Math.round(p.K),b=simBounds(s=>kdeStats(kdeData(s,n),w,K,p.off),120);return[[b[0],b[1]],[b[2],b[3],b[4]],[b[5]],[b[6]]]};
