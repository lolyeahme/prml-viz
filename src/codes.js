// Code tab programs, one per topic (inserted into src/app.js at the CODES_JS marker by scripts/build.cjs).
// CODES[module](params) returns sections [step, text]; step -1 belongs to every step, otherwise the section is highlighted on that step.
// Every print line ends with a comment. "# = ..." states the exact output (format numbers with pyFix, which rounds like NumPy).
// "# 接近 ..." marks output that depends on random numbers; CODE_NEAR[module](params) gives, for each such print in order,
// bounds [lo, hi] for its numbers (the last bound repeats for the remaining numbers); a list that starts with a word (such as '发散') also accepts exactly that word as the output.
// tests/browser.cjs runs every program with Python + NumPy and checks both kinds of comment.
const pyNum=v=>{const t=String(+(+v).toFixed(6));return /[.e]/.test(t)?t:t+'.0'};
// Like fmt, but an exact tie rounds to even, as NumPy and Python print it (0.5625 -> 0.562).
const pyFix=(x,d=3)=>{const s=fmt(x,d),e=Math.abs(x).toFixed(100),i=e.indexOf('.')+1+d;if(!/^50*$/.test(e.slice(i))||+e[i-1-(d?0:1)]%2)return s;return(x<0?'-':'')+e.slice(0,d?i:i-1)};
const CODES={},CODE_NEAR={};
// Helpers: F(x) formats like Python's f"{x:.3f}", E3(x) like f"{x:.3e}"; A([..]) like a NumPy array printed with 3 decimals; L([..]) writes numbers as a Python list.
const E3=x=>{const [m,e]=x.toExponential(3).split('e');return m+'e'+(e[0]==='-'?'-':'+')+String(Math.abs(+e)).padStart(2,'0')},F=(x,d=3)=>pyFix(x,d),A=(xs,d=3)=>'('+xs.map(x=>pyFix(x,d)).join(', ')+')',L=xs=>'['+xs.map(pyNum).join(', ')+']',r4=x=>+(+x).toFixed(4);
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
CODES.blr=p=>{const n=Math.round(p.n),M=Math.round(p.M),seed=state.seed,rd=D=>D.map(d=>({x:r4(d.x),t:r4(d.t)})),Dl=rd(blrData(seed,'line',Math.max(n,1)).slice(0,n)),Ds=rd(blrData(seed,'sin',25)),Dn=Ds.slice(0,n),Dg=blrData(seed,'grid',10).map(d=>({x:d.x,t:r4(d.t)}));
 const P1=blrPost(Dl,'line',BLR_A,BLR_B),sd=[0,1].map(i=>Math.sqrt(P1.S[i][i])),P2=blrPost(Dn,'gauss',BLR_A,BLR_B),P3=blrPost(Dn,'gaussb',BLR_A,BLR_B),kd=Dn.map(d=>blrKernel(P3,p.x0,d.x)),
  rows=Array.from({length:10},(_,k)=>blrEvidence(Dg,k,BLR_PA,BLR_PB)),best=rows.reduce((b,r,k)=>r.lnEv>rows[b].lnEv?k:b,0),eig=blrEig(blrPost(Ds,'gauss',1,BLR_B).G),Rn=blrEvidence(Ds,'gauss',Math.exp(p.lna),BLR_B,eig),it=blrAlphaIter(Ds,'gauss',BLR_B,1,200,eig);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
N = ${n}   # 数据点数
x0 = ${pyNum(p.x0)}   # 预测位置
M = ${M}   # 多项式阶数（第 4 步）
alpha_now = np.exp(${pyNum(p.lna)})   # 先验精度 α（第 5 步）
alpha, beta = 2.0, 25.0   # 前三步用的先验精度 α 和噪声精度 β（噪声标准差 0.2）

def posterior(Phi, t, alpha, beta):   # 后验 N(w | m_N, S_N)（公式推演 1）
    S = np.linalg.inv(alpha * np.eye(Phi.shape[1]) + beta * Phi.T @ Phi)
    return beta * S @ Phi.T @ t, S

centers = np.arange(9) / 8   # 9 个高斯基函数的中心，宽度 0.1
def gauss_basis(x, bias=False):
    G = np.exp(-(np.asarray(x, dtype=float)[:, None] - centers) ** 2 / (2 * 0.1 ** 2))
    return np.column_stack([np.ones(len(G)), G]) if bias else G

# 页面上的数据（保留 4 位小数）：真实曲线 sin(2πx) 加上标准差 0.2 的噪声
x_sin = np.array(${L(Ds.map(d=>d.x))})
t_sin = np.array(${L(Ds.map(d=>d.t))})`],
[0,`# 第 1 步：直线 t = w₀ + w₁x：逐点加入数据，后验越来越集中（真实参数 −0.3、0.5）
x_line = np.array(${L(Dl.map(d=>d.x))})   # 页面上的前 N 个点
t_line = np.array(${L(Dl.map(d=>d.t))})
m, S = posterior(np.column_stack([np.ones(len(x_line)), x_line]), t_line, alpha, beta)
sd = np.sqrt(np.diag(S))
print(m, sd, f"{S[0, 1] / (sd[0] * sd[1]):.2f}")   # = ${A(P1.m)} ${A(sd)} ${F(P1.S[0][1]/(sd[0]*sd[1]),2)}：后验均值 (w₀, w₁)、标准差、相关系数`],
[1,`# 第 2 步：预测分布：σ_N²(x) = 1/β + φ(x)ᵀ S_N φ(x)，离数据和基函数越远越不确定（公式推演 2、3）
m, S = posterior(gauss_basis(x_sin[:N]), t_sin[:N], alpha, beta)
F = gauss_basis([0.5, 1.25])
print(np.sqrt(1 / beta + np.sum(F @ S * F, axis=1)))   # = ${A([.5,1.25].map(x=>Math.sqrt(blrPredict(P2,x).v)))}：σ_N(0.5) 和 σ_N(1.25)`],
[2,`# 第 3 步：等价核：预测均值 = 各个标签 tₙ 的加权和，权重 k(x₀, xₙ) = β φ(x₀)ᵀ S_N φ(xₙ)
Phi = gauss_basis(x_sin[:N], bias=True)
m, S = posterior(Phi, t_sin[:N], alpha, beta)
f0 = gauss_basis([x0], bias=True)[0]
k = beta * f0 @ S @ Phi.T   # 每个数据点的权重
print(f"{k.sum():.3f} {k @ t_sin[:N]:.3f} {f0 @ m:.3f}")   # = ${F(kd.reduce((s,v)=>s+v,0))} ${F(kd.reduce((s,v,i)=>s+v*Dn[i].t,0))} ${F(blrPredict(P3,p.x0).mean)}：权重之和、加权和、预测均值（后两个相等）`],
[3,`# 第 4 步：模型证据：在 10 个等距点上比较 0…9 阶多项式（α = 0.005，β = 11.1）（公式推演 4）
x10 = np.arange(10) / 9
t10 = np.array(${L(Dg.map(d=>d.t))})   # 页面上的数据，噪声标准差 0.3
def log_evidence(order, a=5e-3, b=11.1):
    Phi = np.vander(x10, order + 1, increasing=True)   # 基函数 1, x, …, x^M
    m, S = posterior(Phi, t10, a, b)
    ed = np.sum((t10 - Phi @ m) ** 2)
    fit = len(x10) / 2 * np.log(b / (2 * np.pi)) - b / 2 * ed   # 拟合得分
    ln_ev = (order + 1) / 2 * np.log(a) + fit - a / 2 * m @ m + np.linalg.slogdet(S)[1] / 2
    return ln_ev, fit
ln_ev, fit = log_evidence(M)
print(f"{ln_ev:.2f} {fit:.2f} {ln_ev - fit:.2f}")   # = ${F(rows[M].lnEv,2)} ${F(rows[M].fit,2)} ${F(rows[M].pen,2)}：对数证据 = 拟合得分 + 惩罚
print(max(range(10), key=lambda o: log_evidence(o)[0]))   # = ${best}：证据最大的阶数`],
[4,`# 第 5 步：证据近似：反复令 α ← γ / m_Nᵀm_N，让数据自己选 α（公式推演 5）
Phi = gauss_basis(x_sin)   # 全部 25 个点
lam = np.linalg.eigvalsh(beta * Phi.T @ Phi)
def gamma_and_mm(a):
    m, S = posterior(Phi, t_sin, a, beta)
    return np.sum(lam / (a + lam)), m @ m   # 有效参数个数 γ，以及 m_Nᵀm_N
print(f"{gamma_and_mm(alpha_now)[0]:.2f}")   # = ${F(Rn.gamma,2)}：当前 α 下的 γ
a = 1.0
for _ in range(200):
    g, mm = gamma_and_mm(a)
    a_new = g / mm
    converged = abs(np.log(a_new / a)) < 1e-10
    a = a_new
    if converged:
        break
print(f"{np.log(a):.2f} {gamma_and_mm(a)[0]:.2f}")   # = ${F(Math.log(it.alpha),2)} ${F(blrEvidence(Ds,'gauss',it.alpha,BLR_B,eig).gamma,2)}：迭代得到的 ln α̂ 和 γ̂`]]};
CODES.classification=p=>{const th=classTheory(p),D=classData(p,state.seed).map(q=>({x:r4(q.x),t:q.t})),x1=D.filter(q=>q.t).map(q=>q.x),x2=D.filter(q=>!q.t).map(q=>q.x),lam=classLambda(p),fr=logisticFit(D,lam),
 miss=D.filter(q=>q.t&&q.x<th.xstar).length,fa=D.filter(q=>!q.t&&q.x>=th.xstar).length;return[
[-1,`import numpy as np
from math import erf, sqrt, log
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
gap, sigma = ${pyNum(p.gap)}, ${pyNum(p.sigma)}   # 类均值差 μ₁ − μ₂（μ₂ = 0）、共同标准差 σ
tau = ${pyNum(p.threshold)}   # 判定阈值 τ
prior = ${pyNum(p.prior)}   # 先验 π₁ = P(C₁)
lam = ${lam?pyNum(lam):'0.0'}   # 拟合正则化 λ${lam?'':'（滑块在最左端：不加正则化）'}

# 页面上的样本（保留 4 位小数）：接触 C₁ 的读数来自 N(μ₁, σ²)，未接触 C₂ 的来自 N(0, σ²)
x1 = np.array(${L(x1)})
x2 = np.array(${L(x2)})
x = np.concatenate([x1, x2])
t = np.concatenate([np.ones(len(x1)), np.zeros(len(x2))])   # 标签：接触为 1，未接触为 0`],
[0,`# 第 1 步：两类读数各有自己的分布，重叠多少看类间距和标准差之比
print(f"{gap / sigma:.2f}", len(x1), len(x2))   # = ${F(p.gap/p.sigma,2)} ${x1.length} ${x2.length}：(μ₁ − μ₂)/σ，以及两类的样本数`],
[1,`# 第 2 步：同方差高斯代入贝叶斯定理，二次项抵消，后验 = sigmoid(w x + w₀)（公式推演 1、2）
w = gap / sigma ** 2
w0 = -gap ** 2 / (2 * sigma ** 2) + log(prior / (1 - prior))
print(f"{w:.2f} {w0:.2f} {-w0 / w:.2f}")   # = ${F(th.w,2)} ${F(th.w0,2)} ${F(-th.w0/th.w,2)}：斜率 w、偏置 w₀、后验为 0.5 的读数`],
[2,`# 第 3 步：后验 ≥ τ 就判为接触，边界 x* 满足 w x* + w₀ = ln(τ / (1 − τ))（公式推演 3）
x_star = (log(tau / (1 - tau)) - w0) / w
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))   # 标准正态分布函数
miss = prior * Phi((x_star - gap) / sigma)   # 接触却判成未接触
false_alarm = (1 - prior) * (1 - Phi(x_star / sigma))   # 未接触却判成接触
print(f"{x_star:.2f} {100 * miss:.1f}% {100 * false_alarm:.1f}%")   # = ${F(th.xstar,2)} ${F(100*th.miss,1)}% ${F(100*th.falseAlarm,1)}%：判定边界、漏判率、误报率
print(np.sum(x1 < x_star), np.sum(x2 >= x_star))   # = ${miss} ${fa}：样本里漏判和误报的个数`],
[3,`# 第 4 步：不估计两类分布，直接用牛顿法最小化交叉熵 + (λ/2) w²，拟合 sigmoid(w x + w₀)（公式推演 4、5）
def cross_entropy(w0, w):   # 平均交叉熵，用 logaddexp 计算，不会出现 log(0)
    a = w * x + w0
    return np.mean(np.where(t == 1, np.logaddexp(0, -a), np.logaddexp(0, a)))
def fit(lam):
    b = np.zeros(2)   # (w₀, w)，从 0 开始
    Phi = np.column_stack([np.ones(len(x)), x])
    obj = lambda b: len(x) * cross_entropy(*b) + lam / 2 * b[1] ** 2
    for _ in range(100):
        y = 1 / (1 + np.exp(-(Phi @ b)))
        g = Phi.T @ (y - t) + lam * np.array([0, b[1]])   # 梯度
        H = Phi.T @ (Phi * (y * (1 - y))[:, None]) + lam * np.diag([0, 1])   # 黑塞矩阵
        d = np.linalg.solve(H, g)
        step = 1.0
        while obj(b - step * d) > obj(b) + 1e-12 and step > 1e-6:   # 目标变大就缩短步长
            step /= 2
        b = b - step * d
        if np.sum(np.abs(step * d)) < 1e-10:
            break
    return b
separable = x2.max() < x1.min()   # 两类能否被一个阈值完全分开
${fr.finite?`w0_hat, w_hat = fit(lam)
print(f"{w_hat:.2f} {w0_hat:.2f} {cross_entropy(w0_hat, w_hat):.3f} {cross_entropy(w0, w):.3f}")   # = ${F(fr.w,2)} ${F(fr.w0,2)} ${F(crossEntropy(D,fr.w,fr.w0),3)} ${F(crossEntropy(D,th.w,th.w0),3)}：估计的 w、w₀，平均交叉熵（拟合 / 理论）`:`print(separable)   # = True：完全可分且 λ = 0，交叉熵可以无限接近 0，w 没有有限的最优值，所以这里不拟合`}`],
[4,`# 第 5 步：完全可分时把曲线越拉越陡，交叉熵越来越小，w 趋于无穷；加上 λ 就有了有限解
print(separable)   # = ${classSeparable(D)?'True':'False'}：样本是否完全可分
ks = [1, 4, 16]   # 保持边界不动，把理论曲线的 w 和 w₀ 同时放大 k 倍
print(" ".join(f"{cross_entropy(k * w0, k * w):.4f}" for k in ks))   # = ${[1,4,16].map(k=>F(crossEntropy(D,k*th.w,k*th.w0),4)).join(' ')}：变陡后的交叉熵；${crossEntropy(D,16*th.w,16*th.w0)<crossEntropy(D,th.w,th.w0)?'理论边界正好把样本完全分开，曲线越陡交叉熵越小':'有样本落在理论边界错误的一侧，曲线越陡罚得越重，交叉熵上升'}`]]};
CODES.lincls=p=>{const seed=state.seed,out=Math.round(p.out),rd=D=>D.map(q=>({...q,x:[r4(q.x[0]),r4(q.x[1])]})),XY=D=>'['+D.map(q=>'['+pyNum(q.x[0])+', '+pyNum(q.x[1])+']').join(', ')+']',C=D=>'['+D.map(q=>q.c).join(', ')+']',
 D1=rd(lcLsData(seed,out)),a=lcLeastSq(D1),b=lcLogistic(D1),D2=rd(lcFiData(seed)),Fi=lcFisher(D2),Jc=lcJ(D2,Fi,p.ang),af=lcAng(Fi.w),Jf=lcJ(D2,Fi,af),
 D3=rd(lcPcData(seed)),P3=lcPerceptron(D3,LC_W0,1000),N3=lcNovikoff(D3),k3=Math.min(Math.round(p.t),P3.hist.length-1),D4=rd(lcXorData(seed)),raw=lcPerceptron(D4,[0,0,0],LC_U),sq=lcPerceptron(D4,[0,0,0,0],LC_U,true),k4=Math.min(Math.round(p.t),raw.hist.length-1),Lp=lcLaplace(p.k);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
n_out = ${out}   # 额外的远处点（第 1 步）
theta = ${pyNum(p.ang)}   # 投影方向角，单位度（第 2 步）
T = ${Math.round(p.t)}   # 感知机更新次数（第 3、4 步）
k = ${pyNum(p.k)}   # σ(kz + 4) 中的 k（第 5 步）

def aug(X):   # 每个点前面补 1，φ = (1, x₁, x₂)
    return np.column_stack([np.ones(len(X)), X])
def errors(w, X, c):   # w·φ > 0 判为第 1 类，数一数分错几个
    return int(np.sum((aug(X) @ w > 0) != (c == 1)))
def angle(v):   # 法向量的角度，折算到 (−90°, 90°]
    a = np.degrees(np.arctan2(v[1], v[0]))
    return a - 180 if a > 90 else a + 180 if a <= -90 else a`],
[0,`# 第 1 步：最小二乘把 ±1 当回归目标，远处“分得很对”的点也会把分界线拉偏；logistic 回归几乎不受影响（公式推演 1）
X1 = np.array(${XY(D1)})   # 页面上的点（保留 4 位小数），最后 n_out 个是远处的点
c1 = np.array(${C(D1)})
Phi = aug(X1)
w_ls = np.linalg.solve(Phi.T @ Phi, Phi.T @ np.where(c1 == 1, 1.0, -1.0))
w_lr = np.zeros(3)
for _ in range(50):   # logistic 回归：牛顿法，斜率上加很小的惩罚 0.01|w|²/2
    y = 1 / (1 + np.exp(-(Phi @ w_lr)))
    g = Phi.T @ (y - c1) + 0.01 * w_lr * [0, 1, 1]
    H = Phi.T @ (Phi * (y * (1 - y))[:, None]) + np.diag([1e-9, 0.01, 0.01])
    d = np.linalg.solve(H, g)
    w_lr -= d
    if np.linalg.norm(d) < 1e-12:
        break
print(errors(w_ls, X1, c1), errors(w_lr, X1, c1), f"{angle(w_ls[1:]):.1f} {angle(w_lr[1:]):.1f}")   # = ${lcErrs(D1,a)} ${lcErrs(D1,b)} ${F(lcAng([a[1],a[2]]),1)} ${F(lcAng([b[1],b[2]]),1)}：分错个数和法向角度（最小二乘 / logistic）`],
[1,`# 第 2 步：Fisher 判别：找投影方向，让两类投影后中心离得远、各自又挤得紧（公式推演 2）
X2 = np.array(${XY(D2)})
c2 = np.array(${C(D2)})
m0, m1 = X2[c2 == 0].mean(axis=0), X2[c2 == 1].mean(axis=0)
S_W = sum(np.outer(x - (m1 if c else m0), x - (m1 if c else m0)) for x, c in zip(X2, c2))   # 类内散度矩阵
def J(deg):   # 方向角 deg 上的 Fisher 准则和中点阈值下的分错个数
    w = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    p0, p1 = w @ m0, w @ m1
    pred = (X2 @ w - (p0 + p1) / 2) * np.sign(p1 - p0) > 0
    return (w @ (m1 - m0)) ** 2 / (w @ S_W @ w), int(np.sum(pred != (c2 == 1)))
w_f = np.linalg.solve(S_W, m1 - m0)   # Fisher 方向 ∝ S_W⁻¹(m₁ − m₀)
print(f"{J(theta)[0]:.3f}", J(theta)[1], f"{angle(w_f):.1f} {J(angle(w_f))[0]:.3f}")   # = ${F(Jc.J)} ${Jc.err} ${F(af,1)} ${F(Jf.J)}：当前方向的 J 和分错个数，Fisher 方向的角度和 J`],
[2,`# 第 3 步：感知机：轮流检查每个点，分错就令 w ← w + tφ，直到全部分对（公式推演 3）
X3 = np.array(${XY(D3)})
c3 = np.array(${C(D3)})
def perceptron(Phi, t, w, max_updates):
    history = [w.copy()]
    i = clean = 0   # clean：连续分对的点数
    while len(history) - 1 < max_updates and clean < len(t):
        n = i % len(t)
        if (w @ Phi[n]) * t[n] <= 0:   # 分错了（或正好在线上）
            w = w + t[n] * Phi[n]
            history.append(w.copy())
            clean = 0
        else:
            clean += 1
        i += 1
    return history, clean >= len(t)
t3 = np.where(c3 == 1, 1.0, -1.0)
hist, ok = perceptron(aug(X3), t3, np.array([0.0, 1.0, 0.0]), 1000)
print(min(T, len(hist) - 1), errors(hist[min(T, len(hist) - 1)], X3, c3), len(hist) - 1)   # = ${k3} ${lcErrs(D3,P3.hist[k3].w)} ${P3.hist.length-1}：已更新次数、当前分错个数、全部分对共需更新`],
[2,`# 收敛定理：更新次数不超过 (R/γ)²，γ 是最好的分界面留出的最小间隔
R = np.max(np.linalg.norm(aug(X3), axis=1))
F = aug(X3) * t3[:, None]
def margin(a, b):   # 单位向量 w 由两个角度给出
    return np.min(F @ [np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
best = max(((margin(-np.pi / 2 + np.pi * i / 90, 2 * np.pi * j / 180), -np.pi / 2 + np.pi * i / 90, 2 * np.pi * j / 180)
            for i in range(91) for j in range(180)), key=lambda r: r[0])   # 先在网格上找
st = np.pi / 90
for _ in range(40):   # 再在附近细找
    improved = False
    for da, db in [(st, 0), (-st, 0), (0, st), (0, -st)]:
        g = margin(best[1] + da, best[2] + db)
        if g > best[0]:
            best, improved = (g, best[1] + da, best[2] + db), True
    if not improved:
        st /= 2
print(f"{(R / best[0]) ** 2:.1f}")   # = ${F(N3.bound,1)}：上界 (R/γ)²`],
[3,`# 第 4 步：异或：没有一条直线能分开，感知机永远停不下来；加一个特征 x₁x₂ 就能分开
X4 = np.array(${XY(D4)})
c4 = np.array(${C(D4)})
t4 = np.where(c4 == 1, 1.0, -1.0)
hist, _ = perceptron(aug(X4), t4, np.zeros(3), ${LC_U})
errs = [int(np.sum(t4 * (aug(X4) @ w) <= 0)) for w in hist]   # 和感知机一样，正好在线上也算分错
hist_sq, ok_sq = perceptron(np.column_stack([aug(X4), X4[:, 0] * X4[:, 1]]), t4, np.zeros(4), ${LC_U})
print(errs[min(T, len(hist) - 1)], min(errs), len(hist_sq) - 1 if ok_sq else "未收敛")   # = ${raw.hist[k4].err} ${Math.min(...raw.hist.map(q=>q.err))} ${sq.converged?sq.hist.length-1:'未收敛'}：当前分错个数、前 ${LC_U} 次更新中最少分错、加上 x₁x₂ 后全部分对所需更新`],
[4,`# 第 5 步：拉普拉斯近似：在众数 z₀ 处把 ln f 展开到二次项，用高斯 N(z₀, 1/A) 代替 f(z) = exp(−z²/2)σ(kz + 4)（公式推演 4、5）
ln_f = lambda z: -z ** 2 / 2 - np.logaddexp(0, -(k * z + 4))
sig = lambda a: 1 / (1 + np.exp(-a))
z0 = 0.0
for _ in range(100):   # 牛顿法找众数：ln f 的导数为 0
    s = sig(k * z0 + 4)
    d = (-z0 + k * (1 - s)) / (-1 - k * k * s * (1 - s))
    z0 -= d
    if abs(d) < 1e-14:
        break
s = sig(k * z0 + 4)
A = 1 + k * k * s * (1 - s)   # −(ln f)″ 在 z₀ 处的值
z = -10 + (np.arange(40000) + 0.5) * 20 / 40000   # 在 [−10, 10] 上数值积分，得到真实的值
p = np.exp(ln_f(z)) * 20 / 40000
Z = p.sum()
mean = (p * z).sum() / Z
sd = np.sqrt((p * z * z).sum() / Z - mean ** 2)
print(f"{z0:.3f} {mean:.3f} {1 / np.sqrt(A):.3f} {sd:.3f}")   # = ${F(Lp.z0)} ${F(Lp.mean)} ${F(1/Math.sqrt(Lp.A))} ${F(Lp.sd)}：众数 / 真实均值，近似标准差 / 真实标准差
print(f"{np.exp(ln_f(z0)) * np.sqrt(2 * np.pi / A):.3f} {Z:.3f}")   # = ${F(Lp.ZL)} ${F(Lp.Z)}：归一化常数（近似 / 真实）`]]};
CODES.descent=p=>{const g=descentGeometry(p),H=g.H,K=Math.round(p.iter),B=clamp(Math.round(p.batch),1,20),
 gd=()=>{let w=DESCENT_START.slice(),div=false;for(let k=0;k<K;k++){const gr=descentGradient(H,w);w=[w[0]-p.rate*gr[0],w[1]-p.rate*gr[1]];if(!(Math.hypot(w[0]-1,w[1]-2)<1e6)){div=true;break}}return{w,div}},R=gd(),ex=descentExcess(H,R.w),gr=descentGradient(H,R.w),
 sgd=s=>{const r=descentRun(p,s),d=Math.hypot(r.w[0]-1,r.w[1]-2),e=descentExcess(H,r.w);return r.diverged||!(e<1e12)?null:[d,e]},run=descentRun(p,state.seed),pd=sgd(state.seed),ep=K*B/20;
 const res=(R,ex,gr)=>R.div?'发散':A(R.w)+' '+E3(ex)+' '+E3(Math.hypot(gr[0],gr[1]));return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
eta = ${pyNum(p.rate)}   # 学习率 η
K = ${K}   # 迭代次数
xbar = ${pyNum(p.xbar)}   # 读数均值
B = ${B}   # 每次更新的样本数（第 5 步）
noise = ${pyNum(p.noise)}   # 数据噪声标准差

# 拟合直线 t = w₀ + w₁x。20 个读数的标准差是 0.5，所以 Hessian 正好是下面这个矩阵（公式推演 1）
H = np.array([[1.0, xbar], [xbar, xbar ** 2 + 0.25]])
w_hat = np.array([1.0, 2.0])   # 本页的数据经过构造，最小点正好是 (1, 2)
excess = lambda w: 0.5 * (w - w_hat) @ H @ (w - w_hat)   # E − E*，误差是 w 的二次函数（公式推演 2）

def gradient_descent(K):   # 整批梯度下降：梯度 = H(w − ŵ)
    w = np.array([-1.0, -1.0])   # 起点
    for _ in range(K):
        w = w - eta * H @ (w - w_hat)
        if not np.linalg.norm(w - w_hat) < 1e6:
            return w, True   # 发散了
    return w, False`],
[0,`# 第 1 步：沿着负梯度一步一步往下走
w, diverged = gradient_descent(K)
print("发散" if diverged else f"{w} {excess(w):.3e} {np.linalg.norm(H @ (w - w_hat)):.3e}")   # = ${res(R,ex,gr)}${R.div?'':'：第 K 步的参数、E − E*、梯度长度'}`],
[1,`# 第 2 步：等高线是椭圆，长短轴由 Hessian 的特征值决定（公式推演 3）
lam2, lam1 = np.linalg.eigvalsh(H)   # 从小到大
print(f"{lam1:.3f} {lam2:.3f} {np.sqrt(lam1 / lam2):.2f}")   # = ${F(g.l1)} ${F(g.l2)} ${F(Math.sqrt(g.kappa),2)}：两个特征值、长短半轴之比`],
[2,`# 第 3 步：每个特征方向上的偏差每步乘以 1 − ηλ，绝对值小于 1 才会收敛（公式推演 4）
print(f"{1 - eta * lam1:.2f} {1 - eta * lam2:.2f} {2 / lam1:.3f}")   # = ${F(1-p.rate*g.l1,2)} ${F(1-p.rate*g.l2,2)} ${F(g.etaMax)}：两个收缩因子、学习率上限 2/λ₁`],
[3,`# 第 4 步：条件数 κ = λ₁/λ₂ 越大，山谷越狭长，最好的固定学习率也只能收缩得很慢（公式推演 5）
print(f"{lam1 / lam2:.1f} {2 / (lam1 + lam2):.3f}")   # = ${F(g.kappa,1)} ${F(g.etaBest)}：条件数、最佳固定学习率 η*
print("发散" if diverged else f"{excess(w):.3e}")   # = ${R.div?'发散':E3(ex)+'：第 K 步的 E − E*'}`],
[4,`# 第 5 步：随机梯度下降：每次只用 B 个样本的平均梯度，每轮开始时打乱顺序
N = 20
z = (np.arange(N) - (N - 1) / 2) * 0.5 / np.sqrt((N * N - 1) / 12)   # 标准差正好 0.5
e = noise * rng.standard_normal(N)
e -= e.mean()
e -= (e @ z) / (z @ z) * z   # 去掉噪声里能被直线解释的部分，最小点就保持在 (1, 2)
x = xbar + z
t = 1 + 2 * x + e
w, order, pos, diverged = np.array([-1.0, -1.0]), [], N, False
for _ in range(K):
    idx = []
    for _ in range(min(B, N)):
        if pos >= N:   # 用完一轮，重新打乱
            order, pos = rng.permutation(N), 0
        idx.append(order[pos])
        pos += 1
    res = t[idx] - w[0] - w[1] * x[idx]
    w = w + eta * np.array([res.mean(), (res * x[idx]).mean()])
    if not np.linalg.norm(w - w_hat) < 1e6:
        diverged = True
        break
print(f"{K * min(B, N) / N:.1f}")   # = ${F(ep,1)}：用掉的样本轮数（epoch）
print("发散" if diverged or not excess(w) < 1e12 else f"{np.linalg.norm(w - w_hat):.3e} {excess(w):.3e}")   # 接近 ${pd?'页面上的 '+E3(pd[0])+' 和 '+E3(pd[1])+'（离最小点的距离、E − E*）':'发散（页面上这组设置发散了）'}；打乱的顺序和噪声是随机的，数值会有出入`]]};
CODE_NEAR.descent=p=>{const H=descentHessian(p.xbar),runs=Array.from({length:200},(_,i)=>{const r=descentRun(p,5000+i),e=descentExcess(H,r.w);return r.diverged||!(e<1e12)?null:[Math.hypot(r.w[0]-1,r.w[1]-2),e]}),ok=runs.filter(Boolean),nd=runs.length-ok.length;
 if(!ok.length)return[['发散']];const b=ok[0].map((_,j)=>{const xs=ok.map(r=>r[j]).sort((a,b)=>a-b);return[xs[0]/3-1e-3,xs[xs.length-1]*3+1e-3]});return[nd?['发散',...b]:b]};
// Code tab helper: the page's training loop (nnRun) on the rounded data the program embeds, from a given initial net.
const nnCodeRun=(D,net0,rate,K=NN_MAX,th=nnTanh)=>{const M=net0.w.length,net=nnCopy(net0),N=D.train.length,snaps=new Map();let diverged=0;const rec=k=>snaps.set(k,{net:nnCopy(net),train:2*nnLoss(net,D.train),valid:2*nnLoss(net,D.valid)});rec(0);
 for(let k=1;k<=K;k++){const gw=Array(M).fill(0),gb=Array(M).fill(0),gv=Array(M).fill(0);let gc=0;for(const q of D.train){const z=net.w.map((w,j)=>th(w*q.x+net.b[j]));let y=net.c;for(let j=0;j<M;j++)y+=net.v[j]*z[j];const dk=y-q.y;gc+=dk/N;for(let j=0;j<M;j++){gv[j]+=dk*z[j]/N;const dj=(1-z[j]*z[j])*net.v[j]*dk;gw[j]+=dj*q.x/N;gb[j]+=dj/N}}
  let big=Math.abs(net.c-=rate*gc);for(let j=0;j<M;j++){net.w[j]-=rate*gw[j];net.b[j]-=rate*gb[j];net.v[j]-=rate*gv[j];big=Math.max(big,Math.abs(net.w[j]),Math.abs(net.b[j]),Math.abs(net.v[j]))}if(!(big<1e6)){diverged=k;break}if(NN_MARK.has(k))rec(k)}return{snaps,diverged}};
const nnCodeData=(p,seed)=>{const raw=regressionData(p,seed),rd=d=>d.map(q=>({x:r4(q.x),y:r4(q.y)})),ri=n=>({w:n.w.map(r4),b:n.b.map(r4),v:n.v.map(r4),c:0});return{D:{train:rd(raw.train),valid:rd(raw.valid)},nets:[0,1,2,3,4].map(i=>ri(nnInit(p.M,p.init+i)))}};
const nnCodeAll=p=>{const key='code'+[p.M,p.rate,p.n,p.noise,p.init,state.seed].join();return lcCached(key,()=>{const {D,nets}=nnCodeData(p,state.seed);return{D,nets,runs:nets.map(n=>nnCodeRun(D,n,p.rate))}})};
// Bounds for "接近": long runs at a large learning rate amplify last-digit differences (NumPy's tanh is not the page's),
// so the same training is repeated with Math.tanh and with tiny changes to the initial weights; the spread of these runs sets the bounds.
const nnCodeEnv=p=>lcCached('env'+[p.M,p.rate,p.n,p.noise,p.init,p.logiter,state.seed].join(),()=>{const k=nnK(p),{D,nets,runs}=nnCodeAll(p),vary=(n,d)=>({w:n.w.map(v=>v*(1+d)),b:n.b.map(v=>v*(1-d)),v:n.v.map(v=>v*(1+d)),c:0}),
 alt=(n,K)=>[nnCodeRun(D,n,p.rate,K,Math.tanh),nnCodeRun(D,vary(n,1e-12),p.rate,K,Math.tanh),nnCodeRun(D,vary(n,-1e-12),p.rate,K,Math.tanh)];return{k,D,main:[runs[0],...alt(nets[0],NN_MAX)],all:nets.map((n,i)=>[runs[i],...alt(n,k)])}});
CODES.nn=p=>{const k=nnK(p),M=p.M,{D,nets,runs}=nnCodeAll(p),run=runs[0],s=run.snaps.get(k),eps=10**p.logeps,div=`发散（第 ${run.diverged} 次迭代）`,
 net=s&&s.net,bp=s&&nnBackprop(net,D.train),gb=s&&nnFlat(bp.g),j=s?net.w.reduce((m,_,i)=>Math.abs(bp.g.w[i])>Math.abs(bp.g.w[m])?i:m,0):0,gc=s&&nnNumGrad(net,D.train,eps,true),gf=s&&nnNumGrad(net,D.train,eps,false),
 rel=g=>Math.hypot(...g.map((x,i)=>x-gb[i]))/Math.max(Math.hypot(...gb),1e-300),ks=[...run.snaps.keys()],best=ks.reduce((b,q)=>run.snaps.get(q).valid<run.snaps.get(b).valid?q:b,ks[0]),ok=runs.map(r=>r.snaps.get(k)).filter(Boolean),rg=key=>ok.length?F(Math.min(...ok.map(q=>q[key])))+' '+F(Math.max(...ok.map(q=>q[key]))):'';return[
[-1,`import numpy as np
from math import factorial
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
M = ${M}   # 隐单元个数
k = ${k}   # 迭代次数
eta = ${pyNum(p.rate)}   # 学习率 η
eps = 10 ** ${pyNum(p.logeps)}   # 差分步长 ε（第 3 步）

# 页面上的数据（保留 4 位小数）：t = sin(2πx) 加上标准差 ${pyNum(p.noise)} 的噪声
x = np.array(${L(D.train.map(q=>q.x))})   # 训练集，N = ${D.train.length}
t = np.array(${L(D.train.map(q=>q.y))})
xv = np.array(${L(D.valid.map(q=>q.x))})   # 验证集，100 个点
tv = np.array(${L(D.valid.map(q=>q.y))})
N = len(x)

# 两层网络：y(x) = Σⱼ vⱼ tanh(wⱼx + bⱼ) + c。初值编号 ${p.init}…${p.init+4} 的初始权重（页面上的，保留 4 位小数）
inits = [(np.array(${L(nets[0].w)}), np.array(${L(nets[0].b)}), np.array(${L(nets[0].v)}), 0.0)${nets.slice(1).map(n=>`,
         (np.array(${L(n.w)}), np.array(${L(n.b)}), np.array(${L(n.v)}), 0.0)`).join('')}]

def predict(net, x):
    w, b, v, c = net
    return np.tanh(np.outer(x, w) + b) @ v + c
def mse(net, x, t):
    return np.mean((predict(net, x) - t) ** 2)
def backprop(net):   # 反向传播：误差 E = MSE / 2 对全部参数的梯度（公式推演 1–4）
    w, b, v, c = net
    z = np.tanh(np.outer(x, w) + b)   # 隐单元输出 zⱼ
    d = z @ v + c - t   # 输出端误差信号 δ = y − t
    dj = (1 - z ** 2) * v * d[:, None]   # 隐单元误差信号 δⱼ = (1 − zⱼ²) vⱼ δ
    return dj.T @ x / N, dj.sum(axis=0) / N, z.T @ d / N, d.mean()
marks = sorted({round(10 ** (i * 0.05)) for i in range(81)})   # 记录误差的迭代次数，和滑块的取值一样
# 注意：NumPy 的 tanh 和页面的末位舍入不同，学习率大、迭代多时，这点差别会被放大，所以下面的结果写“接近”
def train(net, K):   # 整批梯度下降 K 次；返回网络、各记录点的 (次数, 训练 MSE, 验证 MSE)、发散时的迭代次数
    log = [(0, mse(net, x, t), mse(net, xv, tv))]
    for i in range(1, K + 1):
        net = tuple(p - eta * g for p, g in zip(net, backprop(net)))
        if not max(np.abs(np.concatenate(net[:3])).max(), abs(net[3])) < 1e6:
            return None, log, i
        if i in marks:
            log.append((i, mse(net, x, t), mse(net, xv, tv)))
    return net, log, 0
net, log, diverged = train(inits[0], k)`],
[0,`# 第 1 步：每个隐单元贡献一条 S 形曲线 vⱼ tanh(wⱼx + bⱼ)，加起来就是网络的输出
print(3 * M + 1, N)   # = ${3*M+1} ${D.train.length}：参数个数 W = 3M + 1、训练样本数
print("发散" if diverged else f"{mse(net, x, t):.3f}")   # 接近 ${s?F(s.train):div}：第 k 次迭代的训练 MSE`],
[1,`# 第 2 步：梯度下降：每次把全部参数沿负梯度挪一小步（上面的 train）
print("发散" if diverged else f"{mse(net, x, t):.3f} {mse(net, xv, tv):.3f}")   # 接近 ${s?F(s.train)+' '+F(s.valid):div}：训练和验证 MSE`],
[2,`# 第 3 步：检查反向传播：和数值差分比一比（公式推演 5）
${s?`g = np.concatenate([np.ravel(a) for a in backprop(net)])   # 反向传播算出的全部 3M + 1 个偏导
theta = np.concatenate([np.ravel(a) for a in net])
E = lambda th: mse((th[:M], th[M:2 * M], th[2 * M:3 * M], th[3 * M]), x, t) / 2
I = np.eye(len(theta))
central = np.array([(E(theta + eps * e) - E(theta - eps * e)) / (2 * eps) for e in I])
forward = np.array([(E(theta + eps * e) - E(theta)) / eps for e in I])
j = np.argmax(np.abs(g[:M]))   # 挑 |∂E/∂wⱼ| 最大的那个 wⱼ
rel = lambda n: np.linalg.norm(n - g) / np.linalg.norm(g)
print(f"{central[j] / g[j]:.6f}")   # 接近 1：中心差分 ÷ 反向传播，两者几乎相等
print(f"{rel(central):.1e} {rel(forward):.1e}")   # 接近 ${E3(rel(gc)).replace(/(\d\.\d)\d\d/,'$1')} ${E3(rel(gf)).replace(/(\d\.\d)\d\d/,'$1')}：全部参数的相对误差（中心差分 / 前向差分），中心差分准得多`:`# 训练在第 ${run.diverged} 次迭代发散了，没有可以检查的网络；把学习率调小再看`}`],
[3,`# 第 4 步：训练久了，训练误差一直降，验证误差却会回升：在验证误差最小处停下（提前停止）
net_end, log_end, _ = train(inits[0], ${NN_MAX})
ks, tr, va = zip(*log_end)
best = int(np.argmin(va))
print(f"{ks[best]} {va[best]:.3f} {${pyNum(p.noise)} ** 2:.4f}")   # 接近 ${run.snaps.size>1?best+' '+F(run.snaps.get(best).valid):''} ${F(p.noise**2,4)}：验证误差最小的迭代次数和 MSE、噪声方差`],
[4,`# 第 5 步：五个不同的初值，各训练 k 次，会停在不同的局部最小值
results = [train(n0, k) for n0 in inits]
done = [(mse(n, x, t), mse(n, xv, tv)) for n, _, _ in results if n is not None]
print(" ".join(f"{min(c):.3f} {max(c):.3f}" for c in zip(*done)) if done else "发散")   # 接近 ${ok.length?rg('train')+' '+rg('valid'):'发散'}：训练 MSE 最小 / 最大、验证 MSE 最小 / 最大
print(factorial(M) * 2 ** M)   # = ${nnSymmetry(M)}：交换隐单元的顺序、把一个隐单元的权重全部取反，输出都不变，等价的权重组数 M! 2^M
${s?`w, b, v, c = net
flipped = (np.r_[-w[0], w[1:]], np.r_[-b[0], b[1:]], np.r_[-v[0], v[1:]], c)   # 把第一个隐单元的权重全部取反
grid = np.arange(101) / 100
print(f"{np.max(np.abs(predict(flipped, grid) - predict(net, grid))):.1e}")   # 接近 0：tanh 是奇函数，取反后输出完全一样`:''}`]]};
CODE_NEAR.nn=p=>{const {k,D,main,all}=nnCodeEnv(p),s0=main[0].snaps.get(k),dv='发散',
 env=vals=>{const v=vals.filter(Number.isFinite);if(!v.length)return null;const lo=Math.min(...v),hi=Math.max(...v),m=.25*(hi-lo)+.003+.01*Math.max(Math.abs(lo),Math.abs(hi));return[lo-m,hi+m]},
 at=(runs,key)=>runs.map(r=>{const q=r.snaps.get(k);return q?q[key]:NaN}),pack=(divs,bs)=>bs.some(b=>!b)?[dv]:divs?[dv,...bs]:bs,out=[];
 const dm=main.some(r=>!r.snaps.get(k));out.push(pack(dm,[env(at(main,'train'))]));out.push(pack(dm,[env(at(main,'train')),env(at(main,'valid'))]));
 if(s0){const net=s0.net,gb=nnFlat(nnBackprop(net,D.train).g),eps=10**p.logeps,rel=a=>Math.hypot(...a.map((x,i)=>x-gb[i]))/Math.max(Math.hypot(...gb),1e-300),rc=rel(nnNumGrad(net,D.train,eps,true)),rf=rel(nnNumGrad(net,D.train,eps,false));
  out.push([[1-30*rc-1e-9,1+30*rc+1e-9]]);out.push([[rc/30,rc*30+1e-12],[rf/30,rf*30+1e-12]])}
 const bests=main.map(r=>{const ks=[...r.snaps.keys()],b=ks.reduce((a,q)=>r.snaps.get(q).valid<r.snaps.get(a).valid?q:a,ks[0]);return[b,r.snaps.get(b).valid]});
 out.push([[Math.min(...bests.map(b=>b[0]))/2,Math.max(...bests.map(b=>b[0]))*2],env(bests.map(b=>b[1])),[p.noise**2-1e-4,p.noise**2+1e-4]]);
 const per=all.map(rs=>rs.map(r=>r.snaps.get(k))),anyDiv=per.some(rs=>rs.some(q=>!q)),okRuns=per.filter(rs=>rs.every(Boolean));
 if(!okRuns.length)out.push([dv]);else{const tr=okRuns.map(rs=>rs.map(q=>q.train)),va=okRuns.map(rs=>rs.map(q=>q.valid)),mins=a=>a[0].map((_,j)=>Math.min(...a.map(r=>r[j]))),maxs=a=>a[0].map((_,j)=>Math.max(...a.map(r=>r[j])));
  const b=[env(mins(tr)),env(maxs(tr)),env(mins(va)),env(maxs(va))];if(anyDiv){b[0][0]=Math.min(b[0][0],0);b[2][0]=Math.min(b[2][0],0);b[1][1]=b[3][1]=Infinity}out.push(b)}
 if(s0)out.push([[0,1e-12]]);return out};
CODES.gp=p=>{const l=10**p.logell,s2=(10**p.logsn)**2,d=gpData(p,state.seed),rd=a=>a.map(q=>({x:r4(q.x),y:r4(q.y)})),tr=rd(d.train),va=rd(d.valid),f=gpFitData(tr,l,s2),mse=(a,g)=>a.reduce((s,q)=>s+(g.predict(q.x).m-q.y)**2,0)/a.length,
 q=f.predict(p.x0),rows=Array.from({length:81},(_,i)=>{const lg=-2+i*.025,g=gpFitData(tr,10**lg,s2);return{lg,ev:g.evidence,va:mse(va,g)}}),be=rows.reduce((b,r)=>r.ev>b.ev?r:b),bv=rows.reduce((b,r)=>r.va<b.va?r:b);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
ell = 10 ** ${pyNum(p.logell)}   # 长度尺度 ℓ
s2 = (10 ** ${pyNum(p.logsn)}) ** 2   # 假设的噪声方差 σ²，也就是对偶表示里的 λ
x0 = ${pyNum(p.x0)}   # 查询点 x*

# 页面上的数据（保留 4 位小数）：t = sin(2πx) 加上标准差 ${pyNum(p.noise)} 的噪声
x = np.array(${L(tr.map(q=>q.x))})   # 训练集，N = ${tr.length}
t = np.array(${L(tr.map(q=>q.y))})
xv = np.array(${L(va.map(q=>q.x))})   # 验证集，100 个点
tv = np.array(${L(va.map(q=>q.y))})

def k(a, b, ell):   # 高斯核 k(x, x') = exp(−(x − x')² / (2ℓ²))，输出所有两两组合
    return np.exp(-0.5 * ((np.asarray(a, dtype=float)[:, None] - np.asarray(b, dtype=float)[None, :]) / ell) ** 2)`],
[0,`# 第 1 步：核函数衡量两个输入有多相似：距离越近越接近 1，ℓ 决定“多近算近”
print(f"{k([0], [0.1], ell)[0, 0]:.3f} {k([0], [0.3], ell)[0, 0]:.3f}", np.sum(k([x0], x, ell) > 0.5))   # = ${F(gpK(0,.1,l))} ${F(gpK(0,.3,l))} ${tr.filter(r=>gpK(r.x,p.x0,l)>.5).length}：相距 0.1、0.3 时的相似度，和 x* 相似度超过 0.5 的训练点数`],
[1,`# 第 2 步：对偶表示：a = (K + λI)⁻¹ t，预测 y(x) = Σₙ aₙ k(x, xₙ)，只用到核函数（公式推演 1、2）
def fit(ell):
    a = np.linalg.solve(k(x, x, ell) + s2 * np.eye(len(x)), t)
    return a, lambda q: k(q, x, ell) @ a
a, y = fit(ell)
mse = lambda y, x, t: np.mean((y(x) - t) ** 2)
print(f"{s2:.4f} {np.abs(a).max():.2f} {mse(y, x, t):.3f} {mse(y, xv, tv):.3f}")   # = ${F(s2,4)} ${F(Math.max(...Array.from(f.a,Math.abs)),2)} ${F(mse(tr,f))} ${F(mse(va,f))}：λ、系数 |aₙ| 的最大值、训练和验证 MSE`],
[2,`# 第 3 步：高斯过程：把 f 在网格上的值看成一个多元高斯 N(0, K)，抽样就得到一条条随机函数（公式推演 3）
grid = np.linspace(-0.3, 1.3, 81)
L = np.linalg.cholesky(k(grid, grid, ell) + 1e-6 * np.eye(81))   # 加一点点对角项，分解更稳定
f_samples = (L @ rng.standard_normal((81, 3))).T   # 三条先验样本，可以画出来看
print(f_samples.shape, f"{k([0], [0.1], ell)[0, 0]:.3f}")   # = (3, 81) ${F(gpK(0,.1,l))}：样本的形状，f(x) 与 f(x + 0.1) 的相关系数（每点先验标准差都是 1）`],
[3,`# 第 4 步：预测分布：均值 m = kᵀC⁻¹t，方差 = 1 + σ² − kᵀC⁻¹k，离数据越远越接近先验（公式推演 4）
C = k(x, x, ell) + s2 * np.eye(len(x))
kx = k([x0], x, ell)[0]
m = kx @ np.linalg.solve(C, t)
sd = np.sqrt(max(0.0, 1 - kx @ np.linalg.solve(C, kx)) + s2)
print(f"{m:.3f} {sd:.3f} {np.sqrt(1 + s2):.3f}")   # = ${F(q.m)} ${F(Math.sqrt(q.vt))} ${F(Math.sqrt(1+s2))}：x* 处的预测均值、标准差，以及先验标准差`],
[4,`# 第 5 步：边缘似然 ln p(t | ℓ) = 拟合项 + 复杂度惩罚，让数据自己选 ℓ（公式推演 5）
def log_evidence(ell):
    C = k(x, x, ell) + s2 * np.eye(len(x))
    return -0.5 * t @ np.linalg.solve(C, t) - 0.5 * np.linalg.slogdet(C)[1] - 0.5 * len(x) * np.log(2 * np.pi)
print(f"{log_evidence(ell):.2f} {mse(y, xv, tv):.3f}")   # = ${F(f.evidence,2)} ${F(mse(va,f))}：当前 ℓ 的 ln p 和验证 MSE
ells = 10 ** (-2 + 0.025 * np.arange(81))   # ℓ 从 0.01 到 1
ev = [log_evidence(e) for e in ells]
vm = [mse(fit(e)[1], xv, tv) for e in ells]
i, j = int(np.argmax(ev)), int(np.argmin(vm))
print(f"{ells[i]:.2f} {ev[i]:.2f} {vm[i]:.3f} {ells[j]:.2f} {vm[j]:.3f}")   # = ${F(10**be.lg,2)} ${F(be.ev,2)} ${F(be.va)} ${F(10**bv.lg,2)} ${F(bv.va)}：边缘似然最大的 ℓ、ln p、验证 MSE，验证误差最小的 ℓ 和 MSE`]]};
const svmCodeData=(p,seed)=>{const rd=a=>a.map(q=>({x:r4(q.x),y:r4(q.y),t:q.t}));return{sep:rd(svmSep(p,seed)),over:rd(svmOver(p,seed)),ring:rd(svmRing(seed))}};
const svmCodeKernel=p=>lcCached('svmk'+[p.logC,p.logell,state.seed].join(),()=>{const pts=svmCodeData(p,state.seed).ring,l=10**p.logell,C=10**p.logC,s=svmSolve(pts,svmRbfK(l),C);return{...s,pts,l,nsv:Array.from(s.a).filter(v=>v>1e-6*Math.max(1,C)).length,train:pts.filter(q=>q.t*s.f(q)>0).length/pts.length}});
CODES.svm=p=>{const D=svmCodeData(p,state.seed),XY=a=>'['+a.map(q=>'['+pyNum(q.x)+', '+pyNum(q.y)+']').join(', ')+']',T_=a=>'['+a.map(q=>q.t).join(', ')+']',
 h=svmLinear(D.sep,SVM_HARD_C),dm=svmDirMargin(D.sep,p.theta),ang=Math.atan2(h.w[1],h.w[0])*180/PI,s=svmLinear(D.over,10**p.logC),N=D.over.length,k=svmCodeKernel(p),cnt=a=>Array.from(a).filter(v=>v>1e-6*Math.max(1,s.C)).length,sum=a=>Array.from(a).reduce((x,y)=>x+y,0);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
theta = ${pyNum(p.theta)}   # 分界线法向量的方向，单位度（第 1 步）
C = 10 ** ${pyNum(p.logC)}   # 惩罚系数（第 3–5 步）
ell = 10 ** ${pyNum(p.logell)}   # 高斯核的长度尺度（第 5 步）

def smo(K, t, C, tol=1e-10):   # 解对偶问题（公式推演 2、5）：每次挑违反最优条件最严重的一对 aᵢ、aⱼ 一起调整
    a, G = np.zeros(len(t)), -np.ones(len(t))   # G：对偶目标（取负号后）对 a 的梯度
    def pick():
        v = -t * G
        up = np.where(t > 0, a < C, a > 0)   # 还能把 tₙaₙ 调大的点
        dn = np.where(t > 0, a > 0, a < C)   # 还能把 tₙaₙ 调小的点
        return v, up, dn
    for _ in range(200000):
        v, up, dn = pick()
        i = np.flatnonzero(up)[np.argmax(v[up])]
        j = np.flatnonzero(dn)[np.argmin(v[dn])]
        if v[i] - v[j] < tol:
            break
        eta = max(1e-12, K[i, i] + K[j, j] - 2 * K[i, j])
        lam = min((v[i] - v[j]) / eta, C - a[i] if t[i] > 0 else a[i], a[j] if t[j] > 0 else C - a[j])
        a[i] += t[i] * lam
        a[j] -= t[j] * lam
        G += t * lam * (K[:, i] - K[:, j])
    v, up, dn = pick()
    free = (a > 1e-8 * C) & (a < C - 1e-8 * C)   # 0 < aₙ < C 的支持向量正好落在间隔边界上，用它们求 b
    b = v[free].mean() if free.any() else (v[up].max() + v[dn].min()) / 2
    return a, b

def linear_svm(X, t, C):
    a, b = smo(X @ X.T, t, C)
    w = (a * t) @ X   # w = Σ aₙtₙxₙ
    z = t * (X @ w + b)   # zₙ = tₙy(xₙ)，大于 1 表示在间隔外侧
    return a, w, z

# 可分数据（页面上的，保留 4 位小数），t = +1 / −1
X1 = np.array(${XY(D.sep)})
t1 = np.array(${L(D.sep.map(q=>q.t))})`],
[0,`# 第 1 步：间隔 = 分界线到最近样本的距离；固定法向方向，把线放在两类投影的正中间
u = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
proj = X1 @ u
print(f"{(proj[t1 > 0].min() - proj[t1 < 0].max()) / 2:.3f}")   # = ${F(dm.margin)}：这个方向的间隔${dm.margin>0?'':'（负数：这个方向分不开两类）'}
a, w, z = linear_svm(X1, t1, 1e5)   # C 取很大，就是硬间隔
print(f"{np.degrees(np.arctan2(w[1], w[0])) % 180:.1f} {1 / np.linalg.norm(w):.3f}")   # = ${F((ang+360)%180,1)} ${F(h.margin)}：间隔最大的方向和最大间隔`],
[1,`# 第 2 步：最大间隔的解只由几个支持向量（aₙ > 0）决定，并且 ‖w‖² = Σaₙ（公式推演 3、4）
print(f"{np.linalg.norm(w):.3f} {1 / np.linalg.norm(w):.3f}", np.sum(a > 1e-6 * 1e5), f"{a.sum():.3f} {w @ w:.3f}")   # = ${F(h.nw)} ${F(h.margin)} ${h.sv.filter(Boolean).length} ${F(sum(h.a))} ${F(h.nw*h.nw)}：‖w‖、间隔、支持向量个数、Σaₙ、‖w‖²`],
[2,`# 第 3 步：软间隔：两类有重叠，允许点越过间隔，代价是 C·Σξₙ，ξₙ = max(0, 1 − zₙ)（公式推演 5）
X2 = np.array(${XY(D.over)})   # 重叠的数据（页面上的）
t2 = np.array(${T_(D.over)})
a, w, z = linear_svm(X2, t2, C)
xi = np.maximum(0, 1 - z)
print(f"{1 / np.linalg.norm(w):.3f}", np.sum(a > 1e-6 * max(1, C)), np.sum((z >= 0) & (z < 1 - 1e-6)), np.sum(z < 0), f"{xi.sum():.2f}")   # = ${F(s.margin)} ${cnt(s.a)} ${s.z.filter(v=>v>=0&&v<1-1e-6).length} ${s.z.filter(v=>v<0).length} ${F(sum(s.xi),2)}：间隔、支持向量个数、间隔内、分错、Σξₙ`],
[3,`# 第 4 步：合页误差 max(0, 1 − z)：z ≥ 1 的点误差为 0，对解没有任何影响
print(np.sum(z >= 1 - 1e-6), f"{xi.mean():.3f}", np.sum(z < 0))   # = ${s.z.filter(v=>v>=1-1e-6).length} ${F(sum(s.xi)/N)} ${s.z.filter(v=>v<0).length}：合页误差为 0 的样本数、平均合页误差、分错的个数（共 ${N} 个）`],
[4,`# 第 5 步：换成高斯核 k(x, x') = exp(−‖x − x'‖² / (2ℓ²))，分界线就能弯曲
X3 = np.array(${XY(k.pts)})   # 环形数据（页面上的）：+1 类在中间，−1 类围成一圈
t3 = np.array(${T_(k.pts)})
rbf = lambda A, B: np.exp(-((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2) / (2 * ell ** 2))
a, b = smo(rbf(X3, X3), t3, C)
y = lambda X: rbf(X, X3) @ (a * t3) + b   # y(x) = Σ aₙtₙk(x, xₙ) + b
print(np.sum(a > 1e-6 * max(1, C)), f"{100 * np.mean(t3 * y(X3) > 0):.1f}%")   # = ${k.nsv} ${F(100*k.train,1)}%：支持向量个数、训练准确率
u = rng.standard_normal((2, 200))   # 新抽 400 个点做验证
ang = 2 * np.pi * rng.random(200)
r = 1.8 + 0.25 * rng.standard_normal(200)
Xv = np.vstack([0.55 * u.T, np.column_stack([r * np.cos(ang), r * np.sin(ang)])])
tv = np.r_[np.ones(200), -np.ones(200)]
print(f"{100 * np.mean(tv * y(Xv) > 0):.1f}%")   # 接近 页面上的 ${F(100*svmKernel(p,state.seed).valid,1)}%：验证准确率；验证点是新抽的，数值会有出入`]]};
CODE_NEAR.svm=p=>{const k=svmCodeKernel(p),acc=Array.from({length:60},(_,i)=>100*svmRing(5000+i,5023,200).filter(q=>q.t*k.f(q)>0).length/400),lo=Math.min(...acc),hi=Math.max(...acc),m=acc.reduce((a,b)=>a+b,0)/acc.length,sd=Math.sqrt(acc.reduce((a,b)=>a+(b-m)**2,0)/acc.length);return[[[Math.min(lo,m-6*sd)-.05,Math.max(hi,m+6*sd)+.05]]]};
const rvmCodeRun=p=>lcCached('rvmc'+[state.seed,p.ell].join(),()=>{const D=rvmData(state.seed).map(d=>({x:r4(d.x),t:r4(d.t)}));return{D,F:rvmFit(D,p.ell)}});
CODES.rvm=p=>{const ell=p.ell,{D,F:R}=rvmCodeRun(p),H=R.last,k=Math.min(Math.round(p.it),R.hist.length-1),Hk=R.hist[k],Q=rvmTwo(p.th,p.la),QO=Number.isFinite(Q.aOpt)?rvmTwo(p.th,Math.log(Q.aOpt)):null,ao=rvmAlphaOpt(p.q2,p.s),
 at=x=>[rvmPredict(D,ell,H,x).v,rvmGp(D,ell,H.beta,[x])[0].v],a5=at(.5),a15=at(1.5);return[
[-1,`import numpy as np
from math import log, pi, inf
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
ell = ${pyNum(ell)}   # 高斯核宽度 ℓ
it = ${Math.round(p.it)}   # 迭代次数（第 2 步）
ln_alpha = ${pyNum(p.la)}   # ln α（第 3、4 步）
th = ${pyNum(p.th)}   # 基向量 φ 的方向，单位度（第 3 步）
q2, s = ${pyNum(p.q2)}, ${pyNum(p.s)}   # 第 4 步的 qᵢ² 和 sᵢ

# 页面上的 30 个点（保留 4 位小数）：t = sin(2πx) 加上标准差 0.2 的噪声（真实 β = 25）
x = np.array(${L(D.map(d=>d.x))})
t = np.array(${L(D.map(d=>d.t))})
N = len(x)
basis = lambda q: np.column_stack([np.ones(len(q)), np.exp(-(np.asarray(q, dtype=float)[:, None] - x) ** 2 / (2 * ell ** 2))])   # 偏置 + 每个数据点一个高斯核
Phi = basis(x)

def posterior(alpha, beta):   # 只用 α 有限的基函数（公式推演 1、2）
    act = np.flatnonzero(alpha < 1e4)
    P = Phi[:, act]
    A = np.diag(alpha[act]) + beta * P.T @ P
    S = np.linalg.inv(A)
    m = beta * S @ P.T @ t
    E = np.sum((t - P @ m) ** 2)
    ln_ev = 0.5 * (N * log(beta) + np.sum(np.log(alpha[act])) - np.linalg.slogdet(A)[1] - beta * E - alpha[act] @ m ** 2 - N * log(2 * pi))
    return act, m, S, E, ln_ev

alpha, beta = np.ones(N + 1), 1 / (0.1 * t.var())   # 初值
history = []
for i in range(1501):   # 反复更新 α 和 β（公式推演 3）
    act, m, S, E, ln_ev = posterior(alpha, beta)
    history.append((len(act), beta, ln_ev))
    if i == 1500:
        break
    g = 1 - alpha[act] * np.diag(S)   # γᵢ：第 i 个权重被数据确定的程度
    new_alpha = alpha.copy()
    new_alpha[act] = g / np.maximum(m ** 2, 1e-300)
    new_beta = (N - g.sum()) / E
    if np.all(np.abs(np.log(np.minimum(new_alpha[act], 1e12) / alpha[act])) < 1e-6) and abs(log(new_beta / beta)) < 1e-6:
        break   # 收敛
    alpha = np.where(new_alpha > 1e4, inf, new_alpha)   # α 超过 10⁴ 当作无穷大：剪掉这个基函数
    beta = new_beta`],
[0,`# 第 1 步：收敛后，大多数基函数被剪掉，只剩少数“相关向量”
print(np.sum(act > 0), N, "有偏置" if 0 in act else "无偏置", f"{beta:.2f} {ln_ev:.3f}")   # = ${H.actIdx.filter(i=>i>0).length} ${D.length} ${H.actIdx[0]===0?'有偏置':'无偏置'} ${F(H.beta,2)} ${F(H.lnEv)}：相关向量个数、样本数、是否保留偏置、β、对数证据`],
[1,`# 第 2 步：迭代过程中，越来越多的 α 变成无穷大
k = min(it, len(history) - 1)
print(k, f"{history[k][0]} {history[k][1]:.2f} {history[k][2]:.3f} {history[-1][2]:.3f}")   # = ${k} ${Hk.act} ${F(Hk.beta,2)} ${F(Hk.lnEv)} ${F(H.lnEv)}：迭代次数、保留的基函数个数、β、对数证据、收敛时的对数证据`],
[2,`# 第 3 步：两个数据点 t = (1.2, 0.5)、1/β = 0.5、一个基向量 φ：C = I/β + φφᵀ/α，看证据随 α 怎样变化（公式推演 4）
tt, b = np.array([1.2, 0.5]), 2.0
phi = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
ln_N = lambda C: -log(2 * pi) - 0.5 * np.linalg.slogdet(C)[1] - 0.5 * tt @ np.linalg.solve(C, tt)
C = lambda a: np.eye(2) / b + np.outer(phi, phi) / a
sq, ss = b * phi @ tt, b * phi @ phi   # q 和 s
print(f"{ln_N(C(np.exp(ln_alpha))):.3f} {ln_N(np.eye(2) / b):.3f} {sq ** 2:.2f} {ss:.2f}")   # = ${F(Q.lnC)} ${F(Q.lnC0)} ${F(Q.q*Q.q,2)} ${F(Q.s,2)}：当前 α 和 α = ∞ 时的 ln p(t)，q²、s
${QO?`print(f"{log(ss ** 2 / (sq ** 2 - ss)):.2f} {ln_N(C(ss ** 2 / (sq ** 2 - ss))):.3f}")   # = ${F(Math.log(Q.aOpt),2)} ${F(QO.lnC)}：q² > s，证据在有限的 α 处最大：最优 ln α 和 ln p`:`print(sq ** 2 > ss)   # = False：q² ≤ s，证据在 α = ∞ 时最大，这个基向量被剪掉`}`],
[3,`# 第 4 步：λ(α) = ½[ln α − ln(α + s) + q²/(α + s)]；q² > s 时最优 α = s²/(q² − s)，否则 α = ∞（公式推演 5）
lam = lambda a: 0.5 * (log(a) - log(a + s) + q2 / (a + s))
${Number.isFinite(ao)?`a_opt = s ** 2 / (q2 - s)
print(f"{log(a_opt):.4f} {lam(a_opt):.4f} {lam(np.exp(ln_alpha)):.4f}")   # = ${F(Math.log(ao),4)} ${F(rvmLambda(ao,p.q2,p.s),4)} ${F(rvmLambda(Math.exp(p.la),p.q2,p.s),4)}：最优 ln α、最优处的 λ、当前 ln α 处的 λ`:`print(q2 > s, f"{lam(np.exp(ln_alpha)):.4f}")   # = False ${F(rvmLambda(Math.exp(p.la),p.q2,p.s),4)}：q² ≤ s，最优 α = ∞（λ → 0）；当前 ln α 处的 λ`}`],
[4,`# 第 5 步：离开数据以后，RVM 的方差缩回噪声方差 1/β，高斯过程的方差回到先验 1 + 1/β
def rvm_var(q):
    f = basis([q])[0, act]
    return 1 / beta + f @ S @ f
def gp_var(q):   # 同样的核和噪声的高斯过程
    K = np.exp(-(x[:, None] - x) ** 2 / (2 * ell ** 2)) + np.eye(N) / beta
    kq = np.exp(-(q - x) ** 2 / (2 * ell ** 2))
    return 1 + 1 / beta - kq @ np.linalg.solve(K, kq)
print(f"{rvm_var(0.5):.4f} {gp_var(0.5):.4f} {rvm_var(1.5):.4f} {gp_var(1.5):.4f} {1 / beta:.4f}")   # = ${F(a5[0],4)} ${F(a5[1],4)} ${F(a15[0],4)} ${F(a15[1],4)} ${F(1/H.beta,4)}：x = 0.5 和 1.5 处的方差（RVM / 高斯过程），噪声方差`]]};
CODES.pgm=p=>{const J=pgmJoint(p),pG0=1-[0,1].reduce((s,b)=>s+J[b][0][1]+J[b][1][1],0),v=[pgmFuel(p),pgmFuel(p,{g:0}),pgmFuel(p,{g:0,b:0}),pgmFuel(p,{g:0,b:1})],d=pgmDenoise(p,state.seed),c=pgmChain(p.J),jn=['tt','ht','hh'].flatMap(k=>[pgmJunction(k,0),pgmJunction(k,1)]);return[
[-1,`import numpy as np
from itertools import product
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
pB, pF = ${pyNum(p.pB)}, ${pyNum(p.pF)}   # 电池有电、油箱有油的概率
beta, eta = ${pyNum(p.beta)}, ${pyNum(p.eta)}   # 相邻像素的耦合、像素与观测的耦合（第 4 步）
noise = ${pyNum(p.noise)}   # 翻转的像素比例
J = ${pyNum(p.J)}   # 链上相邻结点的耦合（第 5 步）`],
[0,`# 第 1 步：油量表例子 B → G ← F：p(B, F, G) = p(B) p(F) p(G | B, F)，只需要 1 + 1 + 4 = 6 个数（公式推演 1、2）
pG1 = np.array([[0.1, 0.2], [0.2, 0.8]])   # p(G = 1 | B, F)，行是 B，列是 F
joint = np.zeros((2, 2, 2))   # joint[B, F, G]
for b, f in product([0, 1], repeat=2):
    w = (pB if b else 1 - pB) * (pF if f else 1 - pF)
    joint[b, f] = [w * (1 - pG1[b, f]), w * pG1[b, f]]
print(f"{joint[:, :, 0].sum():.3f}")   # = ${F(pG0)}：p(G = 0)，油量表显示“空”的概率`],
[1,`# 第 2 步：解释消除：看到油量表为空，油箱空的概率上升；再知道电池没电，油箱空的嫌疑又下降
def p_F0(B=None, G=None):   # 在给定证据下 F = 0 的概率：只留下和证据一致的格子，再求和
    sel = joint
    if B is not None:
        sel = sel[[B]]
    if G is not None:
        sel = sel[:, :, [G]]
    return sel[:, 0].sum() / sel.sum()
print(f"{p_F0():.3f} {p_F0(G=0):.3f} {p_F0(G=0, B=0):.3f} {p_F0(G=0, B=1):.3f}")   # = ${v.map(x=>F(x)).join(' ')}：p(F = 0)，知道 G = 0 后，再知道 B = 0 或 B = 1 后`],
[2,`# 第 3 步：三种连接，观察 c 前后，a 对 b 有没有影响：|p(a = 1 | b = 1, c) − p(a = 1 | b = 0, c)|（公式推演 3、4）
pc, pa, pb = 0.5, 0.4, 0.5
ac, bc, ca = [0.2, 0.8], [0.3, 0.9], [0.15, 0.85]   # p(a = 1 | c)、p(b = 1 | c)、p(c = 1 | a)
cab = [[0.05, 0.7], [0.7, 0.95]]   # p(c = 1 | a, b)
be = lambda q, v: q if v else 1 - q
models = {
    "尾对尾 a ← c → b": lambda a, b, c: be(pc, c) * be(ac[c], a) * be(bc[c], b),
    "头对尾 a → c → b": lambda a, b, c: be(pa, a) * be(ca[a], c) * be(bc[c], b),
    "头对头 a → c ← b": lambda a, b, c: be(pa, a) * be(pb, b) * be(cab[a][b], c),
}
def p_a1(P, b, c=None):
    cs = [0, 1] if c is None else [c]
    return sum(P(1, b, cc) for cc in cs) / sum(P(a, b, cc) for a in [0, 1] for cc in cs)
diffs = []
for P in models.values():
    diffs.append(abs(p_a1(P, 1) - p_a1(P, 0)))   # 不观察 c
    diffs.append(max(abs(p_a1(P, 1, c) - p_a1(P, 0, c)) for c in [0, 1]))   # 观察 c
print(np.array(diffs).reshape(3, 2))   # = ${jn.map(x=>F(x)).join(' ')}：每行一种连接，左边不观察 c，右边观察 c；0 表示 a 和 b 独立`],
[3,`# 第 4 步：图像去噪：能量 E = −β Σ 相邻 xᵢxⱼ − η Σ xᵢyᵢ，用 ICM 逐个像素取能量更低的值
H, W = 32, 48
jj, ii = np.mgrid[0:H, 0:W]
r2 = (ii - 17) ** 2 + (jj - 16) ** 2
img = np.where(((r2 >= 25) & (r2 <= 121)) | ((ii >= 26) & (ii <= 42) & (jj >= 13) & (jj <= 19)), 1, -1)   # 圆环加横条，+1 为零件
y = np.where(rng.random((H, W)) < noise, -img, img)   # 随机翻转一部分像素
def energy(x):
    return -beta * (np.sum(x[:, 1:] * x[:, :-1]) + np.sum(x[1:] * x[:-1])) - eta * np.sum(x * y)
x = y.copy()
for sweep in range(1, 21):   # 按行扫描，直到没有像素再改变（最多 20 遍）
    changed = 0
    for j, i in product(range(H), range(W)):
        s = sum(x[jj2, ii2] for jj2, ii2 in [(j, i - 1), (j, i + 1), (j - 1, i), (j + 1, i)] if 0 <= jj2 < H and 0 <= ii2 < W)
        q = beta * s + eta * y[j, i]
        v = 1 if q > 0 else -1 if q < 0 else x[j, i]
        changed += v != x[j, i]
        x[j, i] = v
    if not changed:
        break
print(f"{100 * np.mean(y != img):.1f}% {100 * np.mean(x != img):.1f}% {energy(y):.1f} {energy(x):.1f}")   # 接近 页面上的 ${F(100*d.errY,1)}% ${F(100*d.errX,1)}% ${F(d.eY,1)} ${F(d.eX,1)}：错误像素比例（加噪 / 恢复）、能量（加噪 / 恢复）；噪声是随机的，数值会有出入`],
[4,`# 第 5 步：8 个结点、每个 3 种状态的链，x₁ = 0、x₈ = 2 已观测；用前向、后向消息求 p(x₄)（公式推演 5）
N, K = 8, 3
psi = np.where(np.eye(K) == 1, 1.0, np.exp(-J))   # 相邻结点相同为 1，不同为 e^(−J)
ev = [np.eye(K)[0]] + [np.ones(K)] * (N - 2) + [np.eye(K)[2]]   # 观测：把不可能的状态乘以 0
alpha = [ev[0]]
for n in range(1, N):
    alpha.append((alpha[-1] @ psi) * ev[n])   # 前向消息
beta_msg = [np.ones(K)]
for n in range(N - 2, -1, -1):
    beta_msg.insert(0, psi @ (ev[n + 1] * beta_msg[0]))   # 后向消息
m = alpha[3] * beta_msg[3]
print(m / m.sum())   # = ${A(c.marg[3])}：p(x₄)
brute = np.zeros(K)   # 对照：逐项求和全部 3⁸ = 6561 种组合
for xs in product(range(K), repeat=N):
    w = np.prod([ev[n][xs[n]] for n in range(N)]) * np.prod([psi[xs[n - 1], xs[n]] for n in range(1, N)])
    brute[xs[3]] += w
print(brute / brute.sum())   # = ${A(c.marg[3])}：结果一样，但消息传递只要 2 × 7 × 9 = 126 次乘法`]]};
CODE_NEAR.pgm=p=>{const b=simBounds(s=>{const d=pgmDenoise(p,s);return[100*d.errY,100*d.errX,d.eY,d.eX]},150);return[[b[0],b[1],b[2],b[3]]]};
CODES.sumprod=p=>{const y=spData(state.seed).map(r4),J=p.J,n=Math.round(p.node)-1,cv=Math.round(p.cv),C=spChain(y,J,null),B=spBrute(y,J,null),nb=n<SP_N-1?n+1:n-1,Cc=cv?spChain(y,J,[n,cv]):C,
 T8=spTree(),M=T8.M,sel=Math.min(4,Math.round(p.node))-1,inc=[[M.fax1],[M.fax2,M.fbx2,M.fcx2],[M.fbx3],[M.fcx4]][sel],t=spTable(p.q),mx=t.p[t.bi][t.bj],tops=[];for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(t.p[i][j]>mx-1e-9)tops.push([i,j]);
 const V=spViterbi(y,J),mm=C.marg.map(q=>q.indexOf(Math.max(...q))+1),lv=spLogP(y,J,V.path),lm=spLogP(y,J,mm),I=a=>'['+a.join(' ')+']';return[
[-1,`import numpy as np
from itertools import product
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
J = ${pyNum(J)}   # 相邻结点的耦合强度
n = ${n+1}   # 查看的结点（从 1 数起）
cv = ${cv}   # 把结点 n 固定为几（0 表示不固定，第 2 步）
q = ${pyNum(p.q)}   # 表 8.1 中移到 (x = 1, y = 1) 的概率（第 4 步）

# 8 个结点的链，每个结点有 3 种状态；页面上的观测 y（保留 4 位小数），真实状态是 1 1 2 2 2 3 3 1
y = np.array(${L(y)})
N, K = len(y), 3
states = np.arange(1, K + 1)
def node_factors(clamp=None):   # 每个结点自己的因子 exp(−(y − k)² / 0.72)；固定结点时其他状态乘以 0
    P = np.exp(-(y[:, None] - states) ** 2 / (2 * 0.36))
    if clamp:
        P[clamp[0] - 1] *= states == clamp[1]
    return P
psi = np.where(np.eye(K) == 1, np.exp(J), 1.0)   # 相邻结点相同为 e^J，不同为 1

def chain_marginals(P):   # 前向消息 α、后向消息 β，边缘概率 ∝ 结点因子 × α × β（公式推演 1、2）
    a, b = [np.ones(K)], [np.ones(K)]
    for i in range(1, N):
        a.append(psi.T @ (P[i - 1] * a[-1]))
    for i in range(N - 2, -1, -1):
        b.insert(0, psi @ (P[i + 1] * b[0]))
    m = P * np.array(a) * np.array(b)
    return m / m.sum(axis=1, keepdims=True), m[0].sum()`],
[0,`# 第 1 步：消息传递只要 (N − 1)K² 次运算，直接求和要 K^N 项，结果一样
marg, Z = chain_marginals(node_factors())
P = node_factors()
Z_brute = sum(np.prod(P[np.arange(N), np.array(x)]) * np.prod(psi[x[:-1], x[1:]]) for x in map(list, product(range(K), repeat=N)))
print(marg[n - 1], f"{Z:.2f} {Z_brute:.2f}")   # = ${A(C.marg[n])} ${F(C.Z,2)} ${F(B.Z,2)}：结点 n 的 p(x = 1, 2, 3)，配分函数 Z（消息 / 直接求和）`],
[1,`# 第 2 步：把结点 n 固定为 cv，影响会顺着链传到邻居
nb = n + 1 if n < N else n - 1   # 邻居结点
print(marg[nb - 1], ${cv?`chain_marginals(node_factors((n, cv)))[0][nb - 1]`:`"不固定"`})   # = ${A(C.marg[nb])} ${cv?A(Cc.marg[nb]):'不固定'}：邻居结点的 p(x = 1, 2, 3)，固定前${cv?' / 固定后':'（把滑块调到 1–3 再看固定后）'}`],
[2,`# 第 3 步：因子图上的和积算法：x₁ —f_a— x₂ —f_b— x₃，x₄ —f_c— x₂，变量的边缘 = 传给它的消息之积（公式推演 3、4）
fa = np.array([[3, 1], [1, 2]])   # fa[x₁, x₂]
fb = np.array([[1, 2], [3, 1]])   # fb[x₂, x₃]
fc = np.array([[2, 1], [1, 4]])   # fc[x₂, x₄]
one = np.ones(2, dtype=int)   # 叶子变量发出的消息
fa_x2, fb_x2, fc_x2 = fa.T @ one, fb @ one, fc @ one   # 因子到变量：对其余变量求和
fa_x1 = fa @ (fb_x2 * fc_x2)   # 变量到因子 = 其他因子传来的消息之积，再经过 f_a
fb_x3 = fb.T @ (fa_x2 * fc_x2)
fc_x4 = fc.T @ (fa_x2 * fb_x2)
incoming = [[fa_x1], [fa_x2, fb_x2, fc_x2], [fb_x3], [fc_x4]][${sel}]   # 传给 x${sel+1} 的消息
un = np.prod(incoming, axis=0)   # 未归一化的 p̃(x${sel+1})
brute = np.zeros(2)   # 对照：直接对 16 种组合求和
for x1, x2, x3, x4 in product([0, 1], repeat=4):
    brute[[x1, x2, x3, x4][${sel}]] += fa[x1, x2] * fb[x2, x3] * fc[x2, x4]
print(np.concatenate(incoming), un, un.sum(), f"{un[1] / un.sum():.4f} {brute[1] / brute.sum():.4f}")   # = ${inc.map(I).join(' ')} ${I(T8.un[sel])} ${T8.Z} ${F(T8.marg[sel][1],4)} ${F(spTreeBrute().marg[sel][1],4)}：传来的消息、相乘、Z、p(x${sel+1} = 1)（消息 / 直接求和）`],
[3,`# 第 4 步：各自取最大的 x*、y* 拼起来，不一定是联合概率最大的那一格
p = np.array([[0.3, 0.3], [0.4 - q, q]])   # p[x, y]
xs, ys = int(p.sum(axis=1)[1] > p.sum(axis=1)[0]), int(p.sum(axis=0)[1] > p.sum(axis=0)[0])
tops = [(int(i), int(j)) for i, j in zip(*np.nonzero(p > p.max() - 1e-9))]
print((xs, ys), f"{p[xs, ys]:.2f}", tops, f"{p.max():.2f}")   # = (${t.xs}, ${t.ys}) ${F(t.p[t.xs][t.ys],2)} [${tops.map(c=>'('+c[0]+', '+c[1]+')').join(', ')}] ${F(mx,2)}：各自最大拼起来的格子和它的概率，联合最大的格子和概率`],
[4,`# 第 5 步：最大和（Viterbi）：在对数域里把“求和”换成“取最大”，记下每步从哪来，最后回溯（公式推演 5）
logP = np.log(node_factors())
m, back = logP[0].copy(), []
for i in range(1, N):
    cand = m[:, None] + J * np.eye(K)   # cand[j, k]：上一个是 j、这一个是 k
    back.append(cand.argmax(axis=0))
    m = cand.max(axis=0) + logP[i]
path = [int(m.argmax())]
for bp in reversed(back):   # 回溯
    path.insert(0, int(bp[path[0]]))
best = np.array(path) + 1
each = marg.argmax(axis=1) + 1   # 每个结点各自取边缘概率最大的状态
log_p = lambda x: np.sum(logP[np.arange(N), x - 1]) + J * np.sum(x[1:] == x[:-1])
print("".join(map(str, best)), "".join(map(str, each)), f"{log_p(best):.3f} {log_p(each):.3f} {np.exp(log_p(best) - log_p(each)):.2f}")   # = ${V.path.join('')} ${mm.join('')} ${F(lv)} ${F(lm)} ${F(Math.exp(lv-lm),2)}：最可能的配置、各自最大拼起来，两者的 ln p̃ 和概率之比`]]};
// Code tab: the page's data with batch-1 readings first (rounded), the EM runs on those, and the data indices each starting point picks.
const gmmCodeSet=p=>lcCached('gmmc'+[p.d,p.pi1,p.s2,p.n,state.seed].join(),()=>{const raw=gmmData(p,state.seed),ord=[...raw.keys()].sort((a,b)=>raw[a].z-raw[b].z||a-b),pos=[];ord.forEach((o,k)=>pos[o]=k);const data=ord.map(o=>({x:r4(raw[o].x),z:raw[o].z})),N=data.length,
 pick=init=>{const r=rng(init*104729+17),i=Math.floor(r()*N);let j=Math.floor(r()*(N-1));if(j>=i)j++;return[pos[i],pos[j]]},sd=()=>{const m=data.reduce((s,q)=>s+q.x,0)/N;return[m,Math.sqrt(data.reduce((s,q)=>s+(q.x-m)**2,0)/N)]},
 run=init=>{const [m0,s0]=sd();let m;if(init===0)m={pi:[.5,.5],mu:[m0,m0],s:[s0,s0]};else{const [i,j]=pick(init);m={pi:[.5,.5],mu:[data[i].x,data[j].x],s:[s0,s0]}}const models=[m],ll=[gmmLogLik(m,data)];for(let k=1;k<=GMM_MAX;k++){m=gmmStep(m,data);models.push(m);ll.push(gmmLogLik(m,data))}return{models,ll}},runs=new Map(),get=i=>{if(!runs.has(i))runs.set(i,run(i));return runs.get(i)};return{data,pick,get}});
CODES.gmm=p=>{const {data,pick,get}=gmmCodeSet(p),N=data.length,n1=data.filter(q=>q.z===0).length,tr=gmmTrue(p),k=Math.round(p.iter),init=Math.round(p.init),R=get(init),mk=R.models[k],start=Math.max(1,init),inits=[0,1,2,3].map(i=>start+i),fin=inits.map(i=>get(i).ll[GMM_MAX]),sym=get(0).ll[GMM_MAX],
 comp=(kk,x)=>tr.pi[kk]*pdf(x,tr.mu[kk],tr.s[kk]**2),g=gmmResp(tr,p.x0),Aq=-1/(2*tr.s[0]**2)+1/(2*tr.s[1]**2),Bq=tr.mu[0]/tr.s[0]**2-tr.mu[1]/tr.s[1]**2,Cq=-(tr.mu[0]**2)/(2*tr.s[0]**2)+tr.mu[1]**2/(2*tr.s[1]**2)+Math.log(tr.pi[0]/tr.s[0])-Math.log(tr.pi[1]/tr.s[1]),
 cuts=Aq!==0?(()=>{const D=Bq*Bq-4*Aq*Cq;return D<0?[]:[(-Bq-Math.sqrt(D))/(2*Aq),(-Bq+Math.sqrt(D))/(2*Aq)].sort((a,b)=>a-b)})():Bq!==0?[-Cq/Bq]:[],
 best=Math.max(...[1,2,3,4].map(i=>get(i).ll[GMM_MAX])),spLL=s=>gmmLogLik(gmmSpike(data,s),data),cross=(()=>{if(spLL(1)>=best)return 0;let lo=-60,hi=0;for(let i=0;i<60;i++){const m=(lo+hi)/2;if(spLL(10**m)>=best)lo=m;else hi=m}return(lo+hi)/2})(),slope=spLL(1e-19)-spLL(1e-20),xs=data.map(q=>q.x);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
d, pi1, s2 = ${pyNum(p.d)}, ${pyNum(p.pi1)}, ${pyNum(p.s2)}   # 两批均值之差、第一批占比、第二批标准差（第一批均值 10、标准差 1）
k = ${k}   # EM 迭代次数
x0 = ${pyNum(p.x0)}   # 查询读数
log_s = ${pyNum(p.logsig)}   # 塌缩分量标准差的常用对数（第 5 步）
true_pi, true_mu, true_s = np.array([pi1, 1 - pi1]), np.array([10.0, 10.0 + d]), np.array([1.0, s2])

# 页面上的 ${N} 个读数（保留 4 位小数），前 ${n1} 个来自第一批
x1 = np.array(${L(xs.slice(0,n1))})
x2 = np.array(${L(xs.slice(n1))})
x = np.concatenate([x1, x2])
N = len(x)

def log_terms(m, x):   # ln(πₖ N(x | μₖ, σₖ²))，每行一个读数、每列一个分量
    pi, mu, s = m
    return np.log(pi) - np.log(s) - 0.5 * np.log(2 * np.pi) - 0.5 * ((np.asarray(x, dtype=float)[:, None] - mu) / s) ** 2
def log_lik(m):   # ln p(X) = Σₙ ln Σₖ πₖ N(xₙ | μₖ, σₖ²)，先减去最大项再取指数，避免下溢
    a = log_terms(m, x)
    top = a.max(axis=1)
    return np.sum(top + np.log(np.exp(a - top[:, None]).sum(axis=1)))
def em_step(m):   # E 步算责任度，M 步按责任度加权重新估计（公式推演 1–4）
    a = log_terms(m, x)
    g = np.exp(a - a.max(axis=1, keepdims=True))
    g /= g.sum(axis=1, keepdims=True)   # 责任度 γₙₖ
    Nk = g.sum(axis=0)
    mu = g.T @ x / Nk
    s = np.sqrt((g * (x[:, None] - mu) ** 2).sum(axis=0) / Nk)
    return Nk / N, mu, np.maximum(s, 1e-3)   # 标准差不小于 0.001
def em(start, iters=50):   # start = 两个均值的初值；返回每次迭代的模型
    models = [(np.array([0.5, 0.5]), np.array(start, dtype=float), np.full(2, x.std()))]
    for _ in range(iters):
        models.append(em_step(models[-1]))
    return models
# 初值编号 i（1–20）：从数据里随机挑两个读数作为两个均值的初值（下面是页面挑中的序号）；编号 0：两个均值都取总平均（对称初值）
picks = {${[...new Set([init,...inits,1,2,3,4].filter(i=>i>0))].sort((a,b)=>a-b).map(i=>i+': '+JSON.stringify(pick(i)).replace(',',', ')).join(', ')}}
start_of = lambda i: x[picks[i]] if i > 0 else [x.mean(), x.mean()]`],
[0,`# 第 1 步：两批零件混在一起：p(x) = π₁N(x | μ₁, σ₁²) + π₂N(x | μ₂, σ₂²)
print(true_pi, true_mu, true_s, len(x1), N)   # = ${A(tr.pi)} ${A(tr.mu)} ${A(tr.s)} ${n1} ${N}：混合系数、均值、标准差，来自第一批的个数和总数`],
[1,`# 第 2 步：责任度 γ₁ = π₁N₁ / (π₁N₁ + π₂N₂)：这个读数来自第一批的概率（公式推演 1）
t = np.exp(log_terms((true_pi, true_mu, true_s), [x0])[0])
A = -1 / 2 + 1 / (2 * s2 ** 2)   # γ₁ = 0.5 ⇔ 两项相等：解一个二次方程
B = 10 / 1 - (10 + d) / s2 ** 2
C = -100 / 2 + (10 + d) ** 2 / (2 * s2 ** 2) + np.log(pi1 / 1) - np.log((1 - pi1) / s2)
r = np.roots([A, B, C])
print(f"{t[0]:.4f} {t[1]:.4f}", t / t.sum(), np.sort(r[np.isreal(r)].real))   # = ${A([comp(0,p.x0),comp(1,p.x0)],4)} ${A(g)} ${cuts.length?A(cuts):'()'}：x0 处的两项 πₖNₖ、责任度、γ₁ = 0.5 的分界点${cuts.length>1?'（两个根，离得远的那个在图外）':''}`],
[2,`# 第 3 步：EM：用当前参数猜每个读数的归属（责任度），再按归属重新估计参数
models = em(start_of(${init}))
pi, mu, s = models[k]
print(f"{log_lik(models[k]):.2f}", mu, s, pi)   # = ${F(R.ll[k],2)} ${A(mk.mu)} ${A(mk.s)} ${A(mk.pi)}：第 k 次迭代的对数似然、均值、标准差、混合系数`],
[3,`# 第 4 步：每次 EM 迭代，对数似然只升不降；不同初值可能停在不同的地方，对称初值则一直对称（公式推演 5）
lls = [log_lik(m) for m in em(start_of(${start}))]
print(f"{lls[k]:.2f}", all(b >= a - 1e-9 for a, b in zip(lls, lls[1:])))   # = ${F(get(start).ll[k],2)} True：初值 ${start} 第 k 次迭代的对数似然，并检查每一步都没有下降
final = [log_lik(em(start_of(i))[-1]) for i in [${inits.join(', ')}]]
print(f"{min(final):.2f} {max(final):.2f} {log_lik(em(start_of(0))[-1]):.2f}")   # = ${F(Math.min(...fin),2)} ${F(Math.max(...fin),2)} ${F(sym,2)}：四个初值第 50 次的最小、最大值，对称初值第 50 次的值`],
[4,`# 第 5 步：奇异性：让一个分量只盖住一个读数、标准差 s → 0，似然可以无限大
spike = lambda s: (np.array([1 - 1 / N, 1 / N]), np.array([x.mean(), x.max()]), np.array([x.std(), s]))
best = max(log_lik(em(start_of(i))[-1]) for i in [1, 2, 3, 4])   # EM 的结果（四个初值里最好的）
lo, hi = -60.0, 0.0   # 二分查找：s 小到多少，似然超过 EM 的结果
if log_lik(spike(1.0)) >= best:
    lo = hi = 0.0
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if log_lik(spike(10 ** mid)) >= best else (lo, mid)
print(f"{log_lik(spike(10 ** log_s)):.2f} {best:.2f} {(lo + hi) / 2:.1f} {log_lik(spike(1e-19)) - log_lik(spike(1e-20)):.2f}")   # = ${F(spLL(10**p.logsig),2)} ${F(best,2)} ${F(cross,1)} ${F(slope,2)}：当前 s 的对数似然、EM 结果、超过它所需的 lg s、s 每缩小 10 倍增加的量（ln 10）`]]};
CODES.vi=p=>{const b=viBound(p.x,p.m,p.s),rho=p.rho,a=viCached(['qp',p.x,p.m,p.s].join(),()=>viFitQP(p.x,p.m,p.s)),pq=viFitPQ(p.x),kk=Math.round(p.k),mf=viMeanField(rho,kk),xs=viGaussData(Math.round(p.N),state.seed).map(r4),st=viGaussStats(xs),E=viExact(st),vb=viVB(st,kk),q=vb.hist[kk];return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
m, s = ${pyNum(p.m)}, ${pyNum(p.s)}   # 近似分布 q(z) = N(m, s²) 的均值和标准差
x = ${pyNum(p.x)}   # 读数
rho = ${pyNum(rho)}   # 相关系数（第 2、4 步）
k = ${kk}   # 更新次数（第 4、5 步）

# 第 1–3 步的模型：z 的先验是两个峰 0.6 N(−1.5, 0.5²) + 0.4 N(1.5, 0.5²)，读数 x ~ N(z, 1)
w0, mu0, v0 = np.array([0.6, 0.4]), np.array([-1.5, 1.5]), 0.25
c = v0 + 1   # 每个峰下 x 的方差
lw = np.log(w0) - 0.5 * np.log(2 * np.pi * c) - (x - mu0) ** 2 / (2 * c)
ln_px = np.logaddexp(*lw)   # 证据 ln p(x)
w = np.exp(lw - ln_px)   # 后验 p(z | x) 仍是两个峰：权重 w、均值 mz、方差 vz
vz = 1 / (1 / v0 + 1)
mz = vz * (mu0 / v0 + x)
def ln_post(z):
    return np.logaddexp(*(np.log(w) - 0.5 * np.log(2 * np.pi * vz) - (np.asarray(z)[..., None] - mz) ** 2 / (2 * vz)).T)
e = np.linspace(-8, 8, 321)   # 对 q 求期望：z = m + s·ε，用辛普森公式在 ε ∈ [−8, 8] 上积分
we = np.where((np.arange(321) == 0) | (np.arange(321) == 320), 1, np.where(np.arange(321) % 2, 4, 2)) * (16 / 320) / 3 * np.exp(-e ** 2 / 2) / np.sqrt(2 * np.pi)
def kl_qp(m, s):   # KL(q‖p) = −H[q] − E_q[ln p(z | x)]
    return -(0.5 * np.log(2 * np.pi * np.e) + np.log(s)) - we @ ln_post(m + s * e)`],
[0,`# 第 1 步：ln p(x) = L(q) + KL(q‖p)：KL ≥ 0，所以 L(q) 是证据的下界，q 越接近后验，下界越紧（公式推演 1）
print(f"{ln_px:.3f} {ln_px - kl_qp(m, s):.3f} {kl_qp(m, s):.3f}")   # = ${F(b.lnpx)} ${F(b.L)} ${F(b.kl)}：证据、下界 L(q)、差距 KL(q‖p)`],
[1,`# 第 2 步：平均场：用两个独立的高斯 q₁(z₁)q₂(z₂) 去近似相关系数为 ρ 的二维高斯（方差都是 1）（公式推演 2、3）
Lam = np.linalg.inv([[1, rho], [rho, 1]])   # 精度矩阵 Λ
print(f"{rho:.2f} {1 / np.sqrt(Lam[0, 0]):.3f} {np.sqrt(np.linalg.eigvalsh([[1, rho], [rho, 1]])[0]):.3f}")   # = ${F(rho,2)} ${F(Math.sqrt(1-rho*rho))} ${F(Math.sqrt(1-rho))}：ρ、q 的标准差 1/√Λ₁₁ = √(1 − ρ²)、真实分布最窄方向的标准差（真实边缘标准差是 1）`],
[2,`# 第 3 步：最小化 KL(q‖p) 只会锁定一个峰；最小化 KL(p‖q) 则是匹配均值和方差，盖住两个峰
def grad(m, u):   # KL(q‖p) 对 m 和 u = ln s 的梯度
    s = np.exp(u)
    z = m + s * e
    r = np.exp(np.log(w) - 0.5 * np.log(2 * np.pi * vz) - (z[:, None] - mz) ** 2 / (2 * vz) - ln_post(z)[:, None])   # 每个峰的后验占比
    d = (r * (mz - z[:, None])).sum(axis=1) / vz   # d/dz ln p(z | x)
    return -(we @ d), -1 - s * (we @ (d * e))
mq, u, f, step = m, np.log(s), kl_qp(m, s), 0.2
for _ in range(3000):   # 从当前 (m, s) 出发做梯度下降，步长太大就减半
    gm, gu = grad(mq, u)
    g2 = gm * gm + gu * gu
    if g2 < 1e-14:
        break
    while True:
        mm, uu = mq - step * gm, u - step * gu
        ff = kl_qp(mm, np.exp(uu))
        if ff <= f - 0.3 * step * g2 or step < 1e-9:
            break
        step /= 2
    mq, u, f, step = mm, uu, ff, min(0.4, step * 1.5)
mean = w @ mz   # KL(p‖q) 的最优解：q 的均值、方差等于后验的
sd = np.sqrt(w @ (vz + mz ** 2) - mean ** 2)
print(f"{mq:.2f} {np.exp(u):.2f} {mean:.2f} {sd:.2f} {f:.3f} {kl_qp(mean, sd):.3f}")   # = ${F(a.m,2)} ${F(a.s,2)} ${F(pq.m,2)} ${F(pq.s,2)} ${F(a.kl)} ${F(pq.kl)}：两种结果的 m、s，以及各自的 KL(q‖p)`],
[3,`# 第 4 步：轮流更新：m₁ ← ρ m₂，m₂ ← ρ m₁，每次离真实均值 (0, 0) 近 ρ 倍（公式推演 4）
v = 1 - rho ** 2
kl_mf = lambda mm: 0.5 * ((mm[0] ** 2 - 2 * rho * mm[0] * mm[1] + mm[1] ** 2) / v - np.log(v))   # KL(q‖p)
mm = np.array([-2.0, 2.0])   # 起点
kl0 = kl_mf(mm)
for i in range(k):
    if i % 2 == 0:
        mm[0] = rho * mm[1]
    else:
        mm[1] = rho * mm[0]
print(mm, f"{kl0:.2f} {kl_mf(mm):.3f}")   # = ${A(mf.m)} ${F(mf.kls[0],2)} ${F(mf.kls[kk])}：第 k 次更新后的均值，KL(q‖p) 起点 → 现在`],
[4,`# 第 5 步：未知均值 μ 和精度 τ：q(μ)q(τ) 两个因子轮流更新，和真实后验（正态–伽马）比较（公式推演 5）
xd = np.array(${L(xs)})   # 页面上的 N = ${xs.length} 个读数（保留 4 位小数），来自 N(1, 0.5²)
N, xb = len(xd), xd.mean()
mu0_, l0, a0, b0 = 0.0, 0.1, 0.1, 0.1   # 先验参数
lN, aN = l0 + N, a0 + (N + 1) / 2
muN = (l0 * mu0_ + N * xb) / lN
q_mu, q_lam, q_b = 0.4, 1 / 0.25 ** 2, aN / 12   # 初始猜测：E[μ] = 0.4、标准差 0.25、E[τ] = 12
for i in range(k):
    if i % 2 == 0:   # 更新 q(μ)：精度 = (λ₀ + N) E[τ]
        q_mu, q_lam = muN, lN * aN / q_b
    else:   # 更新 q(τ)：b_N = b₀ + ½ E[λ₀(μ − μ₀)² + Σ(xₙ − μ)²]
        q_b = b0 + 0.5 * (l0 * ((q_mu - mu0_) ** 2 + 1 / q_lam) + np.sum((xd - q_mu) ** 2 + 1 / q_lam))
a_ex = a0 + N / 2   # 真实后验
b_ex = b0 + np.sum((xd - xb) ** 2) / 2 + l0 * N * (xb - mu0_) ** 2 / (2 * lN)
print(f"{aN / q_b:.2f} {a_ex / b_ex:.2f} {1 / np.sqrt(q_lam):.3f} {np.sqrt(b_ex / (lN * (a_ex - 1))):.3f}")   # = ${F(q.a/q.b,2)} ${F(E.a/E.b,2)} ${F(1/Math.sqrt(q.lam))} ${F(Math.sqrt(E.b/(E.l*(E.a-1))))}：E[τ]（q / 真实）、μ 的标准差（q / 真实）`]]};
const mcCodeSim=(p,s)=>{const n=Math.round(p.n),runs=mcDirect(p.d,n,8,s).map(a=>a.reduce((x,y)=>x+y,0)/n),mo=mcMoments(p.d),rej=mcReject(p.d,p.sq,n,s),start=[p.z0,p.z0],M=mcMetro2(p.rho,p.h,n,start,s),sm=mcStats2(M.path.slice(1)),G=mcGibbs2(p.rho,n,start,s),sg=mcStats2(G.full.slice(1)),M1=mcMetro1(p.d,p.h,n,p.z0,s);
 return[runs[0],Math.sqrt(runs.reduce((a,v)=>a+(v-mo.mean)**2,0)/8),100*rej.acc,100*M.acc,sm.m[0],sm.m[1],sg.m[0],sg.m[1],sg.r,100*M1.acc,M1.switches,M1.right]};
CODES.mcmc=p=>{const n=Math.round(p.n),mo=mcMoments(p.d),sd=Math.sqrt(mo.v),k=mcRejectK(p.d,p.sq),pg=mcCodeSim(p,state.seed),rho=p.rho,f=(i,d)=>F(pg[i],d);return[
[-1,`import numpy as np
from math import erf, sqrt
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
n = ${n}   # 样本数 / 步数
h = ${pyNum(p.h)}   # 提议的步长
rho = ${pyNum(rho)}   # 二维高斯的相关系数（第 3、4 步）
sq = ${pyNum(p.sq)}   # 拒绝采样提议分布的标准差（第 2 步）
d = ${pyNum(p.d)}   # 两个槽位的距离
z0 = ${pyNum(p.z0)}   # 起点

# 目标分布：两个槽 0.6 N(−d/2, 0.5²) + 0.4 N(d/2, 0.5²)
w, mu, s = np.array([0.6, 0.4]), np.array([-d / 2, d / 2]), 0.5
p_tilde = lambda z: w @ np.exp(-(np.asarray(z, dtype=float)[..., None] - mu) ** 2 / (2 * s * s)).T   # 未归一化，积分 Z_p = √(2π)·0.5
def sample_target(L):
    k = (rng.random(L) >= w[0]).astype(int)   # 先抽属于哪个槽，再在槽里抽
    return mu[k] + s * rng.standard_normal(L)`],
[0,`# 第 1 步：蒙特卡洛：用 L 个样本的平均估计期望，误差约为 σ/√L（公式推演 1）
mean_true = w @ mu
sd_true = np.sqrt(s * s + w @ mu ** 2 - mean_true ** 2)
print(f"{mean_true:.3f} {sd_true / np.sqrt(n):.3f}")   # = ${F(mo.mean)} ${F(sd/Math.sqrt(n))}：真实均值、理论标准差 σ/√L
est = np.array([sample_target(n).mean() for _ in range(8)])   # 8 组，每组 n 个样本
print(f"{est[0]:.3f} {np.sqrt(np.mean((est - mean_true) ** 2)):.3f}")   # 接近 页面上的 ${f(0)} ${f(1)}：第 1 组估计、8 组估计的均方根偏差；随机数不同，数值会有出入`],
[1,`# 第 2 步：拒绝采样：从 q 里抽 z，再在 [0, k q(z)] 里均匀撒点，落在 p̃(z) 下面的留下（公式推演 2）
q = lambda z: np.exp(-z * z / (2 * sq * sq)) / (sq * np.sqrt(2 * np.pi))
grid = -8 + 16 * np.arange(4001) / 4000
k = np.max(p_tilde(grid) / q(grid)) * 1.0001   # k q(z) 要处处盖住 p̃(z)
print(f"{k:.2f} {100 * np.sqrt(2 * np.pi) * s / k:.1f}%")   # = ${F(k,2)} ${F(100*MC_ZP/k,1)}%：常数 k、理论接受率 Z_p / k
z = sq * rng.standard_normal(n)
u = rng.random(n) * k * q(z)
print(f"{100 * np.mean(u <= p_tilde(z)):.1f}%")   # 接近 页面上的 ${f(2,1)}%：这 n 个点的接受率`],
[2,`# 第 3 步：Metropolis：在二维高斯（相关系数 ρ）上随机走一步，按 min(1, p(新)/p(旧)) 决定是否接受（公式推演 3）
log_p2 = lambda z: -(z[0] ** 2 - 2 * rho * z[0] * z[1] + z[1] ** 2) / (2 * (1 - rho ** 2))
z, acc, path = np.array([z0, z0]), 0, []
for _ in range(n):
    c = z + h * rng.standard_normal(2)   # 提议
    if np.log(max(rng.random(), 1e-300)) < log_p2(c) - log_p2(z):
        z, acc = c, acc + 1
    path.append(z)   # 被拒绝时，旧位置再记一次
print(f"{h:.2f} {np.sqrt(1 - rho):.2f}")   # = ${F(p.h,2)} ${F(Math.sqrt(1-rho),2)}：步长和最窄方向的标准差 √(1 − ρ)
print(f"{100 * acc / n:.1f}%", np.mean(path, axis=0))   # 接近 页面上的 ${f(3,1)}% (${f(4,2)}, ${f(5,2)})：接受率、样本均值（真值 (0, 0)）`],
[3,`# 第 4 步：吉布斯采样：轮流从条件分布 z₁ | z₂ ~ N(ρz₂, 1 − ρ²) 和 z₂ | z₁ 里抽，每一步都接受（公式推演 4、5）
z, full = np.array([z0, z0]), []
for _ in range(n):
    z[0] = rho * z[1] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
    z[1] = rho * z[0] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
    full.append(z.copy())
full = np.array(full)
print(f"{np.sqrt(1 - rho ** 2):.2f} {np.sqrt(1 + rho):.2f} {1 / (1 - rho):.1f}")   # = ${F(Math.sqrt(1-rho*rho),2)} ${F(Math.sqrt(1+rho),2)} ${F(1/(1-rho),1)}：条件标准差、长轴标准差、近似独立需要间隔的轮数 (L/l)²
print(full.mean(axis=0), f"{np.corrcoef(full.T)[0, 1]:.2f}")   # 接近 页面上的 (${f(6,2)}, ${f(7,2)}) ${f(8,2)}：样本均值（真值 (0, 0)）、相关系数（真值 ${F(rho,2)}）`],
[4,`# 第 5 步：两个槽离得远时，小步长的 Metropolis 链会被困在一个槽里，很少跳到另一个
z, acc, switches, right = z0, 0, 0, 0
for _ in range(n):
    c = z + h * rng.standard_normal()
    if np.log(max(rng.random(), 1e-300)) < np.log(max(p_tilde(c), 1e-300)) - np.log(p_tilde(z)):
        switches += (c > 0) != (z > 0)
        z, acc = c, acc + 1
    right += z > 0
Phi = lambda t: 0.5 * (1 + erf(t / sqrt(2)))
print(f"{w @ np.array([1 - Phi(-m / s) for m in mu]):.3f}")   # = ${F(mcRightProb(p.d))}：真实分布落在右槽（z > 0）的概率
print(f"{100 * acc / n:.1f}%", switches, f"{right / n:.3f}")   # 接近 页面上的 ${f(9,1)}% ${pg[10]} ${f(11)}：接受率、在两槽之间跳转的次数、链落在右槽的比例`]]};
CODE_NEAR.mcmc=p=>{const b=simBounds(s=>mcCodeSim(p,s),300);return[[b[0],b[1]],[b[2]],[b[3],b[4],b[5]],[b[6],b[7],b[8]],[b[9],b[10],b[11]]]};
const hmcCodeSims=(p,s)=>{const sl=hmcSliceChain(s,p.w,4000),h1=hmc1d(s,p.eps,Math.round(p.L),5000),zb=HMC_NORM.zb;return[sl.rec.reduce((a,t)=>a+t.evals,0)/4000,sl.zs.filter(z=>z>zb).length/4000,h1.acc,h1.zs.filter(z=>z>zb).length/5000]};
const hmcCodeSims2=(p,s)=>{const L=Math.round(p.L),g=hmc2d(s,p.eps,L,p.smin,200),st=a=>{const m=a.reduce((x,y)=>x+y,0)/a.length;return[m,Math.sqrt(a.reduce((x,v)=>x+(v-m)**2,0)/(a.length-1))]},n=Math.round(p.nc);return[g.acc,g.macc,g.hj,g.mj,...st(hmcChainRuns(s,p.mu,1,1000,40)),...st(hmcChainRuns(s,p.mu,n,1000,40))]};
CODES.hmc=p=>{const L=Math.round(p.L),eps=p.eps,n=Math.round(p.nc),I=hmcIntegrators(eps,L),last=P=>P[P.length-1],Hs=[I.eu,I.me,I.lf].map(P=>I.H(last(P))),hf=x=>Math.abs(x)<1e6?'.3f':'.3e',hv=x=>Math.abs(x)<1e6?F(x):E3(x),a=hmcCodeSims(p,state.seed),b=hmcCodeSims2(p,state.seed);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
eps, L = ${pyNum(eps)}, ${L}   # 蛙跳步长 ε、每次的蛙跳步数
w = ${pyNum(p.w)}   # 切片的初始宽度（第 1 步）
smin = ${pyNum(p.smin)}   # 二维高斯窄方向的标准差（第 4 步）
mu = ${pyNum(p.mu)}   # p₁ 的中心（第 5 步）
n_mid = ${n}   # 中间分布的个数（第 5 步）

# 第 1、2 步的目标：两个峰 p̃(z) = exp(−(z + 1)²/(2·0.55²)) + 0.7 exp(−(z − 1.5)²/(2·0.45²))，能量 E = −ln p̃
p_tilde = lambda z: np.exp(-(z + 1) ** 2 / (2 * 0.55 ** 2)) + 0.7 * np.exp(-(z - 1.5) ** 2 / (2 * 0.45 ** 2))
def dE(z):
    a, b = np.exp(-(z + 1) ** 2 / (2 * 0.55 ** 2)), 0.7 * np.exp(-(z - 1.5) ** 2 / (2 * 0.45 ** 2))
    return (a * (z + 1) / 0.55 ** 2 + b * (z - 1.5) / 0.45 ** 2) / (a + b)
zg = -0.5 + 0.001 * np.arange(1501)
zb = zg[np.argmin(p_tilde(zg))]   # 两峰之间的谷底，右边算右峰
zz = -6 + 0.001 * np.arange(12001)
tw = np.where((zz == zz[0]) | (zz == zz[-1]), 0.5, 1.0) * p_tilde(zz)   # 梯形法积分
right_true = tw[zz > zb].sum() / tw.sum()

def leapfrog(z, r, eps, L, grad):   # 蛙跳：半步动量、整步位置、半步动量（公式推演 2、3）
    z, r = np.array(z, dtype=float), np.array(r, dtype=float)
    g = grad(z)
    for _ in range(L):
        r -= eps / 2 * g
        z += eps * r
        g = grad(z)
        r -= eps / 2 * g
    return z, r`],
[0,`# 第 1 步：切片采样：在 [0, p̃(z)] 里抽一个高度 u，再在 {z : p̃(z) ≥ u} 上均匀地抽新的 z（公式推演 1）
z, evals, zs = 0.0, 0, []
for _ in range(4000):
    u = rng.random() * p_tilde(z)
    lo = z - w * rng.random()   # 随机放一个宽 w 的窗口
    hi = lo + w
    evals += 2
    while p_tilde(lo) > u:   # 两端还在切片里，就往外扩
        lo -= w
        evals += 1
    while p_tilde(hi) > u:
        hi += w
        evals += 1
    while True:   # 在窗口里抽，抽到切片外就把窗口朝 z 收缩
        zs_new = lo + rng.random() * (hi - lo)
        evals += 1
        if p_tilde(zs_new) >= u:
            break
        lo, hi = (zs_new, hi) if zs_new < z else (lo, zs_new)
    z = zs_new
    zs.append(z)
print(f"{right_true:.3f}")   # = ${F(HMC_NORM.right)}：真实分布在右峰的比例
print(f"{evals / 4000:.2f} {np.mean(np.array(zs) > zb):.3f}")   # 接近 页面上的 ${F(a[0],2)} ${F(a[1])}：每次更新平均算 p̃ 的次数、右峰样本比例`],
[1,`# 第 2 步：哈密顿蒙特卡洛：每次重新抽动量 r ~ N(0, 1)，沿 H = E(z) + r²/2 走 L 步蛙跳，再按 min(1, e^(H − H*)) 接受
z, acc, zs = -1.0, 0, []
for _ in range(5000):
    r0 = rng.standard_normal()
    z1, r1 = leapfrog([z], [r0], eps, L, dE)
    H0 = -np.log(p_tilde(z)) + r0 ** 2 / 2
    with np.errstate(all="ignore"):
        H1 = -np.log(p_tilde(z1[0])) + r1[0] ** 2 / 2
    if np.isfinite(H1) and rng.random() < min(1.0, np.exp(H0 - H1)):
        z, acc = z1[0], acc + 1
    zs.append(z)
print(f"{acc / 5000:.3f} {np.mean(np.array(zs) > zb):.3f}")   # 接近 页面上的 ${F(a[2])} ${F(a[3])}：接受率、右峰样本比例`],
[2,`# 第 3 步：在 H = (z² + r²)/2 上比较三种积分方法：欧拉法会让能量越来越大，蛙跳法几乎守恒
H = lambda z, r: (z * z + r * r) / 2
z, r = 0.0, 1.0
for _ in range(L):   # 欧拉法：用旧的 r 和 z 同时更新
    z, r = z + eps * r, r - eps * z
H_euler = H(z, r)
z, r = 0.0, 1.0
for _ in range(L):   # 改进的欧拉法：先更新 r，再用新的 r 更新 z
    r = r - eps * z
    z = z + eps * r
H_mod = H(z, r)
zl, rl = leapfrog([0.0], [1.0], eps, L, lambda z: z)
print(f"{H_euler:${hf(Hs[0])}} {H_mod:${hf(Hs[1])}} {H(zl[0], rl[0]):${hf(Hs[2])}}")   # = ${Hs.map(hv).join(' ')}：${L} 步后的 H（欧拉 / 改进欧拉 / 蛙跳），真实值是 0.5`],
[3,`# 第 4 步：狭长的二维高斯（长轴标准差 1、窄方向 smin，转了 45°）：HMC 一次能走很远，随机游走只能小步挪
c = np.sqrt(0.5)
R = np.array([[c, c], [-c, c]])   # 转到主轴坐标
prec = np.array([1.0, 1 / smin ** 2])
E2 = lambda z: 0.5 * prec @ (R @ z) ** 2
grad2 = lambda z: R.T @ (prec * (R @ z))
start = R.T @ np.array([-1.5, 0.0])
z, acc, hz = start.copy(), 0, [start]
for _ in range(200):
    r0 = rng.standard_normal(2)
    z1, r1 = leapfrog(z, r0, eps, L, grad2)
    dH = E2(z1) + r1 @ r1 / 2 - E2(z) - r0 @ r0 / 2
    if np.isfinite(dH) and rng.random() < min(1.0, np.exp(-dH)):
        z, acc = z1, acc + 1
    hz.append(z)
m, macc, mz = start.copy(), 0, [start]
for _ in range(200 * L):   # Metropolis：步长 smin，和 HMC 算同样多次梯度 / 密度
    q = m + smin * rng.standard_normal(2)
    if rng.random() < np.exp(E2(m) - E2(q)):
        m, macc = q, macc + 1
    mz.append(m)
long_axis = lambda zs, k: np.mean(np.abs(np.diff((np.array(zs)[::k] @ R.T)[:, 0])))   # 每次迭代沿长轴移动的距离
print(f"{acc / 200:.2f} {macc / (200 * L):.2f} {long_axis(hz, 1):.2f} {long_axis(mz, L):.2f}")   # 接近 页面上的 ${b.slice(0,4).map(x=>F(x,2)).join(' ')}：接受率（HMC / Metropolis）、每次迭代沿长轴的平均移动（HMC / Metropolis）
print(f"{eps * L:.2f} {2 * np.pi:.2f}")   # = ${F(eps*L,2)} 6.28：轨迹长度 εL 和长轴方向的周期 2π`],
[4,`# 第 5 步：估计配分函数之比 Z₁/Z₀ = E₀[e^(−E₁ + E₀)]：p₀、p₁ 离得远时直接估计很不稳，中间插几个分布连乘就稳得多（公式推演 5）
s1 = 0.4   # E₀ = z²/2，E₁ = (z − μ)²/(2·0.4²)，真实 ln(Z₁/Z₀) = ln 0.4
def chained(n, budget=1000):
    per, ln = budget // n, 0.0
    for i in range(1, n + 1):
        a0, a1 = (i - 1) / n, i / n
        lam = (1 - a0) + a0 / s1 ** 2   # 中间分布 E_α = (1 − α)E₀ + αE₁ 也是高斯，可以直接抽样
        z = a0 * mu / s1 ** 2 / lam + rng.standard_normal(per) / np.sqrt(lam)
        d = (z - mu) ** 2 / (2 * s1 ** 2) - z * z / 2
        ln += np.log(np.mean(np.exp(-(a1 - a0) * d)))
    return ln
direct = [chained(1) for _ in range(40)]
chain = [chained(n_mid) for _ in range(40)]
print(f"{np.log(s1):.3f}")   # = ${F(Math.log(HMC_S1))}：真实值
print(f"{np.mean(direct):.3f} {np.std(direct, ddof=1):.3f} {np.mean(chain):.3f} {np.std(chain, ddof=1):.3f}")   # 接近 页面上的 ${b.slice(4).map(x=>F(x)).join(' ')}：直接估计、链式估计各 40 次的平均和标准差`]]};
CODE_NEAR.hmc=p=>{const a=simBounds(s=>hmcCodeSims(p,s),40),b=simBounds(s=>hmcCodeSims2(p,s),60);return[[a[0],a[1]],[a[2],a[3]],[b[0],b[1],b[2],b[3]],[b[4],b[5],b[6],b[7]]]};
const pcaCodeSim=(p,s)=>{const raw=pcaData(p,s),k=10**p.logk,st=pcaStats(raw),pr=pcaProject(raw,st,p.theta*PI/180),sk=pcaStats(raw.map(([x,y])=>[x,k*y])),w=pcaWhiten(raw,st),q=Math.sqrt(-2*Math.log(.05)),inside=w.filter(([a,b])=>a*a+b*b<=q*q).length;
 return[pr.variance,pcaAngle(st.angle),st.l1,pr.J,st.trace,st.l2,pcaAngle(sk.angle),100*sk.l1/sk.trace,1+Math.abs(st.r),1-Math.abs(st.r),100*inside/raw.length]};
CODES.pca=p=>{const S_=[[p.sx*p.sx,p.rho*p.sx*p.sy],[p.rho*p.sx*p.sy,p.sy*p.sy]],e=eigen2(S_[0][0],S_[0][1],S_[1][1]),pg=pcaCodeSim(p,state.seed),f=(i,d=3)=>F(pg[i],d);return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
theta = ${pyNum(p.theta)}   # 投影方向，单位度
sx, sy, rho = ${pyNum(p.sx)}, ${pyNum(p.sy)}, ${pyNum(p.rho)}   # 两个方向的标准差 / mm、相关系数
n = ${Math.round(p.n)}   # 样本数
k = 10 ** ${pyNum(p.logk)}   # y 的单位换算系数（第 4 步）

a, b = rng.standard_normal((2, n))   # 抽样：和“二维高斯分布”页一样
X = np.column_stack([sx * a, sy * (rho * a + np.sqrt(1 - rho ** 2) * b)])
def stats(X):   # 样本协方差 S（除以 N）和它的特征分解，特征值从大到小
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / len(X)
    lam, U = np.linalg.eigh(S)
    return S, lam[::-1], U[:, ::-1]
angle = lambda u: np.degrees(np.arctan2(u[1], u[0])) % 180   # 方向的角度，折算到 [0°, 180°)
S, lam, U = stats(X)
u = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])   # 投影方向的单位向量`],
[0,`# 第 1 步：把每个样本投影到方向 u 上，投影坐标的方差 = uᵀSu（公式推演 1）
z = (X - X.mean(axis=0)) @ u
print(f"{z.var():.3f} {u @ S @ u:.3f}")   # 接近 页面上的 ${f(0)}：两种算法结果相同（投影方差 / mm²）；样本是随机的，数值会有出入`],
[1,`# 第 2 步：让 uᵀSu 最大的方向，就是 S 最大特征值对应的特征向量（公式推演 2）
print(f"{angle(U[:, 0]):.1f} {lam[0]:.3f}")   # 接近 页面上的 ${f(1,1)} ${f(2)}：第一主成分的方向（度）、最大特征值
Sigma = np.array([[sx ** 2, rho * sx * sy], [rho * sx * sy, sy ** 2]])   # 总体协方差，样本多时 S 接近它
l_true, U_true = np.linalg.eigh(Sigma)
print(f"{angle(U_true[:, 1]):.1f} {l_true[1]:.3f}")   # = ${F(pcaAngle(e.angle),1)} ${F(e.l1)}：用总体协方差算出的方向和最大特征值`],
[2,`# 第 3 步：重建误差 J = 平均 ‖xₙ − x̃ₙ‖²；投影方差 + 重建误差 = 总方差 tr S，所以方差最大就是误差最小（公式推演 3、4）
Xc = X - X.mean(axis=0)
J = np.mean(np.sum((Xc - np.outer(Xc @ u, u)) ** 2, axis=1))
print(f"{u @ S @ u:.3f} {J:.3f} {np.trace(S):.3f} {lam[1]:.3f}")   # 接近 页面上的 ${f(0)} ${f(3)} ${f(4)} ${f(5)}：投影方差、重建误差、总方差、最小可能的误差 λ₂`],
[3,`# 第 4 步：只把 y 的单位换掉（乘以 k），主成分方向就变了；先标准化（相关矩阵）才不受单位影响
Sk, lk, Uk = stats(X * [1, k])
r = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])   # 样本相关系数
print(f"{angle(Uk[:, 0]):.1f} {100 * lk[0] / lk.sum():.1f}% {1 + abs(r):.2f} {1 - abs(r):.2f}")   # 接近 页面上的 ${f(6,1)} ${f(7,1)}% ${f(8,2)} ${f(9,2)}：换单位后第一主成分的方向和占比，标准化后的两个特征值 1 ± |r|`],
[4,`# 第 5 步：白化：投影到主轴上，再各自除以 √λ，数据的协方差变成单位矩阵（公式推演 5）
Y = (X - X.mean(axis=0)) @ U / np.sqrt(lam)
print(Y.T @ Y / n)   # = [[1.000, 0.000], [0.000, 1.000]]：白化后的协方差
r95 = np.sqrt(-2 * np.log(0.05))   # 二维标准正态的 95% 圆半径
print(f"{100 * np.mean(np.sum(Y ** 2, axis=1) <= r95 ** 2):.1f}%")   # 接近 页面上的 ${f(10,1)}%：落在 95% 圆内的样本比例`]]};
CODE_NEAR.pca=p=>{const b=simBounds(s=>pcaCodeSim(p,s),200),ang=j=>{const x=b[j];return x[1]-x[0]>120?[-1,181]:x};return[[b[0],b[0]],[ang(1),b[2]],[b[0],b[3],b[4],b[5]],[ang(6),b[7],b[8],b[9]],[b[10]]]};
CODES.ppca=p=>{const sig=p.sig,W=PP_W,wn2=W[0]*W[0]+W[1]*W[1],X0=ppData(state.seed,sig).map(d=>[r4(d.x[0]),r4(d.x[1])]),s0=ppStats(X0),k=Math.round(p.it),th=Math.atan2(s0.u2[1],s0.u2[0])+10*PI/180,E=ppEM(X0,[Math.cos(th),Math.sin(th)],8),Hk=E.hist[k],M=ppML(X0),mw=M.W[0]**2+M.W[1]**2,
 Dk=kpData(state.seed).map(q=>({x:[r4(q.x[0]),r4(q.x[1])],k:q.k})),KF=kpFit(Dk,p.c,8),tot=KF.lam.reduce((s,v)=>s+Math.max(0,v),0),kc=Math.round(p.kc)-1,big=KF.A[kc].reduce((b,v,i)=>Math.abs(v)>Math.abs(KF.A[kc][b])?i:b,0),sg=KF.A[kc][big]<0?-1:1,
 ym=[0,1,2].map(g=>{const v=Dk.filter(q=>q.k===g).map(q=>sg*kpProj(KF,q.x,kc));return v.reduce((s,x)=>s+x,0)/v.length}),XY=a=>'['+a.map(q=>'['+pyNum(q[0])+', '+pyNum(q[1])+']').join(', ')+']';return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
sig = ${pyNum(sig)}   # 生成数据的噪声标准差 σ（第 1–3 步）
it = ${k}   # EM 迭代次数（第 2 步）
kc = ${kc+1}   # 查看第几个核主成分（第 5 步）
c = ${pyNum(p.c)}   # 高斯核 exp(−‖x − x'‖²/c) 的宽度（第 4、5 步）

W = np.array([1.2, 0.7])   # 生成模型 x = W z + ε，z ~ N(0, 1)，ε ~ N(0, σ²I)
# 页面上按这个模型抽的 60 个点（保留 4 位小数）
X = np.array(${XY(X0)})
N = len(X)
Xc = X - X.mean(axis=0)
S = Xc.T @ Xc / N   # 样本协方差（除以 N）
lam2, lam1 = np.linalg.eigvalsh(S)`],
[0,`# 第 1 步：生成模型：沿 W 的方差是 ‖W‖² + σ²，垂直方向只有噪声 σ²；整体协方差 C = WWᵀ + σ²I（公式推演 1）
C = np.outer(W, W) + sig ** 2 * np.eye(2)
print(f"{W @ W + sig ** 2:.3f} {sig ** 2:.3f}", C)   # = ${F(wn2+sig*sig)} ${F(sig*sig)} [[${F(W[0]*W[0]+sig*sig)}, ${F(W[0]*W[1])}], [${F(W[0]*W[1])}, ${F(W[1]*W[1]+sig*sig)}]]：沿 W / 垂直方向的方差，C`],
[1,`# 第 2 步：σ² → 0 时的 EM：E 步把每个点投影到 W 上（ωₙ），M 步按 ωₙ 重新拟合 W，像皮筋一样转到主轴
a = 0.5 * np.arctan2(2 * S[0, 1], S[0, 0] - S[1, 1])   # 第一主轴的角度
u1, u2 = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
t0 = np.arctan2(u2[1], u2[0]) + np.radians(10)   # 起点：和第一主轴差 80°
w = np.array([np.cos(t0), np.sin(t0)])
for _ in range(it):
    om = Xc @ w / (w @ w)   # E 步
    w = om @ Xc / (om @ om)   # M 步
om = Xc @ w / (w @ w)
err = np.mean(np.sum((Xc - np.outer(om, w)) ** 2, axis=1))   # 平均“皮筋长度”平方
print(f"{np.degrees(np.arccos(min(1, abs(w @ u1) / np.linalg.norm(w)))):.2f} {err:.4f} {lam2:.4f}")   # = ${F(ppAngle(Hk.W,E.s.u1),2)} ${F(Hk.err,4)} ${F(E.s.l2,4)}：和第一主轴的夹角（度）、平均皮筋长度平方、它的最小值 λ₂`],
[2,`# 第 3 步：极大似然解：σ²_ML = λ₂（丢掉的方向的方差），‖W_ML‖² = λ₁ − σ²；后验均值会向内收缩（公式推演 2、3、4）
s2 = lam2
W_ml = u1 * np.sqrt(lam1 - s2)
C = np.outer(W_ml, W_ml) + s2 * np.eye(2)
log_lik = -N / 2 * (2 * np.log(2 * np.pi) + np.log(np.linalg.det(C)) + np.trace(np.linalg.solve(C, S)))
print(f"{lam1:.3f} {s2:.3f} {W_ml @ W_ml:.3f} {W_ml @ W_ml / (W_ml @ W_ml + s2):.3f} {log_lik:.2f}")   # = ${F(M.l1)} ${F(M.s2)} ${F(mw)} ${F(mw/(mw+M.s2))} ${F(ppLogLik(X0,M.W,M.s2),2)}：λ₁、σ²_ML、‖W_ML‖²、收缩系数、对数似然`],
[3,`# 第 4 步：核 PCA：在特征空间里做 PCA，只需要核矩阵；先把它中心化，再求特征值（公式推演 5）
Z = np.array(${XY(Dk.map(q=>q.x))})   # 三个簇，每簇 30 个点（页面上的，保留 4 位小数）
K = np.exp(-((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2) / c)
n = len(Z)
rm = K.mean(axis=1)
Kc = K - rm[:, None] - rm[None, :] + rm.mean()   # 中心化
vals, vecs = np.linalg.eigh(Kc)
vals, vecs = vals[::-1], vecs[:, ::-1]   # 从大到小
lam = vals / n   # 特征空间协方差的特征值
print(" ".join(f"{v:.4f}" for v in lam[:4]), np.sum(lam > 0.01 * lam[0]), f"{lam[:2].sum() / np.maximum(lam, 0).sum():.3f}")   # = ${KF.lam.slice(0,4).map(v=>F(v,4)).join(' ')} ${KF.lam.filter(v=>v>KF.lam[0]*.01).length} ${F((KF.lam[0]+KF.lam[1])/tot)}：前 4 个特征值（远多于数据维度 2 个）、大于 λ₁ 的 1% 的成分数、前两个成分的占比`],
[4,`# 第 5 步：第 kc 个核主成分的投影 y(x) = Σₙ aₙ k̃(x, xₙ)；特征向量的正负号可以任意取，这里约定绝对值最大的分量为正
i = kc - 1
v = vecs[:, i] * np.sign(vecs[np.argmax(np.abs(vecs[:, i])), i])
a_i = v / np.sqrt(vals[i])   # 归一化：λᵢ N aᵢᵀaᵢ = 1
y = (K - K.mean(axis=1, keepdims=True) - rm[None, :] + rm.mean()) @ a_i   # 每个点的投影
print(f"{lam[i]:.4f} {lam[i] / np.maximum(lam, 0).sum():.3f}", [f"{y[g * 30:(g + 1) * 30].mean():.2f}" for g in range(3)])   # = ${F(KF.lam[kc],4)} ${F(KF.lam[kc]/tot)} [${ym.map(v=>"'"+F(v,2)+"'").join(', ')}]：λ、占比、三个簇（左下、上、右）的平均投影`]]};
const hmmCodeSim=(p,s)=>{const P=hmmModel(p.a,p.sd),D=hmmData(s,p.a,p.sd,800),Fb=hmmFB(D.x,P),nv=hmmNaive(D.x,P),z0=nv.findIndex(v=>v===0);return[z0>=0?z0+1:NaN,Fb.lnp/Math.LN10,Math.min(...Fb.c),Math.max(...Fb.c)]};
CODES.hmm=p=>{const a=p.a,sd=p.sd,P=hmmModel(a,sd),D2=hmmData(state.seed,a,sd,200),x2=D2.x.map(r4),x=x2.slice(0,HMM_T),z=D2.z.slice(0,HMM_T),n=Math.round(p.n)-1,Fb=hmmFB(x,P),V=hmmViterbi(x,P),gp=Fb.g.map(g=>g.indexOf(Math.max(...g))),err=q=>q.reduce((s,k,i)=>s+(k!==z[i]),0),lg=hmmLogJoint(x,gp,P),
 it=Math.round(p.it),H=hmmEM(x2,hmmInit(x2),it),Pk=H[it].P,tl=hmmFB(x2,P).lnp,pg=hmmCodeSim(p,state.seed),lgs=v=>Number.isFinite(v)?F(v):'-inf';return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
a = ${pyNum(a)}   # 状态 1、3 的停留概率
n = ${n+1}   # 查看的时刻（第 2 步，从 1 数起）
it = ${it}   # EM 迭代次数（第 5 步）
sd = ${pyNum(sd)}   # 发射噪声的标准差

# 三个状态，读数 x ~ N(μ_z, sd²)；状态 1、3 不能直接互跳
mu = np.array([0.0, 1.5, 3.0])
A = np.array([[a, 1 - a, 0], [(1 - a) / 2, a, (1 - a) / 2], [0, 1 - a, a]])   # A[j, k] = p(zₙ = k | zₙ₋₁ = j)
pi = np.full(3, 1 / 3)
# 页面上的 200 步（读数保留 4 位小数；前 60 步就是图里那段）和真实状态（0、1、2 表示状态 1、2、3）
x_all = np.array(${L(x2)})
z_all = np.array(${'['+D2.z.join(', ')+']'})
x, z = x_all[:60], z_all[:60]
emis = lambda x, mu, sd: np.exp(-(np.asarray(x)[:, None] - mu) ** 2 / (2 * sd ** 2)) / (np.sqrt(2 * np.pi) * sd)   # p(xₙ | zₙ = k)

def forward_backward(x, pi, A, mu, sd):   # 带缩放的前向-后向：α̂ 每步归一化，cₙ = p(xₙ | x₁…xₙ₋₁)（公式推演 1–3）
    E = emis(x, mu, sd)
    ah, c = np.zeros_like(E), np.zeros(len(x))
    for t in range(len(x)):
        v = E[t] * (ah[t - 1] @ A if t else pi)
        c[t] = v.sum()
        ah[t] = v / c[t]
    bh = np.ones_like(E)
    for t in range(len(x) - 2, -1, -1):
        bh[t] = A @ (E[t + 1] * bh[t + 1]) / c[t + 1]
    xi = ah[:-1, :, None] * A[None] * (E[1:] * bh[1:])[:, None, :] / c[1:, None, None]   # ξ(zₙ₋₁, zₙ)
    return ah, ah * bh, xi, np.log(c).sum(), c`],
[0,`# 第 1 步：马尔可夫链：每一步以概率 a 留在原状态，平均停留 1/(1 − a) 步；我们只看到读数，看不到状态
print(f"{a:.2f} {1 / (1 - a):.1f}", np.sum(z[1:] != z[:-1]), np.bincount(z, minlength=3))   # = ${F(a,2)} ${F(1/(1-a),1)} ${z.filter((k,i)=>i&&k!==z[i-1]).length} [${[0,1,2].map(k=>z.filter(q=>q===k).length).join(' ')}]：停留概率、平均停留步数、60 步中状态改变的次数、三个状态出现的次数`],
[1,`# 第 2 步：滤波 α̂(zₙ) 只用到第 n 步为止的读数；平滑 γ(zₙ) 用上全部读数
ah, gamma, xi, ln_p, c = forward_backward(x, pi, A, mu, np.full(3, sd))
print(f"{x[n - 1]:.2f}", z[n - 1] + 1, ah[n - 1], gamma[n - 1], f"{ln_p:.3f}")   # = ${F(x[n],2)} ${z[n]+1} ${A(Fb.ah[n])} ${A(Fb.g[n])} ${F(Fb.lnp)}：时刻 n 的读数、真实状态、滤波、平滑、ln p(X) = Σ ln cₙ`],
[2,`# 第 3 步：不缩放的前向递推，α 是很多个小于 1 的数连乘，序列一长就下溢成 0；缩放后改为累加 ln cₙ
zz = [rng.choice(3, p=pi)]   # 按模型新抽一条 800 步的序列
for _ in range(799):
    zz.append(rng.choice(3, p=A[zz[-1]]))
xl = mu[zz] + sd * rng.standard_normal(800)
alpha, under = pi * emis(xl[:1], mu, sd)[0], None
for t in range(1, 800):
    alpha = (alpha @ A) * emis(xl[t:t + 1], mu, sd)[0]   # 不缩放
    if under is None and alpha.sum() == 0:
        under = t + 1
print(under if under else "未下溢")   # 接近 页面上的 ${Number.isFinite(pg[0])?pg[0]:'未下溢'}：第几步变成 0
_, _, _, ln_pl, cl = forward_backward(xl, pi, A, mu, np.full(3, sd))
print(f"{ln_pl / np.log(10):.1f} {cl.min():.3f} {cl.max():.3f}")   # 接近 页面上的 ${F(pg[1],1)} ${F(pg[2])} ${F(pg[3])}：缩放后求得的 log₁₀ p(X)、cₙ 的最小值和最大值；序列是新抽的，数值会有出入`],
[3,`# 第 4 步：维特比算法：在对数域里取最大并记下来路，得到联合概率最大的整条状态序列（公式推演 4）
with np.errstate(divide="ignore"):
    lA, lE = np.log(A), np.log(emis(x, mu, sd))
w, back = np.log(pi) + lE[0], []
for t in range(1, 60):
    cand = w[:, None] + lA   # cand[j, k]：从 j 走到 k
    back.append(cand.argmax(axis=0))
    w = cand.max(axis=0) + lE[t]
path = [int(w.argmax())]
for bp in reversed(back):
    path.insert(0, int(bp[path[0]]))
path, each = np.array(path), gamma.argmax(axis=1)   # each：每个时刻各自取 γ 最大的状态
def log_joint(zs):
    with np.errstate(divide="ignore"):
        return np.log(pi[zs[0]]) + np.sum(lA[zs[:-1], zs[1:]]) + np.sum(lE[np.arange(60), zs])
print(np.sum(path != z), np.sum(each != z), f"{w.max():.3f} {log_joint(each):.3f}", np.sum(path != each))   # = ${err(V.path)} ${err(gp)} ${F(V.lmax)} ${lgs(lg)} ${gp.filter((k,i)=>k!==V.path[i]).length}：与真实状态不同的个数（维特比 / 逐个取最大）、ln p(X, Z)（维特比 / 逐个取最大）、两条路径不同的时刻数`],
[4,`# 第 5 步：鲍姆-韦尔奇（EM）：用 γ、ξ 重新估计初始分布、转移矩阵、均值和标准差，对数似然逐步上升（公式推演 5）
lo, hi = x_all.min(), x_all.max()
P = (np.full(3, 1 / 3), np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]]), lo + (hi - lo) * np.array([0.2, 0.5, 0.8]), np.full(3, (hi - lo) / 4))   # 起点
for _ in range(it):
    _, g, xi, _, _ = forward_backward(x_all, *P)
    Nk = g.sum(axis=0)
    m = g.T @ x_all / Nk
    s = np.sqrt(np.maximum(1e-4, (g * (x_all[:, None] - m) ** 2).sum(axis=0) / Nk))
    T_ = xi.sum(axis=0)
    P = (g[0], T_ / T_.sum(axis=1, keepdims=True), m, s)
print(f"{forward_backward(x_all, *P)[3]:.2f} {forward_backward(x_all, pi, A, mu, np.full(3, sd))[3]:.2f}", P[2], np.diag(P[1]))   # = ${F(H[it].lnp,2)} ${F(tl,2)} ${A(Pk.mu)} ${A(Pk.A.map((q,k)=>q[k]))}：第 it 次的 ln p(X)、用真实参数的 ln p(X)、估计的均值（真实 0, 1.5, 3）、估计的停留概率`]]};
CODE_NEAR.hmm=p=>{const runs=Array.from({length:200},(_,i)=>hmmCodeSim(p,5000+i)),u=runs.filter(r=>Number.isFinite(r[0])),bd=j=>{const xs=runs.map(r=>r[j]).filter(Number.isFinite),m=xs.reduce((a,b)=>a+b,0)/xs.length,sd=Math.sqrt(xs.reduce((a,b)=>a+(b-m)**2,0)/Math.max(1,xs.length-1));return[Math.min(Math.min(...xs),m-6*sd)-1e-3,Math.max(Math.max(...xs),m+6*sd)+1e-3]};
 const first=!u.length?['未下溢']:u.length<runs.length?['未下溢',bd(0)]:[bd(0)];return[first,[bd(1),bd(2),bd(3)]]};
CODES.kalman=p=>{const d=kfData(p,state.seed),z=d.z.map(r4),x=d.x.map(r4),g=p.q*p.q,s=p.r*p.r,gF=g*10**p.logqf,v0=p.s0*p.s0,rows=kfFilter(x,gF,s,v0),k=Math.round(p.k),row=rows[k-1],st=kfSteady(gF,s),rms=a=>Math.sqrt(a.reduce((q,v)=>q+v*v,0)/a.length),raw=rms(x.map((v,i)=>v-z[i])),filt=rms(rows.map((q,i)=>q.mu-z[i]));return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数

# 本页参数（随滑块变化）
k = ${k}   # 查看的时刻（从 1 数起）
Gamma = ${pyNum(p.q)} ** 2   # 每步位置变化的方差 Γ / mm²
Sigma = ${pyNum(p.r)} ** 2   # 读数噪声的方差 Σ / mm²
Gamma_f = Gamma * 10 ** ${pyNum(p.logqf)}   # 滤波器假设的 Γ（第 5 步可以故意设错）
V0 = ${pyNum(p.s0)} ** 2   # 初始方差

# 页面上的 40 步（保留 4 位小数）：真实位置 zₙ = zₙ₋₁ + 变化，读数 xₙ = zₙ + 噪声
z = np.array(${L(z)})
x = np.array(${L(x)})

def kalman(x, Gamma_f, Sigma, V0):   # 一维卡尔曼滤波（A = C = 1）；返回每一步的 (预测均值, 预测方差 P, 增益 K, 估计均值, 估计方差 V)
    rows, mu, V = [], 0.0, V0
    for n, xn in enumerate(x):
        P = V0 if n == 0 else V + Gamma_f   # 预测：位置又走了一步，方差加上 Γ（公式推演 1）
        K = P / (P + Sigma)   # 卡尔曼增益（公式推演 2、3）
        mu_pred = mu
        mu = mu_pred + K * (xn - mu_pred)   # 更新：按增益把预测往读数拉
        V = (1 - K) * P
        rows.append((mu_pred, P, K, mu, V))
    return np.array(rows)
R = kalman(x, Gamma_f, Sigma, V0)
rms = lambda e: np.sqrt(np.mean(e ** 2))`],
[0,`# 第 1 步：位置看不到，只能看到带噪声的读数
print(f"{Gamma:.2f} {Sigma:.2f} {z[k - 1]:.2f} {x[k - 1]:.2f} {rms(x - z):.2f} {x.mean():.2f}")   # = ${F(g,2)} ${F(s,2)} ${F(z[k-1],2)} ${F(x[k-1],2)} ${F(raw,2)} ${F(x.reduce((a,b)=>a+b,0)/x.length,2)}：Γ、Σ，第 k 步的真实位置和读数，读数的均方根误差，全部读数的平均`],
[1,`# 第 2 步：预测：用上一步的估计 (μ, V)，方差变成 P = V + Γ
prev_mu, prev_V = (0.0, V0) if k == 1 else (R[k - 2, 3], R[k - 2, 4])
print(f"{prev_mu:.2f} {prev_V:.2f} {R[k - 1, 1]:.2f} {np.sqrt(prev_V):.2f} {np.sqrt(R[k - 1, 1]):.2f}")   # = ${F(row.prevMu,2)} ${F(row.prevV,2)} ${F(row.P,2)} ${F(Math.sqrt(row.prevV),2)} ${F(Math.sqrt(row.P),2)}：上一步的估计 μ、V，预测方差 P，标准差（估计 → 预测）`],
[2,`# 第 3 步：更新：K = P / (P + Σ)，估计 = 预测 + K·(读数 − 预测)
mu_pred, P, K, mu, V = R[k - 1]
print(f"{K:.3f} {mu_pred:.2f} {x[k - 1]:.2f} {mu:.2f} {V:.2f} {z[k - 1]:.2f}")   # = ${F(row.K)} ${F(row.muP,2)} ${F(x[k-1],2)} ${F(row.mu,2)} ${F(row.V,2)} ${F(z[k-1],2)}：增益，预测 → 读数 → 估计，估计方差，真实位置`],
[3,`# 第 4 步：增益很快稳定到 K∞：稳态的 P 满足 P² − ΓP − ΓΣ = 0（公式推演 4）
P_inf = (Gamma_f + np.sqrt(Gamma_f ** 2 + 4 * Gamma_f * Sigma)) / 2
K_inf = P_inf / (P_inf + Sigma)
V_inf = (1 - K_inf) * P_inf
print(f"{R[k - 1, 2]:.3f} {K_inf:.3f} {rms(R[:, 3] - z):.2f} {rms(x - z):.2f} {np.sqrt(V_inf):.2f}")   # = ${F(row.K)} ${F(st.K)} ${F(filt,2)} ${F(raw,2)} ${F(Math.sqrt(st.V),2)}：第 k 步的增益、稳态增益，均方根误差（滤波 / 直接用读数），稳态标准差 √V∞`],
[4,`# 第 5 步：滤波器假设的 Γ 设错时，增益不对，实际误差会比它自己报告的 √V∞ 大（公式推演 5）
E = ((1 - K_inf) ** 2 * Gamma + K_inf ** 2 * Sigma) / (1 - (1 - K_inf) ** 2)   # 固定增益 K∞ 在真实系统上的长期误差方差
print(f"{10 ** ${pyNum(p.logqf)}:.2f} {K_inf:.3f} {np.sqrt(E):.2f} {np.sqrt(V_inf):.2f} {rms(R[:, 3] - z):.2f} {rms(x - z):.2f}")   # = ${F(10**p.logqf,2)} ${F(st.K)} ${F(Math.sqrt(kfErrVar(st.K,g,s)),2)} ${F(Math.sqrt(st.V),2)} ${F(filt,2)} ${F(raw,2)}：假设的 Γ 是真实值的几倍、K∞，理论误差 / 自报标准差，这条序列的均方根误差（滤波 / 直接用读数）`]]};
// Code tab: the page's 20 regression points and 120 training points (rounded); bootstrap draws and test sets are new random numbers in the program.
const ensCodeData=p=>lcCached('ensc'+[state.seed,p.flip].join(),()=>{const reg=ensRegData(state.seed).map(q=>({x:r4(q.x),y:r4(q.y)})),tr=ensTrain(state.seed,p.flip).map(q=>({x:r4(q.x),y:r4(q.y),t:q.t}));return{reg,tr}});
// Ridge fit by the normal equations (same model as fit; only used for the bounds, where a 1e-12 difference does not matter).
const ensCodeFit=set=>{const m=ENS_D+1,A=Array.from({length:m},(_,i)=>Array.from({length:m},(_,j)=>i===j&&i>0?ENS_LAM:0)),b=Array(m).fill(0);for(const q of set){const z=2*q.x-1,ph=[1];for(let j=1;j<m;j++)ph.push(ph[j-1]*z);for(let i=0;i<m;i++){b[i]+=ph[i]*q.y;for(let j=0;j<m;j++)A[i][j]+=ph[i]*ph[j]}}return lcSolve(A,b)};
const ensCodeBag=(reg,M,boot,s)=>{const r=rng(s),N=reg.length,h=ENS_GRID.map(x=>Math.sin(2*PI*x)),err=ys=>ys.reduce((a,v,i)=>a+(v-h[i])**2,0)/ys.length,avg=new Array(ENS_GRID.length).fill(0);let sumE=0;
 for(let m=0;m<M;m++){let set;if(boot){set=[];for(let i=0;i<N;i++)set.push(reg[Math.min(N-1,Math.floor(r()*N))])}else set=m===0?reg:ensRegSet(rng(s+31*m));const Y=ENS_GRID.map(x=>predict(ensCodeFit(set),x));Y.forEach((v,i)=>avg[i]+=v);sumE+=err(Y)}return[sumE/M,err(avg.map(v=>v/M))]};
const ensCodeAda=(tr,M)=>{const N=tr.length;let w=new Array(N).fill(1/N);const rounds=[];for(let m=0;m<M;m++){const st=ensStump(tr,w),tot=w.reduce((s,v)=>s+v,0),eps=clamp(st.err/tot,1e-12,1-1e-12),alpha=Math.log((1-eps)/eps);rounds.push({...st,eps,alpha,w:w.slice()});w=w.map((v,i)=>ensStumpPred(st,tr[i])!==tr[i].t?v*Math.exp(alpha):v);const s=w.reduce((a,b)=>a+b,0);w=w.map(v=>v/s)}return rounds};
const ensCodeAll=p=>lcCached('ensa'+[state.seed,p.flip,Math.round(p.m),Math.round(p.depth)].join(),()=>{const {reg,tr}=ensCodeData(p),m=Math.round(p.m),R=ensCodeAda(tr,m),f=q=>R.reduce((s,r)=>s+r.alpha*ensStumpPred(r,q),0),T=ensTree(tr,Math.round(p.depth));return{reg,tr,R,f,T}});
const ensCodeSims=(p,s)=>{const {reg,f,T}=ensCodeAll(p),te=ensClsData(s,2000,9311,p.flip);return[...ensCodeBag(reg,Math.round(p.M),p.boot,s),100*te.filter(q=>q.t*f(q)<=0).length/2000,100*te.filter(q=>ensTreePred(T,q)===q.t).length/2000]};
CODES.ens=p=>{const M=Math.round(p.M),m=Math.round(p.m),d=Math.round(p.depth),{reg,tr,R,f,T}=ensCodeAll(p),N=tr.length,h=ENS_GRID.map(x=>Math.sin(2*PI*x)),single=ENS_GRID.reduce((a,x,i)=>a+(predict(fit(reg,ENS_D,ENS_LAM),x)-h[i])**2,0)/ENS_GRID.length,pg=ensCodeSims(p,state.seed),
 Rm=R[m-1],trErr=tr.filter(q=>q.t*f(q)<=0).length/N,expL=tr.reduce((s,q)=>s+Math.exp(-q.t*f(q)/2),0)/N,g0=ensGini(tr),leaves=ensLeaves(T).length,tracc=tr.filter(q=>ensTreePred(T,q)===q.t).length/N,nm=q=>q==='x'?'x₁':'x₂';return[
[-1,`import numpy as np
from math import exp, log, sqrt
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
M = ${M}   # 委员会人数
m = ${m}   # 提升的轮数
depth = ${d}   # 树的最大深度
boot = ${p.boot}   # 1：自助采样；0：每个成员用独立的新数据
flip = ${pyNum(p.flip)}   # 标签被翻转的比例`],
[0,`# 第 1 步：委员会：M 个 7 阶多项式各自拟合一份训练集，预测取平均；误差都和真实曲线 sin(2πx) 比
x0 = np.array(${L(reg.map(q=>q.x))})   # 页面上的 20 个点（保留 4 位小数），噪声标准差 0.3
y0 = np.array(${L(reg.map(q=>q.y))})
grid = np.arange(201) / 200
h = np.sin(2 * np.pi * grid)
def fit_poly(x, y, lam=3e-3):   # 基函数 (2x − 1)ʲ，j = 0…7，对 w₁…w₇ 加很小的惩罚
    Phi = np.vander(2 * x - 1, 8, increasing=True)
    A = np.vstack([Phi, np.sqrt(lam) * np.eye(8)[1:]])
    w = np.linalg.lstsq(A, np.r_[y, np.zeros(7)], rcond=None)[0]
    return np.vander(2 * grid - 1, 8, increasing=True) @ w   # 在网格上的预测
def new_set():   # 同样方式新抽一份 20 个点
    x = (np.arange(20) + 0.1 + 0.8 * rng.random(20)) / 20
    return x, np.sin(2 * np.pi * x) + 0.3 * rng.standard_normal(20)
preds = []
for k in range(M):
    if boot:
        i = rng.integers(0, 20, 20)   # 自助采样：有放回地抽 20 个
        preds.append(fit_poly(x0[i], y0[i]))
    else:
        preds.append(fit_poly(x0, y0) if k == 0 else fit_poly(*new_set()))
preds = np.array(preds)
E_av = np.mean((preds - h) ** 2)   # 单个模型的平均误差
E_com = np.mean((preds.mean(axis=0) - h) ** 2)   # 委员会的误差
print(f"{np.mean((fit_poly(x0, y0) - h) ** 2):.3f}")   # = ${F(single)}：用全部 20 个点只拟合一次的误差
print(f"{E_av:.3f} {E_com:.3f}")   # 接近 页面上的 ${F(pg[0])} ${F(pg[1])}：E_AV、E_COM（E_COM 不会超过 E_AV）；抽样是随机的，数值会有出入`],
[1,`# 第 2 步：成员的误差互不相关时，E_COM = E_AV / M；自助采样的成员高度相关，降不了那么多（公式推演 1、2）
print(f"{E_com:.4f} {E_av / M:.4f} {E_com / (E_av / M):.1f}")   # 接近 页面上的 ${F(pg[1],4)} ${F(pg[0]/M,4)} ${F(pg[1]/(pg[0]/M),1)}：E_COM、理论值 E_AV/M、两者之比`],
[2,`# 第 3 步：AdaBoost：每轮找加权错误率最低的“决策桩”，分错的点权重乘以 e^α，下一轮更受重视（公式推演 3）
pts = np.array(${'['+tr.map(q=>'['+pyNum(q.x)+', '+pyNum(q.y)+']').join(', ')+']'})   # 页面上的 120 个训练点：圆内为 +1，部分标签被翻转
t = np.array(${'['+tr.map(q=>q.t).join(', ')+']'})
N = len(t)
def stump_pred(st, X):   # 决策桩：只看一个坐标，超过阈值判 s，否则判 −s
    f, thr, s = st
    return np.where(X[:, f] > thr, s, -s)
def best_stump(w):   # 逐个试所有坐标和阈值（相邻两点的中间），挑加权错误最小的
    best, tot = None, sum(w)
    for f in (0, 1):
        idx = sorted(range(N), key=lambda i: (pts[i, f], i))
        above_pos = 0.0
        for i in idx:
            if t[i] > 0:
                above_pos += w[i]
        above_neg, low_pos, low_neg = tot - above_pos, 0.0, 0.0
        for kk in range(-1, N):
            if kk >= 0:
                i = idx[kk]
                if t[i] > 0:
                    low_pos += w[i]
                else:
                    low_neg += w[i]
            if 0 <= kk < N - 1 and pts[idx[kk], f] == pts[idx[kk + 1], f]:
                continue
            thr = pts[idx[0], f] - 0.01 if kk < 0 else pts[idx[kk], f] + 0.01 if kk == N - 1 else (pts[idx[kk], f] + pts[idx[kk + 1], f]) / 2
            e1 = low_pos + (above_neg - low_neg)   # 超过阈值判 +1 时的加权错误
            for s, e in ((1, e1), (-1, tot - e1)):
                if best is None or e < best[0]:
                    best = (e, (f, thr, s))
    return best
w, rounds = [1 / N] * N, []
for _ in range(m):
    err, st = best_stump(w)
    eps = min(max(err / sum(w), 1e-12), 1 - 1e-12)
    alpha = log((1 - eps) / eps)
    rounds.append((st, eps, alpha, max(w)))
    wrong = stump_pred(st, pts) != t
    w = [v * exp(alpha) if bad else v for v, bad in zip(w, wrong)]
    total = sum(w)
    w = [v / total for v in w]
score = lambda X: sum(a * stump_pred(st, X) for st, _, a, _ in rounds)   # 合起来的打分 Σ αₘ yₘ(x)
st, eps, alpha, wmax = rounds[-1]
print(f"{eps:.3f} {alpha:.3f} {100 * np.mean(t * score(pts) <= 0):.1f}% {wmax * N:.2f}")   # = ${F(Rm.eps)} ${F(Rm.alpha)} ${F(100*trErr,1)}% ${F(Math.max(...Rm.w)*N,2)}：第 m 个桩的 εₘ、αₘ，前 m 个桩合起来的训练错误率，这一轮最大权重是平均权重的几倍
Xt = rng.uniform(-2, 2, (2000, 2))   # 新抽 2000 个测试点
tt = np.where(np.sum(Xt ** 2, axis=1) < 1.6, 1, -1) * np.where(rng.random(2000) < flip, -1, 1)
print(f"{100 * np.mean(tt * score(Xt) <= 0):.1f}%")   # 接近 页面上的 ${F(pg[2],1)}%：测试错误率；测试点是新抽的，数值会有出入`],
[3,`# 第 4 步：AdaBoost 一步步最小化指数误差 E = 平均 exp(−t·f/2)，每一轮 E 乘以 2√(ε(1 − ε)) < 1（公式推演 4、5）
print(f"{np.mean(np.exp(-t * score(pts) / 2)):.3f} {2 * sqrt(eps * (1 - eps)):.3f}")   # = ${F(expL)} ${F(2*Math.sqrt(Rm.eps*(1-Rm.eps)))}：平均指数误差、这一轮乘上的因子`],
[4,`# 第 5 步：决策树：每次挑一个坐标和阈值把区域一分为二，让基尼指数下降最多，直到最大深度
gini = lambda tt: 0.0 if len(tt) == 0 else 2 * np.mean(tt > 0) * (1 - np.mean(tt > 0))
def grow(idx, depth):
    tt = t[idx]
    label = 1 if 2 * np.sum(tt > 0) >= len(tt) else -1
    if depth == 0 or len(set(tt)) == 1 or len(idx) < 2:
        return ("leaf", label)
    best, g0 = None, gini(tt)
    for f in (0, 1):
        s = sorted(idx, key=lambda i: pts[i, f])
        for kk in range(len(s) - 1):
            if pts[s[kk], f] == pts[s[kk + 1], f]:
                continue
            g = ((kk + 1) * gini(t[s[:kk + 1]]) + (len(s) - kk - 1) * gini(t[s[kk + 1:]])) / len(s)
            if best is None or g < best[0] - 1e-12:
                best = (g, f, (pts[s[kk], f] + pts[s[kk + 1], f]) / 2)
    if best is None or best[0] >= g0 - 1e-12:
        return ("leaf", label)
    g, f, thr = best
    return ("split", f, thr, g0 - g, grow([i for i in idx if pts[i, f] <= thr], depth - 1), grow([i for i in idx if pts[i, f] > thr], depth - 1))
tree = grow(list(range(N)), depth)
def tree_pred(node, q):
    while node[0] == "split":
        node = node[4] if q[node[1]] <= node[2] else node[5]
    return node[1]
leaves = lambda node: 1 if node[0] == "leaf" else leaves(node[4]) + leaves(node[5])
acc = lambda X, tt: 100 * np.mean([tree_pred(tree, q) == v for q, v in zip(X, tt)])
print(leaves(tree), f"{acc(pts, t):.1f}% {gini(t):.3f}", ${T.leaf?`"不切"`:`f"{gini(t) - tree[3]:.3f}", ["x₁", "x₂"][tree[1]], f"{tree[2]:.2f}"`})   # = ${leaves} ${F(100*tracc,1)}% ${F(g0)} ${T.leaf?'不切':F(g0-T.gain)+' '+nm(T.f)+' '+F(T.thr,2)}：叶子数、训练正确率、切之前的基尼指数${T.leaf?'（一刀都不切）':'，第一刀之后的基尼指数和第一刀的位置'}
print(f"{acc(Xt, tt):.1f}%")   # 接近 页面上的 ${F(pg[3],1)}%：测试正确率`]]};
// Test-set bounds: a fresh set of 2000 points gives a binomial count; the page's own test set estimates the rate, so the spread is about sqrt(2) times one binomial sd.
CODE_NEAR.ens=p=>{const M=Math.round(p.M),{reg}=ensCodeAll(p),b=simBounds(s=>{const v=ensCodeBag(reg,M,p.boot,s);return[v[0],v[1],v[1]/(v[0]/M)]},60),pg=ensCodeSims(p,state.seed),bin=v=>{const q=Math.min(Math.max(v/100,1/2000),1-1/2000),d=600*Math.SQRT2*Math.sqrt(q*(1-q)/2000)+.06;return[v-d,v+d]};
 return[[b[0],b[1]],[b[1],[b[0][0]/M,b[0][1]/M],b[2]],[bin(pg[2])],[bin(pg[3])]]};
const ltCodeSim=(p,s)=>{const l=Math.round(p.l),N=Math.max(1,Math.round(10**p.logN)),e=ltHoeff(l,p.delta),R=ltRuns(s,200,l),G=ltGuessers(s,N,l),mn=Math.min(...G),S=ltSrm(s,l,p.delta),bk=S.reduce((a,b)=>b.bound<a.bound?b:a),tk=S.reduce((a,b)=>b.test<a.test?b:a);
 return[R.filter(a=>Math.abs(a[l-1]-LT_P)>=e).length,mn,.5-mn,bk.k,bk.bound,tk.k,tk.test,S[16].train,S[16].test]};
CODES.lt=p=>{const l=Math.round(p.l),N=Math.max(1,Math.round(10**p.logN)),dl=p.delta,n=Math.round(p.npts),D=ltDichotomies(n,p.layout),h=Math.round(p.h),pg=ltCodeSim(p,state.seed),cov=ltCover(40,h),f=(i,d=3)=>F(pg[i],d);return[
[-1,`import numpy as np
from math import comb, log, sqrt, ceil
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
l = ${l}   # 样本数
n_pts = ${n}   # 点的个数（第 3 步）
h = ${h}   # VC 维（第 4 步）
N = ${N}   # 候选模型个数（第 2 步，10 ** ${pyNum(p.logN)} 取整）
delta = ${pyNum(dl)}   # 允许出错的概率
layout = ${p.layout}   # 点的摆法：0 一般位置，1 特殊位置

eps_hoeff = lambda l, delta, N=1: sqrt(log(2 * N / delta) / (2 * l))   # 霍夫丁不等式给出的带宽（公式推演 1、2）`],
[0,`# 第 1 步：一个真实错误率 0.2 的分类器，在 l 个测试样本上的错误率，以 1 − δ 的概率落在 0.2 ± ε 之内
eps = eps_hoeff(l, delta)
print(f"{eps:.3f}", ceil(log(2 / delta) / (2 * 0.05 ** 2)))   # = ${F(ltHoeff(l,dl))} ${Math.ceil(Math.log(2/dl)/(2*.05*.05))}：带宽 ε、要让 ε = 0.05 需要的样本数
emp = rng.binomial(l, 0.2, 200) / l   # 重复测试 200 次
print(np.sum(np.abs(emp - 0.2) >= eps))   # 接近 页面上的 ${pg[0]}：落在带外的次数（应不超过约 ${F(200*dl,0)} 次）`],
[1,`# 第 2 步：N 个“瞎猜”的模型（真实错误率都是 0.5），挑训练错误最低的那个，会被运气骗；带宽要按 N 放大
train_err = rng.binomial(l, 0.5, N) / l
print(f"{eps_hoeff(l, delta):.3f} {eps_hoeff(l, delta, N):.3f}")   # = ${F(ltHoeff(l,dl))} ${F(ltHoeff(l,dl,N))}：ε₁ 和 ε_N
print(f"{train_err.min():.3f} {0.5 - train_err.min():.3f}")   # 接近 页面上的 ${f(1)} ${f(2)}：最好的训练错误率、真实错误率比它高出多少`],
[2,`# 第 3 步：打散：直线能把这些点的 2ⁿ 种标签分法全部实现吗？平面上的直线最多打散 3 个点（VC 维 3）
pts = np.array(${JSON.stringify(D.pts).replace(/,/g,', ')})   # 页面上这组点的坐标
ang = list(np.pi * np.arange(720) / 360)   # 候选方向：均匀的 720 个，加上每对点连线的法向（稍微偏一点）
for i in range(n_pts):
    for j in range(i + 1, n_pts):
        a = np.arctan2(*(pts[j] - pts[i])[::-1]) + np.pi / 2
        ang += [a - 1e-6, a + np.pi - 1e-6, a + 1e-6, a + np.pi + 1e-6]
W = np.column_stack([np.cos(ang), np.sin(ang)])
def separable(lab):   # 存在方向 w，让正类的投影全部大于负类的投影
    if lab.all() or not lab.any():
        return True
    proj = pts @ W.T
    return np.max(proj[lab].min(axis=0) - proj[~lab].max(axis=0)) > 1e-9
count = sum(separable(np.array([(m >> i) & 1 == 1 for i in range(n_pts)])) for m in range(2 ** n_pts))
print(count, 2 ** n_pts, count == 2 ** n_pts)   # = ${D.count} ${1<<n} ${D.count===(1<<n)?'True':'False'}：能实现的分法、全部分法、是否被打散`],
[3,`# 第 4 步：生长函数：VC 维为 h 的线性分类器，在 l 个点上能实现的分法数只按多项式增长（公式推演 3、4）
cover = min(2 ** 40, 2 * sum(comb(39, i) for i in range(h)))   # 40 个一般位置的点能被分开的方式数
print(cover, 2 ** 40, f"{log(cover):.1f} {h * (log(40 / h) + 1) if 40 > h else 40 * log(2):.1f}")   # = ${Math.round(cov)} ${2**40} ${F(Math.log(cov),1)} ${F(ltLogBound(40,h),1)}：实际分法数、2⁴⁰，ln m 的实际值和资料给的界
g = lambda n_: 8 / 0.1 ** 2 * log(4 * ((2 * n_) ** h + 1) / 0.1)   # VC 界要求 N ≥ g(N)，用不动点迭代求最小的 N
n_req = 1000.0
for _ in range(200):
    m_ = g(n_req)
    if abs(m_ - n_req) < 1e-9:
        break
    n_req = m_
print(f"{n_req:.0f}")   # = ${F(ltPacN(h,.1,.1),0)}：ε = δ = 0.1 时 VC 界要求的样本数`],
[4,`# 第 5 步：结构风险最小化：Sₖ = 最多改变 k 次标签的分类器（VC 维 k + 1），选“训练误差 + 置信项”最小的 k（公式推演 5）
target = lambda x: np.where(np.sin(4 * np.pi * x + 0.5) > 0, 1, -1)
def line_data(n_):   # x 均匀分布，标签按 target，10% 被翻转
    x = np.sort(rng.random(n_))
    return x, target(x) * np.where(rng.random(n_) < 0.1, -1, 1)
x, t = line_data(l)
xt, tt = line_data(4000)
def erm(k):   # 动态规划：在最多改变 k 次的标签序列里，找训练错误最少的
    INF = 10 ** 9
    dp = np.full((k + 1, 2), INF)   # dp[j, s]：用了 j 次改变、当前标签为 s（0 表示 −1）时的最少错误数
    back = []
    for i, ti in enumerate(t):
        cost = np.array([ti != -1, ti != 1], dtype=int)
        if i == 0:
            nd = np.full((k + 1, 2), INF)
            nd[0] = cost
            bk = np.zeros((k + 1, 2, 2), dtype=int)
        else:
            sw = np.vstack([np.full((1, 2), INF), dp[:-1, ::-1]])   # 在这一点改变标签
            stay = dp <= sw
            nd = np.where(stay, dp, sw) + cost
            jj, ss = np.meshgrid(np.arange(k + 1), [0, 1], indexing="ij")
            bk = np.stack([np.where(stay, jj, jj - 1), np.where(stay, ss, 1 - ss)], axis=-1)
        dp = nd
        back.append(bk)
    j, s = np.unravel_index(np.argmin(dp), dp.shape)
    lab = np.zeros(len(t), dtype=int)
    for i in range(len(t) - 1, -1, -1):
        lab[i] = 1 if s else -1
        j, s = back[i][j, s]
    cuts = (x[:-1] + x[1:])[lab[1:] != lab[:-1]] / 2
    predict = lambda q: lab[0] * (-1) ** np.searchsorted(cuts, q, side="left")
    return np.min(dp) / len(t), np.mean(predict(xt) != tt)
def vapnik(remp, hh):   # 以 1 − δ 的概率成立的风险上界
    E = 4 * (hh * (log(2 * l / hh) + 1) - log(delta / 4)) / l
    return remp + E / 2 * (1 + sqrt(1 + 4 * remp / E))
res = [erm(k) for k in range(17)]
bounds = [vapnik(r, k + 1) for k, (r, _) in enumerate(res)]
k_srm, k_test = int(np.argmin(bounds)), int(np.argmin([te for _, te in res]))
print(k_srm, f"{bounds[k_srm]:.3f}", k_test, f"{res[k_test][1]:.3f} {res[16][0]:.3f} {res[16][1]:.3f}")   # 接近 页面上的 ${pg[3]} ${f(4)} ${pg[5]} ${f(6)} ${f(7)} ${f(8)}：SRM 选的 k 和它的保证风险、测试集选的 k 和测试错误率、k = 16 时的训练和测试错误率；数据是新抽的，数值会有出入`]]};
CODE_NEAR.lt=p=>{const l=Math.round(p.l),N=Math.max(1,Math.round(10**p.logN)),e=ltHoeff(l,p.delta),a=simBounds(s=>[ltRuns(s,200,l).filter(r=>Math.abs(r[l-1]-LT_P)>=e).length],80),
 b=simBounds(s=>{const mn=Math.min(...ltGuessers(s,N,l));return[mn,.5-mn]},Math.max(12,Math.min(80,Math.round(4e6/(N*l))))),c=simBounds(s=>{const S=ltSrm(s,l,p.delta),bk=S.reduce((x,y)=>y.bound<x.bound?y:x),tk=S.reduce((x,y)=>y.test<x.test?y:x);return[bk.k,bk.bound,tk.k,tk.test,S[16].train,S[16].test]},40);
 return[[a[0]],[b[0],b[1]],c]};
// RL: 1000 random walks from the start (mean discounted return, share ending at the goal / in a pit).
function rlCodeWalk(seed,g,slip){const r=rng(seed);let sg=0,ng=0,np=0;for(let e=0;e<1000;e++){let s=RL_START,G=0,disc=1;for(let t=0;t<60&&!rlTerminal(s);t++){s=rlStep(s,Math.min(3,Math.floor(r()*4)),slip,r);G+=disc*rlReward(s);disc*=g}sg+=G;ng+=s===RL_GOAL;np+=RL_PITS.includes(s)}return[sg/1000,ng/1000,np/1000]}
// RL: Q-learning runs for step 4 (this page's epsilon) and step 5 (epsilon 0.05 / 0.2 / 0.5): true value of the greedy policy,
// cells that agree with the optimal policy, mean return of the last 100 episodes.
function rlCodeQL(seed,g,slip,n){const Vs=rlCached(['vi',g,slip].join(),()=>rlValueIter(g,slip,200)).hist[200],pis=rlPolicyOf(Vs,g,slip),live=rlStates().filter(s=>!rlTerminal(s));
 return eps=>{const L=rlQLearn(seed,g,slip,eps,.1,n,Math.max(1,n)),pi=rlQPolicy(L.snaps[L.snaps.length-1]),m=n?L.rets.slice(Math.max(0,n-100)).reduce((a,b)=>a+b,0)/Math.min(100,n):NaN;
  return[rlEvalPolicy(pi,g,slip)[RL_START],live.filter(s=>pi[s]===pis[s]).length,m]}}
function rlCodeSim(p,s){const g=p.gamma,n=Math.round(p.n/10)*10,run=rlCodeQL(s,g,p.slip,n),a=run(p.eps),b=[.05,.2,.5].map(run);return[...a,...b.map(x=>x[0]),...b.map(x=>x[2])]}
CODES.rl=p=>{const g=p.gamma,slip=p.slip,K=Math.round(p.k),n=Math.round(p.n/10)*10,eps=p.eps,E=rlEpisode(state.seed,slip),G=rlReturn(E.rew,g),sum=E.rew.reduce((a,b)=>a+b,0),
 ev=rlCached(['eval',g,slip].join(),()=>rlEvalRandom(g,slip,200)),vi=rlCached(['vi',g,slip].join(),()=>rlValueIter(g,slip,200)),conv=R=>R.delta.findIndex((d,i)=>i>0&&d<1e-3),
 live=rlStates().filter(s=>!rlTerminal(s)),piK=rlPolicyOf(vi.hist[K],g,slip),Vs=vi.hist[200],
 wk=rlCodeWalk(state.seed,g,slip),pg=rlCodeSim(p,state.seed),f=(i,d=3)=>Number.isFinite(pg[i])?F(pg[i],d):'—';return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
gamma = ${pyNum(g)}   # 折扣因子 γ
slip = ${pyNum(slip)}   # 打滑概率：向左右两侧各滑开 slip/2
k = ${K}   # 迭代轮数（第 2、3 步）
n = ${n}   # Q 学习的回合数（第 4、5 步）
eps = ${pyNum(eps)}   # 探索率 ε（第 4 步）

# 6 × 4 的网格，格子编号 s = 行 × 6 + 列（第 0 行在最下面）：起点 0，工位 5（+10），掉落区 2、3（−10），障碍 14，其余每走一步 −0.4
W, H, START, GOAL, PITS, WALL = 6, 4, 0, 5, (2, 3), 14
DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]   # 动作 0、1、2、3 = 上、右、下、左
terminal = lambda s: s == GOAL or s in PITS
reward = lambda s2: 10.0 if s2 == GOAL else -10.0 if s2 in PITS else -0.4   # 奖励看走到了哪一格
def move(s, d):   # 出界或撞上障碍就留在原地
    x, y = s % W + DIRS[d][0], s // W + DIRS[d][1]
    if not (0 <= x < W and 0 <= y < H) or y * W + x == WALL:
        return s
    return y * W + x
def step(s, a):   # 模拟走一步：按想走的方向走的概率 1 − slip
    u = rng.random()
    return move(s, a if u < 1 - slip else (a + 1) % 4 if u < 1 - slip / 2 else (a + 3) % 4)
P = np.zeros((24, 4, 24))   # 转移概率 P[s, a, s']
for s in range(24):
    for a in range(4):
        for d, pr in ((a, 1 - slip), ((a + 1) % 4, slip / 2), ((a + 3) % 4, slip / 2)):
            P[s, a, move(s, d)] += pr
r_next = np.array([reward(t) for t in range(24)])
cont = np.array([0.0 if terminal(t) else 1.0 for t in range(24)])   # 到了终点就没有以后
live = np.array([not terminal(s) and s != WALL for s in range(24)])   # 需要做决定的 20 个格子
Q_of = lambda V: P @ (r_next + gamma * cont * V)   # Q(s, a) = Σ p(s'|s, a)(r(s') + γV(s'))
greedy = lambda Q: np.argmax(Q >= Q.max(axis=-1, keepdims=True) - 1e-9, axis=-1)   # 取 Q 最大的动作，并列时取编号小的
def eval_policy(pi):   # 固定策略的精确价值：解线性方程 (I − γP_π)V = r_π
    Pp, idx, V = P[np.arange(24), pi], np.flatnonzero(live), np.zeros(24)
    V[idx] = np.linalg.solve(np.eye(len(idx)) - gamma * Pp[np.ix_(idx, idx)], Pp[idx] @ r_next)
    return V`],
[0,`# 第 1 步：回报 G = r₁ + γr₂ + γ²r₃ + …：越晚拿到的奖励打的折越多
path = ${'['+E.path.join(', ')+']'}   # 页面上随机乱走的那次尝试经过的格子（最多 60 步）
rew = [reward(s) for s in path[1:]]
G = sum(gamma ** t * r for t, r in enumerate(rew))
print(len(rew), path[-1], f"{G:.2f} {sum(rew):.2f}")   # = ${E.rew.length} ${E.path[E.path.length-1]} ${F(G,2)} ${F(sum,2)}：走了几步、停下的格子（5 是工位，2、3 是掉落区）、折扣回报、不打折的奖励总和
res = []   # 再随机乱走 1000 次
for _ in range(1000):
    s, G, disc = START, 0.0, 1.0
    for t in range(60):
        if terminal(s):
            break
        s = step(s, int(rng.integers(4)))
        G, disc = G + disc * reward(s), disc * gamma
    res.append((G, s == GOAL, s in PITS))
res = np.array(res)
print(f"{res[:, 0].mean():.2f} {res[:, 1].mean():.3f} {res[:, 2].mean():.3f}")   # 接近 页面上的 ${F(wk[0],2)} ${F(wk[1])} ${F(wk[2])}：1000 次的平均折扣回报、到达工位的比例、掉进坑里的比例`],
[1,`# 第 2 步：策略评估：四个方向各 1/4 的随机策略，反复用 V(s) ← Σₐ ¼ Q(s, a) 同时更新所有格子
V, hist, delta = np.zeros(24), [np.zeros(24)], [0.0]
for _ in range(200):
    V_new = np.where(live, Q_of(V).mean(axis=1), 0.0)
    delta.append(np.abs(V_new - V).max())
    V = V_new
    hist.append(V)
conv = next((i for i in range(1, 201) if delta[i] < 1e-3), -1)   # 变化第一次小于 0.001 的轮数
${K?`print(f"{hist[k][START]:.3f} {delta[k]:.4f}", conv)   # = ${F(ev.hist[K][RL_START])} ${F(ev.delta[K],4)} ${conv(ev)}：第 k 轮后起点的 V(S)、这一轮的最大变化、变化小于 0.001 所需轮数`:`print(f"{hist[k][START]:.3f}", conv)   # = ${F(ev.hist[K][RL_START])} ${conv(ev)}：第 0 轮（还没更新）起点的 V(S)、变化小于 0.001 所需轮数`}`],
[2,`# 第 3 步：价值迭代：把平均换成取最大，V(s) ← maxₐ Q(s, a)，收敛到最优价值 V*；按 V 贪心就得到策略
V, vhist, vdelta = np.zeros(24), [np.zeros(24)], [0.0]
for _ in range(200):
    V_new = np.where(live, Q_of(V).max(axis=1), 0.0)
    vdelta.append(np.abs(V_new - V).max())
    V = V_new
    vhist.append(V)
vconv = next((i for i in range(1, 201) if vdelta[i] < 1e-3), -1)
${K?`print(f"{vhist[k][START]:.3f} {vdelta[k]:.4f}", vconv)   # = ${F(vi.hist[K][RL_START])} ${F(vi.delta[K],4)} ${conv(vi)}：第 k 轮后起点的 V(S)、这一轮的最大变化、变化小于 0.001 所需轮数`:`print(f"{vhist[k][START]:.3f}", vconv)   # = ${F(vi.hist[K][RL_START])} ${conv(vi)}：第 0 轮（还没更新）起点的 V(S)、变化小于 0.001 所需轮数`}
print(greedy(Q_of(vhist[k]))[live])   # = [${live.map(s=>piK[s]).join(' ')}]：第 k 轮的贪心动作，按格子编号排（0 上 1 右 2 下 3 左），就是图上的箭头`],
[3,`# 第 4 步：Q 学习：不知道转移概率，只靠自己走：Q(s, a) ← Q(s, a) + α(r + γ maxₐ' Q(s', a') − Q(s, a))
def q_learning(eps, n, alpha=0.1):   # ε-贪心地走，每回合最多 100 步
    Q, rets = np.zeros((24, 4)), []
    for _ in range(n):
        s, G, disc = START, 0.0, 1.0
        for t in range(100):
            if terminal(s):
                break
            a = int(rng.integers(4)) if rng.random() < eps else int(greedy(Q[s]))
            s2 = step(s, a)
            target = reward(s2) + (0.0 if terminal(s2) else gamma * Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])
            G, disc, s = G + disc * reward(s2), disc * gamma, s2
        rets.append(G)
    return Q, np.array(rets)
V_star = vhist[200]
pi_star = greedy(Q_of(V_star))   # 最优策略
Q, rets = q_learning(eps, n)
pi = greedy(Q)
print(f"{V_star[START]:.3f}")   # = ${F(Vs[RL_START])}：最优价值 V*(S)
${n?`print(f"{eval_policy(pi)[START]:.3f}", np.sum(pi[live] == pi_star[live]), f"{rets[-100:].mean():.2f}")   # 接近 页面上的 ${f(0)} ${pg[1]} ${f(2,2)}：n 回合后贪心策略的真实价值、20 个格子里与最优策略动作相同的个数、最近 100 回合的平均回报`:`print(f"{eval_policy(pi)[START]:.3f}", np.sum(pi[live] == pi_star[live]))   # 接近 页面上的 ${f(0)} ${pg[1]}：还没学（Q 全是 0，处处往上走）时策略的真实价值、20 个格子里与最优策略动作相同的个数`}`],
[4,`# 第 5 步：探索与利用：ε 太小容易困在早期碰巧学到的路线上，ε 太大则训练时总在乱走、平均回报低
runs = [q_learning(e, n) for e in (0.05, 0.2, 0.5)]
print(*[f"{eval_policy(greedy(Q))[START]:.2f}" for Q, _ in runs])   # 接近 页面上的 ${f(3,2)} ${f(4,2)} ${f(5,2)}：ε = 0.05、0.2、0.5 学 n 回合后贪心策略的真实价值
${n?`print(*[f"{r[-100:].mean():.2f}" for _, r in runs])   # 接近 页面上的 ${f(6,2)} ${f(7,2)} ${f(8,2)}：训练时最近 100 回合的平均回报`:`# n = 0 时还没有训练回合，没有平均回报可算`}`]]};
CODE_NEAR.rl=p=>{const n=Math.round(p.n/10)*10,w=simBounds(s=>rlCodeWalk(s,p.gamma,p.slip),60),reps=Math.max(20,Math.min(60,Math.round(4e4/(n+1)))),b=simBounds(s=>rlCodeSim(p,s),reps),
  vs=rlCached(['vi',p.gamma,p.slip].join(),()=>rlValueIter(p.gamma,p.slip,200)).hist[200][RL_START];
 // A learned policy is never better than the optimal one, but now and then much worse: widen the lower side threefold.
 // Allow for printing with 2 decimals (0.005) and a couple of cells more or fewer.
 [0,3,4,5].forEach(i=>{b[i]=[vs-3*(vs-b[i][0])-.01,vs+.01]});b[1]=[b[1][0]-2,b[1][1]+2];[2,6,7,8].forEach(i=>{b[i]=[b[i][0]-.005,b[i][1]+.005]});w[0]=[w[0][0]-.005,w[0][1]+.005];
 return n?[w,[b[0],b[1],b[2]],[b[3],b[4],b[5]],[b[6],b[7],b[8]]]:[w,[b[0],b[1]],[b[3],b[4],b[5]]]};
// DDPM: training-view numbers (step 4) and the generated samples (step 5) for seed s.
function ddCodeTrain(s,t){const R=ddTrain(s,Math.max(1,t)),e0=R.P.reduce((a,q)=>a+q.e[0]**2+q.e[1]**2,0)/R.P.length;return[R.loss,e0,R.err]}
function ddCodeGen(s,lam){const G=ddSample(s,lam),n=G.n,ks=new Set();for(let i=0;i<n;i++)ks.add(ddNearest([G.X[2*i],G.X[2*i+1]]).k);return[ddSpread(G.X,n,0),ks.size]}
CODES.ddpm=p=>{const t=Math.round(p.t),tt=Math.max(1,t),x0=p.x0,lam=p.lam,e=p.e,ab=DD_ABAR[t],abT=DD_ABAR[tt],ab1=DD_ABAR[tt-1],b=DD_BETA[tt],xt=Math.sqrt(abT)*x0+Math.sqrt(1-abT)*e,P=ddPost(tt,xt,x0),
 half=DD_ABAR.findIndex(a=>a<.5),tiny=DD_ABAR.findIndex(a=>a<.01),sd=Math.sqrt(1-abT),
 v=ddCached(['n1',state.seed,tt].join(),()=>ddNoise1d(state.seed,tt));let sm=0,sq=0;for(const q of v){sm+=q;sq+=q*q}const mm=sm/v.length,ss=Math.sqrt(sq/v.length-mm*mm),
 tr=ddCodeTrain(state.seed,t),gen=ddCached(['code',state.seed,lam].join(),()=>ddCodeGen(state.seed,lam)),sg=t?lam*Math.sqrt((1-DD_ABAR[t-1])/(1-DD_ABAR[t])*DD_BETA[t]):0;return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印数组时保留 3 位小数
rng = np.random.default_rng(0)

# 本页参数（随滑块变化）
t = ${t}   # 扩散步 t
x0 = ${pyNum(x0)}   # 一维例子的 x₀（第 2、3 步）
lam = ${pyNum(lam)}   # 随机项倍数 λ（第 5 步）
e = ${pyNum(e)}   # 一维例子的噪声 ε（第 3 步）

T = 1000
beta = np.concatenate([[0.0], np.linspace(1e-4, 0.02, T)])   # β₁ … β_T 线性增大；beta[0] 只是占位
abar = np.cumprod(1 - beta)   # ᾱₜ = (1 − β₁)(1 − β₂)…(1 − βₜ)
# 二维数据：沿螺旋排开的 40 个小高斯团（标准差 0.05）
u = np.arange(40) / 39
MU = np.stack([(0.2 + 0.8 * u) * np.cos(np.pi / 2 + 2.5 * np.pi * u), (0.2 + 0.8 * u) * np.sin(np.pi / 2 + 2.5 * np.pi * u)], axis=1)
S = 0.05
def x0_hat(x, t):   # 理想的网络：按混合分布精确算出 E[x₀ | xₜ]（页面用它代替训练好的 U-Net）
    sa, v = np.sqrt(abar[t]), abar[t] * S ** 2 + 1 - abar[t]   # p(xₜ | 第 k 团) = N(√ᾱₜ μₖ, v I)
    l = -((x[:, None, :] - sa * MU) ** 2).sum(-1) / (2 * v)
    w = np.exp(l - l.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)   # xₜ 来自各团的概率
    m = w @ MU
    return m + sa * S ** 2 / v * (x - sa * m)
eps_star = lambda x, t: (x - np.sqrt(abar[t]) * x0_hat(x, t)) / np.sqrt(1 - abar[t])   # 对应的“猜噪声”ε*`],
[0,`# 第 1 步：前向过程每步 xₜ = √(1 − βₜ) xₜ₋₁ + √βₜ ε：信号乘 √ᾱₜ 越缩越小，噪声越加越多
${t?`print(f"{beta[t]:.5f} {abar[t]:.4f} {np.sqrt(abar[t]):.3f} {np.sqrt(1 - abar[t]):.3f}")   # = ${F(DD_BETA[t],5)} ${F(ab,4)} ${F(Math.sqrt(ab))} ${F(Math.sqrt(1-ab))}：第 t 步的 βₜ、ᾱₜ、信号系数 √ᾱₜ、噪声系数 √(1 − ᾱₜ)`:`print(f"{abar[t]:.4f} {np.sqrt(abar[t]):.3f} {np.sqrt(1 - abar[t]):.3f}")   # = ${F(ab,4)} ${F(Math.sqrt(ab))} ${F(Math.sqrt(1-ab))}：t = 0 还没加噪：ᾱ₀、信号系数、噪声系数`}
print(np.argmax(abar < 0.5), np.argmax(abar < 0.01), f"{abar[T]:.1e}")   # = ${half} ${tiny} ${DD_ABAR[DD_T].toExponential(1).replace(/e([-+])(\d)$/,'e$10$2')}：信号能量 ᾱₜ 第一次低于一半、低于 1% 的步数，以及最后的 ᾱ_T（几乎是纯噪声）`],
[1,`# 第 2 步：一步到位：xₜ = √ᾱₜ x₀ + √(1 − ᾱₜ) ε；拿 4000 条一维链一步步加噪来验证
tt = max(1, t)   # t = 0 时按 t = 1 算
x = np.full(4000, x0)
for s in range(1, tt + 1):
    x = np.sqrt(1 - beta[s]) * x + np.sqrt(beta[s]) * rng.standard_normal(4000)
print(f"{x.mean():.4f} {x.std():.4f}")   # 接近 页面上的 ${F(Math.sqrt(abT)*x0+mm,4)} ${F(ss,4)}：模拟的均值和标准差
wrong = np.sum(np.sqrt(beta[1:tt + 1] * abar[tt] / abar[1:tt + 1]))   # 错误做法：把每步噪声的标准差直接相加
print(f"{np.sqrt(abar[tt]) * x0:.4f} {np.sqrt(1 - abar[tt]):.4f} {wrong:.4f}")   # = ${F(Math.sqrt(abT)*x0,4)} ${F(sd,4)} ${F(ddWrongStd(tt),4)}：公式的均值 √ᾱₜ x₀、标准差 √(1 − ᾱₜ)、错误做法的标准差（方差才能相加）`],
[2,`# 第 3 步：已知 x₀ 时，反向一步 q(xₜ₋₁ | xₜ, x₀) 是高斯，均值是 xₜ 和 x₀ 的加权
xt = np.sqrt(abar[tt]) * x0 + np.sqrt(1 - abar[tt]) * e
ct = np.sqrt(1 - beta[tt]) * (1 - abar[tt - 1]) / (1 - abar[tt])
c0 = np.sqrt(abar[tt - 1]) * beta[tt] / (1 - abar[tt])
mu = ct * xt + c0 * x0
print(f"{xt:.4f} {mu:.4f} {ct:.3f} {c0:.3f} {(1 - abar[tt - 1]) / (1 - abar[tt]):.3f}")   # = ${F(xt,4)} ${F(P.mu,4)} ${F(P.ct)} ${F(P.c0)} ${F(P.v/b)}：xₜ、后验均值 μ̃ₜ、xₜ 与 x₀ 的权重、β̃ₜ / βₜ
${tt>1?`prec = (1 - beta[tt]) / beta[tt] + 1 / (1 - abar[tt - 1])   # 公式推演 4：两个高斯相乘，精度相加
mu2 = (np.sqrt(1 - beta[tt]) * xt / beta[tt] + np.sqrt(abar[tt - 1]) * x0 / (1 - abar[tt - 1])) / prec
`:''}mu3 = (xt - beta[tt] / np.sqrt(1 - abar[tt]) * e) / np.sqrt(1 - beta[tt])   # 公式推演 5：用噪声 ε 代替 x₀
${tt>1?`print(f"{mu2:.4f} {mu3:.4f} {1 / prec / beta[tt]:.3f}")   # = ${F(P.mu,4)} ${F(P.mu,4)} ${F(P.v/b)}：三种算法得到同一个均值和 β̃ₜ / βₜ`:`print(f"{mu3:.4f}")   # = ${F(P.mu,4)}：用噪声算出的均值与上面相同（t = 1 时 ᾱ₀ = 1，精度相加的式子不适用）`}`],
[3,`# 第 4 步：训练就是让网络从 xₜ 猜出加进去的噪声 ε；这里用理想网络 ε*，看损失有多小
k = rng.integers(40, size=400)
X0 = MU[k] + S * rng.standard_normal((400, 2))   # 400 个训练点
eps = rng.standard_normal((400, 2))
sa, sb = np.sqrt(abar[tt]), np.sqrt(1 - abar[tt])
Xt = sa * X0 + sb * eps   # 一步到位加噪
h = eps_star(Xt, tt)
X0_hat = (Xt - sb * h) / sa   # 由猜出的噪声倒推 x₀
print(f"{((eps - h) ** 2).sum(1).mean():.3f} {(eps ** 2).sum(1).mean():.3f} {np.linalg.norm(X0_hat - X0, axis=1).mean():.3f}")   # 接近 页面上的 ${F(tr[0])} ${F(tr[1])} ${F(tr[2])}：理想网络的损失、总猜 0 的损失（约等于 2）、x̂₀ 与真实 x₀ 的平均距离`],
[4,`# 第 5 步：生成：从纯噪声出发，每步 xₜ₋₁ = (xₜ − βₜ/√(1 − ᾱₜ) ε*) / √(1 − βₜ) + λσₜ z，σₜ² = β̃ₜ
${t?`print(f"{lam * np.sqrt((1 - abar[t - 1]) / (1 - abar[t]) * beta[t]):.4f}")   # = ${F(sg,4)}：第 t 步随机项的标准差 λσₜ`:`# t = 0：已经去噪完成`}
x = rng.standard_normal((400, 2))
for s in range(T, 0, -1):
    sig = lam * np.sqrt((1 - abar[s - 1]) / (1 - abar[s]) * beta[s])
    x = (x - beta[s] / np.sqrt(1 - abar[s]) * eps_star(x, s)) / np.sqrt(1 - beta[s]) + sig * rng.standard_normal((400, 2))
d = np.linalg.norm(x[:, None, :] - MU, axis=2)   # 到 40 个团中心的距离
print(f"{np.sqrt((d.min(axis=1) ** 2).mean()):.3f}", len(set(d.argmin(axis=1))))   # 接近 页面上的 ${F(gen[0])} ${gen[1]}：生成的点离螺旋的均方根距离（数据本身约 0.062）、覆盖了 40 段中的几段`]]};
CODE_NEAR.ddpm=p=>{const t=Math.round(p.t),tt=Math.max(1,t),m=Math.sqrt(DD_ABAR[tt])*p.x0,sd=Math.sqrt(1-DD_ABAR[tt]),k=6,
 tr=simBounds(s=>ddCodeTrain(s,t),200),g=simBounds(s=>ddCodeGen(s,p.lam),12);
 // Mean and standard deviation of 4000 normal draws: within 6 standard errors (plus rounding to 4 decimals).
 return[[[m-k*sd/Math.sqrt(4000)-1e-4,m+k*sd/Math.sqrt(4000)+1e-4],[sd*(1-k/Math.sqrt(8000))-1e-4,sd*(1+k/Math.sqrt(8000))+1e-4]],tr,[[g[0][0]-.005,g[0][1]+.005],[g[1][0]-2,g[1][1]+2]]]};
