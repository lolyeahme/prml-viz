# 代码导航与数学约定

## 构建关系

scripts/build.cjs 将 src/index.template.html 中四个占位符替换为业务 CSS、业务 JS、KaTeX CSS 和 KaTeX JS，输出 index.html。模板内保留资料说明与第三方许可。所有输入均在仓库内，构建无网络请求。

src/app.js 是现有稳定脚本的原样提取。此次未重构业务逻辑，以便保留行为；需要更细拆分时可在回归检查保护下继续。

## src/app.js 定位表

| 标识符 | 职责 |
| --- | --- |
| rng、normal、pdf | 可复现随机数、高斯采样与概率密度 |
| gaussSamples、eigen2、gaussianGeometry | 二维采样、对称矩阵特征分解、概率椭圆几何 |
| bayesHistory | 固定未知均值的逐次高斯更新，最多 12 次观测 |
| basis、fit、predict、regressionData、mse | 多项式基、QR 岭回归求解、预测、合成训练/验证集 |
| quizBank、lessons、derivations | 单选题、概念课文、公式推演 |
| assemblyConnections、assemblyHTML | 机器人场景和扩展联想 |
| tex、rich、mathErrors | KaTeX 渲染、富文本数学转换、渲染错误收集 |
| defaults、state、controlSpecs、presetBank | 默认值、页面状态、参数控件、预设 |
| frame、svgMath、gaussianPlot、bayesPlot、regressionPlot、classificationPlot、descentPlot、pcaPlot、nnPlot | 坐标变换、图内公式及七个模块绘图 |
| classTheory、classData、logisticFit、crossEntropy、normCdf | 二分类模块：理论后验与判定边界、合成数据、带 L2 的牛顿法拟合、稳定的交叉熵、正态分布函数 |
| descentData、descentHessian、descentGeometry、descentRun、descentExcess | 梯度下降模块：标定数据、解析 Hessian 与特征分解、批量/随机/mini-batch 迭代、二次型误差 |
| pcaData、pcaStats、pcaProject、pcaWhiten | PCA 模块：二维高斯定位误差样本、1/N 协方差与特征分解、沿任意方向的投影与重建误差、白化 |
| nnInit、nnPredict、nnLoss、nnBackprop、nnNumGrad、nnRun、nnFlip、nnTanh | 单隐层网络模块：初值、前向、误差、反向传播、有限差分梯度、带快照的批量梯度下降、隐单元取反、与引擎无关的 tanh |
| selectStep、setupExperiment、updateExperiment | 教学步骤切换、题目实验条件、参数变化后的更新 |
| showRecords | 按需打开贝叶斯更新记录或回归比较 |
| globalThis.PRML | 供离线检查访问的计算函数与状态 |

## 高斯椭圆

令协方差矩阵为正定矩阵，特征分解为 Sigma u_i = lambda_i u_i。页面的 95% 概率椭圆满足：

$$
(x-\mu)^T\Sigma^{-1}(x-\mu)=q,\qquad q=-2\ln(0.05)\approx5.99146.
$$

主轴端点为：

$$
\mu\pm\sqrt{q\lambda_i}\,u_i.
$$

方向标准差为 sqrt(lambda_i)，95% 半轴为约 2.448 sqrt(lambda_i)。二维情况下马氏距离平方服从自由度为 2 的卡方分布，因此一倍马氏距离区域的概率是 1-exp(-1/2)，约 39.3%。

总体均值十字与样本均值空心圆只标记位置。紫色虚线表示椭圆主轴；原点坐标轴、均值标记和椭圆主轴是三种不同对象。图采用横纵相同的数据尺度，必要时扩展显示范围以容纳椭圆。

## 贝叶斯更新

theta 是固定未知偏差，先验为 N(m_0, v_0)，观测为 y_n = theta + epsilon_n，epsilon_n 独立且服从 N(0, sigma^2)。已知 sigma^2 时：

$$
K_n=\frac{v_{n-1}}{v_{n-1}+\sigma^2},\quad
m_n=m_{n-1}+K_n(y_n-m_{n-1}),\quad
v_n=(1-K_n)v_{n-1}.
$$

测试用独立的批量精度加权公式核对递推结果。当前生成观测的真值为 1.2；实验不包含系统性偏置，也不包含随时间变化的真实状态。

## 回归

合成目标为 sin(2 pi x) 加零均值高斯噪声；训练和验证使用独立随机序列。基函数采用 z = 2x-1 的幂，减少直接在原 x 上使用高阶单项式的数值困难。

目标函数采用残差平方和加岭惩罚，截距不受惩罚：

$$
\min_w\sum_n (y_n-\phi(x_n)^T w)^2+\lambda\sum_{j=1}^{d}w_j^2.
$$

fit 使用增广系统和带重正交化的 Modified Gram-Schmidt QR，不显式求逆。不要在文档中把 lambda 的定义默认为基于均方误差的同一数值；两种目标的缩放约定不同。

## 二分类与 logistic 回归

一维读数 x（单位 N），两类同方差高斯：x | C1 ~ N(mu1, sigma^2)，x | C2 ~ N(0, sigma^2)，P(C1) = pi1。理论后验为

$$
p(C_1\mid x)=\sigma(wx+w_0),\qquad w=\frac{\mu_1-\mu_2}{\sigma^2},\qquad w_0=-\frac{\mu_1^2-\mu_2^2}{2\sigma^2}+\ln\frac{\pi_1}{\pi_2}.
$$

阈值 tau 对应判定边界 x* = (logit(tau) - w0)/w；漏判率 pi1 Phi((x*-mu1)/sigma)，误报率 pi2 (1 - Phi((x*-mu2)/sigma))，均为联合概率。期望代价最小的阈值 tau* = L_FP/(L_FP + L_FN)。

数据按先验比例分配两类（n1 = round(N pi1)，至少各 1 个），再在类内抽样；抖动只用于绘图。logisticFit 用牛顿法最小化总和形式的交叉熵加 (lambda/2) w^2（不惩罚 w0），2×2 方程用克拉默法则求解，目标上升时步长减半。lambda = 0 且样本完全可分时返回 finite: false，界面不显示估计曲线。交叉熵用 softplus 计算，不截断概率，因此极端 logit 下仍有限且准确。

正则化滑块 loglambda ≤ -6 表示 lambda = 0；它只用于第 4、5 步的拟合。

## 梯度下降

线性标定 t = w0 + w1 x，N = 20。x 为无量纲的归一化读数，均匀分布在 xbar 两侧，总体标准差固定为 0.5；t 单位 mm。误差取平均形式 E(w) = (1/2N) Σ (t_n - w^T φ_n)^2，φ_n = (1, x_n)，所以

$$
\mathbf H=\frac1N\sum_n\boldsymbol\phi_n\boldsymbol\phi_n^{\mathsf T}=\begin{pmatrix}1&\bar x\\\bar x&\bar x^2+0.25\end{pmatrix},\qquad\det\mathbf H=0.25 .
$$

噪声生成后减去均值并去掉与 x 相关的分量，使最小二乘解对任何种子和 xbar 都恰为 (1, 2) mm；残差仍不为零，所以单样本梯度在最小点处一般不为零。初始点固定为 (-1, -1) mm。等高线按 E - E* = c 画椭圆，半轴 sqrt(2c/λ_i) 沿特征向量 u_i；c 由可见窗口反推，使外接框（半宽 sqrt(2c (H⁻¹)_kk)）落在窗口内，椭圆不被裁切。

descentRun 每步用 B 个样本的平均梯度更新（B = 20 即批量梯度下降，与闭式解 (I - ηH)^K d0 完全一致；B = 1 为 LMS）。B < N 时每个 epoch 开始随机重排样本。偏离最小点超过 1e6 mm 时判为发散并停止。E - E* 用二次型 ½ dᵀHd 计算，避免两个接近的数相减。

## 主成分分析

样本为零均值二维高斯（sx、sy 单位 mm，相关系数 rho），种子偏移 404。协方差 S 按 PRML 12.3 用 1/N。pcaProject 沿 u = (cos θ, sin θ) 投影：z_n = uᵀ(x_n - x̄)，重建 x̄ + z_n u，返回投影方差 uᵀSu 和平均重建误差 J，二者之和恒为 tr S。第 4 步把 y 换成 k·y（logk 滑块，k = 10^logk），在数值坐标下重新做特征分解；相关系数 r 不随 k 变化，二维标准化后的特征值为 1 ± |r|。第 5 步白化 y_n = L^{-1/2}Uᵀ(x_n - x̄)，样本协方差为单位阵，|y|² 等于马氏距离；虚线圆 |y|² = -2 ln 0.05 ≈ 5.99。

## 单隐层神经网络

网络 y = Σ_j v_j tanh(w_j x + b_j) + c，一维输入 x ∈ [0, 1]，数据为回归模块的带噪声正弦（regressionData）。误差 E = (1/2N) Σ (y - t)²，读数 MSE = 2E。初值：w_j ~ N(0, 4²)，b_j = -w_j c_j（c_j ~ U(0,1)，让 tanh 台阶落在数据范围内），v_j ~ N(0, 1/M)，c = 0；“初值编号”决定种子。nnRun 用学习率 η 做 10000 次批量梯度下降，在滑块能取到的迭代次数（10^(0.05 i) 取整，i = 0…80）处保存权重与训练/验证 MSE，并按参数缓存，拖动迭代次数滑块不会重新训练。任一参数绝对值超过 1e6 判为发散。训练循环展开了 nnBackprop 的同一组公式，smoke 测试逐位比较两者。

跨浏览器一致性：Math.log、Math.cos、Math.tanh 在不同 JS 引擎间可能相差 1 ulp。实测 Node 22 与 Chromium 生成的样本和初值就有 1 ulp 差别，M = 2 时训练几千次后停在不同的局部极小。因此 nnRun 把样本与初值舍入到 1e-9，训练和绘图用 nnTanh（只用加减乘除和 Math.round 的 expm1 多项式，误差约 3 ulp）。tests/browser.cjs 在 Chromium 中重算课文第 5 步的数值，与 Node 中的结果比对。

第 3 步沿 |∂E/∂w_j| 最大的第一层权重画误差切片，并对全部 3M + 1 个参数比较反向传播与前向/中心差分（相对误差用向量范数）。第 5 步同时训练初值编号 init…init+4 的五个网络。

## 高斯混合与 EM

一维两分量混合，真实参数 μ₁ = 10 N、σ₁ = 1 N，μ₂ = 10 + Δμ，σ₂、π₁ 可调；gmmData 先按 π₁ 抽批次再抽读数，读数舍入到 1e-9。gmmTerms 以最大指数为基准计算 π_k N_k，避免小方差时溢出；gmmExpNeg 只用四则运算与 2 的整数幂计算 e^x（x ≤ 0），与 nnTanh 同理，保证 EM 结果在 Node 与浏览器中逐位一致（对数似然只用于显示，可用 Math.log）。

gmmInit：编号 0 把两个分量都放在样本均值、方差取样本方差（EM 的不动点）；其他编号取两个不同的随机样本作为均值，π = (0.5, 0.5)。gmmStep 先算 μ_k 再算 σ_k（9-026），σ_k 下限 GMM_SMIN = 0.001 N。gmmRun 缓存 50 次迭代的全部模型与对数似然。

第 4 步画初值 init…init+3 与对称初值的对数似然曲线；第 5 步的两个分量不是 EM 结果，而是演示用：宽分量取全部数据的均值与标准差、系数 (N-1)/N，窄分量放在最大读数上、系数 1/N，横轴为 log10 s，参考线为初值 1–4 的最高 EM 结果，交点用二分法求（gmmCrossing），曲线按数据缓存。

## 核方法与高斯过程

核函数 k(x, x') = exp(-(x - x')²/(2ℓ²))（PRML 6.23，带宽记作 ℓ），用 gmmExpNeg 计算以保证跨引擎一致。数据沿用回归模块的 regressionData，样本舍入到 1e-9。gpFitData 组成 C_N = K + σ²I，用 gpChol（Cholesky）分解，a = C_N⁻¹t 同时是核岭回归 λ = σ² 时的对偶解（6.8）；predict 返回均值、函数方差 1 - kᵀC_N⁻¹k 与含噪声的方差；对数边缘似然由 Cholesky 对角元求 ln|C_N|。gpFit 按参数缓存。

第 3 步在 [-0.3, 1.3] 的 81 个等距点上从 N(0, K + 10⁻⁶I) 抽 5 条样本（对角线小量仅为数值稳定）。第 5 步 gpEvidenceCurve 在 log10 ℓ ∈ [-2, 0] 的 81 个点上计算对数边缘似然和验证误差，按数据与 σ 缓存。

## 支持向量机

三组合成二维数据：可分数据（两类中心 ±(sep/2)(0.8, 0.6)，标准差 0.55，各 14 个）、重叠数据（中心 ±(0.8, 0.6)，标准差可调，各 25 个）、环形数据（一类在原点附近，另一类在半径约 1.8 的环上，各 30 个，另有 400 个验证点）。标准正态数舍入到 1e-9。svmSolve 求 PRML 7.32–7.33 的对偶问题：SMO，每步取最大违反对（i 取 I_up 中 -t∇ 最大者，j 取 I_low 中最小者），沿 a_i += t_iλ、a_j -= t_jλ 解析求步长并截断到 [0, C]，m - M < 1e-10 时停止；b 取自由支持向量的平均（PRML 7.37），没有自由支持向量时取 (m + M)/2。线性核另给出 w、间隔 1/‖w‖、z = t y(x)、ξ 与原问题目标值。硬间隔用 C = 10⁵ 近似。svmDirMargin 给出固定法向量方向时把分界线放在两类投影正中所得的间隔，用于第 1 步。svmContour 把每个网格单元拆成两个三角形做等值线，避免歧义情形。

## 图模型

油量表例子（PRML 8.2.1）：电池 B、油箱 F、油量表 G，p(B = 1)、p(F = 1) 可调，p(G = 1 | B, F) 取书中的 0.8、0.2、0.2、0.1。pgmJoint 按 8.5 组成 8 个联合概率，pgmFuel 对给定证据直接求和得到 p(F = 0 | 证据)。pgmJunction 用固定概率表构造尾对尾、头对尾、头对头三种三节点图，返回 |p(a = 1 | b = 1, 观察) - p(a = 1 | b = 0, 观察)|，为 0 即条件独立。

去噪：48 × 32 的二值图（环加横条），按种子以概率 noise 翻转像素（偏移 8081）。pgmICM 对能量 E = -β Σ x_i x_j - η Σ x_i y_i（PRML 8.42，h = 0）按行扫描，把每个像素设成能量更低的值，相等时保持不变，直到一轮没有变化；只用四则运算。pgmEnergy、pgmErr 给出能量与错误率，pgmDenoise 按参数缓存。

链：8 个节点、每个 3 种状态，ψ(a, b) = 1（相同）或 e^{-J}（不同），两端分别固定为状态 0 与 2。pgmChain 按 8.55、8.57 前后各传一遍消息，边缘分布 = α β 归一化（8.54）；pgmChainBrute 穷举 3⁸ = 6561 种组合用于核对。

## 变分推断

一维例子：零件位置 z 的先验为 0.6 N(-1.5, 0.5²) + 0.4 N(1.5, 0.5²)，读数 x = z + N(0, 1) 噪声。viPost 给出闭式后验（仍是两个高斯的混合）和 ln p(x)。viKL 用 z = m + sε、ε ∈ [-8, 8] 上 321 个节点的 Simpson 公式求 KL(q‖p) 及其对 m、ln s 的梯度；viBound 给出 L = ln p(x) - KL。viFitQP 从给定 (m, s) 出发做带回溯的梯度下降（梯度平方 < 1e-14 停止），落到最近的局部最优；viFitPQ 匹配后验的均值和方差（高斯族中 KL(p‖q) 的最小值）。

二维例子：方差为 1、相关系数 ρ 的高斯，viMeanField 从 (-2, 2) 出发轮流令 m₁ = ρm₂、m₂ = ρm₁，并给出每步的 KL(q‖p) = ½(mᵀΣ⁻¹m - ln(1 - ρ²))。

未知均值与精度：viGaussData 生成 50 个 N(1, 0.5²) 读数（偏移 6151），取前 N 个；先验 μ₀ = 0、λ₀ = a₀ = b₀ = 0.1。viExact 给出精确的正态–伽马后验，viVB 从初始猜测（μ = 0.4、标准差 0.25、E[τ] = 12）起交替更新 q(μ) 与 q(τ)（10.26–10.30，a_N 按笔记勘误）。等值线用 svmContour 画在对数密度比峰值低 0.5 与 2 处。

## 采样与 MCMC

一维目标沿用变分推断的两槽分布，槽位距离 d 可调：p̃(z) = 0.6 exp(-(z + d/2)²/0.5) + 0.4 exp(-(z - d/2)²/0.5)，Z_p = √(2π)·0.5。mcDirect 按“先选槽、再加噪声”直接抽 8 组各 2000 个样本（偏移 3301 + 97r）。mcReject 用 q = N(0, σ_q²)，k 取 [-8, 8] 上 4001 个点处 p̃/q 的最大值乘 1.0001（偏移 4409）。二维目标是方差为 1、相关系数 ρ 的高斯；mcMetro2 用各向同性高斯提议（偏移 5507），mcGibbs2 交替从 N(ρz₂, 1 - ρ²) 与 N(ρz₁, 1 - ρ²) 抽样（偏移 6607），起点 (z0, z0)。mcMetro1 在一维两槽分布上跑 Metropolis（偏移 7703），记录跳转次数和 z > 0 的比例；mcRightProb 用 Simpson 公式算正态分布函数得到真实 P(z > 0)。接受判断都写成 ln u < ln p̃(z*) - ln p̃(z)。

## 卡尔曼滤波

一维线性动态系统，A = C = 1（PRML 13.75–13.80）：真实位置 z_n 做随机游走，z_1 ~ N(0, 3²)，每步变化标准差 q；读数 x_n = z_n + v_n，噪声标准差 r。kfData 先按种子抽出固定的标准正态数（舍入到 1e-9），再乘以 q、r，因此改噪声大小时随机形状不变。kfFilter 按 13.88–13.92 递推：第 1 步直接用先验 N(0, s0²) 更新，之后 P = V + Γ_假设、K = P/(P + Σ)、μ += K(x - μ)、V = (1 - K)P；只用四则运算。kfSteady 给出 P∞ = (Γ + √(Γ² + 4ΓΣ))/2 与 K∞、V∞，kfErrVar 给出固定增益 K 跟踪真实系统时的长期误差方差 ((1 - K)²Γ + K²Σ)/(1 - (1 - K)²)，两者都是本页推导。kfRun 与 kfTuneCurve（log10 Γ_假设/Γ ∈ [-2, 2] 的 81 个点）按参数缓存。

数据的种子偏移取 1316，使默认序列的滤波误差（1.59 mm）接近理论稳态标准差，便于课文举例；换样本后不再保证。

## 组合模型

回归部分：ensRegData 生成 20 个 x 分层均匀、t = sin 2πx + N(0, 0.3²) 的点（偏移 8807）。ensBag(seed, 50, boot) 一次训练 50 个模型：boot = 1 时每份数据从这 20 个点有放回抽 20 次（偏移 8911），boot = 0 时第 1 份用原数据、其余各用 ensRegSet 新抽（偏移 9001 + 31m）。基础模型是 fit/predict 的 7 次多项式、λ = 0.003；误差在 [0, 1] 的 201 个点上对 h(x) = sin 2πx 取平均。因为随机数按顺序抽取，前 M 个模型与只训练 M 个时完全相同，页面只缓存 50 个的结果。

分类部分：ensClsData 在 [-2, 2]² 均匀抽点，圆 x₁² + x₂² < 1.6 内为 +1，按比例 flip 翻转标签；训练集 120 个（偏移 9203），测试集 2000 个（偏移 9311）。ensStump 在两个坐标、所有相邻值的中点及两端外 0.01、两个方向中找加权错误最小的桩。ensAda 按 PRML 14.15–14.18 更新并每轮归一化权重；ensAdaCurve 记录每轮的训练、测试错误率和平均指数误差 (1/N)Σexp(-t f_m)，f_m = ½Σα_l y_l。第 3 步的底色利用 f = g(x₁) + k(x₂) 在 100 × 100 网格上分别求两部分再合并同号的格子。ensTree 用加权基尼指数贪心生长，到最大深度、结点已纯或无改进时停止，不剪枝；每片叶子记录自己的方框。

## 学习理论

ltRuns 模拟真实错误率 0.2 的固定分类器：200 组、每组 2000 个伯努利结果的累计频率（偏移 1201 + 53k）；ltHoeff(l, δ, N) = √(ln(2N/δ)/(2l))。ltGuessers 生成 N 个真实错误率 0.5 的瞎猜模型在 l 个样本上的训练错误率（偏移 2203）。ltSeparate 用 720 个方向加每对点连线法向 ±1e-6 判断一种标法能否被直线严格分开，取间隔最大的方向画线；ltPoints 给出 1–5 个点的一般位置与特殊位置坐标。ltCover 是 Cover 的计数 2Σ_{i<h}C(l-1, i)，ltSauer 是 Σ_{i≤h}C(l, i)，ltLogBound 是资料的 h(ln(l/h) + 1)。ltPacN 用不动点迭代解资料第 126 页的隐式样本数。ltSrm 在 [0, 1] 上生成 l 个点（偏移 3301）和 4000 个测试点（偏移 3407），真实标签 sign(sin(4πx + 0.5))、翻转 10%，对 k = 0…16 用动态规划求“最多跳变 k 次”的精确 ERM，并按资料第 96 页的界（B = 1，η = δ）算保证风险。

## 强化学习（未核对）

6 × 4 格子，状态 s = 6y + x（y 向上）。起点 0，工位 5（+10），坑 2、3（−10），三者都结束回合；障碍 14；其余每步 −0.4。动作上右下左；以 1 − slip 的概率按原方向走，slip/2 的概率偏到左右两侧之一，撞墙或越界则原地不动。rlTrans 给出合并后的转移表，rlQ 计算 Q(s, a)。rlEvalRandom 与 rlValueIter 做同步扫描并记录每轮 V 与最大变化；rlEvalPolicy 用带主元的高斯消元精确解 (I − γP_π)V = r_π。rlEpisode 用偏移 4101 模拟随机策略（最多 60 步）；rlQLearn 用偏移 5203、ε-贪心、步长 0.1、每回合最多 100 步，每 10 回合保存一次 Q；rlCurve 把每个快照的贪心策略精确求值。贪心动作得分相同时取靠前的方向。

## 隐马尔可夫模型

三个状态，发射为高斯（均值 0、1.5、3，标准差 σ），hmmA 给出状态 1、3 不能直接互跳的转移矩阵（停留概率 a）。hmmData 用偏移 9901 做祖先采样；hmmFB 是带缩放的前向-后向（α̂、β̂、cₙ、γ、ξ 与 ln p(X)）；hmmNaive 是不缩放的前向递推，用来展示下溢；hmmViterbi 在对数域做最大和与回溯；hmmLogJoint 是 ln p(X, Z)；hmmEM 是鲍姆-韦尔奇（每个状态各自的方差），hmmInit 是粗略初值。结果按参数缓存。

## 概率 PCA 与核 PCA

ppData 用偏移 9701 按 x = Wz + ε（W = (1.2, 0.7)，噪声标准差 σ）生成 60 个二维点。ppStats 给出均值、协方差（除以 N）与特征分解；ppML 是 (12.45)、(12.46) 的极大似然解（R = I）；ppLogLik 是 (12.44)；ppPost 是隐变量的后验；ppEM 是 σ² → 0 的 EM（(12.58)、(12.59)），记录每次的 W、投影坐标与平均投影误差；ppAngle 是与主轴的夹角。kpData 用偏移 9801 生成三簇各 30 个点（标准差 0.1）；kpEig 是带特征向量的循环 Jacobi 法；kpFit 构造高斯核矩阵、按 (12.85) 中心化、求特征分解并按 (12.81) 缩放系数；kpProj 用中心化的测试核计算新点在某个成分上的投影。等高线用简单的 marching squares 画出，网格结果按参数缓存。

## 切片采样与哈密顿蒙特卡洛

一维目标 hmcPt 是两个高斯形的峰（中心 −1、1.5，宽 0.55、0.45，权重 1、0.7），hmcE、hmcdE 是能量与导数，HMC_NORM 用梯形法给出归一化常数、峰间最低点和右峰质量。hmcSliceStep 按笔记 11-043 做一次切片更新（抽 u、随机放置宽 w 的窗口、向外扩展、向 z 收缩），记录每一步；hmcSliceSet 给出精确的切片区间。hmcLeap 是通用的蛙跳积分（单位质量）；hmc1d 在一维目标上做 HMC；hmcIntegrators 在 H = (z² + r²)/2 上比较三种积分方法。hmcG2 是标准差 1 与 σmin、旋转 45° 的二维高斯；hmc2d 比较 HMC 与每次迭代 L 次提议的随机游走 Metropolis；hmcAccCurve 从目标分布精确抽起点估计平均接受率。hmcAlpha、hmcChain、hmcChainRuns 用 E₀ = z²/2 与 E₁ = (z − μ)²/(2·0.4²) 之间的高斯中间分布估计 ln(Z₁/Z₀)。结果按参数缓存。

## 和积算法与最大和算法

spData 用偏移 8901 给 8 个结点（真实状态 1,1,2,2,2,3,3,1）各生成一个加噪声（标准差 0.6）的读数。结点因子 spPhi = exp(−(y−k)²/0.72)，相邻因子 spPsi 在状态相同时为 e^J。spNode 可以把一个结点钉在某个状态。spChain 按 (8.55)–(8.57) 算前向、后向消息、Z 与边缘；spBrute 穷举 3⁸ 种组合作对照，同时给出最大配置。spLogP 是未归一化对数概率；spViterbi 是最大和与回溯。spTree 用三张 2×2 表算图 8.51 中两遍传递的全部消息，spTreeBrute 穷举 16 种组合对照。spTable 是表 8.1 及把 (1,0) 的概率移到 (1,1) 的变化。

## 相关向量机（RVM）

rvmData 用偏移 8801 生成 30 个 sin 2πx 加噪声（标准差 0.2）的点并按 x 排序。rvmBasis 是偏置加每个训练点一个高斯核。rvmInv 用 gpChol 求逆和对数行列式；rvmPost 只在未剪掉的基函数上算后验 m、Σ 和对数证据 (7.85)；rvmFit 从 α = 1、β = 1/(0.1 var t) 开始按 (7.87)、(7.88) 迭代，α 超过 10⁴ 记为无穷并剪掉，最多 1500 次，记录每次的 α、β、保留个数与证据。rvmPredict 给出 (7.90)、(7.91) 的均值和方差；rvmGp 是同一个核（信号方差 1）和噪声的高斯过程。rvmTwo 计算图 7.10 的两个数据点例子；rvmLambda、rvmAlphaOpt 是 (7.97) 与 (7.101)。拟合按 (样本, ℓ) 缓存。

## 线性判别、感知机与拉普拉斯近似

模块键名 lincls。lcSolve 是带主元的小型线性方程组求解。lcLsData 用偏移 8601（远处点 8611）生成两个斜长条类别，lcLeastSq 用 ±1 目标做最小二乘（两类各 40 个点时与 1-of-K 的分界线相同，也与 Fisher 方向相同），lcLogistic 是带 0.01 权重惩罚的牛顿法。lcFiData（偏移 8631）、lcFisher、lcJ 给出类均值、S_W、Fisher 方向与任意角度下的 J 和按中点阈值的错误数。lcPcData（偏移 8701）只保留离真实分界线至少 0.25 的点，保证可分；lcPerceptron 按顺序逐点更新并记录每次更新后的 w 与错误数；lcNovikoff 在三维增广空间中用网格加局部搜索找最大间隔 γ，给出 (R/γ)²。lcXorData（偏移 8721）是异或数据。lcLaplace 用牛顿法找 p(z) ∝ exp(−z²/2)σ(kz+4) 的众数，A 取解析二阶导，真实 Z、均值和标准差用 40000 个中点数值积分。lcLine 画直线，lcEqual 为面板选等比例坐标范围。

## 非参数方法：直方图、核密度与 K 近邻

真实密度是两峰混合 0.4 N(0.3, 0.07²) + 0.6 N(0.7, 0.1²)（kdeTrue、kdeTrueCdf）。kdeData 用偏移 8301 生成固定的 1000 个点，取前 N 个，所以加点时原来的点不变。kdeHist 按宽度与起点偏移分箱；kdeBox、kdeGauss 是 Parzen 窗与高斯核估计；kdeIse 在 [−0.3, 1.3] 上用 800 个中点求积分平方误差；kdeLoo 是高斯核的留一法对数似然。kdeRegion 用二项分布精确给出 K/(NV) 的分布、均值与标准差。kdeKnn 是一维 K 近邻密度；knnData 用偏移 8401（训练）和 8503（测试）生成两类二维数据，knnClass 是 K 近邻投票（平票取最近点的类），knnBayes 是最优错误率 Φ(−d/2)。第 4 步的误差与留一法曲线、第 5 步的分类网格与测试错误率按 (样本, N, K) 缓存。分类网格放在一个整体透明度的组里，避免相邻方块重叠处出现接缝。

## Beta、Dirichlet 与指数族

betaLnGamma 用 Lanczos 近似（g = 7）；betaPdf、dirLnPdf 由它计算归一化常数。betaTosses 用偏移 8101 抛真实 μ = 0.7 的硬币；dirCounts 用偏移 8203 掷概率 (0.5, 0.3, 0.2) 的三面骰子。betaDecomp 对 m = 0…N 用贝塔-二项分布精确求和，给出先验方差、后验方差的平均与后验均值的方差。betaLogitDens 是 μ ~ Beta(a, b) 时对数几率 θ 的密度；a = b = 0 时返回未归一化的常数。Dirichlet 热图把单纯形分成 36² 个小三角形，用面板色与紫色混合的不透明颜色填充，避免接缝。

## 信息论

INFO_Q 是书中 8 状态的概率；infoFlat 按 p_i ∝ q_i^{1/τ} 拉平（本页设定）；infoH 以奈特为单位（0 ln 0 = 0）；infoHuffman 用确定的并列规则构造哈夫曼码（与书中码字一致）。INFO_B30 是 30 格上标准差 2 格的离散高斯；infoMult 按最大余数法取整 n_i 后计算 (1/N) ln W。infoBinned 用 normCdf 求每个区间的精确概率。infoKL 在 [−12, 12] 上用 4800 个中点积分两峰分布 p 与高斯 q 之间两个方向的 KL；infoBestQ 对 KL(p‖q) 用矩匹配，对 KL(q‖p) 交替做黄金分割搜索，结果缓存。infoChannel 给出翻转线路的联合分布与各种熵（位）。

## 贝叶斯线性回归与证据近似

blrPhi 给出基向量：'line' 为 (1, x)；'gauss' 为 9 个高斯基（中心 j/8，宽度 0.1），不带常数项，远离中心时 φ(x) 全部趋于 0；'gaussb' 在前面加常数 1（等价核求和为 1 的证明需要常数基）；数字 M 为 (1, x, …, x^M)。blrData 的偏移：'line' 7101（前两个点固定为讲义的 (0.9, 0.1) 与 (−0.7, −0.8)），'sin' 7203，'test' 7503，'grid' 7331（10 个等距点，噪声 0.3）。blrPost 用 gpChol 求 A = αI + βΦᵀΦ 的逆与 ln|A|；blrEig 是 Jacobi 特征值；blrEvidence 给出对数证据、拟合得分（ln N(t｜Φm_N, β⁻¹I)）与其余部分（奥卡姆惩罚）和 γ，可传入预先算好的 ΦᵀΦ 特征值；blrAlphaIter 固定 β 迭代 α ← γ/mᵀm；blrAlphaCurve 在 ln α ∈ [−6, 6] 的 121 个点上算 γ、αmᵀm、证据与测试误差。panelFrame 在一张图里画左右两个子图，各用自己的 clipPath id。

## 扩散模型（DDPM）

T = 1000，β_t 从 1e−4 线性增加到 0.02（资料第 41 页），DD_BETA[t] 与 DD_ABAR[t] 下标从 1 开始，DD_ABAR[0] = 1。数据是螺旋上的 40 个高斯分量（标准差 0.05，等权），ddData 用偏移 6101 抽 400 个点。ddForward 用偏移 6203 逐步加噪并保存每一步；ddNoise1d 用偏移 6301 模拟一维链的噪声部分（x_t = √ᾱ_t x0 + n_t）；ddWrongStd 把“标准差直接相加”推广到整条链。ddPost 给出后验的均值、方差与两个权重。ddPostMean 按混合分布精确计算 E[x0｜x_t]，ddEps 由它得到理想网络 ε*；ddTrain 用偏移 6407 的噪声给出训练视图与损失；ddSample 用偏移 6509 按第 32、42 页的公式反向采样（σ_t² = β̃_t，乘以倍数 λ）并保存每一步；ddSpread 是到最近分量中心的均方根距离。

## 入门辅助

src/app.js 末尾 NAV_ORDER 之前是入门辅助：`aids[module][step]` 为 `{level, gist, analogy, myth, pre, tour, calc}`，`prereqs[key]` 是共用的前置知识卡（`go:[module, step]` 指向讲过它的步骤）。renderLesson 在标题下插入 aidHTML()。

跟我看：tourGo(i) 把参数设为 `{...defaults, ...tour[i].setup}`、种子设为 42，调用 updateExperiment()，并让图例和读数中包含 `look` 关键词的项闪烁（aidPulse）。手算一遍：`calc(p)` 返回 `{title, head, rows, note}`，由当前参数实时计算，updateExperiment() 里的 refreshAidCalc() 负责刷新；`state.aid.shown` 控制已揭开的行数。点击由主点击处理函数先交给 aidClick(b)。

state.aid 在切换模块或步骤时重置。新加辅助时，跟我看里写出的数字要在 tests/smoke.cjs 中检查：能在读数里看到的数字写进该句的 `expect:[...]`（smoke 逐句检查它出现在 #readouts 中），读数里没有的数字在“Beginner aids”块中另写断言。

## 随机性与状态

使用有种子的伪随机采样，方便固定样本比较参数。换样本是显式操作。选择题状态存于页面内存，手动完成标记等状态通过 localStorage 保存。各参数事件应只更新当前实验，不触发教学导航。
