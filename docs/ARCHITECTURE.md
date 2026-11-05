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
| frame、svgMath、gaussianPlot、bayesPlot、regressionPlot | 坐标变换、图内公式及三个模块绘图 |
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

## 随机性与状态

使用有种子的伪随机采样，方便固定样本比较参数。换样本是显式操作。选择题状态存于页面内存，手动完成标记等状态通过 localStorage 保存。各参数事件应只更新当前实验，不触发教学导航。
