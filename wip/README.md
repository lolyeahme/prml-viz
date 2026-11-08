# 未验证的扩展模型草稿

models.js 保存九类候选主题的数值函数草稿。**它未集成、缺少完整回归验证且存在已知问题，也不是可运行的独立模块。** 当前构建与稳定网页不加载此文件。是否采用及实施顺序由后续具体任务决定。

| 主题 | 主要函数 |
| --- | --- |
| 二分类（已由正式模块取代，见下） | sigmoid、classData、classStats |
| 梯度下降（已由正式模块取代，见下） | descent |
| 单隐层网络（已由正式模块取代，见下） | initNet、netForward、netGradient、trainNet |
| RBF 核回归 | choleskySolve、rbf、kernelModel |
| 高斯混合与 EM | mixtureData、mixtureFit |
| PCA（已由正式模块取代，见下） | pcaModel |
| 隐状态序列过滤 | sequenceModel |
| 有限状态 MDP | mdpTransitions、valueIteration |
| 简化高斯混合扩散例子 | diffusionModel |

部分函数依赖主程序的 rng、normal、pdf、PI、gaussSamples、eigen2、regressionData；没有模块导出。参数范围、控件、课程解释、题目、绘图、基准结果尚未一起定义。不要直接把文件拼接进 src/app.js 后宣称已实现九个模块。

接手时先做独立数学与数值审查，尤其是数值稳定性、边界参数、EM 方差下限、扩散条件均值计算，以及简化模型与真实算法之间的差别。优先采用独立参考公式、有限差分梯度或可解析特例作为检查依据。

初步审查发现、但本交接包尚未修复的具体问题：diffusionModel 在极端观测下可能因密度同时下溢而产生 NaN；classStats 对概率做截断会低估极端误分类的对数损失；sequenceModel 的数据生成转移概率固定为 0.9、初始状态固定为 0，推断使用可调持续概率和 0.5 的初始先验，需要明确区分真实生成机制与推断假设。它们进一步说明本文件应作为待审查草稿保留。

2026-11-06：二分类已作为正式模块加入 src/app.js，按 PRML 第 1.5、4.2、4.3.2 节重新建模（同方差高斯两类、理论后验、阈值与代价、交叉熵牛顿法拟合、线性可分），没有沿用这里的 classData 与 classStats；后者的概率截断问题因此不再影响页面。

2026-11-08：梯度下降已作为正式模块加入 src/app.js，用最小点精确已知的线性标定问题重新建模（二次误差、Hessian 特征分解、学习率上限、条件数、批量/随机/mini-batch），没有沿用这里的 descent。

2026-11-08：PCA 已作为正式模块加入 src/app.js（投影、最大方差、最小误差、单位与标准化、白化），没有沿用这里的 pcaModel。

2026-11-08：单隐层神经网络已作为正式模块加入 src/app.js（S 形曲线叠加、批量梯度下降、反向传播与差分检验、提前停止、初值与对称性），没有沿用这里的 initNet/trainNet。

2026-11-08：高斯混合与 EM 已作为正式模块加入 src/app.js（混合密度、责任度、EM 迭代、对数似然下界、奇异性），没有沿用这里的 mixtureData/mixtureFit。

2026-11-08：核方法与高斯过程已作为正式模块加入 src/app.js（高斯核、对偶表示、高斯过程先验、预测与不确定度、边缘似然选长度尺度），没有沿用这里的 choleskySolve/rbf/kernelModel。

2026-11-08：卡尔曼滤波（PRML 13.3）已作为正式模块加入 src/app.js（随机游走、预测、增益与更新、稳态增益、噪声设错），没有沿用这里的 sequenceModel；后者的离散两状态 HMM 过滤及其“生成机制与推断假设不一致”的问题因此不再影响页面。
