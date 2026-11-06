# 学习资料与引用范围

主线资料是《淡蓝小点-PRML Page-by-page Note-v1.04.pdf》，976 页。当前网页登记的对应位置如下；均指 PDF 文件页码，不是 PRML 英文原书页码：

| 当前主题 | 登记页码 |
| --- | --- |
| 高斯分布 | 第 15、65–68 页 |
| 贝叶斯更新 | 第 10、91–92 页 |
| 回归与正则化 | 第 8–9 页；回归章节从第 139 页开始 |
| 二分类与 logistic 回归 | 第 31–33 页（1-047 至 1-050：最小错分率、损失矩阵、拒绝选项、生成式与判别式）；第 221–223 页（4-023 至 4-025：sigmoid、对数几率、同方差高斯得到线性 $a$）；第 231–233 页（4-035 至 4-038：参数数量、交叉熵 4.90、梯度 4.91、线性可分时极大似然发散） |

2026-11-05 内容审校使用的具体条目：高斯为笔记 1-025（第 15 页）、第 65–67 页的特征分解与马氏距离、2-019（第 68 页）；95% 椭圆阈值依据《实变&概率统计》第 175 页的 χ² 分布定义推得；贝叶斯为 1-019（第 10 页）、2-034 与 2-035（第 91–92 页）；回归为 1-008 至 1-010（第 8 页）、1-013 与 1-014（第 9 页）。

用户提供过的辅助资料：

- 线性代数—机器学习数学基础.pdf
- 实变&概率统计—机器学习数学基础.pdf
- LearningTheory.pdf
- primary_pytorch.pdf
- DDPM原理推导及代码实现.pdf

上述六份 PDF 已原样保存在仓库的 materials/pdf/，可通过 [资料索引](../materials/README.md) 直接打开；逐份文件大小与 SHA-256 见 [校验清单](../materials/manifest.json)。新增章节需要读取对应资料，核对定义、假设与页码；不要把旧页码映射视作新增内容的依据。本次补充完成了文件一致性核验，没有重新完成六份 PDF 的逐页审查。

页面已有的概率椭圆参考链接：

- [Penn State STAT 505：Multivariate Normal Distribution](https://online.stat.psu.edu/stat505/Lesson04)
- [Illinois：Multivariate Normal Distribution](https://education.illinois.edu/docs/default-source/carolyn-anderson/edpsy584/lectures/MultivariateNormal-beamer-online.pdf)

Protocol Explorer（Dilum Sanjaya）提供界面组织参考。仓库不包含其保存页面、脚本或插图；目前交互代码和教学说明在本项目中重新组织。

机器人例子是为教学构造的解释和数值例，不应自动标注为原教材结论或论文实验结果。未来涉及具体控制方法、接触模型或实测数据时，应逐条增加来源与适用条件。
