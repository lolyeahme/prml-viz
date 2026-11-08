# PRML Explorer · 概率与机器学习交互学习

中文、离线运行的 PRML 学习网站。通过“调节参数 → 观察图形 → 阅读解释 → 选择题验证”理解数学概念，并联系机器人定位、测量与精密装配。

**项目首要要求：知识正确。** 交互图形、公式、答案和解释必须相互一致；视觉简洁不能以省略关键假设为代价。

## 当前可以使用什么

| 模块 | 交互实验 | 学习内容 |
| --- | --- | --- |
| 二维高斯分布 | 均值、标准差、相关系数、样本数与 95% 概率椭圆 | 5 个步骤、5 道单选题 |
| 贝叶斯更新 | 已知噪声方差下，固定未知均值的逐次高斯更新 | 5 个步骤、5 道单选题 |
| 多项式回归与正则化 | 阶数、样本数、噪声、岭回归与独立验证集 | 5 个步骤、5 道单选题 |
| 二分类与 logistic 回归 | 同方差高斯两类读数、后验 sigmoid、判定阈值与错判代价、交叉熵拟合、线性可分与正则化 | 5 个步骤、5 道单选题 |
| 梯度下降 | 线性标定的二次误差曲面、Hessian 特征值与椭圆等高线、学习率上限、条件数与中心化、随机与 mini-batch 梯度下降 | 5 个步骤、5 道单选题 |
| 主成分分析（PCA） | 投影与投影方差、最大方差即特征向量、方差 + 重建误差 = tr S、单位换算与标准化、白化与马氏距离 | 5 个步骤、5 道单选题 |
| 单隐层神经网络 | tanh 隐单元叠加、批量梯度下降训练、反向传播与有限差分检验、训练/验证误差与提前停止、不同初值与 M!2^M 对称性 | 5 个步骤、5 道单选题 |
| 高斯混合与 EM | 两批读数的混合密度、责任度与分界点、EM 迭代（E 步与 M 步）、对数似然不下降与不同初值、分量塌缩导致的奇异性 | 5 个步骤、5 道单选题 |

合计 40 个学习步骤、40 道题、每题 4 个选项及反馈；另有 40 个机器人装配联系场景、80 条可展开延伸。支持公式推演、深色模式、换样本、重置实验和手动标记学习进度。

**当前是八个模块的可运行原型，不是完整 PRML 课程。** 二分类、梯度下降、PCA、单隐层网络和高斯混合模块由 `wip/` 中的草稿重新设计而来；`wip/models.js` 中其余四类扩展数值模型尚未整合到页面，缺少完整回归验证，且存在已知问题，不能算作已完成模块。细节见 [草稿说明](wip/README.md)。

## 立即打开

双击仓库根目录的 **`index.html`**，在现代浏览器中打开即可。页面内嵌 KaTeX、字体和全部代码，无需安装依赖、启动后端或联网。资料中的外部链接只有点击后才需要网络。

浏览器保存手动标记的进度和部分界面状态；答题记录只在本次页面会话内保留。浏览器对 `file://` 存储的限制可能影响持久化，正式浏览器验收见 [验证说明](docs/VALIDATION.md)。

## 修改与验证

开发验证需要 Node.js 22 或以上版本；此次实际验证使用 Node.js 26.13.0。没有 npm 第三方依赖，**无需执行 `npm install`**。

在仓库根目录执行：

```sh
node scripts/build.cjs
node scripts/build.cjs --check
node tests/smoke.cjs
```

若本机装有 Playwright 和 Chromium（不是项目依赖），可再运行 `node tests/browser.cjs` 做真实浏览器布局与交互检查；没有 Playwright 时它会提示 SKIP 并以退出码 2 结束。

也可以执行 `npm run build`、`npm run verify`、`npm run test:browser`。构建只读取仓库内文件，不依赖原作者电脑上的 VS Code、临时目录或绝对路径。

**修改 `src/` 后重新构建，并把更新后的 `index.html` 一起提交。** 不直接修改生成的 `index.html`，否则下次构建会覆盖改动。

## 文件导航

| 路径 | 用途 |
| --- | --- |
| `index.html` | 可直接打开的完整离线网页，也是提交给静态托管的入口 |
| `src/app.js` | 数值模型、课程、题库、装配联系、绘图和界面状态 |
| `src/app.css` | 布局、主题、控件、公式与图例样式 |
| `src/index.template.html` | 页面结构、对话框与构建占位符 |
| `vendor/katex/` | 从稳定版本保留的数学渲染器、内嵌字体样式与许可 |
| `scripts/build.cjs` | 无外部依赖的离线构建与一致性检查 |
| `tests/smoke.cjs` | 针对实际生成 HTML 的数值和交互逻辑回归检查 |
| `tests/browser.cjs` | 在真实 Chromium 中检查多尺寸、深浅色下的布局、标签重叠、离线与键盘交互 |
| `AGENTS.md` | 后续 AI 必须遵循的长期开发约束 |
| `HANDOFF.md` | 当前进度、未完成事项、优先级和接手流程 |
| `docs/` | 代码导航、数学与资料说明、验证记录、验收清单 |
| `materials/` | 六份原始学习 PDF、资料索引与原样复制校验清单 |
| `wip/` | 未验证扩展草稿，不进入构建 |

## 已验证与未验证

本次交接确认：源文件可以重建原网页；15 个步骤、60 个选项反馈分支运行通过；公式渲染错误为 0；250 组高斯参数对应的 1,000 个 SVG 主轴端点满足椭圆方程。详见 [验证说明](docs/VALIDATION.md) 与 [机器可读结果](docs/validation-result.json)。

smoke 测试使用简化 DOM 桩；tests/browser.cjs 在无头 Chromium 中补充了布局、标签重叠、离线与键盘调参检查。**常用桌面浏览器中的人工观感、对比度、屏幕阅读器和持久化仍未验证。**

## 上传 GitHub 并交接

直接将**本项目文件夹**作为本地 Git 仓库提交到 GitHub，保留现有目录结构，无需压缩。仓库首页应直接看到 README.md、index.html、src/ 和 materials/，无需再嵌套一层 prml-github-handoff/。下一位 AI 可以同时读取代码、交接文档和 materials/ 中的原始资料。

需要提交 `src/`、`vendor/`、`scripts/`、`tests/`、`docs/`、`materials/`、`wip/`、根目录的全部 Markdown 文档、`index.html`、`package.json`、`.gitignore` 和 `.gitattributes`。缓存、旧 HTML 备份或本机账户配置不属于提交内容。

后续 AI 需要能够访问该仓库；私有仓库需要给对应连接授权。GitHub Pages 只是可选的网页预览方式，接手代码不依赖 Pages。原始资料已经包含在仓库文件夹中，详见 [资料索引](materials/README.md)。

主笔记约 37.6 MiB，超过 GitHub 网页上传的单文件 25 MiB 限制，请通过 Git 命令行或 GitHub Desktop 提交整个文件夹。六份 PDF 均小于普通 Git 的单文件 100 MiB 限制，不需要仅为此次提交引入 Git LFS。限制依据见 [GitHub 官方说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。

可直接把下面这段发给接手 AI：

> 请按 README.md → AGENTS.md → HANDOFF.md → materials/README.md → docs/VALIDATION.md 的顺序阅读，先运行构建一致性检查和现有测试，再根据我本轮指定的任务开展工作。需要继续开发网站时，优先处理 HANDOFF.md 中的 P0 项，并结合 materials/pdf/ 核对知识内容。保留中央交互和现有教学风格，知识正确性优先。不要把 wip 草稿视为已完成模块，不要未经必要性分析重写技术栈。每次交付说明改了什么、验证了什么、还有什么没有验证。

## 资料与许可

学习资料映射见 [REFERENCES.md](docs/REFERENCES.md)。所有实验数据均为合成数据，机器人场景是注明假设的教学推演，不能直接当成经过验证的装配控制方案。

第三方数学渲染组件保留原许可，见 [THIRD_PARTY.md](THIRD_PARTY.md)。项目原创代码和教学内容的开源许可证尚未由所有者选定；第三方 MIT 许可不代表整个项目已经采用 MIT 许可。
