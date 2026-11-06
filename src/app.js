
'use strict';
// All numerical models and graphics below are original, local computations.
const $=id=>document.getElementById(id), PI=Math.PI, clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const fmt=(x,n=3)=>Math.abs(x)<.5*10**(-n)?(0).toFixed(n):Number(x).toFixed(n);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function rng(seed){let x=seed>>>0;return()=>{x+=0x6D2B79F5;let t=x;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296}}
function normal(r){return Math.sqrt(-2*Math.log(Math.max(1e-12,r())))*Math.cos(2*PI*r())}
function pdf(x,m,v){return Math.exp(-.5*(x-m)**2/v)/Math.sqrt(2*PI*v)}
function gaussSamples(p,seed){const r=rng(seed);return Array.from({length:p.n},()=>{const a=normal(r),b=normal(r);return[p.mx+p.sx*a,p.my+p.sy*(p.rho*a+Math.sqrt(1-p.rho*p.rho)*b)]})}
function eigen2(a,b,c){const d=Math.hypot(a-c,2*b);return{l1:(a+c+d)/2,l2:(a+c-d)/2,angle:.5*Math.atan2(2*b,a-c)}}
function bayesHistory(p,seed){const r=rng(seed+91);let m=p.m0,v=p.s0*p.s0;const rows=[{n:0,y:null,m,v,k:null,prevM:m,prevV:v}];for(let n=1;n<=12;n++){const y=1.2+p.sn*normal(r),prevM=m,prevV=v,k=v/(v+p.sn*p.sn);m+=k*(y-m);v=(1-k)*v;rows.push({n,y,m,v,k,prevM,prevV})}return rows}
function basis(x,d){const z=2*x-1;return Array.from({length:d+1},(_,j)=>z**j)}
// Modified Gram-Schmidt QR with reorthogonalization on an augmented ridge system.
// The intercept is not penalized; no matrix inverse is formed.
function fit(data,d,lambda){let A=data.map(p=>basis(p.x,d)),b=data.map(p=>p.y);if(lambda>0)for(let j=1;j<=d;j++){let row=Array(d+1).fill(0);row[j]=Math.sqrt(lambda);A.push(row);b.push(0)}const n=A.length,m=d+1,Q=[],R=Array.from({length:m},()=>Array(m).fill(0));for(let j=0;j<m;j++){let v=A.map(row=>row[j]);for(let pass=0;pass<2;pass++)for(let i=0;i<j;i++){const r=v.reduce((s,x,k)=>s+x*Q[i][k],0);R[i][j]+=r;v=v.map((x,k)=>x-r*Q[i][k])}const norm=Math.sqrt(v.reduce((s,x)=>s+x*x,0));if(norm<1e-13)throw Error('设计矩阵接近秩亏，请增加样本量或正则化。');R[j][j]=norm;Q[j]=v.map(x=>x/norm)}let w=Q.map(q=>q.reduce((s,x,k)=>s+x*b[k],0));for(let j=m-1;j>=0;j--){for(let k=j+1;k<m;k++)w[j]-=R[j][k]*w[k];w[j]/=R[j][j]}return w}
function predict(w,x){const z=2*x-1;let y=0;for(let i=w.length-1;i>=0;i--)y=y*z+w[i];return y}
function regressionData(p,seed){let r=rng(seed+777);const train=Array.from({length:p.n},(_,i)=>{let x=(i+.1+.8*r())/p.n;return{x,y:Math.sin(2*PI*x)+p.noise*normal(r)}});r=rng(seed+9021);const valid=Array.from({length:100},()=>{let x=r();return{x,y:Math.sin(2*PI*x)+p.noise*normal(r)}});return{train,valid}}
const mse=(data,w)=>data.reduce((s,p)=>s+(predict(w,p.x)-p.y)**2,0)/data.length;

function question(prompt,options,correct,hint,verify,setup){return{prompt,options:options.map(([label,feedback],i)=>({value:'ABCD'[i],label,feedback})),correct,hint,verify,setup}}
const quizBank={
gaussian:[
question('把每个散点看作一次孔中心定位误差测量。图中的一个点代表什么？',[
 ['一个位置的概率密度高度','散点图的两个坐标都是位置误差；密度高低体现在点的聚集程度中。'],
 ['同一次测量的 x、y 两轴误差','每个样本是一个二维向量，两个坐标共同记录一次测量的两轴误差。'],
 ['所有测量的平均位置','所有样本的平均位置只有一个，不能把每个样本都当作均值。'],
 ['一次装配的成功概率','这些点只表示位置误差；没有给定装配成功条件，不能直接得到成功概率。']
],1,'先看横纵坐标的名称和单位，再考虑一次测量会给出几个数。','展开更多参数，把样本数从 30 增加到 300，观察点云结构是否更清楚。',{mx:0,my:0,sx:1.3,sy:.75,rho:.65,n:30}),
question('固定标准差和相关系数，只将 μx 从 0 改为 1 mm。总体分布会怎样变化？',[
 ['横向变宽，中心保持不变','横向尺度由 σx 控制，改变 μx 不会改变横向标准差。'],
 ['发生旋转，中心保持不变','分布主轴由协方差决定；这里协方差没有改变。'],
 ['向右平移 1 mm，形状保持不变','均值决定位置。μx 增加 1 mm，会让分布整体沿 x 方向平移 1 mm。'],
 ['变得更集中，中心保持不变','集中程度由协方差决定，移动均值不会让不确定性减小。']
],2,'均值与标准差分别控制分布的哪一类性质？','点击“设置实验条件”，在更多参数中将 μx 从 0 调到 1；保持 σx、σy 和 ρ 不变。',{mx:0,my:0,sx:1.3,sy:.75,rho:.65,n:180}),
question('固定均值、σx 和 σy，把 ρ 从 +0.8 改为 −0.8。概率椭圆会怎样变化？',[
 ['倾斜方向改变，两轴边缘方差不变','协方差 ρσxσy 改变符号，椭圆倾斜方向随之改变；σx²、σy² 没有变化。'],
 ['中心位置改变，两轴边缘方差不变','均值没有改变，所以椭圆中心保持不变。'],
 ['横向方差增大，纵向方差减小','两个边缘方差分别是 σx² 和 σy²，与 ρ 的正负无关。'],
 ['形状变成圆形，中心位置不变','圆形需要协方差为零且两个轴的方差相等；将 ρ 变为负值不满足这些条件。']
],0,'比较协方差矩阵中的对角项与非对角项，找出哪个发生了变化。','把 ρ 从 +0.8 调到 −0.8，再展开计算记录核对矩阵。',{mx:0,my:0,sx:1.3,sy:.75,rho:.8,n:180}),
question('若协方差矩阵两个主轴对应的特征值为 4 mm² 和 1 mm²，两方向的标准差之比是多少？',[
 ['1∶1','两个特征值不同，对应方向的分散程度也不同。'],
 ['4∶1','4∶1 是方差之比；标准差需要对方差开平方。'],
 ['16∶1','特征值已经表示方差，无需再将它平方。'],
 ['2∶1','两个标准差分别为 √4 = 2 mm 和 √1 = 1 mm，因此比值为 2∶1。']
],3,'先检查单位：特征值的单位是 mm²，标准差的单位是什么？','设置 σx = 2、σy = 1、ρ = 0，观察主轴长度并核对图下方的主方向标准差：应为 2 mm 和 1 mm，平方后即特征值 4 mm² 和 1 mm²。',{mx:0,my:0,sx:2,sy:1,rho:0,n:180}),
question('这里使用已知总体均值和协方差绘制的“95% 概率椭圆”，应怎样理解？',[
 ['每批 100 个样本都恰好有 95 个在内','95% 是总体概率，有限样本的落入数量会随机波动。'],
 ['独立抽取一个新样本，落入其中的概率为 95%','该区域包含总体分布的 95% 概率质量；这不是对某一批样本比例的精确保证。'],
 ['总体均值有 95% 概率落在这个椭圆内','这里的总体均值和协方差是已指定的参数，椭圆描述单个新样本的分布范围，不是均值的估计区间。'],
 ['位于椭圆内的初始偏差都能成功装配','装配成功还取决于几何、接触和控制条件，概率区域不能代替装配成功边界。']
],1,'区分“随机抽到的样本”与“估计出的均值”；这个实验把哪一个当作随机变量？','点击几次“换一组样本”，展开计算记录，比较椭圆内样本比例。',{mx:0,my:0,sx:1.3,sy:.75,rho:.65,n:180})
],
bayes:[
question('先验描述对一个固定未知孔位偏差 θ 的认识。增大先验标准差，表示什么？',[
 ['真实孔位的物理波动变大','本例假设 θ 固定，变化的是对它的认识，不是孔位本身在运动。'],
 ['测量传感器的噪声变大','观测噪声由 σ 单独表示，不由先验标准差控制。'],
 ['对初始偏差判断的不确定性更大','先验标准差描述对 θ 的不确定性；变大意味着先验分布更宽、初始判断更弱。'],
 ['初始估计一定更接近真实值','先验标准差不会直接改变先验均值，也不能保证估计误差减小。']
],2,'θ 的真实值与我们对 θ 的认识，是两个不同的层面。','保持先验均值不变，将先验标准差从 0.2 调到 2 mm，观察蓝色分布。',{m0:-.8,s0:.2,sn:.7,n:0}),
question('先验标准差与观测噪声标准差都是 1 mm。第一次更新中，新观测的权重 K 是多少？',[
 ['0.25','K 使用方差之比：1 / (1 + 1)，这里没有额外的平方因子。'],
 ['0.50','先验方差与噪声方差都为 1 mm²，因此 K = 1 / (1 + 1) = 0.5。'],
 ['0.75','两个信息来源的精度相同，首次更新不会给新观测 75% 的权重。'],
 ['1.00','噪声方差不为零，不能把新观测当成完全精确的真值。']
],1,'K = v₀ / (v₀ + σ²)。注意题目给出的是标准差。','点击“设置实验条件”，展开计算记录，检查第 1 次更新的 K。',{m0:0,s0:1,sn:1,n:1}),
question('先验标准差为 1 mm，每次独立观测的噪声标准差也为 1 mm。加入两条观测后，后验方差是多少？',[
 ['1 mm²','独立观测带来了信息，后验方差不会保持为先验方差。'],
 ['1/2 mm²','这是只加入一条观测时的后验方差；题目包含两条。'],
 ['2/3 mm²','总精度 3 mm⁻² 求得后应取倒数，而不是用 1 减去 1/3；后验方差是总精度的倒数。'],
 ['1/3 mm²','后验精度为 1 + 1 + 1 = 3 mm⁻²，所以后验方差为 1/3 mm²。']
],3,'先把每个信息来源的方差转换为精度，然后相加。','展开更新记录：第 2 次的标准差约为 0.577 mm，它的平方约为 1/3 mm²。',{m0:0,s0:1,sn:1,n:2}),
question('保持先验和观测数量不变，并正确使用本模型。减小已知观测噪声 σ，对后验标准差有什么影响？',[
 ['后验标准差减小','观测精度 n/σ² 增大，因此后验方差及其平方根都会减小。'],
 ['后验标准差增大','更精确的独立观测增加信息；在本模型中不会增大参数不确定性。'],
 ['后验标准差不变','后验方差同时依赖先验方差、观测数量和观测噪声。'],
 ['后验标准差立刻等于零','有限条带非零噪声的观测只能降低不确定性，不能把它完全消除。']
],0,'比较 1/vₙ = 1/v₀ + n/σ² 中各项的变化。','保持观测数为 5，把 σ 从 1 调到 0.5 mm，比较绿色曲线宽度。',{m0:-.8,s0:1.2,sn:1,n:5}),
question('如果真实测量有未建模的系统性偏置，后验分布已经很窄，应该如何判断？',[
 ['后验很窄，估计就必然准确','后验宽度反映所假定模型内的不确定性，不能排除模型遗漏的系统性误差。'],
 ['继续重复测量，一定能消除偏置','重复测量可以平均独立零均值噪声，却不一定消除每次共同存在的偏置。'],
 ['估计可能很自信，但仍偏离真实值','忽略系统性偏置会使模型对错误的位置越来越自信，需要检查或扩展观测模型。'],
 ['更换一个先验，就能保证模型正确','先验不能自动修复错误的观测假设；需要识别偏置来源或增加相应参数。']
],2,'“模型内的不确定性减小”与“模型假设正确”是否是同一件事？','本实验不含系统偏置，不能用它验证带偏置的情形。可比较强、弱先验的收缩过程，再思考真实测量应增加哪些校验。',{m0:-.8,s0:1.2,sn:.7,n:12})
],
regression:[
question('想判断模型对新数据的预测表现，训练数据和验证数据应该怎样使用？',[
 ['把训练误差直接当成泛化误差','模型已经利用训练点拟合参数，训练误差通常无法客观代表新数据表现。'],
 ['让同一批样本同时承担两个角色','重复使用同一批样本不能独立检验模型对新观测的表现。'],
 ['把验证样本加入拟合，再报告其误差','验证数据一旦参与拟合，它就不再是对这次训练的独立验证。'],
 ['用训练集拟合，再在独立验证集上比较','独立验证能检查新数据表现；若反复利用它调参，最终评估还要另留测试集。']
],3,'模型拟合时已经“见过”的数据，能否独立检验它对新样本的预测？','观察蓝色训练点和橙色验证点；真实装配数据还应按轨迹或工况划分。',{degree:0,n:12,noise:.25,loglambda:-8}),
question('把多项式阶数设为 M = 1。这个模型能画出的拟合曲线属于哪一类？',[
 ['直线，只能调整斜率和截距','M = 1 时 ŷ = w₀ + w₁(2x − 1)，展开后仍然是关于 x 的直线。'],
 ['抛物线，可以出现一个弯曲顶点','抛物线需要二次项，一次模型没有 x² 项。'],
 ['正弦曲线，可以自动学习周期','训练数据来自正弦函数，不代表所选的线性多项式模型能表达正弦形状。'],
 ['任意曲线，可以穿过每个训练点','一次模型只有两个参数，通常无法同时穿过多个带噪声的训练点。']
],0,'写出 j 只取 0 和 1 时的多项式，再观察其中有哪些幂次。','点击“设置实验条件”，观察直线与正弦虚线之间的系统性差异。',{degree:1,n:12,noise:.25,loglambda:-8}),
question('固定同一训练集，令 λ = 0，并求得各阶模型的最小二乘最优解。把阶数从 3 增到 9，哪项成立？',[
 ['训练误差和验证误差都必然减小','高阶模型可以包含低阶模型，但对独立验证数据没有误差单调下降的保证。'],
 ['训练误差可能增大，验证误差必然减小','在题设的最优求解和嵌套模型条件下，训练误差不应增大；验证误差也没有必降保证。'],
 ['训练误差不会增大，验证误差不保证减小','高阶模型可以把新增系数设为零来复现低阶解，因此最优训练误差不增；泛化表现仍需验证。'],
 ['训练误差必然归零，验证误差保持不变','参数更多不保证能插值全部样本，也不保证对验证数据的预测保持不变。']
],2,'高阶多项式能否通过把新增系数设为零，复现低阶多项式？','点击“设置实验条件”，展开模型比较记录，比较 M = 3 和 M = 9 两行。',{degree:3,n:12,noise:.25,loglambda:-8}),
question('如果某模型训练误差很低，但独立验证误差明显更高，这更支持哪一种判断？',[
 ['模型已经充分学到了可泛化规律','若已很好地泛化到同分布新数据，通常不应出现如此明显的训练与验证差距。'],
 ['模型可能拟合了训练数据中的噪声','这是过拟合的常见信号；还需要检查数据划分、分布差异和多次实验结果。'],
 ['只要继续提高阶数，验证误差就会下降','提高容量可能进一步贴合训练噪声，不能保证验证表现改善。'],
 ['可以直接删除验证集，再判断模型好坏','删除验证集会失去检查泛化的依据，无法解决已观察到的误差差距。']
],1,'比较的是模型已经见过的数据与没有见过的数据。','设置 M = 9、N = 12、λ = 0；再换几组样本，观察误差差距是否稳定。',{degree:9,n:12,noise:.25,loglambda:-8}),
question('保持数据、阶数和特征缩放不变。本实验增大 λ，直接加强的是哪一种约束？',[
 ['直接减少多项式的最高阶数','增大 λ 不改变 M；它影响已有系数的取值。'],
 ['直接增加验证样本的数量','正则化系数不会生成新数据，样本量是另一个独立设置。'],
 ['直接惩罚截距，其他系数不受影响','本实验特意排除了截距 w₀，惩罚的是 j ≥ 1 的系数。'],
 ['更强地惩罚非截距系数的平方和','目标函数增加 (λ/2)Σⱼ≥₁wⱼ²。λ 越大，参数幅度的代价越大，但验证误差未必一直下降。']
],3,'查看公式中的正则化求和从 j = 0 还是 j = 1 开始。','从 λ = 0 缓慢增大，比较曲线、参数范数和验证误差；留意约束过强时的表现。',{degree:9,n:12,noise:.25,loglambda:-8})
]
};
Object.entries(quizBank).forEach(([module,items])=>items.forEach((q,i)=>q.id=module+'-'+i));

const T=String.raw;
const defaults={gaussian:{mx:0,my:0,sx:1.3,sy:.75,rho:.65,n:180},bayes:{m0:-.8,s0:1.2,sn:.7,n:0},regression:{degree:0,n:12,noise:.25,loglambda:-8}};
const topics={gaussian:{name:'高斯分布与协方差',source:'PDF 第 15、65–68 页',steps:['观察二维样本','定位分布中心','理解协方差','找到主要变化方向','解释概率区域']},bayes:{name:'贝叶斯逐次更新',source:'PDF 第 10、91–92 页',steps:['表达先验认识','融合一次观测','继续更新后验','理解不确定性收缩','检查模型的局限']},regression:{name:'回归与正则化',source:'PDF 第 8–9 页；第 139 页起',steps:['区分训练与验证','理解模型表达能力','增加多项式阶数','识别过拟合','理解正则化']}};
const lessons={
gaussian:[
 {title:'一个点，一次测量',p:[T`图中的每个点，表示一次测量的两轴定位误差 $(x,y)$。点云让我们看到：误差集中在哪里，以及在哪个方向上更分散。`],example:{title:'例子：重复测量同一个孔',p:[T`假设一次测量得到 $(0.5,-0.2)\,\mathrm{mm}$，它表示横向误差为 $0.5\,\mathrm{mm}$、纵向误差为 $-0.2\,\mathrm{mm}$。重复测量，便得到一片点云。`]},try:'改变样本数量，或者换一组样本。比较哪些总体特征保持相似，哪些细节发生变化。',deeper:'本实验从指定的二维高斯分布中生成样本。真实测量是否近似高斯，需要依据实际数据检查。'},
 {title:'中心偏了，还是误差更散？',p:[T`均值 $\boldsymbol{\mu}$ 决定分布中心。只改变均值，会让点云整体平移；它的宽窄和倾斜方向保持不变。`],example:{title:'例子：消除固定定位偏差',p:[T`如果定位结果整体向右偏了 $1\,\mathrm{mm}$，可以通过校准修正这个中心偏移。但每次测量的随机波动不会因此自动消失。`]},eq:[T`\boldsymbol{\mu}=\begin{pmatrix}\mu_x\\\mu_y\end{pmatrix}`],terms:[T`总体均值是生成分布的参数；样本均值 $\bar{\mathbf{x}}$ 由有限个观测计算，两者不必完全相等。`],try:T`将 $\mu_x$ 从 $0$ 调到 $1\,\mathrm{mm}$，保持其他参数不变，观察整个点云怎样移动。`,deeper:'均值偏差与随机分散程度需要分别评估。只报告均值接近零，不能说明每次测量都很准确。'},
 {title:'为什么两个标准差还不够？',p:[T`$\sigma_x$ 和 $\sigma_y$ 分别告诉我们两个轴的误差有多分散，却没有告诉我们：横向误差增大时，纵向误差通常怎样变化。`,T`协方差描述这种共同变化。两个分量偏离各自均值时，经常同号，协方差倾向于为正；经常异号，则倾向于为负。点云因此呈现不同的倾斜方向。`,T`相关系数 $\rho$ 将协方差除以两个标准差，消除了单位影响。改变 $\rho$ 的符号，会改变倾斜方向，而两个轴各自的方差可以保持不变。`],example:{title:'例子：沿斜方向更难定位',p:[T`假设某个视觉定位方向更模糊，误差可能沿斜方向拉长。投影到水平、竖直两轴后，两轴误差就可能一起变化。`,T`例如 $\sigma_x=1\,\mathrm{mm}$、$\sigma_y=0.5\,\mathrm{mm}$、$\rho=0.8$，协方差为 $0.4\,\mathrm{mm}^2$。若把 $\rho$ 改成 $-0.8$，协方差变成 $-0.4\,\mathrm{mm}^2$，两个边缘方差仍相同。`]},eq:[T`\boldsymbol{\Sigma}=\begin{pmatrix}\sigma_x^2&\rho\sigma_x\sigma_y\\\rho\sigma_x\sigma_y&\sigma_y^2\end{pmatrix}`],terms:[T`对角项：各轴方差。非对角项：两轴协方差。$\rho$ 没有单位；矩阵元素的单位为 $\mathrm{mm}^2$。`],try:T`固定两个标准差，把 $\rho$ 从 $+0.8$ 调到 $-0.8$。观察椭圆如何转向，再比较讲解中的当前协方差矩阵。`,deeper:T`对于这里的联合高斯模型，$\rho=0$ 还意味着两个分量独立。对一般分布，不相关并不保证独立。`},
 {title:'从坐标轴，转向误差自己的方向',p:[T`横轴和纵轴是我们选定的观察方向。点云真正最分散的方向，未必与这两个轴重合。`,T`协方差的特征向量给出点云的主轴方向，特征值给出这些方向上的方差。特征值的平方根才是标准差，也决定了相同概率椭圆的半轴比例。`],example:{title:'例子：一个方向比另一个更不确定',p:[T`若两个主方向的特征值为 $4\,\mathrm{mm}^2$ 和 $1\,\mathrm{mm}^2$，标准差分别为 $2\,\mathrm{mm}$ 和 $1\,\mathrm{mm}$。椭圆半轴之比是 $2:1$，不是 $4:1$。`,T`在装配定位中，这可以帮助识别需要优先改善的测量方向。但它本身并没有规定机器人应该向哪个方向施力。`]},eq:[T`\boldsymbol{\Sigma}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^{\mathsf T}`,T`\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\lambda_2),\qquad \sigma_i^{\mathrm{principal}}=\sqrt{\lambda_i}`],terms:[T`$\mathbf{U}$ 的列是单位特征向量；$\lambda_i$ 是对应方向上的方差。图中的两条彩色线段标出这两个方向，各自的半长等于该方向的一个标准差。`],try:T`设置 $\sigma_x=2$、$\sigma_y=1$、$\rho=0$，先看轴对齐的情形，再增大 $\rho$ 观察主轴旋转。`,deeper:T`若两个特征值相等，点云在各方向上同样分散，主轴方向并不唯一。此时无需为一个特定角度赋予物理含义。`},
 {title:'95% 椭圆，到底覆盖什么？',p:[T`这里的实线椭圆覆盖指定高斯分布的 $95\%$ 概率质量。独立抽取一个新误差样本，它落入椭圆内的概率是 $95\%$。`,T`这并不要求每批 $100$ 个点恰好有 $95$ 个在内，也不是在说均值有 $95\%$ 的概率落在椭圆中。总体均值和协方差在这个实验里已经给定。`],example:{title:'例子：误差范围不等于装配成功范围',p:[T`即使孔位误差落在这个椭圆内，轴也不一定能够插入。装配成功还取决于间隙、姿态误差、接触状态和控制策略。概率区域与任务允许的误差范围需要分别建立。`]},eq:[T`d^2=(\mathbf{x}-\boldsymbol{\mu})^{\mathsf T}\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})`,T`P(d^2\leq5.991)\approx0.95`],terms:[T`$d$ 是马氏距离。二维高斯使用自由度为 $2$ 的卡方分位数，不能直接套用一维正态分布的 $\pm1.96\sigma$。`],try:'换几组样本，比较椭圆内的实际样本比例。增大样本量后，观察这个比例的波动。',deeper:'如果均值和协方差也是用少量数据估计的，还需要考虑参数估计的不确定性。本实验暂不加入这一层。'}
],
bayes:[
 {title:'固定的孔位，为什么还要用分布？',p:[T`要估计的 $\theta$ 是一个固定但未知的孔位偏差。我们用分布描述对它的认识，而不是假设孔位本身在随机运动。`,T`先验均值 $m_0$ 是初始判断；先验方差 $v_0$ 表示这个判断有多不确定。分布越宽，就越愿意接受与初始判断不同的新证据。`],example:{title:'例子：先有粗定位，再做精测',p:[T`假设粗定位给出的判断是 $-0.8\,\mathrm{mm}$，但误差范围较大。可用 $m_0=-0.8\,\mathrm{mm}$、$\sqrt{v_0}=1.2\,\mathrm{mm}$ 表达这份初始认识。随后再用独立测量修正它。`]},eq:[T`\theta\sim\mathcal N(m_0,v_0)`],terms:[T`先验标准差是 $\sqrt{v_0}$；观测噪声标准差是 $\sigma$。它们分别描述参数认识与测量过程，不能混为一谈。`],try:'保持先验均值不变，增大先验标准差，观察分布变宽。',deeper:'先验可以来自标定、历史数据或粗定位。设置得很窄意味着强烈相信它，需要有相应依据。'},
 {title:'两个有噪声的判断，如何融合？',p:[T`新观测 $y_1$ 也有噪声，所以不能直接当作真值。更新时，先比较已有判断和新观测各自的不确定性，再决定向新观测靠近多少。`,T`权重 $K_1$ 越大，修正幅度越大。已有判断很不确定、观测很可靠时，新观测会获得更大的权重。`],example:{title:'具体算一次：相同精度，各占一半',p:[T`假设先验均值为 $0\,\mathrm{mm}$，一次观测为 $2\,\mathrm{mm}$，两者标准差都为 $1\,\mathrm{mm}$。此时 $K_1=0.5$，更新后的均值为 $1\,\mathrm{mm}$。`,T`更新后的方差是 $0.5\,\mathrm{mm}^2$。这是一个独立的演算例子；图中的观测由随机样本生成，数值可以不同。`]},eq:[T`K_1=\frac{v_0}{v_0+\sigma^2}`,T`m_1=m_0+K_1(y_1-m_0)`,T`v_1=(1-K_1)v_0`],terms:[T`$y_1-m_0$ 是观测与原判断的差；$K_1$ 将这个差转换成实际修正量。`],try:'把先验标准差和噪声标准差都设为 1，加入一次观测，在“更新记录”中检查观测权重。',deeper:T`概率上，这一步是在用似然 $p(y_1\mid\theta)$ 修正先验 $p(\theta)$，再归一化得到后验。图中的单次似然按参数轴归一化，仅用于比较形状。`},
 {title:'下一条观测来了，需要从头计算吗？',p:[T`在这个高斯模型中，上一步后验仍然是高斯分布。它的均值和方差已经概括了此前观测提供的信息，可以直接作为下一步的先验。`,T`从“精度”角度看会更直观：精度是方差的倒数。独立信息越多，总精度越大，方差越小。`],example:{title:'具体算一次：两条独立观测',p:[T`若先验方差为 $1\,\mathrm{mm}^2$，每条观测的噪声方差也是 $1\,\mathrm{mm}^2$，两条观测后的总精度为 $1+1+1=3\,\mathrm{mm}^{-2}$。`,T`因此后验方差为 $1/3\,\mathrm{mm}^2$，标准差约为 $0.577\,\mathrm{mm}$。传感器单次观测的噪声并没有改变；更精确的是对固定偏差的估计。`]},eq:[T`\frac{1}{v_n}=\frac{1}{v_{n-1}}+\frac{1}{\sigma^2}`,T`v_n=\left(\frac{1}{v_0}+\frac{n}{\sigma^2}\right)^{-1}`],try:'保持两个标准差都为 1，依次加入两条观测，对照后验标准差的变化。',deeper:'这些精度相加的公式依赖条件独立的观测。把高度相关的重复读数当成独立信息，会夸大获得的信息量。'},
 {title:'曲线变窄，究竟是哪种不确定性在减小？',p:[T`绿色曲线描述我们对固定偏差 $\theta$ 的不确定性。在本模型中，每加入一条独立观测，它都必然变窄：后验方差 $v_n=(v_0^{-1}+n\sigma^{-2})^{-1}$ 只取决于先验方差、观测数量和噪声方差，与观测到的具体数值无关。直观地说，独立零均值噪声的影响可以在重复测量中相互抵消。`,T`观测本身仍有噪声。这里减少的是参数估计的不确定性，而不是让传感器的每次读数都变得更精确。后验均值也可能在某一步暂时离真值更远。`],example:{title:'例子：多次测量一个固定孔位',p:[T`若先验和观测噪声的标准差都为 $1\,\mathrm{mm}$，加入 $5$ 条独立观测后，后验标准差为 $1/\sqrt{6}\approx0.408\,\mathrm{mm}$。`,T`保持观测数量不变，降低噪声标准差也能使后验变窄。这对应于换用更精确的测量方式。`]},eq:[T`\sqrt{v_n}=\left(v_0^{-1}+n\sigma^{-2}\right)^{-1/2}`],try:'固定观测数为 5，把噪声标准差从 1 调到 0.5，比较绿色曲线的宽度。',deeper:T`图中的区间是当前高斯后验的 $95\%$ 可信区间。它的解释以观测模型和先验设定为前提，不能单凭区间变窄就判断实际模型正确。`},
 {title:'很有把握，也可能判断错',p:[T`后验会在我们假定的模型内收缩。如果真实测量存在未建模的系统偏置，越来越多数据也可能让模型对错误的结果越来越自信。`,T`因此，实际研究不仅要看不确定性有多小，还要检查测量是否有偏、观测是否独立，以及真实过程是否符合模型。`],example:{title:'例子：每次读数都多了 0.4 mm',p:[T`假设真实偏差为 $1.2\,\mathrm{mm}$，传感器每次都额外报告 $0.4\,\mathrm{mm}$。若只建模零均值随机噪声，大量观测的平均值会趋近 $1.6\,\mathrm{mm}$，后验均值也随之趋近 $1.6\,\mathrm{mm}$，而不是真实的 $1.2\,\mathrm{mm}$。`,T`反复测量能够抑制随机波动，却不能自动消除这个共同偏置。需要标定、增加偏置参数，或引入独立参考测量。`]},eq:[T`y_n=\theta+b+\varepsilon_n`],terms:[T`$b$ 是系统性偏置。本页图形采用 $b=0$ 的教学模型，上面的有偏情形是对模型局限的说明。`],try:'比较强先验和弱先验的更新过程，再思考真实实验需要哪些独立校验。',deeper:'窄区间只表示模型内的确定程度。模型失配、数据分布变化和系统误差需要另外验证。'}
],
regression:[
 {title:'学过的题，与没见过的题',p:[T`蓝色训练点用于求模型参数。橙色验证点独立生成，用来检查模型在新数据上的预测表现。两者的用途不同。`,T`本实验的真实规律是正弦函数加随机噪声。虚线显示无噪声规律；真实研究中通常无法直接看到这条“答案曲线”。`],example:{title:'例子：一次装配轨迹不等于许多独立实验',p:['相邻时刻的力和位姿往往很相似。如果把同一条轨迹随机拆到训练和验证两边，验证成绩可能过于乐观。研究新工况适应性时，更合适的方式通常是按完整轨迹或工况划分。']},eq:[T`t_i=\sin(2\pi x_i)+\varepsilon_i`],try:'换一组样本，比较蓝点和橙点。注意它们来自同一规律，但不是同一批观测。',deeper:'验证集可用于选择模型和参数。反复调参之后，最终性能还应在未参与选择的测试数据上报告。'},
 {title:'模型先决定了“能画什么”',p:[T`一次多项式只能画直线。即使优化完全正确，也无法用一条直线表达正弦函数的完整起伏，这就是模型表达能力不足的例子。`],example:{title:'例子：用直线描述弯曲关系',p:['如果局部力—位移关系近似线性，直线模型可能已经足够。若跨越接触状态变化，关系出现明显弯曲，仅靠更认真地拟合同一条直线，通常无法解决表达能力的问题。']},eq:[T`\hat y(x)=w_0+w_1z,\qquad z=2x-1`],terms:[T`$w_0$ 为截距，$w_1$ 决定斜率。这里只是通用回归演示，不是接触力学仿真。`],try:'设置阶数为 1，观察拟合直线无法同时跟随波峰和波谷的现象。',deeper:'欠拟合也可能来自遗漏关键输入，而不仅仅是模型阶数低。应先判断输入是否包含决定输出所需的信息。'},
 {title:'表达能力增强，为什么还可能预测更差？',p:[T`提高阶数，会增加多项式可以表达的形状。高阶模型只需把新增系数设为零，就能退回原来的低阶模型。`,T`因此，在同一训练集上、没有正则化且求得最小二乘最优解时，增加阶数不会让最优训练误差增大。但训练点以外的曲线可能变化很大，验证误差没有同样的保证。`],example:{title:'例子：连接点，更要看点之间',p:[T`比较 $M=3$ 与 $M=9$：高阶曲线可以更贴近有限个训练点，但它也可能在点之间摆动。降低已知点上的误差，并没有直接约束所有未知位置的误差。`]},eq:[T`\hat y(x)=\sum_{j=0}^{M}w_jz^j,\qquad z=2x-1`],terms:[T`模型对输入 $x$ 可以是非线性的，但对待估参数 $\mathbf w$ 仍然是线性的。`],try:'令正则化为零，在“模型比较”中比较 3 阶和 9 阶的训练与验证误差。',deeper:'这里对训练误差的单调性判断依赖最优求解、同一数据集和嵌套模型。不能直接套用于任意训练过程。'},
 {title:'把随机噪声，也学成了规律',p:[T`有限训练数据同时包含真实规律和噪声。模型过于灵活时，可能为解释某几个偶然偏高或偏低的点而大幅弯曲。`,T`这样可以得到很低的训练误差，但新样本中的噪声不会重复相同形状，预测表现便可能变差。独立验证集帮助我们看见这个差距。`],example:{title:'例子：12 个训练点，10 个系数',p:[T`$M=9$ 的多项式有 $10$ 个系数。在只有 $12$ 个带噪训练点时，它有较大的自由度去追随个别样本。`,T`这不是说“9 阶一定不好”。数据量、噪声、采样位置和正则化都会影响结果，应比较多组样本和不同条件。`]},eq:[T`\operatorname{MSE}=\frac1N\sum_{i=1}^{N}(\hat y_i-t_i)^2`],try:'设置 9 阶、12 个样本、正则化为零；换几组样本，比较两种误差及曲线摆动。',deeper:'训练与验证差距还可能受分布差异、异常样本或划分方式影响。单次结果是线索，需要结合实验条件判断。'},
 {title:'为什么给参数加一个代价？',p:[T`最小二乘只关心怎样贴近训练点。正则化再加入一个要求：较大的参数幅度也要付出代价。模型必须在拟合数据与控制参数幅度之间折中。`,T`在这里的多项式基下，约束系数通常能抑制为追随少数噪声点而出现的剧烈摆动。但约束过强，也会压掉真实变化，造成欠拟合。`],example:{title:'例子：不必解释每一个小起伏',p:[T`先用 9 阶模型拟合 12 个带噪样本，再逐渐增大 $\lambda$。曲线可能更稳定；在每个 $\lambda$ 都求得最优解时，训练误差不会下降、非截距系数的范数不会增大，但验证误差可能先下降、再上升。`,T`本实验不惩罚截距 $w_0$，保留整体上下平移的自由；惩罚从 $w_1$ 开始。`]},eq:[T`E_\lambda(\mathbf w)=\frac12\sum_i(\hat y_i-t_i)^2+\frac\lambda2\sum_{j=1}^{M}w_j^2`],terms:[T`$\lambda$ 控制惩罚强度。输入已变换为 $z=2x-1$，系数的大小与这个特征尺度有关。`],try:'逐渐增大正则化，观察曲线和验证误差。检查是否存在约束过强的情形。',deeper:'更换特征基、缩放输入或使用平均损失，都会改变同一数值正则化系数的实际作用。比较方法时需要对齐这些约定。'}
]};
const derivations={
gaussian:[['定义二维误差',T`\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)`,'均值描述中心，协方差描述分散程度与共同变化。'],['写出协方差',T`\boldsymbol\Sigma=\begin{pmatrix}\sigma_x^2&\rho\sigma_x\sigma_y\\\rho\sigma_x\sigma_y&\sigma_y^2\end{pmatrix}`,'两个标准差为正，相关系数的绝对值小于 1，使本实验中的协方差正定。'],['用主轴理解形状',T`\boldsymbol\Sigma=\mathbf U\boldsymbol\Lambda\mathbf U^{\mathsf T}`,'特征向量给出方向；特征值的平方根给出主方向的标准差。'],['定义概率区域',T`(\mathbf x-\boldsymbol\mu)^{\mathsf T}\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\leq 5.991`,'二维高斯在这个区域内的概率约为 95%。']],
bayes:[['明确观测模型',T`\theta\sim\mathcal N(m_0,v_0),\quad y_n\mid\theta\sim\mathcal N(\theta,\sigma^2)`,'偏差固定未知；噪声独立、零均值，方差已知。'],['用新证据更新',T`p(\theta\mid y_{1:n})\propto p(y_n\mid\theta)\,p(\theta\mid y_{1:n-1})`,'上一步后验乘以本次似然，再归一化。'],['先算信息权重',T`K_n=\frac{v_{n-1}}{v_{n-1}+\sigma^2}`,'先验越不确定、观测越精确，新观测的权重越大。'],['更新均值与方差',T`\begin{aligned}m_n&=m_{n-1}+K_n(y_n-m_{n-1})\\v_n&=(1-K_n)v_{n-1}\end{aligned}`,'新的均值和方差概括全部历史观测的信息。'],['核对批量形式',T`v_n=\left(v_0^{-1}+n\sigma^{-2}\right)^{-1}`,'在这些假设下，逐次处理和一次处理全部观测得到相同结果。']],
regression:[['选取基函数',T`\phi_j(x)=(2x-1)^j,\quad \hat y(x)=\sum_{j=0}^{M}w_j\phi_j(x)`,'输入缩放到 [−1,1]，有 M+1 个待估系数。'],['拟合训练数据',T`E(\mathbf w)=\frac12\sum_i(\hat y(x_i)-t_i)^2`,'最小化训练残差，并不直接保证新数据表现。'],['加入正则化',T`E_\lambda=E+\frac\lambda2\sum_{j=1}^{M}w_j^2`,'不惩罚截距，其余系数以相同权重收缩。'],['稳定地求参数',T`\min_{\mathbf w}\left\|\begin{bmatrix}\boldsymbol\Phi\\\sqrt\lambda\mathbf D\end{bmatrix}\mathbf w-\begin{bmatrix}\mathbf t\\\mathbf 0\end{bmatrix}\right\|_2^2`,T`$\mathbf D=\operatorname{diag}(0,1,\ldots,1)$。采用带再正交化的 QR 求解，避免直接求逆。`],['在独立数据上检验',T`\operatorname{MSE}=\frac1N\sum_i(\hat y_i-t_i)^2`,'训练、验证和最终测试各自承担不同用途。']]
};

// These are teaching scenarios derived from the stated models, not experimental results.
const assemblyConnections={
gaussian:[
 {title:'把重复定位实验，整理成误差点云',body:[T`对同一个孔重复执行“拍照—定位—移动”，每次记录末端相对孔中心的横向、纵向误差。一个点是一整次实验的 $(\Delta x,\Delta y)$，不能把横向和纵向读数打乱配对。`,T`先按相机视角、夹具位置、机器人姿态分别画点云，再比较中心和形状。把不同工况直接混在一起，可能把工况间的偏移误认为单一工况内的随机波动。`],more:[['扩展到位姿误差',T`后续可把小角度偏差也放入误差向量，例如 $(\Delta x,\Delta y,\Delta\beta)$。位置和角度的单位不同，直接比较协方差特征值大小没有统一的物理尺度，需先明确坐标、单位和任务度量。`],['扩展到力感知',T`对无接触状态下的 $(F_x,F_y)$ 作图，可以观察噪声和共同变化。但点云偏移可能来自零偏、重力补偿残差等多个来源，单靠分布形状不能确定原因。`]]},
 {title:'校准偏差，与提高重复定位能力，是两件事',body:[T`独立数值例：若相同姿态下，末端相对孔中心的平均误差为 $(0.4,-0.2)\,\mathrm{mm}$，可先检查坐标变换、工具中心点或视觉标定是否有系统偏移。校正后，点云中心可能靠近原点。`,T`但点云仍然可能很宽。中心校正主要针对偏差；减少随机分散还要检查成像质量、重复定位、夹具和测量过程。一次实验的样本均值只是总体均值的估计，不能把它当作精确真值。`],more:[['用新数据检查校准',T`用一批数据估计并扣除平均偏差，会使这批数据的平均残差变成零。应再用独立重复实验检查效果，而不是用训练这次校准的数据证明精度。`],['姿态变化是另一层问题',T`若平均误差随机器人姿态变化，一个固定平移补偿通常不足。可以比较不同姿态下的均值，再判断是否需要姿态相关的误差模型。`]]},
 {title:'同样的横纵精度，也可能需要不同的搜索形状',body:[T`两套视觉定位结果可以有相同的 $\sigma_x,\sigma_y$，却分别沿左下—右上、左上—右下方向拉长。只报告两个轴的标准差，会漏掉这种方向性；协方差把它保留下来。`,T`若把这个分布用于安排接近孔口前的候选测量位置或搜索范围，椭圆的方向可以作为依据。具体搜索轨迹还取决于间隙、表面几何和接触约束，不能直接把协方差主轴当作安全运动方向。`],more:[['旋转坐标系，不等于提高精度',T`同一批误差换到旋转后的坐标系，可使协方差变为对角形式。这只是换了描述方向，物理误差并没有变小。`],['相关性也可能来自共同扰动',T`夹具的一次倾斜或成像中的共同扰动，可能同时影响两个坐标。相关不等于一个轴的误差引起另一个轴的误差，需通过干预或几何分析进一步判断。`]]},
 {title:'更值得补哪一个方向的测量？',body:[T`若长轴方向的方差明显更大，当前定位在那个方向上更不确定。可以考虑增加一个对该方向更敏感的相机视角、位移测量，或经过建模的接触探测。`,T`关键在于新增观测到底约束了哪个方向，以及观测噪声有多大。重复采集对长轴方向几乎不敏感的读数，未必能有效缩短长轴。这里提出的是测量设计思路，并未给出机器人控制律。`],more:[['接触可能提供方向性信息',T`已知几何和接触状态时，碰到一个平面可能较强地约束法向位置，却仍允许切向滑动。它与“一个方向更确定、另一个方向仍不确定”的椭圆直觉相通；具体后验还需要接触观测模型。`],['主轴不能直接决定柔顺性',T`不确定性方向描述“哪里知道得少”；柔顺控制还要考虑接触法向、摩擦、姿态和力限制。不能仅凭某方向方差大，就直接把该方向刚度设得更低或更高。`]]},
 {title:'概率范围，如何与轴孔间隙联系？',body:[T`在一个非常简化的几何模型中，轴孔轴线平行，横向中心误差满足 $\sqrt{\Delta x^2+\Delta y^2}<c$ 才能无干涉通过，其中 $c=r_{\mathrm{hole}}-r_{\mathrm{peg}}$ 是半径差。这个允许区域是圆盘，与定位误差的概率椭圆不同。`,T`独立数值例：均值为零、各向同性标准差为 $0.02\,\mathrm{mm}$ 时，二维 $95\%$ 概率圆半径约为 $0.04895\,\mathrm{mm}$。若 $c=0.05\,\mathrm{mm}$，该概率圆在允许圆盘内。在这个简化模型下，至少约 $95\%$ 的横向误差满足几何条件；这仍不是完整装配成功率。`],more:[['有倾角，条件就变了',T`轴线有倾角、零件具有倒角或发生弹性变形时，上述圆盘条件不再足以描述整个插入过程。还要考虑插入深度、接触和姿态。`],['用两类边界安排下一步',T`概率区域较大时，可以先补充定位信息；接近几何容许边界时，可能需要姿态修正或受约束的接触策略。是否执行还需依据力限制和实际工况，不能只看椭圆是否变小。`]]}
],
bayes:[
 {title:'粗视觉定位，可以成为接触精定位的起点',body:[T`相机先给出孔位偏差的粗估计，后续精测再修正它。先验均值表示粗定位结果，先验方差可来自独立标定和重复实验，而不应为了让曲线看起来更窄而随意设小。`,T`若图像中有两个相似孔、目前无法确定目标是哪一个，单个高斯可能不合适：它可能把均值放到两个孔之间。此时应保留多个假设，而不是强行用一个窄分布概括。`],more:[['历史工况何时可复用',T`同一夹具和成像条件下的历史结果，可以为先验提供信息。换了夹具、光照或相机位姿，旧先验是否适用需要重新检查。`],['先验不是物理刚度',T`很小的先验方差表示“判断很有把握”，并不表示机器人或工件刚度高。认识上的不确定性与机械属性应分开建模。`]]},
 {title:'视觉与探测结果不同，该更相信谁？',body:[T`独立数值例：视觉估计为 $0.4\,\mathrm{mm}$、标准差 $0.2\,\mathrm{mm}$；另一次位置探测给出 $0.1\,\mathrm{mm}$、标准差 $0.05\,\mathrm{mm}$。若二者满足本页独立、无偏高斯假设，新观测权重为 $0.04/(0.04+0.0025)\approx0.941$，融合均值约为 $0.118\,\mathrm{mm}$。`,T`这里融合的是同一个坐标系中、关于同一个位置量的两个估计。若输入是接触力，必须先建立力与位置的观测关系；不能把以牛顿表示的读数直接代入以毫米表示的位置更新公式。`],more:[['同源信息可能被算两次',T`若两份位置估计都使用了同一张图像或同一标定结果，它们可能相关。直接按独立信息融合，可能低估最终不确定性。`],['接触状态影响观测含义',T`同一个力读数，在单点接触、两点接触和卡滞时可能对应不同位姿。先判断接触状态，或者在观测模型中显式考虑这种歧义。`]]},
 {title:'重复探测什么时候真的带来新信息？',body:[T`对固定孔位重复进行独立测量，可以逐次累积信息。但连续视频帧、经过低通滤波的力信号、同一次接触中的高频读数，往往彼此相关；不能简单把每个时间点都当作一条全新独立证据。`,T`如果探测过程中机器人或工件移动了，待估量在当前坐标中的含义也可能变化。需要进行坐标变换，或加入状态预测，再讨论新观测；本页固定参数的更新公式本身没有包含运动模型。`],more:[['比较两种重复方式',T`可以比较“同一接触内连续采样”与“退出后重新接近再测量”的统计相关性。后者也不自动保证独立，但它提供了检查重复过程的实验思路。`],['辨识不可区分的情况',T`若所有观测都只约束同一个方向，另一方向可能始终不确定。增加观测数量与增加可辨识的信息方向，是不同的事情。`]]},
 {title:'什么时候值得停止测量，进入下一阶段？',body:[T`可以把位置估计的不确定性与任务需要的定位范围一起考察：如果仍然远大于间隙相关的容许误差，继续补充测量可能比立即插入更合理。若信息已经足够，再增加同类测量可能只带来很小收益。`,T`这可以启发“粗定位—精定位—受约束接触—插入”的阶段切换设计，但后验变窄只是其中一个依据。姿态、接触力、模型有效性和几何条件仍需分别满足。`],more:[['下一次测什么，而不只是再测一次',T`在多维问题中，可以比较候选测量对不同方向的不确定性会减少多少，再结合探测成本和接触条件选择。单纯增加读数数量不一定是最有效的办法。`],['确定程度与实际误差分开看',T`实验评估时，同时记录估计区间与相对于独立参考真值的误差。很窄但经常漏掉参考值的区间，提示需要检查噪声、相关性或模型偏差。`]]},
 {title:'力传感器补偿残差，会不会被误当成接触信息？',body:[T`若力传感器零偏或重力补偿仍有残差，观测中的共同偏移可能被误认为真实接触信号。后续估计即使越来越集中，也可能围绕错误结果收缩。可在无接触状态和不同姿态下检查残差，再决定如何建模。`,T`更一般地，若观测始终只有 $y=\theta+b+\varepsilon$，且 $\theta$ 与偏置 $b$ 都未知，仅重复这一种观测只能识别它们的和。需要独立参考、额外先验信息，或能区分二者影响的实验条件。`],more:[['与多姿态标定联系',T`当重力项随姿态按已知模型变化，而某些零偏保持不变时，不同姿态有机会提供区分它们的信息。能否辨识仍取决于具体模型和激励条件，不是姿态数量足够多就一定可行。`],['残差变化也可能来自工况',T`温漂、负载变化、运动加速度和接触状态变化，都可能使原来的误差模型失效。更新估计前，应先判断所使用的噪声与偏置假设是否仍适用。`]]}
],
regression:[
 {title:'评估的是新采样点，还是新的装配任务？',body:[T`若目标是预测下一次装配的力或位姿误差，验证集应包含没有参与训练的完整装配过程。把同一条轨迹的相邻时刻随机分到两边，可能让模型依靠相似样本取得过于乐观的结果。`,T`可以进一步分别验证：新的重复试验、新的初始偏差、新的夹具或零件。不同划分回答不同问题，不能把“同工况重复有效”直接说成“跨工况也有效”。`],more:[['按实际用途设计数据划分',T`要研究对新初始偏差的适应性，就留出一部分偏差条件；要研究新零件上的表现，就按零件分组留出。数据划分应与论文声称的泛化范围对应。`],['成功样本之外还要看什么',T`如果只采集平稳插入片段，模型可能从未见过接触建立或卡滞前后的变化。应明确数据覆盖的阶段，再判断模型能用于哪部分任务。`]]},
 {title:'局部力—位移关系，什么时候可以近似成直线？',body:[T`在接触状态、方向和速度范围固定的一小段过程中，可以尝试用 $F_n\approx k\delta+b$ 近似法向力与压入位移的关系。这里的线性模型是一种待验证的局部近似，不是所有装配过程的通用定律。`,T`跨越自由空间、接触建立、滑动和多点接触时，关系可能换了形式。此时可以先考虑分阶段模型或增加必要状态，而不只是不断提高多项式阶数。`],more:[['模型对参数线性，与对输入线性不同',T`使用 $1,x,x^2$ 作基函数，曲线可以弯曲，但参数仍以线性方式进入模型，因此仍可用线性回归求系数。`],['漏掉输入，复杂曲线也未必有用',T`若接触力还明显依赖速度、倾角或接触状态，只用一个位移量拟合，再高阶的函数也可能把不同条件混在一起。`]]},
 {title:'增加特征，应对应什么物理变化？',body:[T`想从力与力矩预测位姿偏差时，增加特征应对应具体假设，例如某些分量受横向偏差与倾角共同影响。交叉项可以增加表达能力，但是否需要它，应由建模和独立数据共同判断。`,T`更复杂的回归也无法自动解决不可区分的接触情况：若不同位姿产生相同观测，静态映射可能根本不是一一对应，需要额外探测、接触状态或历史信息。`],more:[['局部模型与更广范围',T`在小误差区域拟合有效的映射，不能直接证明大偏差和不同接触状态下也有效。扩大范围时，需要检查关系是否仍保持相同结构。`],['多加一项，如何证明有价值',T`保持数据划分和评价指标一致，比较增加特征前后的验证表现，并检查不同初始偏差下的结果。训练误差下降本身不足以说明改进。`]]},
 {title:'回归曲线抖动，可能怎样影响控制使用？',body:[T`若模型追随力传感器噪声和少数异常点，附近输入可能得到差异很大的预测。把这样的模型接入运动或力指令之前，需要检查输入扰动对输出的影响，而不只看平均预测误差。`,T`在新轨迹和不同初始偏差下，检查误差、输出连续性以及超出训练范围的表现。较低的验证误差也不等于闭环稳定或接触安全，控制系统还需要自己的分析和限制。`],more:[['异常点不一定只是坏数据',T`突然的大力变化可能是测量异常，也可能是接触切换或卡滞征兆。删除之前，应回看同步位姿、接触过程和原始信号。`],['拟合历史噪声，还是保留真实突变',T`过度平滑可能掩盖接触建立等真实事件。需要区分随机高频噪声与具有物理意义的阶段变化，再选择模型和处理方式。`]]},
 {title:'已知物理模型，加一个受约束的残差模型',body:[T`可把预测写成 $\hat F=F_{\mathrm{model}}(\mathbf x)+r(\mathbf x;\mathbf w)$：已有模型描述已知关系，数据模型学习剩余差异。对残差模型加正则化，可以限制它为追随有限噪声而出现过大的系数。`,T`这是模型与数据结合的一种思路。若基础模型遗漏了主要接触机制，过强的正则化又会把必要修正压小；应分别比较纯模型、纯数据和组合模型，并在相同的独立工况上评价。`],more:[['特征尺度影响惩罚含义',T`力、力矩、位移和角度的数值尺度不同。应明确单位并用训练数据确定缩放方式，再选择正则化强度；验证集不应参与拟合这些预处理参数。`],['正则化参数不是导纳阻尼',T`这里的 $\lambda$ 调整统计拟合中参数幅度的代价，并不是导纳控制里的质量、阻尼或刚度。两者可以在同一系统中出现，但作用对象和物理含义不同。`]]}
]};

// Align teaching text with the probability axes actually drawn in the graph.
lessons.gaussian[1].terms.push(T`图例中的十字是总体均值 $\boldsymbol\mu$；空心圆是样本均值 $\bar{\mathbf x}$。它们都是位置标记，标记本身的大小没有统计长度含义。`);
lessons.gaussian[3].eq=[T`\boldsymbol\Sigma=\mathbf U\boldsymbol\Lambda\mathbf U^{\mathsf T}`,T`\sigma_i=\sqrt{\lambda_i},\qquad a_i=\sqrt{q_{.95}\lambda_i}`,T`P\bigl(\chi^2(2)\le q_{.95}\bigr)=0.95`,T`q_{.95}\approx5.9915`];
lessons.gaussian[3].terms=[T`$\mathbf U$ 的列是单位特征向量。$\sigma_i$ 是主方向标准差；$a_i$ 是二维 $95\%$ 概率椭圆的半轴长，约为 $2.448\sigma_i$。图中的紫色虚线连接椭圆两端，全长为 $2a_i$，并不表示两个均值。`,T`$\chi^2(2)$ 表示自由度为 $2$ 的卡方分布（括号内是自由度，与资料记号一致）；$q_{.95}$ 是它的下侧 $0.95$ 分位数，即 $-2\ln 0.05$。`];
lessons.gaussian[3].example.p[0]=T`若两个主方向的特征值为 $4\,\mathrm{mm}^2$ 和 $1\,\mathrm{mm}^2$，标准差为 $2\,\mathrm{mm}$ 和 $1\,\mathrm{mm}$；二维 $95\%$ 椭圆半轴长约为 $4.895\,\mathrm{mm}$ 和 $2.448\,\mathrm{mm}$。两者的比均为 $2:1$，但标准差与概率半轴不是同一个长度。`;
lessons.gaussian[3].deeper=T`均值描述位置，特征向量描述方向，特征值描述方差，概率水平决定椭圆放大倍数。半轴为 $\sqrt{\lambda_i}$ 的二维高斯椭圆，仅包含约 $39.3\%$ 的概率，不能叫 $68\%$ 或 $95\%$ 椭圆。若两个特征值相等，主轴方向不唯一。`;
lessons.gaussian[4].eq.splice(1,1,T`P(d^2\leq q_{.95})=0.95`,T`q_{.95}=-2\ln(0.05)\approx5.9915`);
derivations.gaussian[3]=['定义概率区域',T`(\mathbf x-\boldsymbol\mu)^{\mathsf T}\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\leq q_{.95}`,'二维高斯的马氏距离平方服从自由度为 2 的卡方分布。'];
derivations.gaussian.push(['将概率水平转换为轴长',T`q_{.95}=-2\ln(0.05),\quad a_i=\sqrt{q_{.95}\lambda_i}`,T`从中心到边界的距离是 $a_i$，不是 $\sqrt{\lambda_i}$。图中主轴端点为 $\boldsymbol\mu\pm a_i\mathbf u_i$。`]);
const GAUSS95=-2*Math.log(.05);
function gaussianGeometry(p){const eig=eigen2(p.sx*p.sx,p.rho*p.sx*p.sy,p.sy*p.sy);const axes=[{lambda:eig.l1,angle:eig.angle},{lambda:eig.l2,angle:eig.angle+PI/2}].map(a=>{const half=Math.sqrt(GAUSS95*a.lambda),dx=half*Math.cos(a.angle),dy=half*Math.sin(a.angle);return{...a,half,std:Math.sqrt(a.lambda),ends:[[p.mx-dx,p.my-dy],[p.mx+dx,p.my+dy]]}});return{eig,axes,q:GAUSS95}}
function assemblyHTML(){const a=assemblyConnections[state.module][state.step];return '<section class="assembly-connection"><h3>装配联想 · '+a.title+'</h3>'+paragraphs(a.body)+'<details><summary>继续联想</summary>'+a.more.map(([title,body])=>'<h4>'+title+'</h4><p>'+rich(body)+'</p>').join('')+'</details></section>';}

// One renderer is used for formulas, labels, questions and SVG annotations.
const mathCache=new Map(), mathErrors=[];
function tex(s,display=false){const key=(display?'D':'I')+s;if(mathCache.has(key))return mathCache.get(key);let html;try{html=katex.renderToString(s,{displayMode:display,throwOnError:true,strict:'error',trust:false,output:'htmlAndMathml'})}catch(e){mathErrors.push({s,message:e.message});html='<span class="math-error">'+esc(s)+'</span>'}if(mathCache.size>2000)mathCache.clear();mathCache.set(key,html);return html}
const legacyMath={
 'K = 1 / (1 + 1) = 0.5':T`K=\frac1{1+1}=0.5`, '1 / (1 + 1)':T`\frac1{1+1}`, '1 + 1 + 1 = 3':T`1+1+1=3`, 'n/σ²':T`n/\sigma^2`, '1/3':T`\frac13`, '1/2':T`\frac12`, '2/3':T`\frac23`, 'M = 1':T`M=1`, 'M = 3':T`M=3`, 'M = 9':T`M=9`, 'N = 12':T`N=12`, 'λ = 0':T`\lambda=0`, 'j ≥ 1':T`j\ge1`, 'j = 0':T`j=0`, 'j = 1':T`j=1`,
 'ŷ = w₀ + w₁(2x − 1)':T`\hat y=w_0+w_1(2x-1)`, 'K = v₀ / (v₀ + σ²)':T`K=\frac{v_0}{v_0+\sigma^2}`, '1/vₙ = 1/v₀ + n/σ²':T`\frac1{v_n}=\frac1{v_0}+\frac n{\sigma^2}`, '(λ/2)Σⱼ≥₁wⱼ²':T`\frac\lambda2\sum_{j\ge1}w_j^2`,
 'ρσxσy':T`\rho\sigma_x\sigma_y`, 'σx²':T`\sigma_x^2`, 'σy²':T`\sigma_y^2`, 'σx':T`\sigma_x`, 'σy':T`\sigma_y`, 'μx':T`\mu_x`, 'μy':T`\mu_y`, 'σ²':T`\sigma^2`, 'v₀':T`v_0`, 'vₙ':T`v_n`, 'w₀':T`w_0`, 'w₁':T`w_1`, 'θ':T`\theta`, 'ρ':T`\rho`, 'λ':T`\lambda`, 'σ':T`\sigma`, 'x²':T`x^2`, 'mm²':T`\mathrm{mm}^2`, 'mm⁻²':T`\mathrm{mm}^{-2}`, 'mm':T`\mathrm{mm}`, '√4 = 2':T`\sqrt4=2`, '√1 = 1':T`\sqrt1=1`, 'M+1':T`M+1`, '[−1,1]':T`[-1,1]`, 'MSE':T`\operatorname{MSE}`
};
const literalRE=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
const legacyRE=new RegExp(Object.keys(legacyMath).sort((a,b)=>b.length-a.length).map(literalRE).join('|')+'|\\b[xyNnMKj]\\b','g');
function legacyRich(s){let out='',end=0;for(const m of s.matchAll(legacyRE)){out+=esc(s.slice(end,m.index))+tex(legacyMath[m[0]]||m[0]);end=m.index+m[0].length}return out+esc(s.slice(end))}
function rich(s){s=String(s);let out='',end=0;for(const m of s.matchAll(/\$([^$]+)\$/g)){out+=legacyRich(s.slice(end,m.index))+tex(m[1]);end=m.index+m[0].length}return out+legacyRich(s.slice(end))}
const paragraphs=arr=>arr.map(s=>'<p>'+rich(s)+'</p>').join('');
// These prompts now point to compact readouts or optional records, never a permanent log.
quizBank.gaussian[2].verify='把 $\\rho$ 从 $+0.8$ 调到 $-0.8$，核对讲解中的当前协方差矩阵。';
quizBank.gaussian[4].verify='点击几次“换一组样本”，比较图下方的椭圆内样本比例。';
quizBank.bayes[1].verify='点击“设置实验条件”，再打开图下方的“更新记录”，检查第 1 次更新的 $K_1$。';
quizBank.bayes[2].verify='打开图下方的“更新记录”：第 2 次标准差约为 $0.577\\,\\mathrm{mm}$，它的平方约为 $1/3\\,\\mathrm{mm}^2$。';
quizBank.regression[2].verify='点击“设置实验条件”，打开“模型比较”，比较 $M=3$ 和 $M=9$ 两行。';
quizBank.regression[4].verify='从 $\\lambda=0$ 缓慢增大，打开“模型比较”查看参数范数与验证误差，留意约束过强时的表现。';
let saved={};try{saved=JSON.parse(localStorage.getItem('prml-explorer-v1')||'{}')}catch{}
const state={module:'gaussian',step:0,params:structuredClone(defaults),seed:42,view:'chart',tab:'learn',answers:{},completed:Array.isArray(saved.completed)?saved.completed:[],dark:!!saved.dark};
const current=()=>state.params[state.module], currentQuestion=()=>quizBank[state.module][state.step];
const lambdaValue=p=>p.loglambda<=-8?0:10**p.loglambda;
function save(){try{localStorage.setItem('prml-explorer-v1',JSON.stringify({completed:state.completed,dark:state.dark}))}catch{}}
let toastTimer;function toast(s){$('toast').textContent=s;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,2600)}
function renderNav(){
 $('navigation').innerHTML=Object.entries(topics).map(([id,t],i)=>'<div class="topic-group"><button class="topic '+(id===state.module?'active ':'')+(state.completed.includes(id)?'completed':'')+'" data-module="'+id+'" aria-current="'+(id===state.module?'true':'false')+'"><span class="number">'+(state.completed.includes(id)?'✓':String(i+1).padStart(2,'0'))+'</span><span>'+t.name+'</span></button>'+(id===state.module?'<div class="steps">'+t.steps.map((s,j)=>'<button class="step '+(j===state.step?'active':'')+'" data-step="'+j+'" aria-current="'+(j===state.step?'step':'false')+'"><b>'+(j+1)+'</b><span>'+s+'</span></button>').join('')+'</div>':'')+'</div>').join('');
 $('progress').textContent=state.completed.filter(x=>topics[x]).length+' / '+Object.keys(topics).length+' 主题已理解';$('step-count').textContent=(state.step+1)+' / 5';$('experiment-title').textContent=topics[state.module].name;$('previous').disabled=state.step===0&&state.module==='gaussian';$('next').disabled=state.step===4&&state.module===Object.keys(topics).at(-1);$('next').textContent=state.step===4?'下一主题':'下一步';$('understood').textContent=state.completed.includes(state.module)?'✓ 已理解':'标记已理解';$('understood').classList.toggle('completed',state.completed.includes(state.module));
}
const controlSpecs={
 gaussian:[['sx','横向标准差 $\\sigma_x$',.3,2.5,.05,2,'mm'],['sy','纵向标准差 $\\sigma_y$',.3,2.5,.05,2,'mm'],['rho','相关系数 $\\rho$',-.95,.95,.05,2,''],['mx','横向均值 $\\mu_x$',-2,2,.1,1,'mm'],['my','纵向均值 $\\mu_y$',-2,2,.1,1,'mm'],['n','样本数 $N$',30,500,10,0,'']],
 bayes:[['s0','先验标准差 $\\sqrt{v_0}$',.2,2.5,.05,2,'mm'],['sn','观测噪声 $\\sigma$',.2,2,.05,2,'mm'],['n','观测数量 $n$',0,12,1,0,''],['m0','先验均值 $m_0$',-2,2,.1,1,'mm']],
 regression:[['degree','多项式阶数 $M$',0,9,1,0,''],['n','训练样本数 $N$',12,60,1,0,''],['loglambda','正则化 $\\lambda$',-8,2,.25,2,'lambda'],['noise','噪声标准差 $\\sigma$',.05,.6,.025,3,'']]
};
function controlValue(spec){const [key,,,,,digits,unit]=spec,p=current();if(unit==='lambda'||unit==='lambda6')return tex(p.loglambda<=(unit==='lambda'?-8:-6)?'0':T`10^{${fmt(p.loglambda,2).replace(/\.00$/,'')}}`);return tex(fmt(p[key],digits)+(unit==='mm'?T`\,\mathrm{mm}`:unit==='N'?T`\,\mathrm{N}`:''))}
function renderControls(){const specs=controlSpecs[state.module];const html=spec=>{const [key,label,min,max,step]=spec;return '<div class="slider"><label for="param-'+key+'" class="slider-label"><span>'+rich(label)+'</span><output id="value-'+key+'" for="param-'+key+'">'+controlValue(spec)+'</output></label><input id="param-'+key+'" type="range" data-param="'+key+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+current()[key]+'" aria-label="'+esc(label.replace(/\$[^$]*\$/g,''))+'"></div>'};$('basic-controls').innerHTML=specs.slice(0,3).map(html).join('');$('advanced-controls').innerHTML=specs.slice(3).map(html).join('');$('presets').innerHTML=presetBank[state.module].map((p,i)=>'<button data-preset="'+i+'">'+p[0]+'</button>').join('');$('observe').hidden=state.module!=='bayes';$('compare').hidden=state.module!=='regression';$('resample').textContent=state.module==='bayes'?'换一组观测':'换一组样本';}
function syncControls(){for(const spec of controlSpecs[state.module]){const key=spec[0];$('param-'+key).value=current()[key];$('value-'+key).innerHTML=controlValue(spec)}$('observe').disabled=current().n>=12}
const presetBank={gaussian:[['独立两轴',{rho:0}],['正相关',{rho:.8}],['负相关',{rho:-.8}]],bayes:[['弱先验',{s0:2}],['强先验',{s0:.25}],['高噪声',{sn:1.8}]],regression:[['低阶模型',{degree:1,loglambda:-8}],['高阶模型',{degree:9,loglambda:-8}],['加入正则化',{degree:9,loglambda:-2}]]};
function renderLesson(){const l=lessons[state.module][state.step];$('learn-pane').innerHTML='<h2 class="lesson-title">'+l.title+'</h2><div class="lesson-prose">'+paragraphs(l.p)+'</div><div class="lesson-example"><h3>'+rich(l.example.title)+'</h3>'+paragraphs(l.example.p)+'</div>'+(l.eq||[]).map(s=>'<div class="math-block">'+tex(s,true)+'</div>').join('')+(l.terms?'<div class="symbols">'+paragraphs(l.terms)+'</div>':'')+'<div id="current-concept"></div><div class="try-it"><strong>动手观察</strong><p>'+rich(l.try)+'</p><button data-setup="true">设置实验条件</button></div>'+assemblyHTML()+'<details class="lesson-deeper"><summary>再想深一步</summary><p>'+rich(l.deeper)+'</p></details><p class="lesson-source">对应笔记：'+topics[state.module].source+'</p>';renderCurrentConcept();}
function renderCurrentConcept(){const el=$('current-concept');if(!el)return;const p=current();el.innerHTML=state.module==='gaussian'&&state.step===2?'<div class="symbols"><p>当前协方差矩阵：</p></div><div class="math-block">'+tex(T`\boldsymbol\Sigma=\begin{pmatrix}${fmt(p.sx**2,3)}&${fmt(p.rho*p.sx*p.sy,3)}\\${fmt(p.rho*p.sx*p.sy,3)}&${fmt(p.sy**2,3)}\end{pmatrix}\,\mathrm{mm}^2`,true)+'</div>':'';}
function renderQuiz(){const q=currentQuestion(),a=state.answers[q.id]||{},checked=a.checked;let h='<fieldset class="quiz-prompt"><legend>'+rich(q.prompt)+'</legend>';q.options.forEach((o,i)=>{h+='<label class="quiz-option '+(checked&&i===q.correct?'correct':checked&&a.selected===i?'wrong':'')+'"><input type="radio" name="quiz-answer" value="'+i+'" '+(a.selected===i?'checked':'')+'><span class="option-letter">'+o.value+'</span><span>'+rich(o.label)+'</span></label>'});h+='</fieldset><div class="quiz-actions"><button class="primary" id="check-answer" '+(a.selected===undefined?'disabled':'')+'>检查答案</button><button data-setup="true">设置实验条件</button></div><details class="quiz-hint"><summary>给我一点提示</summary><p>'+rich(q.hint)+'</p></details><div id="quiz-feedback" aria-live="polite">';if(checked){const ok=a.selected===q.correct;h+='<div class="feedback '+(ok?'':'incorrect')+'"><strong>'+(ok?'回答正确':'再看一下：正确选项是 '+q.options[q.correct].value)+'</strong><p>'+rich(q.options[a.selected].feedback)+'</p>'+(!ok?'<p>'+rich(q.options[q.correct].feedback)+'</p>':'')+'<p class="verification">'+rich(q.verify)+'</p></div>'}h+='</div>';$('quiz-pane').innerHTML=h;}
function renderDerivations(){$('math-view').innerHTML=derivations[state.module].map(([title,eq,note],i)=>'<div class="derivation-step"><h3>'+(i+1)+'. '+title+'</h3><div class="math-block">'+tex(eq,true)+'</div><p>'+rich(note)+'</p></div>').join('');}
function setTabs(){for(const [ids,value,active] of [[['chart','math'],state.view,'view'],[['learn','quiz'],state.tab,'tab']])for(const id of ids){const chosen=id===value,b=$(id+'-tab');b.setAttribute('aria-selected',String(chosen));b.tabIndex=chosen?0:-1;$(id==='chart'?'plot-view':id==='math'?'math-view':id+'-pane').hidden=!chosen}}
function color(k){return getComputedStyle(document.documentElement).getPropertyValue('--'+k).trim()}
function svgMath(x,y,w,h,s){return '<foreignObject x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'"><div xmlns="http://www.w3.org/1999/xhtml" class="svg-math">'+tex(s)+'</div></foreignObject>'}
function niceStep(min,max,count){const raw=(max-min)/count,pow=10**Math.floor(Math.log10(raw)),norm=raw/pow;return(norm<=1?1:norm<=2?2:norm<=5?5:10)*pow}
function niceTicks(min,max,count=5,step=niceStep(min,max,count)){const arr=[];for(let n=Math.ceil(min/step)*step;n<=max+step*1e-8;n+=step)arr.push(Math.abs(n)<step*1e-8?0:n);return arr}
let lastGeometry=null;
function frame(xmin,xmax,ymin,ymax,xlabel,ylabel,equal=false){const box=$('plot-area'),W=Math.max(280,box.clientWidth||760),H=Math.max(250,box.clientHeight||420),L=64,R=W-22,U=36,B=H-62;if(equal){const scale=Math.min((R-L)/(xmax-xmin),(B-U)/(ymax-ymin)),cx=(xmin+xmax)/2,cy=(ymin+ymax)/2;xmin=cx-(R-L)/(2*scale);xmax=cx+(R-L)/(2*scale);ymin=cy-(B-U)/(2*scale);ymax=cy+(B-U)/(2*scale)}const X=x=>L+(x-xmin)/(xmax-xmin)*(R-L),Y=y=>B-(y-ymin)/(ymax-ymin)*(B-U),grid=color('soft'),line=color('line');let h='<defs><clipPath id="plot-clip"><rect x="'+L+'" y="'+U+'" width="'+(R-L)+'" height="'+(B-U)+'"/></clipPath></defs>';
 // Equal-scale charts share one tick spacing, chosen so the shorter axis still shows several ticks.
 const shortSpan=Math.min(xmax-xmin,ymax-ymin),xstep=equal?Math.max(niceStep(0,shortSpan,5),niceStep(xmin,xmax,Math.max(3,Math.floor((R-L)/30)))):niceStep(xmin,xmax,W<400?4:6),ystep=equal?xstep:niceStep(ymin,ymax,4);
 for(const t of niceTicks(xmin,xmax,0,xstep)){const x=X(t);h+='<line x1="'+x+'" x2="'+x+'" y1="'+U+'" y2="'+B+'" stroke="'+(t===0?line:grid)+'"/><text class="tick-label" x="'+x+'" y="'+(B+22)+'" text-anchor="middle">'+fmt(t,Math.abs(t)<1&&t!==0?2:1).replace(/\.0$/,'')+'</text>'}
 for(const t of niceTicks(ymin,ymax,0,ystep)){const y=Y(t);h+='<line x1="'+L+'" x2="'+R+'" y1="'+y+'" y2="'+y+'" stroke="'+(t===0?line:grid)+'"/><text class="tick-label" x="'+(L-10)+'" y="'+(y+4)+'" text-anchor="end">'+fmt(t,Math.abs(t)<1&&t!==0?2:1).replace(/\.0$/,'')+'</text>'}
 h+='<path d="M'+L+','+U+'V'+B+'H'+R+'" fill="none" stroke="'+line+'"/>'+svgMath((L+R)/2-70,B+31,140,28,xlabel)+'<g transform="translate(15 '+(U+B)/2+') rotate(-90)">'+svgMath(-85,-14,170,28,ylabel)+'</g>';
 lastGeometry={W,H,L,R,U,B,xmin,xmax,ymin,ymax};return{W,H,L,R,U,B,X,Y,xmin,xmax,ymin,ymax,h};}
const polyline=(pts,col,width=2,dash='')=>'<polyline points="'+pts.map(p=>p.map(v=>fmt(clamp(v,-1e6,1e6),2)).join(',')).join(' ')+'" fill="none" stroke="'+col+'" stroke-width="'+width+'" '+(dash?'stroke-dasharray="'+dash+'"':'')+'/>';
const dot=(x,y,r,col,opacity=1)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+col+'" opacity="'+opacity+'"/>';
const legendItem=(label,col,style='')=>'<span class="legend-item"><i class="legend-mark '+style+'" style="'+(style==='point'?'background:':'border-color:')+col+'"></i>'+rich(label)+'</span>';
const readout=(label,value)=>'<div class="readout"><span>'+rich(label)+'</span><strong>'+tex(value)+'</strong></div>';
function meanLegend(label,col,kind){const symbol=kind==='cross'?'<path d="M2 8h12M8 2v12" fill="none" stroke="'+col+'" stroke-width="2.3"/>':'<circle cx="8" cy="8" r="5" fill="none" stroke="'+col+'" stroke-width="1.8"/>';return '<span class="legend-item"><svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">'+symbol+'</svg>'+rich(label)+'</span>'}
function gaussianPlot(){
 const p=current(),pts=gaussSamples(p,state.seed),geo=gaussianGeometry(p),s95=Math.sqrt(GAUSS95);
 // Keep the normal view fixed; expand only when needed to show the complete probability region.
 const extent=Math.max(4.5,Math.abs(p.mx)+1.08*s95*p.sx,Math.abs(p.my)+1.08*s95*p.sy);
 const f=frame(-extent,extent,-extent,extent,T`x\,/\,\mathrm{mm}`,T`y\,/\,\mathrm{mm}`,true),{X,Y}=f;
 const blue=color('blue'),teal=color('teal'),orange=color('orange'),purple=color('purple'),cx=X(p.mx),cy=Y(p.my),scale=(f.R-f.L)/(f.xmax-f.xmin);
 const avg=pts.reduce((a,q)=>[a[0]+q[0]/p.n,a[1]+q[1]/p.n],[0,0]);
 let h=f.h+'<g clip-path="url(#plot-clip)">';
 if(state.step>=2)h+='<ellipse class="probability-ellipse" cx="'+cx+'" cy="'+cy+'" rx="'+geo.axes[0].half*scale+'" ry="'+geo.axes[1].half*scale+'" transform="rotate('+(-geo.eig.angle*180/PI)+' '+cx+' '+cy+')" fill="'+blue+'" fill-opacity=".055" stroke="'+blue+'" stroke-width="1.5"/>';
 h+=pts.map(([x,y])=>dot(X(x),Y(y),2.3,blue,.5)).join('');
 if(state.step>=3)geo.axes.forEach((a,i)=>{const [u,v]=a.ends;h+='<line class="probability-axis" data-axis="'+(i+1)+'" x1="'+X(u[0])+'" y1="'+Y(u[1])+'" x2="'+X(v[0])+'" y2="'+Y(v[1])+'" stroke="'+purple+'" stroke-width="1.7" stroke-dasharray="5 4"/>'});
 if(state.step>=1){h+='<path class="population-mean" d="M'+(cx-6)+','+cy+'h12M'+cx+','+(cy-6)+'v12" fill="none" stroke="'+teal+'" stroke-width="2.7"/><circle class="sample-mean" cx="'+X(avg[0])+'" cy="'+Y(avg[1])+'" r="5.5" fill="none" stroke="'+orange+'" stroke-width="1.9"/>'}
 h+='</g>';
 let legend=legendItem('测量样本',blue,'point');
 if(state.step>=1)legend+=meanLegend(T`总体均值 $\boldsymbol\mu$`,teal,'cross')+meanLegend(T`样本均值 $\bar{\mathbf x}$`,orange,'ring');
 if(state.step>=2)legend+=legendItem('95% 概率椭圆',blue);
 if(state.step>=3)legend+=legendItem('95% 椭圆主轴',purple,'dashed');
 if(extent>4.5)legend+='<span>坐标范围已扩大以显示完整椭圆</span>';
 if(pts.some(([x,y])=>x<f.xmin||x>f.xmax||y<f.ymin||y>f.ymax))legend+='<span>部分样本超出坐标范围</span>';
 let r;
 if(state.step===0)r=readout('样本数',String(p.n));
 else if(state.step===1)r=readout('总体均值',T`\boldsymbol\mu=(${fmt(p.mx,2)},${fmt(p.my,2)})\,\mathrm{mm}`)+readout('样本均值',T`\bar{\mathbf x}=(${fmt(avg[0],2)},${fmt(avg[1],2)})\,\mathrm{mm}`);
 else if(state.step===2)r=readout('协方差',T`\operatorname{cov}(x,y)=${fmt(p.rho*p.sx*p.sy,3)}\,\mathrm{mm}^2`);
 else if(state.step===3)r=readout('主方向标准差',T`\sigma_{1,2}=(${fmt(geo.axes[0].std,3)},${fmt(geo.axes[1].std,3)})\,\mathrm{mm}`)+readout('95% 椭圆半轴长',T`a_{1,2}=(${fmt(geo.axes[0].half,3)},${fmt(geo.axes[1].half,3)})\,\mathrm{mm}`);
 else{const inside=pts.filter(([x,y])=>{const a=(x-p.mx)/p.sx,b=(y-p.my)/p.sy;return(a*a-2*p.rho*a*b+b*b)/(1-p.rho*p.rho)<=GAUSS95}).length;r=readout('椭圆内样本',T`${inside}/${p.n}\quad(${fmt(100*inside/p.n,1)}\%)`)}
 return{f,h,legend,r};
}

function bayesPlot(){const p=current(),rows=bayesHistory(p,state.seed),row=rows[p.n],before=p.n?rows[p.n-1]:row,ds=[{m:before.m,v:before.v,col:color('blue')}];if(p.n)ds.push({m:row.y,v:p.sn**2,col:color('purple')},{m:row.m,v:row.v,col:color('teal')});const xmin=Math.min(-1,...ds.map(d=>d.m-3.6*Math.sqrt(d.v))),xmax=Math.max(2,...ds.map(d=>d.m+3.6*Math.sqrt(d.v))),ymax=Math.max(...ds.map(d=>pdf(d.m,d.m,d.v)))*1.15,f=frame(xmin,xmax,0,ymax,T`\theta\,/\,\mathrm{mm}`,T`p\,/\,\mathrm{mm}^{-1}`),{X,Y}=f;let h=f.h+'<g clip-path="url(#plot-clip)">';if(p.n){const lo=row.m-1.96*Math.sqrt(row.v),hi=row.m+1.96*Math.sqrt(row.v),area=[[X(lo),Y(0)],...Array.from({length:100},(_,i)=>{const x=lo+(hi-lo)*i/99;return[X(x),Y(pdf(x,row.m,row.v))]}),[X(hi),Y(0)]];h+='<polygon points="'+area.map(a=>a.join(',')).join(' ')+'" fill="'+color('teal')+'" fill-opacity=".1"/>'}for(const d of ds){const points=Array.from({length:500},(_,i)=>{const x=xmin+(xmax-xmin)*i/499;return[X(x),Y(pdf(x,d.m,d.v))]});h+=polyline(points,d.col,2.3,d.col===color('purple')?'5 4':'')}h+='<line x1="'+X(1.2)+'" x2="'+X(1.2)+'" y1="'+f.U+'" y2="'+f.B+'" stroke="'+color('orange')+'" stroke-dasharray="3 4"/></g>'+svgMath(clamp(X(1.2)-54,f.L,f.R-108),4,108,28,T`\theta_\ast=1.2`);let legend=legendItem(p.n?'更新前':'先验',color('blue'));if(p.n)legend+=legendItem('本次似然（缩放）',color('purple'),'dashed')+legendItem('更新后',color('teal'));legend+=legendItem('真实偏差',color('orange'),'dashed');if(p.n)legend+='<span>浅色区域：95% 后验区间</span>';let r=readout(p.n?'后验均值':'先验均值',T`m_{${p.n}}=${fmt(row.m,3)}\,\mathrm{mm}`)+readout(p.n?'后验标准差':'先验标准差',T`\sqrt{v_{${p.n}}}=${fmt(Math.sqrt(row.v),3)}\,\mathrm{mm}`)+'<button id="history">更新记录</button>';return{f,h,legend,r};}
function regressionPlot(){const p=current(),d=regressionData(p,state.seed),w=fit(d.train,p.degree,lambdaValue(p)),f=frame(0,1,-2,2,T`x`,T`t,\ \hat y(x)`),{X,Y}=f;let h=f.h+'<g clip-path="url(#plot-clip)">';h+=d.valid.map(q=>dot(X(q.x),Y(q.y),2,color('orange'),.32)).join('');h+=polyline(Array.from({length:240},(_,i)=>{const x=i/239;return[X(x),Y(Math.sin(2*PI*x))]}),color('muted'),1.5,'5 4');h+=polyline(Array.from({length:500},(_,i)=>{const x=i/499;return[X(x),Y(predict(w,x))]}),color('blue'),2.3);h+=d.train.map(q=>dot(X(q.x),Y(q.y),3.4,color('blue'))).join('');h+='</g>';let legend=legendItem('训练样本',color('blue'),'point')+legendItem('独立验证样本',color('orange'),'point')+legendItem('真实规律',color('muted'),'dashed');const sampled=Array.from({length:500},(_,i)=>predict(w,i/499));if(sampled.some(y=>y<-2||y>2))legend+='<span>部分曲线超出纵轴范围</span>';if([...d.train,...d.valid].some(q=>q.y<-2||q.y>2))legend+='<span>部分样本超出纵轴范围</span>';const r=readout('训练 MSE',fmt(mse(d.train,w),4))+readout('验证 MSE',fmt(mse(d.valid,w),4));return{f,h,legend,r};}
function renderPlot(){if(state.view!=='chart')return;try{const out=({gaussian:gaussianPlot,bayes:bayesPlot,regression:regressionPlot,classification:classificationPlot})[state.module]();$('chart').setAttribute('viewBox','0 0 '+out.f.W+' '+out.f.H);$('chart').setAttribute('aria-label',topics[state.module].name+'交互图。参数与主要数值在图下方。');$('chart').innerHTML=out.h;$('legend').innerHTML=out.legend;$('readouts').innerHTML=out.r;}catch(e){$('readouts').textContent=e.message;throw e}}
function updateExperiment(){syncControls();renderCurrentConcept();renderPlot();if(state.view==='math'){const view=state.view;state.view='chart';renderPlot();state.view=view}}
function renderAll(){renderNav();renderControls();renderLesson();renderQuiz();renderDerivations();setTabs();updateExperiment();}
function selectStep(module,step){state.module=module;state.step=step;state.tab='learn';if(module==='bayes')state.params.bayes.n=[0,1,2,5,12][step];if(module==='regression'){state.params.regression.degree=[0,1,3,9,9][step];state.params.regression.loglambda=step===4?-2:-8}if(module==='classification')state.params.classification={...defaults.classification,...quizBank.classification[step].setup};$('advanced').open=false;renderAll();document.querySelector('.learning-scroll').scrollTop=0;}
function moveStep(delta){let m=Object.keys(topics).indexOf(state.module),s=state.step+delta;if(s<0){m--;s=4}if(s>4){m++;s=0}if(m>=0&&m<Object.keys(topics).length)selectStep(Object.keys(topics)[m],s)}
function setupExperiment(){state.params[state.module]={...defaults[state.module],...currentQuestion().setup};state.seed=42;$('advanced').open=(state.module==='gaussian'&&state.step<2)||(state.module==='classification'&&[1,3,4].includes(state.step));updateExperiment();toast('已设置本步骤的实验条件');}
function showRecords(){const p=current();if(state.module==='bayes'){const rows=bayesHistory(p,state.seed).slice(0,p.n+1);$('data-title').textContent='贝叶斯更新记录';$('data-content').innerHTML='<table><thead><tr>'+['观测次序 $n$','观测 $y_n$ / mm','权重 $K_n$','后验均值 / mm','后验标准差 / mm'].map(x=>'<th>'+rich(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r.n===p.n?'selected':'')+'"><td>'+r.n+'</td><td>'+(r.y===null?'—':tex(fmt(r.y,3)))+'</td><td>'+(r.k===null?'—':tex(fmt(r.k,3)))+'</td><td>'+tex(fmt(r.m,3))+'</td><td>'+tex(fmt(Math.sqrt(r.v),3))+'</td></tr>').join('')+'</tbody></table><p class="table-note">'+rich('第 $0$ 行是先验。每次更新把上一步的后验作为新的先验；观测噪声标准差保持不变。')+'</p>'}else{const d=regressionData(p,state.seed);$('data-title').textContent='同一组数据下的模型比较';$('data-content').innerHTML='<table><thead><tr>'+['阶数 $M$','训练 MSE','验证 MSE',T`$\|\mathbf w_{1:M}\|_2$`,'查看曲线'].map(x=>'<th>'+rich(x)+'</th>').join('')+'</tr></thead><tbody>'+Array.from({length:10},(_,degree)=>{const w=fit(d.train,degree,lambdaValue(p));return'<tr class="'+(degree===p.degree?'selected':'')+'"><td>'+degree+'</td><td>'+tex(fmt(mse(d.train,w),4))+'</td><td>'+tex(fmt(mse(d.valid,w),4))+'</td><td>'+tex(fmt(Math.hypot(...w.slice(1)),3))+'</td><td><button data-degree="'+degree+'">应用</button></td></tr>'}).join('')+'</tbody></table><p class="table-note">'+rich(T`所有行使用同一训练集、验证集、特征尺度和正则化强度。当前 $\lambda=${lambdaValue(p)===0?'0':Number((10**p.loglambda).toPrecision(3))}$。参数范数不包含截距。`)+'</p>'}$('data-dialog').showModal();}
document.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;if(b.dataset.module){selectStep(b.dataset.module,0);return}if(b.dataset.step!==undefined){selectStep(state.module,+b.dataset.step);return}if(b.dataset.preset!==undefined){Object.assign(current(),presetBank[state.module][+b.dataset.preset][1]);updateExperiment();return}if(b.dataset.setup){setupExperiment();return}if(b.dataset.close){$(b.dataset.close).close();return}if(b.dataset.degree!==undefined){current().degree=+b.dataset.degree;$('data-dialog').close();updateExperiment();return}
 switch(b.id){case'reset':state.params[state.module]={...defaults[state.module],...currentQuestion().setup};state.seed=42;updateExperiment();break;case'resample':state.seed+=97;updateExperiment();break;case'observe':current().n=Math.min(12,current().n+1);updateExperiment();break;case'compare':case'history':showRecords();break;case'previous':moveStep(-1);break;case'next':moveStep(1);break;case'understood':state.completed=state.completed.includes(state.module)?state.completed.filter(x=>x!==state.module):[...state.completed,state.module];save();renderNav();break;case'chart-tab':state.view='chart';setTabs();renderPlot();break;case'math-tab':state.view='math';setTabs();break;case'learn-tab':state.tab='learn';setTabs();break;case'quiz-tab':state.tab='quiz';setTabs();break;case'check-answer':{const q=currentQuestion(),a=state.answers[q.id];if(a?.selected!==undefined){a.checked=true;renderQuiz();$('check-answer').focus()}break}case'sources':$('source-dialog').showModal();break;case'theme':state.dark=!state.dark;document.documentElement.classList.toggle('dark',state.dark);save();renderPlot();break;}
});
document.addEventListener('input',e=>{const key=e.target.dataset.param;if(!key)return;current()[key]=+e.target.value;updateExperiment();});
document.addEventListener('change',e=>{if(e.target.name!=='quiz-answer')return;const q=currentQuestion();state.answers[q.id]={selected:+e.target.value,checked:false};$('check-answer').disabled=false;$('quiz-feedback').innerHTML='';document.querySelectorAll('.quiz-option').forEach(el=>el.classList.remove('correct','wrong'));});
document.addEventListener('keydown',e=>{if(e.target.getAttribute?.('role')==='tab'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();const ids=e.target.id.endsWith('-tab')&&['chart-tab','math-tab'].includes(e.target.id)?['chart-tab','math-tab']:['learn-tab','quiz-tab'];const next=ids.find(id=>id!==e.target.id);$(next).click();$(next).focus();return}if(e.target.closest('input,button,summary,dialog')||e.ctrlKey||e.metaKey||e.altKey)return;if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();moveStep(e.key==='ArrowLeft'?-1:1)}});
let resizeFrame;new ResizeObserver(()=>{cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(renderPlot)}).observe($('plot-area'));
// ---- Module 4: binary classification (PRML 1.5 decision theory; 4.2 generative sigmoid; 4.3.2 logistic regression).
// Data model: x | C1 ~ N(gap, sigma^2) ("contact"), x | C2 ~ N(0, sigma^2) ("no contact"); P(C1)=prior.
const softplus=z=>Math.max(z,0)+Math.log1p(Math.exp(-Math.abs(z)));
const sigmoid=a=>a>=0?1/(1+Math.exp(-a)):Math.exp(a)/(1+Math.exp(a));
// Standard normal CDF from the Numerical Recipes erfc approximation (|relative error| < 1.2e-7).
function normCdf(z){const u=Math.abs(z)/Math.SQRT2,t=1/(1+.5*u),y=t*Math.exp(-u*u-1.26551223+t*(1.00002368+t*(.37409196+t*(.09678418+t*(-.18628806+t*(.27886807+t*(-1.13520398+t*(1.48851587+t*(-.82215223+t*.17087277)))))))))/2;return z>=0?1-y:y}
// Exact posterior parameters under the shared-variance Gaussian model (PRML 4.66-4.67, 1D).
function classTheory(p){const m1=p.gap,m2=0,v=p.sigma*p.sigma,w=(m1-m2)/v,w0=-(m1*m1-m2*m2)/(2*v)+Math.log(p.prior/(1-p.prior)),xstar=(Math.log(p.threshold/(1-p.threshold))-w0)/w,miss=p.prior*normCdf((xstar-m1)/p.sigma),falseAlarm=(1-p.prior)*(1-normCdf((xstar-m2)/p.sigma));return{m1,m2,w,w0,xstar,miss,falseAlarm}}
function classData(p,seed){const r=rng(seed+313),n1=clamp(Math.round(p.n*p.prior),1,p.n-1),data=[];for(let i=0;i<p.n;i++){const t=i<n1?1:0;data.push({x:(t?p.gap:0)+p.sigma*normal(r),t,j:r()})}return data}
// Mean cross-entropy, computed from a=wx+w0 with softplus so that no probability is clipped.
const crossEntropy=(data,w,w0)=>data.reduce((s,q)=>{const a=w*q.x+w0;return s+(q.t?softplus(-a):softplus(a))},0)/data.length;
const classSeparable=data=>{const x1=data.filter(q=>q.t).map(q=>q.x),x2=data.filter(q=>!q.t).map(q=>q.x);return Math.max(...x2)<Math.min(...x1)||Math.max(...x1)<Math.min(...x2)};
// Newton (IRLS) for E(w0,w)=sum CE + (lambda/2) w^2; the bias w0 is not penalized. 2x2 systems solved by Cramer's rule.
function logisticFit(data,lambda){if(lambda===0&&classSeparable(data))return{finite:false,separable:true};let w0=0,w=0;const obj=(a,b)=>data.reduce((s,q)=>{const z=b*q.x+a;return s+(q.t?softplus(-z):softplus(z))},0)+lambda*b*b/2;let E=obj(w0,w),iter=0;for(;iter<100;iter++){let g0=0,g1=lambda*w,h00=0,h01=0,h11=lambda;for(const q of data){const y=sigmoid(w*q.x+w0),r=y*(1-y),e=y-q.t;g0+=e;g1+=e*q.x;h00+=r;h01+=r*q.x;h11+=r*q.x*q.x}const det=h00*h11-h01*h01;if(!(det>0))break;const d0=(h11*g0-h01*g1)/det,d1=(h00*g1-h01*g0)/det;let step=1,a=w0-d0,b=w-d1,En=obj(a,b);while(En>E+1e-12&&step>1e-6){step/=2;a=w0-step*d0;b=w-step*d1;En=obj(a,b)}w0=a;w=b;const done=Math.abs(step*d0)+Math.abs(step*d1)<1e-10;E=En;if(done)break}return{finite:true,separable:classSeparable(data),w,w0,iter,E}}
const classLambda=p=>p.loglambda<=-6?0:10**p.loglambda;
defaults.classification={gap:2,sigma:.6,threshold:.5,prior:.5,n:120,loglambda:-6};
topics.classification={name:'二分类与 logistic 回归',source:'PDF 第 31–33、221–223、231–233 页',steps:['两类读数的分布','后验为何是 S 形','阈值与错判代价','用交叉熵拟合','完全可分时的陷阱']};
state.params.classification=structuredClone(defaults.classification);
controlSpecs.classification=[['gap','类均值差 $\\mu_1-\\mu_2$',.4,5,.1,1,'N'],['sigma','共同标准差 $\\sigma$',.3,2,.05,2,'N'],['threshold','判定阈值 $\\tau$',.05,.95,.01,2,''],['prior','先验 $\\pi_1=P(C_1)$',.1,.9,.05,2,''],['n','样本数 $N$',20,400,10,0,''],['loglambda','拟合正则化 $\\lambda$',-6,1,.25,2,'lambda6']];
presetBank.classification=[['重叠明显',{gap:.8,sigma:.6}],['容易区分',{gap:3,sigma:.5}],['少量样本',{n:20}]];
lessons.classification=[
 {title:'两类读数，各有自己的分布',p:[T`现在要用一个读数 $x$ 判断类别。设 $C_1$ 表示“已接触”，$C_2$ 表示“未接触”。每一类读数都有自己的分布 $p(x\mid C_k)$；这里假设两类都是方差相同的高斯分布。`,T`先验 $\pi_1=P(C_1)$ 表示读数到来之前处于接触状态的比例。图中两条曲线画的是 $\pi_k\,p(x\mid C_k)$，即联合密度 $p(x,C_k)$；两条曲线下的面积分别等于 $\pi_1$ 和 $\pi_2=1-\pi_1$。`],example:{title:'例子：同一个读数，两类都可能出现',p:[T`设 $x$ 是扣除零偏后的法向力读数。未接触时读数围绕 $0\,\mathrm{N}$ 波动，接触时围绕 $2\,\mathrm{N}$，两类标准差都是 $0.6\,\mathrm{N}$。`,T`一个 $1.0\,\mathrm{N}$ 的读数恰好在两类中间，两类都可能产生它。单看这个读数不能确定类别，需要比较两类产生它的可能性。`]},eq:[T`x\mid C_k\sim\mathcal N(\mu_k,\sigma^2)`,T`P(C_1)=\pi_1,\qquad P(C_2)=\pi_2=1-\pi_1`],terms:[T`本页取 $\mu_2=0\,\mathrm{N}$，滑块调节 $\mu_1-\mu_2$。比值 $(\mu_1-\mu_2)/\sigma$ 越大，两类重叠越少。曲线纵轴单位是 $\mathrm{N}^{-1}$，图底部的短竖线是生成的样本；样本按先验比例分配到两类，再在各类内随机抽取读数。`],try:'把类均值差从 2 调到 0.8，或把标准差调大，观察两条曲线的重叠区域。',deeper:'真实的力读数可能有拖尾、温漂，并随接触刚度和速度改变。同方差高斯是为了得到可以推导的教学模型，使用前需要用实际数据检查。'},
 {title:'后验概率为什么是一条 S 形曲线？',p:[T`贝叶斯定理给出 $p(C_1\mid x)$。把它改写后，后验是 logistic sigmoid 函数 $\sigma(a)$，其中 $a$ 是“先验 × 似然”之比的对数，也就是对数几率。`,T`两类方差相同时，两个高斯指数中的 $x^2$ 项互相抵消，$a$ 变成 $x$ 的线性函数 $wx+w_0$。所以后验曲线是一条 S 形曲线：$w$ 决定陡峭程度，$w_0$ 决定左右位置。`],example:{title:'具体算一次',p:[T`取 $\mu_1-\mu_2=2\,\mathrm{N}$、$\sigma=0.6\,\mathrm{N}$、$\pi_1=0.5$：$w=2/0.36\approx5.56\,\mathrm{N}^{-1}$，$w_0=-2^2/(2\times0.36)\approx-5.56$。`,T`于是 $x=1.0\,\mathrm{N}$ 时 $a=0$，后验为 $0.5$；$x=1.3\,\mathrm{N}$ 时 $a\approx1.67$，后验约为 $0.84$。`]},eq:[T`p(C_1\mid x)=\frac{p(x\mid C_1)\pi_1}{p(x\mid C_1)\pi_1+p(x\mid C_2)\pi_2}`,T`=\sigma(a)=\frac1{1+e^{-a}}`,T`a=\ln\frac{p(x\mid C_1)\pi_1}{p(x\mid C_2)\pi_2}`,T`a=wx+w_0,\qquad w=\frac{\mu_1-\mu_2}{\sigma^2}`,T`w_0=-\frac{\mu_1^2-\mu_2^2}{2\sigma^2}+\ln\frac{\pi_1}{\pi_2}`],terms:[T`$a$ 没有单位，$w$ 的单位是 $\mathrm{N}^{-1}$。这是 PRML 4.57 与 4.65–4.67 式的一维形式（笔记第 221–223 页）。图中的点是样本，纵坐标 $1$ 为接触、$0$ 为未接触，并加了少量上下抖动以免重叠。`],try:'展开更多参数，只改变先验，观察曲线左右平移、陡峭程度不变；再改变标准差，观察陡峭程度变化。',deeper:'若两类方差不同，$x^2$ 项不再抵消，$a$ 是 $x$ 的二次函数，后验可能在两侧都偏向方差较大的那一类，判定区域不再只有一条分界线。'},
 {title:'阈值放在哪里，取决于哪种错误更贵',p:[T`后验只给出概率，判定还要选一个阈值 $\tau$：当 $p(C_1\mid x)\ge\tau$ 时判为接触。两类错误代价相同时，$\tau=0.5$ 使错判概率最小，对应两条联合密度曲线的交点。`,T`若“已接触却判为未接触”（漏判）的代价是 $L_{\mathrm{FN}}$，“未接触却判为接触”（误报）的代价是 $L_{\mathrm{FP}}$，期望代价最小的阈值是 $\tau^\ast=L_{\mathrm{FP}}/(L_{\mathrm{FP}}+L_{\mathrm{FN}})$。漏判越贵，阈值越低。`],example:{title:'例子：漏判的代价是误报的 4 倍',p:[T`此时 $\tau^\ast=1/(1+4)=0.2$。沿用上一步的数值，判定边界从 $x^\ast=1.00\,\mathrm{N}$ 左移到约 $0.75\,\mathrm{N}$：漏判减少，误报增加。`,T`代价比由任务决定。这里的 $4$ 只是演算用的数字，不是装配中的推荐值。`]},eq:[T`\text{判为 }C_1\iff p(C_1\mid x)\ge\tau`,T`\iff x\ge x^\ast`,T`x^\ast=\frac{\ln\frac{\tau}{1-\tau}-w_0}{w}`,T`\tau^\ast=\frac{L_{\mathrm{FP}}}{L_{\mathrm{FP}}+L_{\mathrm{FN}}}`],terms:[T`紫色竖线是判定边界 $x^\ast$（本页 $w>0$）。图下方的漏判率与误报率是按模型算出的理论概率 $P(x<x^\ast,C_1)$ 与 $P(x\ge x^\ast,C_2)$，括号内是当前样本中的实际个数。依据：笔记第 31–32 页（PRML 1.5.1–1.5.2 节）。`],try:'把阈值从 0.5 降到 0.2，观察判定边界左移，并比较图下方漏判率与误报率的变化。',deeper:'对后验接近 0.5 的读数，也可以暂不判定，例如再测一次或降低速度后再判断。这对应 PRML 1.5.3 节的拒绝选项（笔记第 32 页）。'},
 {title:'不知道两类分布时，直接学习 w',p:[T`实际中往往不知道 $\mu_k$ 和 $\sigma$。可以直接假设 $p(C_1\mid x)=\sigma(wx+w_0)$，用带标签的数据估计 $w$ 和 $w_0$。这就是判别式的 logistic 回归。`,T`标签 $t_n\in\{0,1\}$ 服从伯努利分布，负对数似然就是交叉熵。它对自信的错误惩罚很重。交叉熵是参数的凸函数；最小值存在时，可以用牛顿法求出。`],example:{title:'例子：自信地判错，代价很高',p:[T`一个接触样本 $t=1$：模型给出 $y=0.9$ 时损失为 $-\ln0.9\approx0.105$；给出 $y=0.1$ 时损失为 $-\ln0.1\approx2.303$。`,T`本页数据由第 1 步的高斯模型生成，所以可以把估计值 $\hat w,\hat w_0$ 与理论值 $w,w_0$ 直接比较。`]},eq:[T`\begin{aligned}E&=-\sum_n\bigl[t_n\ln y_n\\&\qquad+(1-t_n)\ln(1-y_n)\bigr]\end{aligned}`,T`y_n=\sigma(wx_n+w_0)`,T`\frac{\partial E}{\partial w}=\sum_n(y_n-t_n)\,x_n`,T`\frac{\partial E}{\partial w_0}=\sum_n(y_n-t_n)`],terms:[T`虚线是从当前样本拟合的 logistic 曲线，实线是理论后验。PRML 4.90–4.91 式（笔记第 231–232 页）。图下方显示的交叉熵是除以 $N$ 后的平均值。`],try:'展开更多参数，把样本数从 40 增加到 400，比较估计值与理论值、虚线与实线的差距。',deeper:T`判别式模型只有 $2$ 个参数，也不要求类条件分布是高斯。生成式方法要估计每类的均值、共同方差和先验，但得到 $p(x\mid C_k)$ 后还可以做异常读数检测（笔记第 32–33 页）。哪种更好取决于假设是否成立和数据量。`},
 {title:'两类完全分开，反而估不出 w',p:[T`如果训练样本在读数上完全分开，任何落在空隙里的分界都能把样本全部分对。此时保持分界位置不变、把 $w$ 和 $w_0$ 同比例放大，交叉熵会一直下降、趋近于 $0$。极大似然没有有限解，拟合曲线趋向阶跃函数。`,T`给 $w$ 加上惩罚 $\frac\lambda2w^2$（不惩罚 $w_0$）就能得到有限解。$\lambda$ 越小，$\hat w$ 越大、曲线越陡。`],example:{title:'例子：20 次干净的试验',p:[T`取类均值差 $3\,\mathrm{N}$、$\sigma=0.5\,\mathrm{N}$、$N=20$，当前样本完全分开。理论后验仍然是一条有限斜率的 S 形曲线（$w=12\,\mathrm{N}^{-1}$），新读数仍可能落在两类之间。`,T`令 $\lambda=0$，页面不再显示估计曲线，因为不存在有限的极大似然解。加入正则化后，再逐渐减小 $\lambda$，观察 $\hat w$ 变大。`]},eq:[T`E_\lambda(w,w_0)=E(w,w_0)+\frac\lambda2w^2`],terms:[T`笔记第 233 页（PRML 4.3.2 节）讨论了线性可分时极大似然的这一缺陷。本页对总和形式的 $E$ 加惩罚，$\lambda$ 的数值依赖于读数的单位和尺度。`],try:T`点击“设置实验条件”得到完全分开的数据，再把正则化从 $0.1$ 逐步减小到 $0$，观察 $\hat w$。`,deeper:'训练样本完全分开，不代表新样本也能完全分对，常见原因只是样本太少。过陡的曲线会在新工况下非常自信地判错，正则化强度应当用独立验证数据选择。'}
];
quizBank.classification=[
 question(T`两类读数的分布曲线重叠得越多，说明什么？`,[[T`读数本身越精确`,T`精度由 $\sigma$ 描述；重叠多可能是 $\sigma$ 大，也可能是类均值差小。`],[T`单个读数越难判断类别`,T`重叠区内的读数在两类下都可能出现，任何判定规则在那里都会有一定的错判概率。`],[T`接触状态的先验比例越大`,T`先验改变曲线的高度和面积，不是重叠程度的直接原因。`],[T`分类器训练得不好`,T`即使用真实后验做判定，重叠区域仍然会产生错判，这是数据本身的限制。`]],1,T`比较类均值差与标准差：两类中心相隔几个标准差？`,T`把类均值差从 $2$ 调到 $0.8\,\mathrm{N}$，观察重叠区域变大。`,{gap:2,sigma:.6,threshold:.5,prior:.5,n:120,loglambda:-6}),
 question(T`保持类均值差和 $\sigma$ 不变，把先验 $\pi_1$ 从 $0.5$ 增大到 $0.8$。后验曲线怎样变化？`,[[T`向左平移，陡峭程度不变`,T`$w_0$ 增加 $\ln4\approx1.39$，而 $w$ 不变，所以曲线向左平移 $1.39/w$，陡峭程度不变。`],[T`变得更陡，位置不变`,T`陡峭程度由 $w=(\mu_1-\mu_2)/\sigma^2$ 决定，与先验无关。`],[T`向右平移，陡峭程度不变`,T`先验更偏向接触时，同一读数的接触后验变大，曲线应向左移。`],[T`完全不变`,T`先验出现在 $w_0$ 的 $\ln(\pi_1/\pi_2)$ 项中，会改变曲线位置。`]],0,T`先验出现在 $w$ 还是 $w_0$ 里？`,T`展开更多参数，把 $\pi_1$ 从 $0.5$ 调到 $0.8$，观察后验 $0.5$ 对应的读数向左移动。`,{gap:2,sigma:.6,threshold:.5,prior:.5,n:120,loglambda:-6}),
 question(T`若漏判接触的代价是误报的 $4$ 倍，期望代价最小的后验阈值 $\tau$ 是多少？`,[[T`$0.8$`,T`漏判更贵时应更容易判为接触，阈值应低于 $0.5$。`],[T`$0.5$`,T`$0.5$ 只在两类错误代价相同时最优。`],[T`$0.2$`,T`$\tau^\ast=L_{\mathrm{FP}}/(L_{\mathrm{FP}}+L_{\mathrm{FN}})=1/(1+4)=0.2$。`],[T`$0.25$`,T`$1/4$ 是两种代价之比，不是阈值；阈值是 $1/(1+4)$。`]],2,T`当 $\tau\,L_{\mathrm{FN}}=(1-\tau)\,L_{\mathrm{FP}}$ 时，两种判定的期望代价相等。`,T`把阈值调到 $0.2$，比较图下方的漏判率与误报率。`,{gap:2,sigma:.6,threshold:.5,prior:.5,n:120,loglambda:-6}),
 question(T`logistic 回归的交叉熵 $E$ 对 $w$ 的梯度是什么？`,[[T`$\sum_n(y_n-t_n)\,x_n$`,T`$\sigma'(a)=\sigma(1-\sigma)$ 与交叉熵导数中的分母约掉，只剩误差乘以输入。`],[T`$\sum_n(y_n-t_n)\,y_n(1-y_n)\,x_n$`,T`这是平方误差配合 sigmoid 时的梯度；交叉熵的梯度里这个因子被约掉了。`],[T`$\sum_n(y_n-t_n)$`,T`这是对 $w_0$ 的梯度，对 $w$ 还要乘以 $x_n$。`],[T`$-\sum_n t_n\,x_n\ln y_n$`,T`这只是损失中一项的形式，不是梯度。`]],0,T`先写出 $\mathrm dy/\mathrm da=y(1-y)$，再对交叉熵的两项分别求导。`,T`梯度公式不能用滑块直接验证。可在“公式推演”中查看推导；增加样本数时，用它求出的估计曲线会靠近理论后验。`,{gap:2,sigma:.6,threshold:.5,prior:.5,n:40,loglambda:-6}),
 question(T`训练数据完全线性可分、不加正则化时，logistic 回归的极大似然估计会怎样？`,[[T`得到唯一的有限最优 $w$`,T`同比例放大 $w$ 和 $w_0$ 总能让交叉熵继续下降，不存在有限的最小点。`],[T`$|w|$ 趋于无穷，曲线趋近阶跃`,T`交叉熵趋近 $0$ 但取不到，最优解不存在；需要正则化、先验或更多数据。`],[T`$w$ 趋于 $0$，曲线变平`,T`$w=0$ 时所有样本的后验都是常数，交叉熵反而更大。`],[T`交叉熵停在某个正的最小值`,T`完全可分时交叉熵可以无限接近 $0$。`]],1,T`若所有样本都已分对，把 $w$ 和 $w_0$ 同时加倍（分界位置不变），每个样本的 $y_n$ 会离标签更近还是更远？`,T`点击“设置实验条件”，把正则化从 $0.1$ 逐步减小到 $0$，观察 $\hat w$ 的变化。`,{gap:3,sigma:.5,threshold:.5,prior:.5,n:20,loglambda:-1})
];
quizBank.classification.forEach((q,i)=>q.id='classification-'+i);
derivations.classification=[['把贝叶斯定理写成 sigmoid',T`p(C_1\mid x)=\frac1{1+\exp(-a)},\quad a=\ln\frac{p(x\mid C_1)\pi_1}{p(x\mid C_2)\pi_2}`,T`分子分母同除以 $p(x\mid C_1)\pi_1$ 即可得到。$a$ 是两类后验之比的对数（对数几率）。`],['代入同方差高斯',T`a=\frac{\mu_1-\mu_2}{\sigma^2}x-\frac{\mu_1^2-\mu_2^2}{2\sigma^2}+\ln\frac{\pi_1}{\pi_2}`,T`两类的 $-x^2/(2\sigma^2)$ 相同，相减后抵消，所以 $a$ 对 $x$ 是线性的。`],['从阈值得到判定边界',T`\sigma(a)\ge\tau\iff a\ge\ln\frac{\tau}{1-\tau}\iff x\ge x^\ast`,T`sigmoid 单调递增；本页 $\mu_1>\mu_2$，因此 $w>0$，不等号方向不变。`],['交叉熵的梯度',T`\frac{\partial E}{\partial w}=\sum_n\Bigl(-\frac{t_n}{y_n}+\frac{1-t_n}{1-y_n}\Bigr)y_n(1-y_n)x_n=\sum_n(y_n-t_n)x_n`,T`用到 $\sigma'(a)=\sigma(a)\bigl(1-\sigma(a)\bigr)$。`],['牛顿法与正则化',T`\mathbf H=\sum_n y_n(1-y_n)\boldsymbol\phi_n\boldsymbol\phi_n^{\mathsf T}+\lambda\begin{pmatrix}0&0\\0&1\end{pmatrix},\quad\boldsymbol\phi_n=\begin{pmatrix}1\\x_n\end{pmatrix}`,T`每步用 $\mathbf H$ 和梯度解一个 $2\times2$ 线性方程组，并在目标上升时缩短步长。$\lambda=0$ 且数据完全可分时，页面不报告估计值。`]];
assemblyConnections.classification=[
 {title:'用一个力读数判断是否已经接触',body:[T`接近孔口时，法向力读数在未接触状态下也有噪声和零偏残差，接触后读数整体偏大。两类分布重叠的区域，就是单凭这个读数难以判定的区域。`,T`本页的两类高斯分布是教学假设。实际使用前，应在相同速度、姿态和工件条件下分别采集未接触与已接触的数据，检查分布形状与方差是否接近。`],more:[['不止一个传感器',T`把力、位移和电流等组成向量 $\mathbf x$，同协方差高斯假设下后验仍是 $\sigma(\mathbf w^{\mathsf T}\mathbf x+w_0)$，判定边界是一个超平面（PRML 4.65–4.66 式）。各量单位不同，需要先确定缩放方式。`],['分布会随工况改变',T`接触刚度、接近速度和温度都可能改变两类读数的中心与宽度。用一种工况估计的边界，换工况后需要重新检查。`]]},
 {title:'先验比例可以来自任务阶段',body:[T`离孔口还远时，接触的可能性很小，$\pi_1$ 应取小值；接近孔口时，$\pi_1$ 变大。同一个 $1\,\mathrm{N}$ 读数，在两个阶段的接触后验可以不同。`,T`先验应当有依据，例如来自位置估计或历史数据，而不是为了让判定结果“看起来对”而随意调整。`],more:[['作为先验，还是作为输入',T`阶段信息既可以通过先验进入模型，也可以作为额外输入特征。两种做法的假设不同，需要用独立数据比较。`],['先验改变的是位置',T`在本模型中，先验只平移后验曲线，不改变陡峭程度。想让判定更“确定”，需要更好的读数（更大的类间距或更小的噪声）。`]]},
 {title:'阈值体现两种错误的后果',body:[T`漏判接触可能让机器人继续以接近速度运动，导致接触力过大；误报接触可能过早切换到低速力控，使节拍变长。两种后果的代价不同，阈值就不应固定为 $0.5$。`,T`本页演示的是阈值与代价比之间的数学关系。真实的代价比和安全限值需要由实验和安全规范确定，不能直接取页面中的数值。`],more:[['暂不判定也是一种选择',T`后验在 $0.5$ 附近时，可以先减速或再采集一个读数，而不是立即切换控制模式。这对应 PRML 1.5.3 节的拒绝选项。`],['阈值不能替代安全限制',T`即使判定正确，力控制仍需要独立的力和速度限制。分类结果只是切换策略的一个依据。`]]},
 {title:'直接从标注数据学习判定曲线',body:[T`logistic 回归只需要带标签的读数，不必先估计两类分布。关键是标签可靠：接触真值最好来自独立的测量，例如位移突变或电接触信号，而不是由同一个力读数自己判定。`,T`标签错误会使估计的曲线变平或偏移。采集数据时，应记录每个标签的来源和可信程度。`],more:[['按工况划分训练与验证',T`和回归模块一样，验证数据应来自没有参与训练的完整接近过程，不能把同一次接触的相邻读数拆到两边。`],['生成式模型的额外用途',T`估计出 $p(x\mid C_k)$ 后，可以发现两类都不太可能产生的读数，提示传感器异常或未建模的接触状态（笔记第 32–33 页）。`]]},
 {title:'几次试验就完全分开，不代表边界可靠',body:[T`少量干净的试验数据常常完全可分。不加正则化时，拟合出的 $w$ 会非常大，曲线近似阶跃，对新工况中的中间读数也给出接近 $0$ 或 $1$ 的概率。`,T`可以加入正则化，或采集覆盖更多工况、特别是接近边界的数据，并在独立数据上检查概率是否校准，即预测概率为 $0.8$ 的读数中，约有 $80\%$ 确实处于接触。`],more:[['过度自信比不确定更危险',T`交叉熵对自信的错误惩罚很重。若新工况中出现被判为“几乎不可能接触”的接触，说明模型需要更新。`],['用独立数据选择正则化',T`$\lambda$ 是超参数，应在验证数据上选择，最终性能在未参与选择的测试数据上报告。`]]}
];
function classificationPlot(){
 const p=current(),th=classTheory(p),data=classData(p,state.seed),step=state.step,blue=color('blue'),orange=color('orange'),teal=color('teal'),purple=color('purple'),ink=color('ink');
 const xmin=-3.5*p.sigma,xmax=p.gap+3.5*p.sigma;let f,h,legend='',r='';
 const fitResult=step>=3?logisticFit(data,classLambda(p)):null;
 if(step===0){
  const v=p.sigma*p.sigma,peak=Math.max(p.prior,1-p.prior)/Math.sqrt(2*PI*v);f=frame(xmin,xmax,0,peak*1.18,T`x\,/\,\mathrm{N}`,T`\pi_k\,p(x\mid C_k)\,/\,\mathrm N^{-1}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  for(const [m,pi,col] of [[th.m2,1-p.prior,orange],[th.m1,p.prior,blue]]){const pts=Array.from({length:400},(_,i)=>{const x=xmin+(xmax-xmin)*i/399;return[X(x),Y(pi*pdf(x,m,v))]});h+='<polygon points="'+[[X(xmin),Y(0)],...pts,[X(xmax),Y(0)]].map(a=>a.map(z=>fmt(z,2)).join(',')).join(' ')+'" fill="'+col+'" fill-opacity=".08"/>'+polyline(pts,col,2.3)}
  h+=data.map(q=>'<line x1="'+X(q.x)+'" x2="'+X(q.x)+'" y1="'+f.B+'" y2="'+(f.B-9)+'" stroke="'+(q.t?blue:orange)+'" stroke-width="1.2" opacity=".55"/>').join('')+'</g>';
  legend=legendItem(T`接触 $C_1$：$\pi_1p(x\mid C_1)$`,blue)+legendItem(T`未接触 $C_2$：$\pi_2p(x\mid C_2)$`,orange)+'<span>底部短竖线：样本</span>';
  const n1=data.filter(q=>q.t).length;r=readout('类间距 / 标准差',T`(\mu_1-\mu_2)/\sigma=${fmt(p.gap/p.sigma,2)}`)+readout('样本数（接触 / 未接触）',T`${n1}\,/\,${data.length-n1}`);
 }else{
  f=frame(xmin,xmax,-.08,1.08,T`x\,/\,\mathrm{N}`,T`p(C_1\mid x)`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  if(step>=2)h+='<line x1="'+X(xmin)+'" x2="'+X(xmax)+'" y1="'+Y(p.threshold)+'" y2="'+Y(p.threshold)+'" stroke="'+purple+'" stroke-dasharray="2 4"/>';
  h+=polyline(Array.from({length:400},(_,i)=>{const x=xmin+(xmax-xmin)*i/399;return[X(x),Y(sigmoid(th.w*x+th.w0))]}),teal,2.4);
  if(fitResult&&fitResult.finite)h+=polyline(Array.from({length:400},(_,i)=>{const x=xmin+(xmax-xmin)*i/399;return[X(x),Y(sigmoid(fitResult.w*x+fitResult.w0))]}),ink,1.8,'6 4');
  h+=data.map(q=>dot(X(q.x),Y(q.t+(q.j-.5)*.07),2.6,q.t?blue:orange,.6)).join('');
  if(step>=2&&th.xstar>xmin&&th.xstar<xmax)h+='<line class="decision-boundary" x1="'+X(th.xstar)+'" x2="'+X(th.xstar)+'" y1="'+f.U+'" y2="'+f.B+'" stroke="'+purple+'" stroke-width="1.6" stroke-dasharray="5 4"/>';
  h+='</g>';if(step>=2&&th.xstar>xmin&&th.xstar<xmax)h+=svgMath(clamp(X(th.xstar)-60,f.L,f.R-120),4,120,28,T`x^\ast=${fmt(th.xstar,2)}\,\mathrm N`);
  legend=legendItem('理论后验',teal)+legendItem(T`接触样本（$t=1$）`,blue,'point')+legendItem(T`未接触样本（$t=0$）`,orange,'point');
  if(step>=2)legend+=legendItem(T`阈值 $\tau$ 与判定边界 $x^\ast$`,purple,'dashed');
  if(step>=2&&!(th.xstar>xmin&&th.xstar<xmax))legend+='<span>判定边界在显示范围之外</span>';
  if(step>=3)legend+=fitResult.finite?legendItem('由样本拟合的曲线',ink,'dashed'):'<span>'+rich(T`样本完全可分且 $\lambda=0$：极大似然没有有限解，不显示拟合曲线`)+'</span>';
  if(step===1)r=readout('斜率参数',T`w=${fmt(th.w,2)}\,\mathrm N^{-1}`)+readout('偏置',T`w_0=${fmt(th.w0,2)}`)+readout('后验为 0.5 的读数',T`x=${fmt(-th.w0/th.w,2)}\,\mathrm N`);
  else if(step===2){const miss=data.filter(q=>q.t&&q.x<th.xstar).length,fa=data.filter(q=>!q.t&&q.x>=th.xstar).length;r=readout('判定边界',T`x^\ast=${fmt(th.xstar,2)}\,\mathrm N`)+readout('漏判率（样本个数）',T`${fmt(100*th.miss,1)}\%\;(${miss})`)+readout('误报率（样本个数）',T`${fmt(100*th.falseAlarm,1)}\%\;(${fa})`)}
  else if(fitResult.finite)r=readout('估计 / 理论 斜率',T`\hat w=${fmt(fitResult.w,2)}\,/\,${fmt(th.w,2)}\,\mathrm N^{-1}`)+readout('估计 / 理论 偏置',T`\hat w_0=${fmt(fitResult.w0,2)}\,/\,${fmt(th.w0,2)}`)+readout('平均交叉熵（拟合 / 理论）',T`${fmt(crossEntropy(data,fitResult.w,fitResult.w0),3)}\,/\,${fmt(crossEntropy(data,th.w,th.w0),3)}`);
  else r=readout('估计斜率',T`\hat w\to\infty`)+readout('理论斜率',T`w=${fmt(th.w,2)}\,\mathrm N^{-1}`)+readout('样本是否完全可分',T`\text{是}`);
  if(step===4&&fitResult.finite)r+=readout('样本是否完全可分',fitResult.separable?T`\text{是}`:T`\text{否}`);
 }
 return{f,h,legend,r};
}
document.documentElement.classList.toggle('dark',state.dark);renderAll();
// Exposed pure computations and state enable reproducible offline checks.
globalThis.PRML={state,lessons,quizBank,derivations,controlSpecs,assemblyConnections,gaussianGeometry,GAUSS95,mathErrors,tex,rich,selectStep,setupExperiment,renderPlot,updateExperiment,renderQuiz,showRecords,frame,gaussSamples,eigen2,bayesHistory,regressionData,fit,predict,mse,lambdaValue,classTheory,classData,logisticFit,crossEntropy,classSeparable,normCdf,sigmoid,classLambda,topics,defaults,getGeometry:()=>lastGeometry};

