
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
const state={module:'gaussian',step:0,params:structuredClone(defaults),seed:42,view:'chart',tab:'learn',answers:{},completed:Array.isArray(saved.completed)?saved.completed:[],dark:!!saved.dark,aidOpen:!!saved.aidOpen,chartPin:saved.chartPin!==false,groupOpen:{},navOpen:false};
const current=()=>state.params[state.module], currentQuestion=()=>quizBank[state.module][state.step];
const lambdaValue=p=>p.loglambda<=-8?0:10**p.loglambda;
function save(){try{localStorage.setItem('prml-explorer-v1',JSON.stringify({completed:state.completed,dark:state.dark,module:state.module,step:state.step,aidOpen:state.aidOpen,chartPin:state.chartPin}))}catch{}}
// Every step has its own address (#module/step) so a page can be bookmarked or shared; the last position is also remembered.
function parseHash(){try{const m=/^#([a-z]+)\/([1-5])$/.exec(location.hash||'');return m&&topics[m[1]]?[m[1],+m[2]-1]:null}catch{return null}}
function syncHash(){try{const h='#'+state.module+'/'+(state.step+1);if(location.hash!==h)history.replaceState(null,'',h)}catch{}}
let toastTimer;function toast(s){$('toast').textContent=s;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,2600)}
function renderNav(){
 const keys=Object.keys(topics),done=id=>state.completed.includes(id);
 const topicHTML=id=>{const t=topics[id],on=id===state.module,pre=(TOPIC_PRE[id]||[]).filter(k=>topics[k]);return '<div class="topic-group"><button class="topic '+(on?'active ':'')+(done(id)?'completed':'')+'" data-module="'+id+'" aria-current="'+(on?'true':'false')+'"><span class="number">'+(done(id)?'✓':String(keys.indexOf(id)+1).padStart(2,'0'))+'</span><span>'+t.name+'</span></button>'+(on?(pre.length?'<p class="topic-pre">建议先学：'+pre.map(k=>'<button class="pre-link" data-module="'+k+'">'+(done(k)?'✓ ':'')+topics[k].name+'</button>').join('、')+'</p>':'')+'<div class="steps">'+t.steps.map((s,j)=>'<button class="step '+(j===state.step?'active':'')+'" data-step="'+j+'" aria-current="'+(j===state.step?'step':'false')+'"><b>'+(j+1)+'</b><span>'+s+'</span></button>').join('')+'</div>':'')+'</div>'};
 $('navigation').innerHTML=NAV_GROUPS.map(([name,all],g)=>{const ids=all.filter(k=>topics[k]),open=g in state.groupOpen?state.groupOpen[g]:ids.includes(state.module);return '<section class="nav-group'+(open?' open':'')+'"><button class="group-head" data-group="'+g+'" aria-expanded="'+open+'"><span>'+name+'</span><i>'+ids.filter(done).length+' / '+ids.length+'</i></button><div class="group-body"'+(open?'':' hidden')+'>'+ids.map(topicHTML).join('')+'</div></section>'}).join('');
 $('nav-toggle').innerHTML='<span><b>目录</b>'+String(keys.indexOf(state.module)+1).padStart(2,'0')+' '+topics[state.module].name+'</span><i>第 '+(state.step+1)+' / 5 步</i>';$('nav-toggle').setAttribute('aria-expanded',String(state.navOpen));$('nav-panel').classList.toggle('open',state.navOpen);
 $('progress').textContent=state.completed.filter(x=>topics[x]).length+' / '+Object.keys(topics).length+' 主题已理解';$('step-count').textContent=(state.step+1)+' / 5';$('experiment-title').textContent=topics[state.module].name;$('previous').disabled=state.step===0&&state.module==='gaussian';$('next').disabled=state.step===4&&state.module===Object.keys(topics).at(-1);$('next').textContent=state.step===4?'下一主题':'下一步';$('understood').textContent=state.completed.includes(state.module)?'✓ 已理解':'标记已理解';$('understood').classList.toggle('completed',state.completed.includes(state.module));
}
const controlSpecs={
 gaussian:[['sx','横向标准差 $\\sigma_x$',.3,2.5,.05,2,'mm'],['sy','纵向标准差 $\\sigma_y$',.3,2.5,.05,2,'mm'],['rho','相关系数 $\\rho$',-.95,.95,.05,2,''],['mx','横向均值 $\\mu_x$',-2,2,.1,1,'mm'],['my','纵向均值 $\\mu_y$',-2,2,.1,1,'mm'],['n','样本数 $N$',30,500,10,0,'']],
 bayes:[['s0','先验标准差 $\\sqrt{v_0}$',.2,2.5,.05,2,'mm'],['sn','观测噪声 $\\sigma$',.2,2,.05,2,'mm'],['n','观测数量 $n$',0,12,1,0,''],['m0','先验均值 $m_0$',-2,2,.1,1,'mm']],
 regression:[['degree','多项式阶数 $M$',0,9,1,0,''],['n','训练样本数 $N$',12,60,1,0,''],['loglambda','正则化 $\\lambda$',-8,2,.25,2,'lambda'],['noise','噪声标准差 $\\sigma$',.05,.6,.025,3,'']]
};
function controlValue(spec){const [key,,,,,digits,unit]=spec,p=current();if(unit==='lambda'||unit==='lambda6')return tex(p.loglambda<=(unit==='lambda'?-8:-6)?'0':T`10^{${fmt(p.loglambda,2).replace(/\.00$/,'')}}`);if(unit==='deg')return tex(fmt(p[key],digits)+T`^\circ`);if(unit==='pow10')return tex(fmt(10**p[key],2));if(unit==='iterint')return tex(String(nnK(p)));if(unit==='exp10')return tex(T`10^{${fmt(p[key],1).replace(/\.0$/,'')}}`);return tex(fmt(p[key],digits)+(unit==='mm'?T`\,\mathrm{mm}`:unit==='N'?T`\,\mathrm{N}`:''))}
// Sliders that can change what this step shows (chart, legend, readouts, current-concept box or hand-calculation table) in at
// least one configuration. Measured in Chromium by scripts/probe-controls.cjs; modules not listed use every slider in every step.
// A slider stays in its original place ("更多参数" or not), so lesson texts that say where to find it remain true.
const STEP_CONTROLS={info:['lt','lt','sig dl','sig mu','a eps'],beta:['a b n','a b n','n al','mu','a b'],kde:['lw n off','lw n x0','lw n','lw n','n K'],blr:['n','n','n x0','M','lna'],classification:['gap sigma prior n','gap sigma prior n','gap sigma threshold prior n','gap sigma threshold prior n loglambda','gap sigma threshold prior n loglambda'],lincls:['out','ang','t','t','k'],nn:['M logiter rate init n noise','M logiter rate init n noise','M logiter rate init n noise logeps','M logiter rate init n noise','M logiter rate init n noise'],gp:['logell n x0','logell logsn n noise','logell','logell logsn n x0 noise','logell logsn n noise'],svm:['theta sep','sep','logC spread','logC spread','logC logell'],rvm:['ell','ell it','la th','la q2 s','ell'],pgm:['pB pF','pB pF','','beta eta noise','J'],sumprod:['J node','J node cv','node','q','J'],gmm:['d pi1 s2 n','d pi1 x0 s2 n','iter d pi1 init s2 n','iter d pi1 init s2 n','d pi1 logsig s2 n'],vi:['m s x','rho','m s x','rho k','k N'],mcmc:['n d','n sq d','n h rho z0','n rho z0','n h d z0'],hmc:['w it','eps L','eps L','eps L smin','mu nc'],pca:['theta rho sx sy n','theta rho sx sy n','theta rho sx sy n','rho sx sy n logk','rho sx sy n'],ppca:['sig','sig it','sig','c','kc c'],hmm:['a sd','a n sd','a sd','a sd','a it sd'],kalman:['k q r','k q r logqf s0','k q r logqf s0','k q r logqf s0','q r logqf s0'],ens:['M boot','M boot','m flip','m flip','depth flip'],lt:['l delta','l logN delta','npts layout','h','l delta'],rl:['gamma slip','gamma k slip','gamma k slip','gamma n slip eps','gamma n slip'],ddpm:['t','t x0','t x0 e','t','t lam']};
function stepKeys(m=state.module,s=state.step){return STEP_CONTROLS[m]?STEP_CONTROLS[m][s].split(' ').filter(Boolean):controlSpecs[m].map(c=>c[0])}
const stepSpecs=()=>{const keep=stepKeys();return controlSpecs[state.module].filter(c=>keep.includes(c[0]))};
function renderControls(){const all=controlSpecs[state.module],keep=stepKeys(),on=c=>keep.includes(c[0]);const html=spec=>{const [key,raw,min,max,step]=spec,label=raw.replace(/（第 [^（）]*步）/g,'').replace(/，第 [^（）]*步）/g,'）');return '<div class="slider"><label for="param-'+key+'" class="slider-label"><span>'+rich(label)+'</span><output id="value-'+key+'" for="param-'+key+'">'+controlValue(spec)+'</output></label><input id="param-'+key+'" type="range" data-param="'+key+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+current()[key]+'" aria-label="'+esc(label.replace(/\$[^$]*\$/g,''))+'"></div>'};const basic=all.slice(0,3).filter(on),more=all.slice(3).filter(on);$('basic-controls').innerHTML=basic.map(html).join('')||(more.length?'':'<p class="no-controls">这一步的图是固定的，没有需要调的滑块。</p>');$('advanced-controls').innerHTML=more.map(html).join('');$('advanced').hidden=!more.length;if(more.length&&!basic.length)$('advanced').open=true;$('presets').innerHTML=presetBank[state.module].map((p,i)=>Object.keys(p[1]).some(k=>keep.includes(k)||!all.some(c=>c[0]===k))?'<button data-preset="'+i+'">'+p[0]+'</button>':'').join('');$('observe').hidden=state.module!=='bayes';$('compare').hidden=state.module!=='regression';$('resample').textContent=state.module==='bayes'?'换一组观测':'换一组样本';}
function syncControls(){for(const spec of stepSpecs()){const key=spec[0];$('param-'+key).value=current()[key];$('value-'+key).innerHTML=controlValue(spec)}$('observe').disabled=current().n>=12}
const presetBank={gaussian:[['独立两轴',{rho:0}],['正相关',{rho:.8}],['负相关',{rho:-.8}]],bayes:[['弱先验',{s0:2}],['强先验',{s0:.25}],['高噪声',{sn:1.8}]],regression:[['低阶模型',{degree:1,loglambda:-8}],['高阶模型',{degree:9,loglambda:-8}],['加入正则化',{degree:9,loglambda:-2}]]};
// Source references inside the running text ("笔记 2-006（第 55 页）") interrupt beginners. They are moved to a numbered list
// at the end of the step; the text keeps a small superscript number. Pure-citation brackets disappear from the sentence.
const CITE_PURE=/笔记|PRML|书中|公式|式|图|节|第|页|章|见|引用|对照|与|和|至|及|到|[\d\s.\-–—~+、，；,;:：()（）]/g,CITE_TOKEN=/笔记(?: ?\d+-\d+\+?(?:(?:[–\-、至 ]|和)+\d+-\d+)*(?:（第 ?[\d–\-、 ]+页）)?(?:和 ?\d+-\d+(?:（第 ?[\d–\-、 ]+页）)?)*|第 ?[\d–\-、 ]+页) ?/g;
const citeNo=n=>n<=20?String.fromCharCode(0x245F+ +n):'['+n+']';
function citeOut(s,notes){const mark=t=>{t=t.replace(/^[，；\s]+|[，；\s]+$/g,'');let i=notes.indexOf(t);if(i<0){notes.push(t);i=notes.length-1}return''+(i+1)+''},token=x=>x.replace(CITE_TOKEN,t=>'笔记'+mark(t));
 return String(s).replace(new RegExp('（([^（）]*笔记[^（）]*(?:（[^（）]*）[^（）]*)?)）|'+CITE_TOKEN.source,'g'),(all,inner)=>inner===undefined?token(all):inner.replace(CITE_PURE,'')===''?mark(inner):'（'+token(inner).replace(/(?<![\d\-–])\d{1,2}-\d{3}(?![\d\-–]) ?/g,id=>'笔记'+mark('笔记 '+id.trim()))+'）')}
function renderLesson(){const l=lessons[state.module][state.step],notes=[],C=a=>a.map(s=>citeOut(s,notes)),R=h=>h.replace(/(\d+)/g,(_,n)=>'<sup class="cite" title="'+esc(notes[n-1].replace(/\$/g,''))+'">'+citeNo(n)+'</sup>');$('learn-pane').innerHTML='<h2 class="lesson-title">'+l.title+'</h2>'+aidHTML()+'<div class="lesson-prose">'+R(paragraphs(C(l.p)))+'</div><div class="lesson-example"><h3>'+rich(l.example.title)+'</h3>'+R(paragraphs(C(l.example.p)))+'</div>'+(l.eq||[]).map(s=>'<div class="math-block">'+tex(s,true)+'</div>').join('')+(l.terms?'<div class="symbols">'+paragraphs(l.terms)+'</div>':'')+'<div id="current-concept"></div><div class="try-it"><strong>动手观察</strong><p>'+rich(l.try)+'</p><button data-setup="true">设置实验条件</button></div>'+assemblyHTML()+'<details class="lesson-deeper"><summary>再想深一步</summary><p>'+rich(l.deeper)+'</p></details><p class="lesson-source">对应笔记：'+topics[state.module].source+'</p>'+(notes.length?'<ol class="lesson-cites" aria-label="本步出处">'+notes.map((n,i)=>'<li><span>'+citeNo(i+1)+'</span>'+rich(n)+'</li>').join('')+'</ol>':'');renderCurrentConcept();}
function renderCurrentConcept(){const el=$('current-concept');if(!el)return;const p=current();el.innerHTML=state.module==='gaussian'&&state.step===2?'<div class="symbols"><p>当前协方差矩阵：</p></div><div class="math-block">'+tex(T`\boldsymbol\Sigma=\begin{pmatrix}${fmt(p.sx**2,3)}&${fmt(p.rho*p.sx*p.sy,3)}\\${fmt(p.rho*p.sx*p.sy,3)}&${fmt(p.sy**2,3)}\end{pmatrix}\,\mathrm{mm}^2`,true)+'</div>':'';}
function renderQuiz(){const q=currentQuestion(),a=state.answers[q.id]||{},checked=a.checked;let h='<fieldset class="quiz-prompt"><legend>'+rich(q.prompt)+'</legend>';q.options.forEach((o,i)=>{h+='<label class="quiz-option '+(checked&&i===q.correct?'correct':checked&&a.selected===i?'wrong':'')+'"><input type="radio" name="quiz-answer" value="'+i+'" '+(a.selected===i?'checked':'')+'><span class="option-letter">'+o.value+'</span><span>'+rich(o.label)+'</span></label>'});h+='</fieldset><div class="quiz-actions"><button class="primary" id="check-answer" '+(a.selected===undefined?'disabled':'')+'>检查答案</button><button data-setup="true">设置实验条件</button></div><details class="quiz-hint"><summary>给我一点提示</summary><p>'+rich(q.hint)+'</p></details><div id="quiz-feedback" aria-live="polite">';if(checked){const ok=a.selected===q.correct;h+='<div class="feedback '+(ok?'':'incorrect')+'"><strong>'+(ok?'回答正确':'再看一下：正确选项是 '+q.options[q.correct].value)+'</strong><p>'+rich(q.options[a.selected].feedback)+'</p>'+(!ok?'<p>'+rich(q.options[q.correct].feedback)+'</p>':'')+'<p class="verification">'+rich(q.verify)+'</p></div>'}h+='</div>';$('quiz-pane').innerHTML=h;}
function renderDerivations(){$('math-view').innerHTML=derivations[state.module].map(([title,eq,note],i)=>'<div class="derivation-step"><h3>'+(i+1)+'. '+title+'</h3><div class="math-block wrap-math">'+tex('\\displaystyle '+eq.replace(/\\mid(?![a-zA-Z])/g,'\\mid\\nobreak '))+'</div><p>'+rich(note)+'</p></div>').join('');}
function setTabs(){$('code-tab').hidden=!CODES[state.module];for(const [ids,value,active] of [[['chart','math','code'],state.view,'view'],[['learn','quiz'],state.tab,'tab']])for(const id of ids){const chosen=id===value,b=$(id+'-tab');b.setAttribute('aria-selected',String(chosen));b.tabIndex=chosen?0:-1;$(id==='chart'?'plot-view':id==='math'?'math-view':id==='code'?'code-view':id+'-pane').hidden=!chosen}miniSync()}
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
function renderPlot(){if(state.view!=='chart')return;try{const out=({gaussian:gaussianPlot,bayes:bayesPlot,regression:regressionPlot,classification:classificationPlot,descent:descentPlot,pca:pcaPlot,nn:nnPlot,gmm:gmmPlot,gp:gpPlot,svm:svmPlot,pgm:pgmPlot,vi:viPlot,mcmc:mcmcPlot,kalman:kalmanPlot,ens:ensPlot,lt:ltPlot,rl:rlPlot,ddpm:ddPlot,blr:blrPlot,info:infoPlot,beta:betaModPlot,kde:kdePlot,lincls:lcPlot,rvm:rvmPlot,sumprod:spPlot,hmc:hmcPlot,ppca:ppPlot,hmm:hmmPlot})[state.module]();$('chart').setAttribute('viewBox','0 0 '+out.f.W+' '+out.f.H);$('chart').setAttribute('aria-label',topics[state.module].name+'交互图。参数与主要数值在图下方。');$('chart').innerHTML=out.h;$('legend').innerHTML=out.legend;$('readouts').innerHTML=out.r;miniDirty=true;miniSync();}catch(e){$('readouts').textContent=e.message;throw e}}
// Phones only: when the chart has scrolled away and the explanation is on screen, a copy of the chart is pinned to the top,
// so the text (and the guided tour) can be read next to the picture. It can be folded; the choice is remembered.
let miniDirty=true,miniFrame=0;
function miniSync(){try{const el=$('mini-chart'),narrow=matchMedia('(max-width:650px)').matches,plot=$('plot-area').getBoundingClientRect(),learn=$('learn-panel').getBoundingClientRect(),show=narrow&&state.view==='chart'&&plot.bottom<8&&learn.bottom>innerHeight*.45;if(el.hidden===!show&&!miniDirty)return;if(el.hidden&&show)miniDirty=true;el.hidden=!show;if(!show)return;el.classList.toggle('folded',!state.chartPin);$('mini-fold').textContent=state.chartPin?'收起小图':'显示小图';if(state.chartPin&&miniDirty){const s=$('mini-svg');s.setAttribute('viewBox',$('chart').getAttribute('viewBox'));s.innerHTML=$('chart').innerHTML.replace(/(id="|url\(#)/g,'$1mini-');miniDirty=false}}catch{}}
try{for(const type of ['scroll','resize'])addEventListener(type,()=>{if(!miniFrame)miniFrame=requestAnimationFrame(()=>{miniFrame=0;miniSync()})},{passive:true})}catch{}
function updateExperiment(){syncControls();renderCurrentConcept();refreshAidCalc();renderPlot();if(state.view!=='chart'){const view=state.view;state.view='chart';renderPlot();state.view=view}if(state.view==='code')renderCode()}
function renderAll(){if(state.view==='code'&&!CODES[state.module])state.view='chart';renderNav();renderControls();renderLesson();renderQuiz();renderDerivations();setTabs();updateExperiment();}
function selectStep(module,step){if(module!==state.module)NAV_GROUPS.forEach(([,ids],g)=>{if(ids.includes(module))delete state.groupOpen[g]});state.module=module;state.step=step;state.tab='learn';state.navOpen=false;if(module==='bayes')state.params.bayes.n=[0,1,2,5,12][step];if(module==='regression'){state.params.regression.degree=[0,1,3,9,9][step];state.params.regression.loglambda=step===4?-2:-8}if(['classification','descent','pca','nn','gmm','gp','svm','kalman','pgm','vi','mcmc','ens','lt','rl','ddpm','blr','info','beta','kde','lincls','rvm','sumprod','hmc','ppca','hmm'].includes(module))state.params[module]={...defaults[module],...quizBank[module][step].setup};$('advanced').open=false;renderAll();document.querySelector('.learning-scroll').scrollTop=0;save();syncHash();}
function moveStep(delta){let m=Object.keys(topics).indexOf(state.module),s=state.step+delta;if(s<0){m--;s=4}if(s>4){m++;s=0}if(m>=0&&m<Object.keys(topics).length)selectStep(Object.keys(topics)[m],s)}
function setupExperiment(){state.params[state.module]={...defaults[state.module],...currentQuestion().setup};state.seed=42;$('advanced').open=(state.module==='gaussian'&&state.step<2)||(state.module==='hmm'&&[3].includes(state.step))||(state.module==='ppca'&&[3,4].includes(state.step))||(state.module==='hmc'&&[0,3,4].includes(state.step))||(state.module==='sumprod'&&[3].includes(state.step))||(state.module==='rvm'&&[2,3].includes(state.step))||(state.module==='lincls'&&[4].includes(state.step))||(state.module==='kde'&&[0,1].includes(state.step))||(state.module==='beta'&&[2,3].includes(state.step))||(state.module==='info'&&[2,4].includes(state.step))||(state.module==='blr'&&[4].includes(state.step))||(state.module==='ddpm'&&[2].includes(state.step))||(state.module==='rl'&&[2,3].includes(state.step))||(state.module==='lt'&&[1,2].includes(state.step))||(state.module==='ens'&&[0,1].includes(state.step))||(state.module==='mcmc'&&[1,4].includes(state.step))||(state.module==='vi'&&[3,4].includes(state.step))||(state.module==='pgm'&&[3].includes(state.step))||(state.module==='classification'&&[1,3,4].includes(state.step))||(state.module==='descent'&&state.step===4)||(state.module==='pca'&&state.step===3)||(state.module==='nn'&&[2,4].includes(state.step))||(state.module==='gmm'&&[1,3,4].includes(state.step))||(state.module==='gp'&&[0,3].includes(state.step))||(state.module==='svm'&&[1,2].includes(state.step))||(state.module==='kalman'&&[3,4].includes(state.step));if(!$('basic-controls').innerHTML.includes('param-'))$('advanced').open=true;updateExperiment();toast('已设置本步骤的实验条件');}
function showRecords(){const p=current();if(state.module==='bayes'){const rows=bayesHistory(p,state.seed).slice(0,p.n+1);$('data-title').textContent='贝叶斯更新记录';$('data-content').innerHTML='<table><thead><tr>'+['观测次序 $n$','观测 $y_n$ / mm','权重 $K_n$','后验均值 / mm','后验标准差 / mm'].map(x=>'<th>'+rich(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r.n===p.n?'selected':'')+'"><td>'+r.n+'</td><td>'+(r.y===null?'—':tex(fmt(r.y,3)))+'</td><td>'+(r.k===null?'—':tex(fmt(r.k,3)))+'</td><td>'+tex(fmt(r.m,3))+'</td><td>'+tex(fmt(Math.sqrt(r.v),3))+'</td></tr>').join('')+'</tbody></table><p class="table-note">'+rich('第 $0$ 行是先验。每次更新把上一步的后验作为新的先验；观测噪声标准差保持不变。')+'</p>'}else{const d=regressionData(p,state.seed);$('data-title').textContent='同一组数据下的模型比较';$('data-content').innerHTML='<table><thead><tr>'+['阶数 $M$','训练 MSE','验证 MSE',T`$\|\mathbf w_{1:M}\|_2$`,'查看曲线'].map(x=>'<th>'+rich(x)+'</th>').join('')+'</tr></thead><tbody>'+Array.from({length:10},(_,degree)=>{const w=fit(d.train,degree,lambdaValue(p));return'<tr class="'+(degree===p.degree?'selected':'')+'"><td>'+degree+'</td><td>'+tex(fmt(mse(d.train,w),4))+'</td><td>'+tex(fmt(mse(d.valid,w),4))+'</td><td>'+tex(fmt(Math.hypot(...w.slice(1)),3))+'</td><td><button data-degree="'+degree+'">应用</button></td></tr>'}).join('')+'</tbody></table><p class="table-note">'+rich(T`所有行使用同一训练集、验证集、特征尺度和正则化强度。当前 $\lambda=${lambdaValue(p)===0?'0':Number((10**p.loglambda).toPrecision(3))}$。参数范数不包含截距。`)+'</p>'}$('data-dialog').showModal();}
document.addEventListener('click',e=>{if(state.navOpen&&!e.target.closest('#nav-panel')){state.navOpen=false;renderNav()}});document.addEventListener('keydown',e=>{if(e.key==='Escape'&&state.navOpen){state.navOpen=false;renderNav();$('nav-toggle').focus()}});
document.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;if(aidClick(b))return;if(b.id==='nav-toggle'){state.navOpen=!state.navOpen;renderNav();if(state.navOpen)document.querySelector('#navigation .topic.active')?.scrollIntoView({block:'nearest'});return}if(b.dataset.group!==undefined){const g=+b.dataset.group;state.groupOpen[g]=!document.querySelector('[data-group="'+g+'"]').closest('.nav-group').classList.contains('open');renderNav();document.querySelector('[data-group="'+g+'"]')?.focus();return}if(b.dataset.module){selectStep(b.dataset.module,0);return}if(b.dataset.step!==undefined){selectStep(state.module,+b.dataset.step);return}if(b.dataset.preset!==undefined){Object.assign(current(),presetBank[state.module][+b.dataset.preset][1]);updateExperiment();return}if(b.dataset.setup){setupExperiment();return}if(b.dataset.close){$(b.dataset.close).close();return}if(b.dataset.degree!==undefined){current().degree=+b.dataset.degree;$('data-dialog').close();updateExperiment();return}
 switch(b.id){case'reset':state.params[state.module]={...defaults[state.module],...currentQuestion().setup};state.seed=42;updateExperiment();break;case'resample':state.seed+=97;updateExperiment();break;case'observe':current().n=Math.min(12,current().n+1);updateExperiment();break;case'compare':case'history':showRecords();break;case'previous':moveStep(-1);break;case'next':moveStep(1);break;case'understood':state.completed=state.completed.includes(state.module)?state.completed.filter(x=>x!==state.module):[...state.completed,state.module];save();renderNav();break;case'chart-tab':state.view='chart';setTabs();renderPlot();break;case'math-tab':state.view='math';setTabs();break;case'code-tab':state.view='code';setTabs();renderCode();break;case'code-copy':copyCode();break;case'learn-tab':state.tab='learn';setTabs();break;case'quiz-tab':state.tab='quiz';setTabs();break;case'check-answer':{const q=currentQuestion(),a=state.answers[q.id];if(a?.selected!==undefined){a.checked=true;renderQuiz();$('check-answer').focus()}break}case'sources':$('source-dialog').showModal();break;case'mini-fold':state.chartPin=!state.chartPin;miniDirty=true;save();miniSync();break;case'mini-back':$('experiment-title').scrollIntoView({behavior:'smooth',block:'start'});break;case'theme':state.dark=!state.dark;document.documentElement.classList.toggle('dark',state.dark);save();renderPlot();break;}
});
document.addEventListener('input',e=>{const key=e.target.dataset.param;if(!key)return;current()[key]=+e.target.value;updateExperiment();});
document.addEventListener('change',e=>{if(e.target.name!=='quiz-answer')return;const q=currentQuestion();state.answers[q.id]={selected:+e.target.value,checked:false};$('check-answer').disabled=false;$('quiz-feedback').innerHTML='';document.querySelectorAll('.quiz-option').forEach(el=>el.classList.remove('correct','wrong'));});
document.addEventListener('keydown',e=>{if(e.target.getAttribute?.('role')==='tab'&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();const ids=[...e.target.parentElement.querySelectorAll('[role=tab]:not([hidden])')].map(t=>t.id),i=ids.indexOf(e.target.id),next=ids[(i+(e.key==='ArrowLeft'?ids.length-1:1))%ids.length];$(next).click();$(next).focus();return}if(e.target.closest('input,button,summary,dialog')||e.ctrlKey||e.metaKey||e.altKey)return;if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();moveStep(e.key==='ArrowLeft'?-1:1)}});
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
// ---- Module 5: gradient descent (PRML 3.1.3 sequential learning 3.22-3.23; 5.2.1-5.2.4 error surface, local quadratic approximation, gradient descent 5.41).
// Example: least-squares calibration t = w0 + w1 x with N=20 normalized readings (dimensionless x, t in mm).
// The readings have population standard deviation 0.5, so H = (1/N) sum phi phi^T = [[1, xbar], [xbar, xbar^2 + 0.25]] exactly.
// Noise is projected orthogonal to span{1, x}, which keeps the least-squares optimum at exactly (1, 2) mm for every seed and xbar.
const DESCENT_OPT=[1,2],DESCENT_START=[-1,-1];
function descentData(p,seed){const N=20,c=.5/Math.sqrt((N*N-1)/12),z=Array.from({length:N},(_,n)=>(n-(N-1)/2)*c),r=rng(seed+517);let e=z.map(()=>p.noise*normal(r));const m=e.reduce((s,v)=>s+v,0)/N;e=e.map(v=>v-m);const zz=z.reduce((s,v)=>s+v*v,0),ez=e.reduce((s,v,i)=>s+v*z[i],0);e=e.map((v,i)=>v-ez/zz*z[i]);return z.map((zi,i)=>{const x=p.xbar+zi;return{x,t:DESCENT_OPT[0]+DESCENT_OPT[1]*x+e[i]}})}
const descentHessian=xbar=>[[1,xbar],[xbar,xbar*xbar+.25]];
function descentGeometry(p){const H=descentHessian(p.xbar),e=eigen2(H[0][0],H[0][1],H[1][1]),c=Math.cos(e.angle),s=Math.sin(e.angle);return{H,l1:e.l1,l2:e.l2,angle:e.angle,u1:[c,s],u2:[-s,c],kappa:e.l1/e.l2,etaMax:2/e.l1,etaBest:2/(e.l1+e.l2),rateBest:(e.l1-e.l2)/(e.l1+e.l2)}}
// E(w) - E* = (1/2) d^T H d with d = w - w_hat; exact because the error is quadratic in w.
const descentExcess=(H,w)=>{const d0=w[0]-DESCENT_OPT[0],d1=w[1]-DESCENT_OPT[1];return .5*(H[0][0]*d0*d0+2*H[0][1]*d0*d1+H[1][1]*d1*d1)};
const descentGradient=(H,w)=>{const d0=w[0]-DESCENT_OPT[0],d1=w[1]-DESCENT_OPT[1];return[H[0][0]*d0+H[0][1]*d1,H[0][1]*d0+H[1][1]*d1]};
const descentLoss=(data,w)=>data.reduce((s,q)=>s+.5*(q.t-w[0]-w[1]*q.x)**2,0)/data.length;
// Mini-batch gradient descent on the mean squared error. B = N is batch gradient descent (PRML 5.41); B = 1 is LMS (PRML 3.22-3.23).
// For B < N the samples are reshuffled at the start of every epoch and taken in order.
function descentRun(p,seed){const data=descentData(p,seed),N=data.length,B=clamp(Math.round(p.batch),1,N),r=rng(seed+733);let w=DESCENT_START.slice(),order=[],pos=N,k=0,diverged=false;const path=[w.slice()];for(;k<p.iter;k++){let idx;if(B>=N)idx=data.map((_,i)=>i);else{idx=[];for(let j=0;j<B;j++){if(pos>=N){order=data.map((_,i)=>i);for(let i=N-1;i>0;i--){const s=Math.floor(r()*(i+1));[order[i],order[s]]=[order[s],order[i]]}pos=0}idx.push(order[pos++])}}let g0=0,g1=0;for(const i of idx){const q=data[i],res=q.t-w[0]-w[1]*q.x;g0-=res/idx.length;g1-=res*q.x/idx.length}w=[w[0]-p.rate*g0,w[1]-p.rate*g1];path.push(w.slice());if(!(Math.hypot(w[0]-DESCENT_OPT[0],w[1]-DESCENT_OPT[1])<1e6)){diverged=true;k++;break}}return{data,path,w,diverged,B,updates:k,epochs:k*B/N}}
const sci=(x,n=3)=>{if(x===0)return'0';const a=Math.abs(x);if(a>=1e-3&&a<1e4)return fmt(x,a>=100?1:n);const e=Math.floor(Math.log10(a)),m=x/10**e;return fmt(m,2)+T`\times10^{${e}}`};
defaults.descent={rate:.5,iter:10,xbar:.5,batch:20,noise:.3};
topics.descent={name:'梯度下降',source:'PDF 第 89–90、150、277–278、286、312 页',steps:['沿负梯度走一步','等高线与 Hessian','学习率与收敛','狭长山谷：条件数','随机梯度下降']};
state.params.descent=structuredClone(defaults.descent);
controlSpecs.descent=[['rate','学习率 $\\eta$',.02,2,.01,2,''],['iter','迭代次数 $K$',0,200,1,0,''],['xbar','读数均值 $\\bar x$',0,3,.1,1,''],['batch','每次更新的样本数 $B$',1,20,1,0,''],['noise','数据噪声标准差',0,.6,.05,2,'mm']];
presetBank.descent=[['已中心化',{xbar:0}],['读数远离零点',{xbar:2,rate:.2}],['学习率过大',{xbar:.5,rate:1.6}]];
lessons.descent=[
 {title:'沿着负梯度，一步一步往下走',p:[T`回归模块直接解方程得到最优参数。参数很多、或者误差函数不是二次函数时（例如神经网络），没有这样的闭式解，只能从一个初始点出发反复修正。梯度 $\nabla E$ 指向 $E$ 增长最快的方向，所以每一步沿 $-\nabla E$ 走一小段，步长由学习率 $\eta$ 控制。`,T`本模块用一个能手算的例子：用 $N=20$ 组标定数据拟合位移传感器的直线 $t=w_0+w_1x$。平均平方误差是 $\mathbf w=(w_0,w_1)$ 的二次函数，等高线是椭圆，最小点 $\hat{\mathbf w}=(1,2)\,\mathrm{mm}$。`],example:{title:'例子：从 (−1, −1) mm 走第一步',p:[T`取 $\bar x=0.5$，此时 $\mathbf H=\begin{pmatrix}1&0.5\\0.5&0.5\end{pmatrix}$（下一步解释）。在 $\mathbf w^{(0)}=(-1,-1)\,\mathrm{mm}$ 处，梯度 $\nabla E=\mathbf H(\mathbf w^{(0)}-\hat{\mathbf w})=(-3.5,-2.5)\,\mathrm{mm}$。`,T`取 $\eta=0.5$：$\mathbf w^{(1)}=(-1,-1)+0.5\times(3.5,2.5)=(0.75,0.25)\,\mathrm{mm}$，$E-E^\ast$ 从 $7.25$ 降到约 $1.02\,\mathrm{mm}^2$。这一步的方向 $(3.5,2.5)$ 并不指向最小点（最小点在 $(2,3)$ 方向），而是与起点处的等高线垂直。`]},eq:[T`\mathbf w^{(\tau+1)}=\mathbf w^{(\tau)}-\eta\,\nabla E(\mathbf w^{(\tau)})`,T`E(\mathbf w)=\frac1{2N}\sum_{n=1}^{N}\bigl(t_n-\mathbf w^{\mathsf T}\boldsymbol\phi_n\bigr)^2`,T`\nabla E=-\frac1N\sum_{n=1}^{N}\bigl(t_n-\mathbf w^{\mathsf T}\boldsymbol\phi_n\bigr)\boldsymbol\phi_n`],terms:[T`$\boldsymbol\phi_n=(1,x_n)^{\mathsf T}$。$x_n$ 是归一化读数（读数除以满量程，无量纲），$t_n$ 是参考位移，单位 $\mathrm{mm}$，所以 $w_0,w_1$ 的单位都是 $\mathrm{mm}$，$\eta$ 无量纲。第一式是 PRML 5.41 式，每步用全部样本，称为批量梯度下降，也叫最速下降法（笔记第 278 页）。紫色箭头画在当前点，指向 $-\nabla E$。`],try:'把迭代次数从 1 逐步调到 10。观察紫色箭头总与经过当前点的深色等高线垂直，而且每一步越走越短。',deeper:'梯度下降只用到一阶导数。共轭梯度法、拟牛顿法通常收敛更快（笔记第 278–283 页）。本模块先把最简单的版本讲透。'},
 {title:'等高线为什么是椭圆：Hessian 的特征值',p:[T`对线性模型，平方误差恰好是参数的二次函数，可以写成以最小点为中心的二次型，其中 Hessian $\mathbf H=\frac1N\sum_n\boldsymbol\phi_n\boldsymbol\phi_n^{\mathsf T}$ 是 $E$ 的二阶导数矩阵。对一般的误差函数，这个式子是最小点附近的二次近似（PRML 5.32 式）。`,T`把 $\mathbf w-\hat{\mathbf w}$ 用 $\mathbf H$ 的单位正交特征向量展开为 $\sum_i\alpha_i\mathbf u_i$，误差变成 $E^\ast+\frac12\sum_i\lambda_i\alpha_i^2$。等高线 $E=C$ 是椭圆，主轴沿特征向量，沿 $\mathbf u_i$ 的半轴长与 $1/\sqrt{\lambda_i}$ 成正比：特征值大的方向陡而窄，特征值小的方向平而长。`],example:{title:'例子：读数均值决定椭圆形状',p:[T`本页读数的标准差固定为 $0.5$，所以 $\mathbf H=\begin{pmatrix}1&\bar x\\\bar x&\bar x^2+0.25\end{pmatrix}$。$\bar x=0$ 时 $\mathbf H$ 是对角阵，特征值为 $1$ 和 $0.25$，椭圆主轴与坐标轴平行，长短半轴之比为 $2$。`,T`$\bar x=0.5$ 时，特征值为 $1.309$ 和 $0.191$，长短半轴之比约 $2.6$，主轴也转了一个角度：偏置 $w_0$ 和斜率 $w_1$ 的误差耦合在一起。`]},eq:[T`E(\mathbf w)=E^\ast+\tfrac12(\mathbf w-\hat{\mathbf w})^{\mathsf T}\mathbf H\,(\mathbf w-\hat{\mathbf w})`,T`\mathbf H\mathbf u_i=\lambda_i\mathbf u_i,\qquad\mathbf w-\hat{\mathbf w}=\sum_i\alpha_i\mathbf u_i`,T`E(\mathbf w)=E^\ast+\frac12\sum_i\lambda_i\alpha_i^2`],terms:[T`$E^\ast=E(\hat{\mathbf w})$ 是最小误差。PRML 5.32–5.36 式；笔记第 277–278 页推出椭圆半轴为 $\sqrt{\tilde C/\lambda_i}$。紫色虚线是 $\mathbf u_1$（特征值大的方向），橙色虚线是 $\mathbf u_2$。本页 $\lambda_1\lambda_2=\det\mathbf H=0.25$ 始终成立。`],try:'把读数均值从 0 调到 1，观察椭圆变扁并且转动。',deeper:T`$\mathbf H$ 正定（所有 $\lambda_i>0$）才保证 $\hat{\mathbf w}$ 是唯一的最小点（PRML 5.37 式）。若某个 $\lambda_i=0$，沿该方向误差不变。例如所有读数都相同时，无法区分偏置和斜率。`},
 {title:'学习率：每个方向各自收缩',p:[T`对二次误差，$\nabla E=\mathbf H(\mathbf w-\hat{\mathbf w})$。代入更新式，再换到特征向量坐标，每个分量各自独立地乘上一个因子：$\alpha_i^{(\tau+1)}=(1-\eta\lambda_i)\,\alpha_i^{(\tau)}$。`,T`只有每个因子的绝对值都小于 $1$，迭代才收敛，即 $0<\eta<2/\lambda_{\max}$。因子为负时，这个分量每步变号，路径在山谷两壁之间来回振荡；绝对值大于 $1$ 时发散。学习率太小则因子接近 $1$，收敛很慢。笔记第 150 页也指出，$\eta$ 太大容易振荡，太小收敛缓慢。`],example:{title:'例子：同一个误差曲面，三个学习率',p:[T`取 $\bar x=0.5$：$\lambda_1=1.309$、$\lambda_2=0.191$，上限 $2/\lambda_1\approx1.53$。$\eta=0.5$ 时两个因子为 $0.35$ 和 $0.90$，两个分量都单调缩小。`,T`$\eta=1.4$ 时 $\mathbf u_1$ 方向的因子为 $-0.83$，路径来回振荡但仍收敛；$\eta=1.6$ 时因子为 $-1.09$，振幅每步放大约 $9\%$，迭代发散。`]},eq:[T`\mathbf w^{(\tau+1)}-\hat{\mathbf w}=(\mathbf I-\eta\mathbf H)(\mathbf w^{(\tau)}-\hat{\mathbf w})`,T`\alpha_i^{(\tau)}=(1-\eta\lambda_i)^{\tau}\,\alpha_i^{(0)}`,T`\text{收敛}\iff0<\eta<\frac{2}{\lambda_{\max}}`],terms:[T`这几个式子由 PRML 5.33、5.35 式和更新式直接推出（见“公式推演”），对二次误差严格成立；对一般误差函数只在最小点附近近似成立。图下方的收缩因子按当前的 $\eta$ 和 $\bar x$ 计算。`],try:'把学习率从 0.5 调到 1.4，再调到 1.6，观察路径从平滑变为振荡，最后发散。',deeper:T`笔记第 312 页提到，提前停止相当于正则化：训练 $\tau$ 步、学习率为 $\eta$，大致对应正则化系数 $(\tau\eta)^{-1}$。用这里的收缩因子可以理解：$\lambda_i$ 小的方向还远没走到最优值，训练就停止了，这些方向的参数因此保持在初始值附近。`},
 {title:'狭长的山谷：条件数决定快慢',p:[T`学习率受最陡方向限制（$\eta<2/\lambda_1$），而最平缓方向每步只收缩到 $1-\eta\lambda_2$。两者之比 $\kappa=\lambda_1/\lambda_2$ 称为条件数。固定学习率的最佳选择是 $\eta^\ast=2/(\lambda_1+\lambda_2)$，此时最慢分量每步乘以 $(\kappa-1)/(\kappa+1)$。$\kappa$ 越大，这个数越接近 $1$，收敛越慢。`,T`本例中，读数离 $0$ 越远，偏置和斜率耦合越强，$\kappa$ 越大。把读数换成中心化的 $x-\bar x$ 后，$\mathbf H$ 与 $\bar x=0$ 时完全相同；模型能表示的直线不变，只是换了参数化，新的偏置等于原直线在 $x=\bar x$ 处的值。`],example:{title:'例子：读数集中在 2 附近',p:[T`$\bar x=0$ 时 $\kappa=4$，$\eta^\ast=1.6$，每步收缩到 $0.6$，约 $9$ 步就把误差分量缩小到 $1\%$。`,T`$\bar x=2$ 时 $\lambda_1=5.20$、$\lambda_2=0.048$，$\kappa\approx108$，$\eta^\ast\approx0.38$，每步只收缩到 $0.982$，需要约 $250$ 步。若取 $\eta=0.2$，$\mathbf u_1$ 方向的因子只有 $-0.04$，路径一两步就落到谷底；$\mathbf u_2$ 方向的因子却是 $0.99$，之后只能沿谷底慢慢爬。`]},eq:[T`\kappa=\frac{\lambda_{\max}}{\lambda_{\min}}`,T`\eta^\ast=\frac{2}{\lambda_{\max}+\lambda_{\min}}`,T`\max_i\,|1-\eta^\ast\lambda_i|=\frac{\kappa-1}{\kappa+1}`],terms:[T`这组结论由上一步的收缩因子推出（见“公式推演”）。笔记没有直接给出，属于本页的推导。图下方的 $\eta^\ast$ 只供参考，实际使用的是滑块上的学习率。`],try:'点击“设置实验条件”（读数均值 2，学习率 0.2），观察路径一两步就落到谷底，然后沿谷底慢慢爬；再把读数均值调回 0。',deeper:T`若再把读数除以它的标准差（标准化），本例的 $\mathbf H$ 会变成单位矩阵，$\kappa=1$，取 $\eta=1$ 一步就到最小点。参数多、量纲各异时，标准化输入是常用的预处理；共轭梯度法和牛顿类方法则利用曲率信息应对病态问题。`},
 {title:'随机梯度下降：每次只看一部分样本',p:[T`批量梯度下降每一步都要遍历全部 $N$ 个样本。随机梯度下降（SGD）每次只用一个样本的梯度 $\nabla E_n$ 更新，对平方误差就是 LMS 算法（PRML 3.22–3.23 式）；mini-batch 每次用 $B$ 个样本的平均梯度。全部样本用过一遍称为一个 epoch（笔记第 150、286 页）。`,T`单个样本的梯度是全体梯度的带噪声的估计：平均方向正确，但每一步都有偏差。学习率固定时，参数最终在 $\hat{\mathbf w}$ 附近来回抖动，不会精确停在 $\hat{\mathbf w}$；$B$ 越大或 $\eta$ 越小，抖动越小。`],example:{title:'例子：同样 200 次更新',p:[T`$N=20$。$B=1$ 时，$200$ 次更新只用了 $10$ 个 epoch，路径很快到达最优点附近，之后反复抖动，距离时大时小。`,T`$B=20$ 时每次用全部样本，结果与批量梯度下降完全相同：$200$ 次更新后几乎精确到达 $\hat{\mathbf w}$，但用了 $200$ 个 epoch，计算量是前者的 $20$ 倍。`]},eq:[T`\mathbf w^{(\tau+1)}=\mathbf w^{(\tau)}+\eta\bigl(t_n-\mathbf w^{(\tau)\mathsf T}\boldsymbol\phi_n\bigr)\boldsymbol\phi_n`,T`\mathbf w^{(\tau+1)}=\mathbf w^{(\tau)}-\frac{\eta}{B}\sum_{n\in\mathcal B_\tau}\nabla E_n(\mathbf w^{(\tau)})`],terms:[T`第一式是单样本更新（$B=1$），第二式是 mini-batch，$\mathcal B_\tau$ 是第 $\tau$ 次更新所用的 $B$ 个样本，$\nabla E_n=-(t_n-\mathbf w^{\mathsf T}\boldsymbol\phi_n)\boldsymbol\phi_n$。本页每个 epoch 开始时把样本随机重排，再依次取用。噪声为 $0$ 时每个样本都落在最优直线上，SGD 也能精确收敛。`],try:'B = 1 时，把迭代次数在 150 到 200 之间来回拖动，观察图下方的距离时大时小；再展开更多参数，把 B 调到 20 比较。',deeper:T`要让 SGD 真正收敛，学习率需要逐渐减小，例如满足 Robbins–Monro 条件的 $a_N=1/N$（笔记第 89–90 页）。SGD 每次更新的计算量与 $N$ 无关，也有机会跳出局部极小（笔记第 286 页）。`}
];
quizBank.descent=[
 question(T`在 $\mathbf w^{(\tau)}$ 处做一步梯度下降，参数沿什么方向移动？`,[[T`沿 $-\nabla E$，与当前等高线垂直`,T`梯度垂直于等高线，指向 $E$ 增大最快的方向；减去 $\eta\nabla E$ 就沿相反方向走。`],[T`直接指向最小点 $\hat{\mathbf w}$`,T`只有等高线是圆（$\mathbf H$ 与单位阵成比例）时才如此。本页第一步的方向是 $(3.5,2.5)$，而最小点在 $(2,3)$ 方向。`],[T`沿等高线的切线方向`,T`沿切线方向，$E$ 的一阶变化为零，不会下降。`],[T`沿 $+\nabla E$`,T`那是 $E$ 增大最快的方向。`]],0,T`梯度和等高线是什么几何关系？`,T`把迭代次数设为 $1$，紫色箭头画在 $\mathbf w^{(1)}$，与经过它的深色等高线垂直；再设为 $2$，路径第二段沿着这个箭头。`,{rate:.5,iter:1,xbar:.5,batch:20,noise:.3}),
 question(T`$\mathbf H$ 的特征值 $\lambda_1>\lambda_2$。误差等高线椭圆的长轴沿哪个方向？`,[[T`沿 $\mathbf u_1$`,T`沿 $\mathbf u_1$ 误差增长最快，等高线在这个方向最窄。`],[T`沿 $\mathbf u_2$`,T`半轴长与 $1/\sqrt{\lambda_i}$ 成正比，$\lambda_2$ 较小，所以沿 $\mathbf u_2$ 的半轴最长。`],[T`总是沿 $w_0$ 轴`,T`只有 $\mathbf H$ 是对角阵（本页 $\bar x=0$）时，主轴才与坐标轴平行。`],[T`取决于学习率`,T`等高线只由误差函数决定，与优化算法的学习率无关。`]],1,T`在 $\frac12\sum_i\lambda_i\alpha_i^2=C-E^\ast$ 中，令另一个分量为零，求这个 $\alpha_i$。`,T`把读数均值调到 $1$，比较紫色虚线（$\mathbf u_1$）和橙色虚线（$\mathbf u_2$）方向上椭圆的宽度。`,{rate:.5,iter:10,xbar:1,batch:20,noise:.3}),
 question(T`$\bar x=0.5$ 时 $\lambda_1=1.309$。下列学习率中，哪一个会使梯度下降发散？`,[[T`$0.5$`,T`$|1-0.5\times1.309|\approx0.35<1$，收敛。`],[T`$1.0$`,T`$|1-1.309|\approx0.31<1$，收敛，并有轻微振荡。`],[T`$1.4$`,T`$|1-1.4\times1.309|\approx0.83<1$，振荡但收敛。`],[T`$1.6$`,T`$|1-1.6\times1.309|\approx1.09>1$，超过上限 $2/\lambda_1\approx1.53$，发散。`]],3,T`收敛要求每个 $|1-\eta\lambda_i|<1$。`,T`把学习率分别调到 $1.4$ 和 $1.6$，观察路径。`,{rate:1.4,iter:20,xbar:.5,batch:20,noise:.3}),
 question(T`读数集中在 $\bar x=2$ 附近时，梯度下降收敛很慢。下列做法中最直接有效的是？`,[[T`把学习率增大到 $1$`,T`上限 $2/\lambda_1\approx0.38$，$\eta=1$ 会发散。学习率受最陡方向限制。`],[T`换一个初始点`,T`除非初始误差恰好只沿 $\mathbf u_1$，否则沿 $\mathbf u_2$ 的分量每步仍只缩小一点点（$\eta=0.2$ 时乘以约 $0.99$）。`],[T`把读数中心化为 $x-\bar x$`,T`中心化后 $\mathbf H$ 与 $\bar x=0$ 时相同，$\kappa$ 从约 $108$ 降到 $4$。`],[T`减小学习率`,T`减小 $\eta$ 会让平缓方向收敛得更慢。`]],2,T`收敛速度由条件数 $\kappa=\lambda_1/\lambda_2$ 决定。哪种做法改变了 $\kappa$？`,T`保持学习率 $0.2$，把读数均值从 $2$ 调到 $0$，比较图下方的 $E-E^\ast$。`,{rate:.2,iter:100,xbar:2,batch:20,noise:.3}),
 question(T`学习率固定、$B=1$ 的随机梯度下降运行很多个 epoch 后，参数会怎样？`,[[T`在 $\hat{\mathbf w}$ 附近来回抖动`,T`在 $\hat{\mathbf w}$ 处，单个样本的梯度一般不为零，固定的步长使参数一直被推来推去。`],[T`精确收敛到 $\hat{\mathbf w}$`,T`需要逐渐减小学习率（Robbins–Monro 条件），或者数据没有噪声。`],[T`一定发散`,T`学习率足够小时不会发散，只是停不下来。`],[T`收敛到与批量梯度下降不同的另一个最小点`,T`本例误差是凸二次函数，只有一个最小点；SGD 只是在它附近抖动。`]],0,T`在 $\hat{\mathbf w}$ 处，全体样本的平均梯度为零。单个样本的梯度也为零吗？`,T`把迭代次数在 $150$ 到 $200$ 之间来回拖动，观察 $\|\mathbf w-\hat{\mathbf w}\|$ 时大时小，不会持续减小到 $0$。`,{rate:.3,iter:200,xbar:.5,batch:1,noise:.3})
];
quizBank.descent.forEach((q,i)=>q.id='descent-'+i);
derivations.descent=[['平方误差的梯度与 Hessian',T`\nabla E=\frac1N\sum_n\bigl(\mathbf w^{\mathsf T}\boldsymbol\phi_n-t_n\bigr)\boldsymbol\phi_n,\qquad\mathbf H=\frac1N\sum_n\boldsymbol\phi_n\boldsymbol\phi_n^{\mathsf T}`,T`对 $\frac1{2N}\sum_n(t_n-\mathbf w^{\mathsf T}\boldsymbol\phi_n)^2$ 逐项求导。$\mathbf H$ 与 $\mathbf w$ 无关，所以误差是严格的二次函数。`],['以最小点为中心的二次型',T`E(\mathbf w)=E(\hat{\mathbf w})+\tfrac12(\mathbf w-\hat{\mathbf w})^{\mathsf T}\mathbf H(\mathbf w-\hat{\mathbf w})`,T`在 $\hat{\mathbf w}$ 处做泰勒展开：一阶项因 $\nabla E(\hat{\mathbf w})=\mathbf 0$ 消失，三阶及以上导数为零。对神经网络等一般误差，这只是 PRML 5.32 式的局部近似。`],['换到特征向量坐标',T`E=E^\ast+\tfrac12\sum_{i,j}\alpha_i\alpha_j\,\mathbf u_i^{\mathsf T}\mathbf H\mathbf u_j=E^\ast+\tfrac12\sum_i\lambda_i\alpha_i^2`,T`用到 $\mathbf H\mathbf u_j=\lambda_j\mathbf u_j$ 和 $\mathbf u_i^{\mathsf T}\mathbf u_j=\delta_{ij}$（笔记第 277 页）。`],['每个方向的收缩因子',T`\mathbf w^{(\tau+1)}-\hat{\mathbf w}=(\mathbf I-\eta\mathbf H)(\mathbf w^{(\tau)}-\hat{\mathbf w})\;\Rightarrow\;\alpha_i^{(\tau+1)}=(1-\eta\lambda_i)\,\alpha_i^{(\tau)}`,T`把 $\nabla E=\mathbf H(\mathbf w-\hat{\mathbf w})$ 代入更新式，再左乘 $\mathbf u_i^{\mathsf T}$。所有 $|1-\eta\lambda_i|<1$ 时收敛，即 $0<\eta<2/\lambda_{\max}$。`],['最佳固定学习率',T`\min_\eta\max\bigl(|1-\eta\lambda_{\min}|,\,|1-\eta\lambda_{\max}|\bigr)\;\Rightarrow\;1-\eta^\ast\lambda_{\min}=\eta^\ast\lambda_{\max}-1`,T`两个绝对值相等时最大值最小，解得 $\eta^\ast=2/(\lambda_{\max}+\lambda_{\min})$，收缩因子为 $(\kappa-1)/(\kappa+1)$。`]];
assemblyConnections.descent=[
 {title:'运行中逐次修正传感器标定',body:[T`位移传感器的零偏和增益可能随温度缓慢漂移。若机器人每次到达已知参考位置都能得到一组 $(x_n,t_n)$，就可以用梯度步逐次修正 $(w_0,w_1)$，不必每次重新求解。`,T`这里的标定模型和数据都是教学假设。实际标定需要先确认传感器在量程内是线性的，并确认参考位置本身的误差足够小。`],more:[['步长的取舍',T`$\eta$ 越大，新数据的影响越大，跟踪漂移越快，但对单次测量噪声也越敏感。合适的取值需要用实测数据确定。`],['有解析解时',T`只有两个参数、数据可以全部保存时，直接解正规方程更简单可靠。梯度方法的优势在参数多、数据持续到达或模型非线性时才显现。`]]},
 {title:'标定点的分布决定哪些参数测得准',body:[T`$\mathbf H=\frac1N\sum_n\boldsymbol\phi_n\boldsymbol\phi_n^{\mathsf T}$ 只由读数决定。特征值小的方向误差曲面平坦，数据很难区分这些参数组合。标定点都集中在量程的一小段时，偏置和斜率会强烈耦合。`,T`噪声独立同方差时，线性最小二乘估计的协方差为 $\frac{\sigma^2}{N}\mathbf H^{-1}$，所以平坦方向也是估计最不确定的方向。这一点来自线性回归理论，不是本页图形演示的内容。`],more:[['让标定点覆盖量程',T`把标定点分布在整个工作范围，并以中心附近为参考，可以减小耦合。具体取点方案应结合传感器手册和实际工况。`],['参数更多时',T`标定机械臂运动学参数时，$\mathbf H$ 可能有接近零的特征值，表示某些参数组合无法从这批姿态中辨识。选择足够多样的姿态属于标定实验设计，本页没有验证具体方法。`]]},
 {title:'学习率过大与增益过大',body:[T`学习率过大时，参数在山谷两壁之间来回跳动。这与反馈增益过大引起的振荡在数学形式上相似：都是线性迭代 $\mathbf e^{(\tau+1)}=\mathbf A\,\mathbf e^{(\tau)}$，本页 $\mathbf A=\mathbf I-\eta\mathbf H$ 对称，稳定条件是它的特征值绝对值都小于 $1$。`,T`这种相似只在“离散线性迭代”这一层成立。真实控制系统还有延迟、饱和和连续时间动态，不能用本页的 $2/\lambda_{\max}$ 直接设定控制增益。`],more:[['不知道上限时',T`$\lambda_{\max}$ 未知时，可以从较小的学习率开始，确认误差稳定下降后再逐步增大。若误差不降反升，说明学习率已经过大。`],['给不同参数不同步长',T`给每个参数单独缩放步长（对角预条件）可以缓解量纲不同带来的问题，作用与输入标准化相近。`]]},
 {title:'量纲不同的参数先缩放',body:[T`同时估计位置（$\mathrm{mm}$）和角度（$\mathrm{rad}$）时，各输入的数值尺度可能相差几个数量级，$\mathbf H$ 的条件数随之变大。本页的中心化与标准化，相当于把每个输入换成“偏离工作点多少个标准差”。`,T`缩放只改变参数化，不改变模型能表达的结果；但它会改变梯度方向，因而改变收敛路径和速度。`],more:[['换算回原单位',T`在标准化坐标下得到参数后，需要换算回原单位。例如本页中心化后的偏置，等于原直线在 $x=\bar x$ 处的值。`],['二阶方法',T`牛顿法用 $\mathbf H^{-1}$ 修正方向，对二次误差一步到达最小点，也不受线性缩放影响。二分类模块拟合 logistic 回归时用的就是牛顿法，代价是每步要构造并求解 $\mathbf H$。`]]},
 {title:'每完成一次装配就更新一次',body:[T`若每次装配后得到一条新的标注数据，可以立刻用这一条做一次 SGD 更新，不必等积累完整的数据集。每次更新的计算量与已收集的数据量无关。`,T`学习率固定的 SGD 会一直在最优点附近抖动。工况缓慢变化时，这反而便于持续跟踪；工况稳定时，逐步减小学习率能得到更准确的估计。如何取舍需要实验数据支持。`],more:[['数据顺序的影响',T`连续几次装配的数据往往相关，例如同一批工件或同一温度。按时间顺序直接更新时，梯度估计的偏差可能比本页随机重排时更大。`],['保留验证数据',T`在线更新也需要定期在未参与训练的数据上检查误差，防止参数漂向错误的方向。`]]}
];
function descentPlot(){
 const p=current(),step=state.step,g=descentGeometry(p),run=descentRun(p,state.seed),blue=color('blue'),teal=color('teal'),orange=color('orange'),purple=color('purple'),ink=color('ink');
 const f=frame(-2.2,4.2,-2.2,5.2,T`w_0\,/\,\mathrm{mm}`,T`w_1\,/\,\mathrm{mm}`,true),{X,Y}=f,scale=(f.R-f.L)/(f.xmax-f.xmin),cx=X(DESCENT_OPT[0]),cy=Y(DESCENT_OPT[1]),inside=([a,b])=>a>=f.xmin&&a<=f.xmax&&b>=f.ymin&&b<=f.ymax;
 let h=f.h+'<g clip-path="url(#plot-clip)">';
 // Contours E - E* = c are ellipses with semi-axes sqrt(2c/lambda_i) along u_i. Their bounding box has half-widths
 // sqrt(2c (H^-1)_kk), so the levels are chosen from the visible window: every drawn ellipse is complete.
 const det=g.H[0][0]*g.H[1][1]-g.H[0][1]**2,inv=[g.H[1][1]/det,g.H[0][0]/det],room=[Math.min(DESCENT_OPT[0]-f.xmin,f.xmax-DESCENT_OPT[0]),Math.min(DESCENT_OPT[1]-f.ymin,f.ymax-DESCENT_OPT[1])],fits=c=>2*c*inv[0]<=room[0]**2&&2*c*inv[1]<=room[1]**2,cfit=.92*Math.min(room[0]**2/(2*inv[0]),room[1]**2/(2*inv[1]));
 const ellipse=(c,cls,opacity,width)=>'<ellipse class="'+cls+'" cx="'+fmt(cx,2)+'" cy="'+fmt(cy,2)+'" rx="'+fmt(Math.sqrt(2*c/g.l1)*scale,2)+'" ry="'+fmt(Math.sqrt(2*c/g.l2)*scale,2)+'" transform="rotate('+fmt(-g.angle*180/PI,3)+' '+fmt(cx,2)+' '+fmt(cy,2)+')" fill="none" stroke="'+blue+'" stroke-opacity="'+opacity+'" stroke-width="'+width+'"/>';
 for(const k of [1,.45,.2,.08,.025])h+=ellipse(cfit*k,'error-contour',.45,1.1);
 const curExcess=descentExcess(g.H,run.w),curContour=step===0&&!run.diverged&&curExcess>1e-9&&fits(curExcess);
 if(curContour)h+=ellipse(curExcess,'current-contour',.9,1.6);
 if(step>=1)for(const [u,col] of [[g.u1,purple],[g.u2,orange]])h+='<line class="eigen-axis" x1="'+fmt(X(DESCENT_OPT[0]-20*u[0]),2)+'" y1="'+fmt(Y(DESCENT_OPT[1]-20*u[1]),2)+'" x2="'+fmt(X(DESCENT_OPT[0]+20*u[0]),2)+'" y2="'+fmt(Y(DESCENT_OPT[1]+20*u[1]),2)+'" stroke="'+col+'" stroke-width="1.5" stroke-dasharray="6 4"/>';
 h+=polyline(run.path.map(([a,b])=>[X(a),Y(b)]),ink,step===4?1.3:1.8);
 if(run.path.length<=61)h+=run.path.slice(1).filter(inside).map(([a,b])=>dot(fmt(X(a),2),fmt(Y(b),2),2.6,ink,.85)).join('');
 const last=run.w;
 if(step===0&&inside(last)){const gr=descentGradient(g.H,last),n=Math.hypot(gr[0],gr[1]);if(n>1e-9){const ux=-gr[0]/n,uy=gr[1]/n,x0=X(last[0]),y0=Y(last[1]),x1=x0+52*ux,y1=y0+52*uy,px=-uy,py=ux;h+='<line class="neg-gradient" x1="'+fmt(x0,2)+'" y1="'+fmt(y0,2)+'" x2="'+fmt(x1,2)+'" y2="'+fmt(y1,2)+'" stroke="'+purple+'" stroke-width="2"/><path d="M'+fmt(x1+8*ux,2)+','+fmt(y1+8*uy,2)+'L'+fmt(x1+4.5*px,2)+','+fmt(y1+4.5*py,2)+'L'+fmt(x1-4.5*px,2)+','+fmt(y1-4.5*py,2)+'Z" fill="'+purple+'"/>'}}
 h+='<circle class="start-point" cx="'+fmt(X(DESCENT_START[0]),2)+'" cy="'+fmt(Y(DESCENT_START[1]),2)+'" r="5.5" fill="none" stroke="'+orange+'" stroke-width="1.9"/><path class="optimum" d="M'+fmt(cx-6,2)+','+fmt(cy,2)+'h12M'+fmt(cx,2)+','+fmt(cy-6,2)+'v12" fill="none" stroke="'+teal+'" stroke-width="2.7"/>';
 if(inside(last))h+=dot(fmt(X(last[0]),2),fmt(Y(last[1]),2),4.6,ink);
 h+='</g>';
 let legend=legendItem(T`等高线 $E=$ 常数`,blue)+legendItem('迭代路径',ink)+meanLegend(T`初始点 $\mathbf w^{(0)}$`,orange,'ring')+meanLegend(T`最小点 $\hat{\mathbf w}$`,teal,'cross');
 if(step===0)legend+=legendItem(T`当前点的 $-\nabla E$ 方向`,purple)+(curContour?legendItem('经过当前点的等高线',blue):'');
 if(step>=1)legend+=legendItem(T`$\mathbf u_1$（陡）`,purple,'dashed')+legendItem(T`$\mathbf u_2$（缓）`,orange,'dashed');
 if(run.diverged||!inside(last))legend+='<span>'+(run.diverged?'迭代发散，':'')+'当前点已超出显示范围</span>';
 const ex=descentExcess(g.H,last),exText=run.diverged||!(ex<1e12)?T`\text{发散}`:T`${sci(ex)}\,\mathrm{mm}^2`,K=run.updates;let r;
 if(step===0){const gr=descentGradient(g.H,last);r=readout(T`第 $K$ 步的参数`,run.diverged?T`\text{发散}`:T`\mathbf w^{(${K})}=(${fmt(last[0],2)},${fmt(last[1],2)})\,\mathrm{mm}`)+readout('与最小误差之差',T`E-E^\ast=`+exText)+readout('梯度长度',run.diverged?T`\text{发散}`:T`\|\nabla E\|=${sci(Math.hypot(gr[0],gr[1]))}\,\mathrm{mm}`)}
 else if(step===1)r=readout('Hessian',T`\mathbf H=\begin{pmatrix}1&${fmt(p.xbar,1)}\\${fmt(p.xbar,1)}&${fmt(g.H[1][1],2)}\end{pmatrix}`)+readout('特征值',T`\lambda_1=${fmt(g.l1,3)},\ \lambda_2=${fmt(g.l2,3)}`)+readout('长短半轴之比',T`\sqrt{\lambda_1/\lambda_2}=${fmt(Math.sqrt(g.kappa),2)}`);
 else if(step===2)r=readout('收缩因子',T`1-\eta\lambda_1=${fmt(1-p.rate*g.l1,2)},\ 1-\eta\lambda_2=${fmt(1-p.rate*g.l2,2)}`)+readout('学习率上限',T`2/\lambda_1=${fmt(g.etaMax,3)}`)+readout(T`第 $${K}$ 步`,T`E-E^\ast=`+exText);
 else if(step===3)r=readout('条件数',T`\kappa=\lambda_1/\lambda_2=${fmt(g.kappa,1)}`)+readout('最佳固定学习率',T`\eta^\ast=${fmt(g.etaBest,3)}`)+readout(T`第 $${K}$ 步`,T`E-E^\ast=`+exText);
 else r=readout('已用样本轮数',T`${fmt(run.epochs,1)}\ \text{epoch}`)+readout('离最小点的距离',run.diverged?T`\text{发散}`:T`\|\mathbf w-\hat{\mathbf w}\|=${sci(Math.hypot(last[0]-DESCENT_OPT[0],last[1]-DESCENT_OPT[1]))}\,\mathrm{mm}`)+readout('与最小误差之差',T`E-E^\ast=`+exText);
 return{f,h,legend,r};
}
// ---- Module 6: principal component analysis (PRML 12.1.1 maximum variance, 12.1.2 minimum error, 12.1.3 standardization and whitening).
// Data: N two-axis positioning errors (mm) from a zero-mean 2D Gaussian. S is the data covariance with 1/N (PRML 12.3).
function pcaData(p,seed){return gaussSamples({mx:0,my:0,sx:p.sx,sy:p.sy,rho:p.rho,n:p.n},seed+404)}
function pcaStats(pts){const N=pts.length,m=pts.reduce((a,q)=>[a[0]+q[0]/N,a[1]+q[1]/N],[0,0]);let a=0,b=0,c=0;for(const [x,y] of pts){const dx=x-m[0],dy=y-m[1];a+=dx*dx/N;b+=dx*dy/N;c+=dy*dy/N}const e=eigen2(a,b,c),co=Math.cos(e.angle),si=Math.sin(e.angle);return{mean:m,S:[[a,b],[b,c]],l1:e.l1,l2:e.l2,angle:e.angle,u1:[co,si],u2:[-si,co],trace:a+c,r:b/Math.sqrt(a*c)}}
// Projection onto the line through the mean along u = (cos theta, sin theta): z_n = u^T (x_n - mean), reconstruction mean + z_n u.
function pcaProject(pts,st,theta){const u=[Math.cos(theta),Math.sin(theta)],N=pts.length;let J=0;const z=[],recon=[];for(const [x,y] of pts){const zn=u[0]*(x-st.mean[0])+u[1]*(y-st.mean[1]),rx=st.mean[0]+zn*u[0],ry=st.mean[1]+zn*u[1];z.push(zn);recon.push([rx,ry]);J+=((x-rx)**2+(y-ry)**2)/N}const variance=st.S[0][0]*u[0]**2+2*st.S[0][1]*u[0]*u[1]+st.S[1][1]*u[1]**2;return{u,z,recon,variance,J}}
// Whitening y_n = L^{-1/2} U^T (x_n - mean) (PRML 12.24): zero mean and identity covariance.
function pcaWhiten(pts,st){return pts.map(([x,y])=>{const dx=x-st.mean[0],dy=y-st.mean[1];return[(st.u1[0]*dx+st.u1[1]*dy)/Math.sqrt(st.l1),(st.u2[0]*dx+st.u2[1]*dy)/Math.sqrt(st.l2)]})}
const pcaAngle=a=>{let d=a*180/PI%180;if(d<0)d+=180;return d};
defaults.pca={theta:0,rho:.6,sx:1.5,sy:.8,n:200,logk:0};
topics.pca={name:'主成分分析（PCA）',source:'PDF 第 808–820 页',steps:['投影到一个方向','方差最大的方向','重建误差最小','单位会改变结果','白化']};
state.params.pca=structuredClone(defaults.pca);
controlSpecs.pca=[['theta','投影方向 $\\theta$',0,179,1,0,'deg'],['rho','相关系数 $\\rho$',-.95,.95,.05,2,''],['sx','$x$ 方向标准差 $\\sigma_x$',.3,2.5,.05,2,'mm'],['sy','$y$ 方向标准差 $\\sigma_y$',.3,2.5,.05,2,'mm'],['n','样本数 $N$',20,400,10,0,''],['logk','$y$ 的单位换算系数 $k$',-1,1,.05,2,'pow10']];
presetBank.pca=[['强相关',{rho:.9}],['几乎不相关',{rho:0}],['两轴同样分散',{sx:1.2,sy:1.2}]];
lessons.pca=[
 {title:'把二维数据投影到一条直线上',p:[T`每个点是一次重复定位的两轴误差 $\mathbf x_n=(x_n,y_n)$，单位 $\mathrm{mm}$。PCA 要回答：如果只能用一个数概括每个点，应该沿哪个方向去量？`,T`选一个单位向量 $\mathbf u$，过样本均值 $\bar{\mathbf x}$ 画一条直线。点 $\mathbf x_n$ 在这条直线上的坐标是 $z_n=\mathbf u^{\mathsf T}(\mathbf x_n-\bar{\mathbf x})$，对应的投影点是 $\bar{\mathbf x}+z_n\mathbf u$。所有 $z_n$ 的方差可以直接用协方差阵 $\mathbf S$ 算出：$\mathbf u^{\mathsf T}\mathbf S\mathbf u$。`],example:{title:'例子：沿 x 轴量和沿 y 轴量',p:[T`设两轴误差的协方差 $\mathbf S=\begin{pmatrix}2.25&0.72\\0.72&0.64\end{pmatrix}\,\mathrm{mm}^2$（$\sigma_x=1.5$、$\sigma_y=0.8\,\mathrm{mm}$、$\rho=0.6$）。`,T`取 $\mathbf u=(1,0)$，投影方差就是 $S_{xx}=2.25\,\mathrm{mm}^2$；取 $\mathbf u=(0,1)$ 只有 $0.64\,\mathrm{mm}^2$。转到 $\theta=60^\circ$ 时为 $1.67\,\mathrm{mm}^2$。方向不同，保留下来的差异就不同。`]},eq:[T`z_n=\mathbf u^{\mathsf T}(\mathbf x_n-\bar{\mathbf x}),\qquad\|\mathbf u\|=1`,T`\mathbf S=\frac1N\sum_{n=1}^{N}(\mathbf x_n-\bar{\mathbf x})(\mathbf x_n-\bar{\mathbf x})^{\mathsf T}`,T`\frac1N\sum_{n=1}^{N}z_n^2=\mathbf u^{\mathsf T}\mathbf S\,\mathbf u`],terms:[T`$\mathbf S$ 用 $1/N$ 而不是 $1/(N-1)$，因为这里描述的是这批数据本身（PRML 12.3 式，笔记第 810–811 页）。紫色虚线是当前方向，橙色点是投影点，灰色短线连接每个样本和它的投影点。图下方的数值由当前样本算出，和例子中的总体值略有差别。`],try:'拖动投影方向 θ，观察橙色投影点散开的程度和图下方投影方差的变化。',deeper:'这里的点是合成的高斯样本。真实的重复定位误差可能含有随时间漂移的成分，先确认数据大致平稳，再用协方差概括它。'},
 {title:'方差最大的方向就是协方差阵的特征向量',p:[T`PCA 的第一种视角：选 $\mathbf u$ 使投影方差 $\mathbf u^{\mathsf T}\mathbf S\mathbf u$ 最大，约束 $\|\mathbf u\|=1$。用拉格朗日乘子求导，得到 $\mathbf S\mathbf u=\lambda\mathbf u$，而且此时投影方差就等于 $\lambda$。`,T`所以最优方向是 $\mathbf S$ 最大特征值 $\lambda_1$ 的特征向量 $\mathbf u_1$，称为第一主成分。第二主成分 $\mathbf u_2$ 与它正交，对应较小的 $\lambda_2$。这和高斯模块中 95% 椭圆的主轴是同一组特征向量，只是这里从“保留最多差异”的角度得到它。`],example:{title:'例子：第一主成分在 20.9°',p:[T`对上一步的 $\mathbf S$，特征值为 $\lambda_1=2.53$、$\lambda_2=0.36\,\mathrm{mm}^2$，$\mathbf u_1$ 与 $x$ 轴夹角约 $20.9^\circ$。`,T`沿 $\mathbf u_1$ 投影，方差为 $2.53\,\mathrm{mm}^2$，比沿 $x$ 轴的 $2.25$ 更大；任何方向都超不过这个值。`]},eq:[T`L=\mathbf u^{\mathsf T}\mathbf S\mathbf u+\lambda\bigl(1-\mathbf u^{\mathsf T}\mathbf u\bigr)`,T`\frac{\partial L}{\partial\mathbf u}=\mathbf 0\;\Rightarrow\;\mathbf S\mathbf u=\lambda\mathbf u`,T`\mathbf u^{\mathsf T}\mathbf S\mathbf u=\lambda`],terms:[T`PRML 12.4–12.6 式，笔记第 811–812 页。$\mathbf S$ 对称，所以特征向量正交。青色实线是由样本算出的第一主成分方向。`],try:'把投影方向 θ 慢慢转到青色实线的方向，观察投影方差何时达到最大，并与图下方的最大特征值比较。',deeper:T`若 $\sigma_x=\sigma_y$ 且 $\rho=0$，两个特征值相等，任何方向的投影方差都一样，第一主成分没有确定的方向。样本少时，这种情况下算出的方向会随样本大幅变化。`},
 {title:'换个角度：重建误差最小',p:[T`PCA 的第二种视角：只保留投影坐标 $z_n$，用 $\bar{\mathbf x}+z_n\mathbf u$ 重建原来的点，要求平均重建误差 $J$ 最小。误差向量 $\mathbf x_n-\tilde{\mathbf x}_n$ 与 $\mathbf u$ 垂直。`,T`由勾股定理，每个点到均值的距离平方 = 投影部分 + 误差部分。对所有点平均，得到 $\mathbf u^{\mathsf T}\mathbf S\mathbf u+J=\operatorname{tr}\mathbf S$。总和固定，所以投影方差最大的方向，也就是重建误差最小的方向，两种视角等价。最小误差等于丢掉的特征值 $\lambda_2$。`],example:{title:'例子：两个方向的对比',p:[T`$\operatorname{tr}\mathbf S=2.25+0.64=2.89\,\mathrm{mm}^2$。沿 $x$ 轴：投影方差 $2.25$，误差 $J=0.64\,\mathrm{mm}^2$。`,T`沿 $\mathbf u_1$：投影方差 $2.53$，误差 $J=\lambda_2=0.36\,\mathrm{mm}^2$，保留了 $2.53/2.89\approx87\%$ 的总方差。`]},eq:[T`\tilde{\mathbf x}_n=\bar{\mathbf x}+z_n\mathbf u`,T`J=\frac1N\sum_{n=1}^{N}\|\mathbf x_n-\tilde{\mathbf x}_n\|^2`,T`\mathbf u^{\mathsf T}\mathbf S\mathbf u+J=\operatorname{tr}\mathbf S`,T`\min_{\mathbf u}J=\lambda_2`],terms:[T`$D$ 维数据保留 $M$ 个主成分时，最小误差为 $J=\sum_{i=M+1}^{D}\lambda_i$（PRML 12.14–12.18 式，笔记第 813–816 页）。本页 $D=2$、$M=1$。图中灰色短线就是误差向量，它们都与紫色虚线垂直。`],try:'转动投影方向 θ，观察图下方三项：投影方差与误差此消彼长，两者之和始终等于 tr S。',deeper:T`回归模块的最小二乘量的是竖直方向的误差（只有 $y$ 有误差），PCA 量的是垂直于直线的距离（两轴地位相同）。同一批点，两者给出的直线一般不同。`},
 {title:'只改单位，主成分方向就变了',p:[T`PCA 只看数值大小。把 $y$ 改用 $1/k\,\mathrm{mm}$ 为单位记录，数值变成 $k$ 倍，$y$ 方向的方差变成 $k^2$ 倍，第一主成分就会转向 $y$ 轴。数据的物理含义没有任何变化，结果却变了。`,T`各维单位不同（例如位置用 $\mathrm{mm}$、力用 $\mathrm N$）时，常先把每一维标准化为均值 $0$、方差 $1$，再做 PCA，相当于对相关系数矩阵做特征分解。二维时它的特征值恰为 $1\pm|r|$，与单位无关。`],example:{title:'例子：把 y 改用 0.1 mm 为单位',p:[T`$k=10$ 时，$\mathbf S'=\begin{pmatrix}2.25&7.2\\7.2&64\end{pmatrix}$，第一主成分从 $20.9^\circ$ 转到 $83.4^\circ$，占总方差的比例从 $87\%$ 升到 $98\%$。`,T`反过来 $k=0.1$ 时转到约 $1.8^\circ$，几乎就是 $x$ 轴。标准化后，三种单位下的特征值都是 $1\pm0.6$，即 $1.6$ 和 $0.4$。`]},eq:[T`y'=k\,y,\qquad\mathbf S'=\begin{pmatrix}S_{xx}&kS_{xy}\\kS_{xy}&k^2S_{yy}\end{pmatrix}`,T`x_i\to\frac{x_i-\bar x_i}{\sigma_i},\qquad\mathbf S\to\mathbf R=\begin{pmatrix}1&r\\r&1\end{pmatrix}`,T`\lambda(\mathbf R)=1\pm|r|`],terms:[T`标准化见 PRML 12.22 式，笔记第 818 页。$r$ 是样本相关系数，不随 $k$ 改变。图中纵轴是换算后的数值 $k\,y$；横纵比例相同，所以看到的角度就是数值意义下的主成分方向。$\lambda(\mathbf R)=1\pm|r|$ 是本页对二维情况的推导。`],try:'点击“设置实验条件”后，在更多参数中把换算系数 k 从 1 拖到 10，再拖到 0.1，观察青色主成分方向和图下方的比例。',deeper:'标准化让每一维的方差都等于 1，但也把噪声很大、不重要的通道放大到同样的权重。是否标准化、按什么尺度缩放，取决于各维误差在任务中的实际意义。'},
 {title:'白化：把椭圆变成圆',p:[T`用特征向量旋转坐标，再把每个方向除以 $\sqrt{\lambda_i}$，得到 $\mathbf y_n=\mathbf L^{-1/2}\mathbf U^{\mathsf T}(\mathbf x_n-\bar{\mathbf x})$。新数据均值为 $\mathbf 0$、协方差为单位阵：椭圆形的点云变成了圆形，这叫白化或球化。`,T`白化后的欧氏距离 $\|\mathbf y\|$ 就是原数据的马氏距离 $\sqrt{(\mathbf x-\bar{\mathbf x})^{\mathsf T}\mathbf S^{-1}(\mathbf x-\bar{\mathbf x})}$。若数据是二维高斯，$\|\mathbf y\|^2\le5.99$ 的圆大约包含 $95\%$ 的点，就是高斯模块中的 95% 椭圆。`],example:{title:'例子：两个“一样远”的点',p:[T`沿 $\mathbf u_1$ 离均值 $\sqrt{2.53}\approx1.59\,\mathrm{mm}$ 的点，和沿 $\mathbf u_2$ 离均值 $\sqrt{0.36}\approx0.60\,\mathrm{mm}$ 的点，白化后都落在单位圆上。`,T`后者的欧氏距离小得多，但在误差本来就很小的方向上偏了 $0.60\,\mathrm{mm}$，同样少见。`]},eq:[T`\mathbf y_n=\mathbf L^{-1/2}\mathbf U^{\mathsf T}(\mathbf x_n-\bar{\mathbf x})`,T`\frac1N\sum_n\mathbf y_n\mathbf y_n^{\mathsf T}=\mathbf L^{-1/2}\mathbf U^{\mathsf T}\mathbf S\mathbf U\mathbf L^{-1/2}=\mathbf I`,T`\|\mathbf y\|^2=(\mathbf x-\bar{\mathbf x})^{\mathsf T}\mathbf S^{-1}(\mathbf x-\bar{\mathbf x})`],terms:[T`$\mathbf U=(\mathbf u_1,\mathbf u_2)$，$\mathbf L=\operatorname{diag}(\lambda_1,\lambda_2)$。PRML 12.24 式，笔记第 819 页。白化后的坐标没有单位。实线圆半径为 $1$，虚线圆满足 $\|\mathbf y\|^2=5.99$（$\chi^2(2)$ 的 $0.95$ 分位数）。`],try:'把相关系数从 0.6 调到 0.9，原数据变得更扁，但白化后的点云仍然是圆形。',deeper:T`白化用的是样本协方差。$\lambda_2$ 很小时，除以 $\sqrt{\lambda_2}$ 会把这个方向上的噪声大幅放大；样本少时 $\mathbf S$ 的估计也不稳定。笔记第 819–820 页还比较了 PCA 与 Fisher 判别：后者利用类别标签，选出的投影方向可能与第一主成分几乎相反。`}
];
quizBank.pca=[
 question(T`把样本投影到过均值、方向为单位向量 $\mathbf u$ 的直线上，第 $n$ 个样本的坐标是？`,[[T`$\|\mathbf x_n\|$`,T`这是到原点的距离，与方向 $\mathbf u$ 无关。`],[T`$\mathbf x_n^{\mathsf T}\bar{\mathbf x}$`,T`这是样本与均值的内积，不是沿 $\mathbf u$ 的坐标。`],[T`$\mathbf u^{\mathsf T}(\mathbf x_n-\bar{\mathbf x})$`,T`先减去均值，再与单位向量做内积，得到沿 $\mathbf u$ 的有符号长度。`],[T`$\mathbf u^{\mathsf T}\mathbf S\mathbf u$`,T`这是所有投影坐标的方差，不是单个样本的坐标。`]],2,T`投影长度 $=\|\mathbf a\|\cos\theta=\mathbf u^{\mathsf T}\mathbf a$，其中 $\mathbf a$ 是从均值指向样本的向量。`,T`把 $\theta$ 设为 $0$：每个投影点与对应样本的横坐标相同，都落在过均值的水平线上。`,{theta:0,rho:.6,sx:1.5,sy:.8,n:200,logk:0}),
 question(T`使投影方差 $\mathbf u^{\mathsf T}\mathbf S\mathbf u$ 最大的单位向量 $\mathbf u$ 是？`,[[T`$\mathbf S$ 最大特征值对应的特征向量`,T`拉格朗日条件给出 $\mathbf S\mathbf u=\lambda\mathbf u$，且投影方差等于 $\lambda$，所以取最大的 $\lambda_1$。`],[T`样本均值的方向`,T`投影前已经减去均值，均值的方向与数据的分散方向无关。`],[T`$\mathbf S$ 最小特征值对应的特征向量`,T`它使投影方差最小，也就是重建误差最大的方向。`],[T`任何方向都一样`,T`只有 $\lambda_1=\lambda_2$ 时才如此。`]],0,T`把 $\mathbf u$ 写成特征向量的组合 $a\mathbf u_1+b\mathbf u_2$（$a^2+b^2=1$），投影方差是多少？`,T`转动 $\theta$，投影方差在紫色虚线与青色实线重合时达到最大，并等于 $\lambda_1$。`,{theta:60,rho:.6,sx:1.5,sy:.8,n:200,logk:0}),
 question(T`对同一批二维数据，任意方向 $\mathbf u$ 的投影方差与平均重建误差 $J$ 之和等于？`,[[T`$\lambda_1$`,T`只有误差为零时投影方差才等于 $\lambda_1$，二维数据一般做不到。`],[T`$0$`,T`两项都非负。`],[T`$1$`,T`$\mathbf u$ 是单位向量，但方差和误差的单位是 $\mathrm{mm}^2$，和不等于 $1$。`],[T`$\operatorname{tr}\mathbf S=\lambda_1+\lambda_2$`,T`勾股定理：到均值的距离平方分成沿 $\mathbf u$ 和垂直于 $\mathbf u$ 两部分，平均后分别是投影方差和 $J$。`]],3,T`误差向量与 $\mathbf u$ 垂直。对每个样本用一次勾股定理。`,T`转动 $\theta$，观察图下方“投影方差 + 误差”始终等于 $\operatorname{tr}\mathbf S$。`,{theta:60,rho:.6,sx:1.5,sy:.8,n:200,logk:0}),
 question(T`其他都不变，只把 $y$ 改用 $0.1\,\mathrm{mm}$ 为单位记录（数值变为 $10$ 倍）。第一主成分方向会怎样？`,[[T`不变，因为物理数据没变`,T`PCA 只看数值，$y$ 方向的方差变成 $100$ 倍，结果会变。`],[T`转向 $y$ 轴`,T`$S'_{yy}=100S_{yy}$，$y$ 方向的数值方差占了主导，本例从 $20.9^\circ$ 转到 $83.4^\circ$。`],[T`转向 $x$ 轴`,T`$x$ 的数值没有变，$y$ 的数值变大，方向应当靠近 $y$ 轴。`],[T`翻转 $180^\circ$`,T`方向翻转 $180^\circ$ 表示同一条直线，不会因为换单位而发生。`]],1,T`写出换算后的协方差阵：哪一项乘了 $k^2$？`,T`在更多参数中把 $k$ 从 $1$ 调到 $10$，观察青色实线和图下方的角度。`,{theta:0,rho:.6,sx:1.5,sy:.8,n:200,logk:0}),
 question(T`白化 $\mathbf y_n=\mathbf L^{-1/2}\mathbf U^{\mathsf T}(\mathbf x_n-\bar{\mathbf x})$ 之后，样本协方差是？`,[[T`仍是 $\mathbf S$`,T`旋转和缩放都会改变协方差。`],[T`$\mathbf S^{-1}$`,T`$\mathbf S^{-1}$ 出现在马氏距离里，不是白化后的协方差。`],[T`单位阵 $\mathbf I$`,T`$\mathbf U^{\mathsf T}\mathbf S\mathbf U=\mathbf L$，再左右各乘 $\mathbf L^{-1/2}$ 得到 $\mathbf I$。`],[T`$\mathbf L=\operatorname{diag}(\lambda_1,\lambda_2)$`,T`这是只旋转、不缩放时的协方差。`]],2,T`先算 $\mathbf U^{\mathsf T}\mathbf S\mathbf U$。`,T`观察图下方白化后协方差的三个元素：$1$、$0$、$1$。`,{theta:0,rho:.6,sx:1.5,sy:.8,n:200,logk:0})
];
quizBank.pca.forEach((q,i)=>q.id='pca-'+i);
derivations.pca=[['投影坐标的方差',T`\frac1N\sum_n\bigl(\mathbf u^{\mathsf T}(\mathbf x_n-\bar{\mathbf x})\bigr)^2=\mathbf u^{\mathsf T}\Bigl[\frac1N\sum_n(\mathbf x_n-\bar{\mathbf x})(\mathbf x_n-\bar{\mathbf x})^{\mathsf T}\Bigr]\mathbf u=\mathbf u^{\mathsf T}\mathbf S\mathbf u`,T`投影坐标的均值为 $0$，所以平方的平均就是方差（笔记第 811 页）。`],['拉格朗日条件',T`\frac{\partial}{\partial\mathbf u}\Bigl[\mathbf u^{\mathsf T}\mathbf S\mathbf u+\lambda(1-\mathbf u^{\mathsf T}\mathbf u)\Bigr]=2\mathbf S\mathbf u-2\lambda\mathbf u=\mathbf 0`,T`用到 $\mathrm d(\mathbf u^{\mathsf T}\mathbf S\mathbf u)/\mathrm d\mathbf u=(\mathbf S+\mathbf S^{\mathsf T})\mathbf u=2\mathbf S\mathbf u$。左乘 $\mathbf u^{\mathsf T}$ 得 $\mathbf u^{\mathsf T}\mathbf S\mathbf u=\lambda$。`],['误差与主方向垂直',T`\mathbf x_n-\tilde{\mathbf x}_n=(\mathbf x_n-\bar{\mathbf x})-z_n\mathbf u,\qquad\mathbf u^{\mathsf T}(\mathbf x_n-\tilde{\mathbf x}_n)=z_n-z_n=0`,T`PRML 12.14 式（笔记第 814 页）的二维、$M=1$ 情形。`],['方差与误差之和',T`\|\mathbf x_n-\bar{\mathbf x}\|^2=z_n^2+\|\mathbf x_n-\tilde{\mathbf x}_n\|^2\;\Rightarrow\;\operatorname{tr}\mathbf S=\mathbf u^{\mathsf T}\mathbf S\mathbf u+J`,T`两边对 $n$ 平均，并用 $\frac1N\sum_n\|\mathbf x_n-\bar{\mathbf x}\|^2=\operatorname{tr}\mathbf S$。$\mathbf u=\mathbf u_1$ 时 $J=\lambda_2$（PRML 12.18 式）。`],['白化后的协方差',T`\frac1N\sum_n\mathbf y_n\mathbf y_n^{\mathsf T}=\mathbf L^{-1/2}\mathbf U^{\mathsf T}\mathbf S\,\mathbf U\mathbf L^{-1/2}=\mathbf L^{-1/2}\mathbf L\mathbf L^{-1/2}=\mathbf I`,T`用到 $\mathbf S\mathbf U=\mathbf U\mathbf L$ 和 $\mathbf U^{\mathsf T}\mathbf U=\mathbf I$（笔记第 819 页）。`]];
assemblyConnections.pca=[
 {title:'重复定位误差的主方向',body:[T`把多次到达同一目标点的两轴误差画出来，第一主成分给出误差最分散的方向。若它与某个关节或某条运动轴的方向接近，可以作为排查误差来源的线索。`,T`这只是线索，不是结论。主方向由数据统计得到，误差来源仍需结合机构和实验确认。`],more:[['先看均值，再看主方向',T`PCA 先减去均值。均值本身（系统偏差）可以通过标定补偿，主成分描述的是去掉均值后的随机分散。`],['样本要足够',T`两个特征值接近时，主方向对样本非常敏感。可以换几组样本比较，看方向是否稳定。`]]},
 {title:'方差最大不等于对装配最重要',body:[T`PCA 只看数据自身的分散程度，不知道任务关心哪个方向。孔轴配合中，影响成败的可能是垂直于插入方向的误差，即使它不是方差最大的方向。`,T`若有“成功/失败”的标签，Fisher 判别这类有监督方法会直接寻找最能区分两类的方向，结果可能与第一主成分完全不同（笔记第 819–820 页）。`],more:[['先定义关心的量',T`用 PCA 降维之前，先确认被丢弃的方向在任务中确实不重要。`],['和二分类模块的联系',T`二分类模块用的是一维读数。若有多个读数，可以先用 PCA 观察数据结构，但判定边界应由带标签的数据决定。`]]},
 {title:'用一个数概括两轴误差',body:[T`保留第一主成分，相当于用沿 $\mathbf u_1$ 的坐标 $z_n$ 记录每次误差，丢掉的部分平均为 $\lambda_2$。本例保留约 $87\%$ 的总方差。`,T`维数很高时（例如力矩传感器的六个通道或一段时间序列），这种压缩更有价值。保留几个主成分，可以按累计方差比例或下游任务的效果来选。`],more:[['丢掉的部分去了哪里',T`重建误差 $J$ 告诉我们平均丢了多少，但不告诉我们丢掉的是噪声还是有用信号。需要结合任务判断。`],['计算量',T`维数为 $D$ 时，求全部特征向量的计算量约为 $O(D^3)$；只要前几个主成分时可以用更快的方法（笔记第 812 页）。`]]},
 {title:'混合单位的传感器先缩放',body:[T`把位置（$\mathrm{mm}$）和力（$\mathrm N$）放在一起做 PCA 时，换一个单位就会改变结果，本页第 4 步演示了这一点。常见做法是先标准化每个通道。`,T`标准化也有代价：噪声大、与任务无关的通道会被放大到与关键通道同样的权重。也可以按各通道的允许误差或测量精度来缩放，这需要工程判断。`],more:[['标准化用哪批数据',T`标准化所用的均值和标准差应当来自训练数据，并在新数据上沿用同样的数值，不能每批数据各自重新计算。`],['与梯度下降模块的联系',T`标准化同样能改善梯度下降的条件数。两个模块里的缩放出于不同目的，但都说明了数值尺度会影响算法结果。`]]},
 {title:'白化与异常误差检测',body:[T`白化后，用到原点的距离判断一次误差是否异常，等价于用马氏距离。它会自动考虑“这个方向上误差通常有多大”，比直接用欧氏距离更合理。`,T`阈值 $5.99$ 只在误差服从二维高斯时对应 $95\%$。真实数据可能有拖尾，阈值应在独立数据上检验误报率。`],more:[['小特征值方向要小心',T`$\lambda_2$ 很小时，该方向的微小测量噪声在白化后会被放大，可能造成误报。可以给 $\lambda_i$ 加一个下限。`],['协方差会随工况变化',T`速度、负载和温度改变后，误差的协方差可能变化。用于检测的 $\mathbf S$ 应来自相同工况的数据。`]]}
];
function pcaPlot(){
 const p=current(),step=state.step,blue=color('blue'),teal=color('teal'),orange=color('orange'),purple=color('purple'),muted=color('muted');
 const raw=pcaData(p,state.seed),k=10**p.logk,pts=step===3?raw.map(([x,y])=>[x,k*y]):raw,st=pcaStats(pts);
 let f,h,legend,r;
 if(step===4){
  const w=pcaWhiten(raw,st),q95=Math.sqrt(-2*Math.log(.05));f=frame(-3.6,3.6,-3.6,3.6,T`y_1`,T`y_2`,true);const {X,Y}=f,scale=(f.R-f.L)/(f.xmax-f.xmin);
  h=f.h+'<g clip-path="url(#plot-clip)">'+'<circle class="unit-circle" cx="'+fmt(X(0),2)+'" cy="'+fmt(Y(0),2)+'" r="'+fmt(scale,2)+'" fill="none" stroke="'+teal+'" stroke-width="1.8"/><circle class="q95-circle" cx="'+fmt(X(0),2)+'" cy="'+fmt(Y(0),2)+'" r="'+fmt(q95*scale,2)+'" fill="none" stroke="'+purple+'" stroke-width="1.5" stroke-dasharray="6 4"/>'+w.map(([a,b])=>dot(fmt(X(a),2),fmt(Y(b),2),2.3,blue,.5)).join('')+'</g>';
  const n=w.length,c11=w.reduce((s,q)=>s+q[0]*q[0],0)/n,c12=w.reduce((s,q)=>s+q[0]*q[1],0)/n,c22=w.reduce((s,q)=>s+q[1]*q[1],0)/n,inside=w.filter(([a,b])=>a*a+b*b<=q95*q95).length;
  legend=legendItem('白化后的样本',blue,'point')+legendItem(T`单位圆 $\|\mathbf y\|=1$`,teal)+legendItem(T`$\|\mathbf y\|^2=5.99$`,purple,'dashed');
  r=readout('原数据特征值',T`\lambda_1=${fmt(st.l1,3)},\ \lambda_2=${fmt(st.l2,3)}\,\mathrm{mm}^2`)+readout('白化后协方差',T`\begin{pmatrix}${fmt(c11,2)}&${fmt(c12,2)}\\${fmt(c12,2)}&${fmt(c22,2)}\end{pmatrix}`)+readout(T`虚线圆内样本`,T`${inside}/${n}\quad(${fmt(100*inside/n,1)}\%)`);
  return{f,h,legend,r};
 }
 const sd=Math.sqrt(Math.max(st.S[0][0],st.S[1][1])),extent=Math.max(3.2*sd,1);
 f=frame(-extent,extent,-extent,extent,T`x\,/\,\mathrm{mm}`,step===3?T`k\,y\,/\,\mathrm{mm}`:T`y\,/\,\mathrm{mm}`,true);const {X,Y}=f,L=4*extent,line=(u,col,dash,width,cls)=>'<line class="'+cls+'" x1="'+fmt(X(st.mean[0]-L*u[0]),2)+'" y1="'+fmt(Y(st.mean[1]-L*u[1]),2)+'" x2="'+fmt(X(st.mean[0]+L*u[0]),2)+'" y2="'+fmt(Y(st.mean[1]+L*u[1]),2)+'" stroke="'+col+'" stroke-width="'+width+'"'+(dash?' stroke-dasharray="'+dash+'"':'')+'/>';
 h=f.h+'<g clip-path="url(#plot-clip)">';
 const theta=p.theta*PI/180,proj=step<3?pcaProject(pts,st,theta):null;
 if(proj){h+=pts.map(([x,y],i)=>'<line x1="'+fmt(X(x),2)+'" y1="'+fmt(Y(y),2)+'" x2="'+fmt(X(proj.recon[i][0]),2)+'" y2="'+fmt(Y(proj.recon[i][1]),2)+'" stroke="'+muted+'" stroke-width="'+(step===2?1:.7)+'" opacity="'+(step===2?.7:.45)+'"/>').join('')}
 if(step>=1)h+=line(st.u1,teal,'',2.2,'pc1-axis');
 if(step===3)h+=line(st.u2,orange,'6 4',1.5,'pc2-axis');
 if(proj)h+=line(proj.u,purple,'6 4',1.7,'projection-line');
 h+=pts.map(([x,y])=>dot(fmt(X(x),2),fmt(Y(y),2),2.3,blue,.5)).join('');
 if(proj)h+=proj.recon.map(([x,y])=>dot(fmt(X(x),2),fmt(Y(y),2),2,orange,.75)).join('');
 h+='<path class="sample-mean" d="M'+fmt(X(st.mean[0])-6,2)+','+fmt(Y(st.mean[1]),2)+'h12M'+fmt(X(st.mean[0]),2)+','+fmt(Y(st.mean[1])-6,2)+'v12" fill="none" stroke="'+teal+'" stroke-width="2.7"/></g>';
 legend=legendItem('样本',blue,'point')+meanLegend(T`样本均值 $\bar{\mathbf x}$`,teal,'cross');
 if(proj)legend+=legendItem(T`投影方向 $\mathbf u$`,purple,'dashed')+legendItem('投影点',orange,'point')+legendItem(step===2?'重建误差（垂直于投影方向）':'样本到投影点',muted);
 if(step>=1)legend+=legendItem(T`第一主成分 $\mathbf u_1$`,teal);
 if(step===3)legend+=legendItem(T`第二主成分 $\mathbf u_2$`,orange,'dashed');
 const unit=step===3?'':T`\,\mathrm{mm}^2`;
 if(step===0)r=readout('投影方向',T`\theta=${fmt(p.theta,0)}^\circ`)+readout('投影方差',T`\mathbf u^{\mathsf T}\mathbf S\mathbf u=${fmt(proj.variance,3)}${unit}`)+readout('样本数',String(pts.length));
 else if(step===1)r=readout(T`投影方向 / 第一主成分`,T`${fmt(p.theta,0)}^\circ\,/\,${fmt(pcaAngle(st.angle),1)}^\circ`)+readout('投影方差',T`\mathbf u^{\mathsf T}\mathbf S\mathbf u=${fmt(proj.variance,3)}${unit}`)+readout('最大特征值',T`\lambda_1=${fmt(st.l1,3)}${unit}`);
 else if(step===2)r=readout('投影方差 + 重建误差',T`${fmt(proj.variance,3)}+${fmt(proj.J,3)}=${fmt(proj.variance+proj.J,3)}${unit}`)+readout('总方差',T`\operatorname{tr}\mathbf S=${fmt(st.trace,3)}${unit}`)+readout('最小误差',T`\lambda_2=${fmt(st.l2,3)}${unit}`);
 else r=readout('第一主成分方向',T`${fmt(pcaAngle(st.angle),1)}^\circ`)+readout('第一主成分占比',T`\lambda_1/(\lambda_1+\lambda_2)=${fmt(100*st.l1/st.trace,1)}\%`)+readout('标准化后特征值',T`1\pm|r|=${fmt(1+Math.abs(st.r),2)},\ ${fmt(1-Math.abs(st.r),2)}`);
 return{f,h,legend,r};
}
// ---- Module 7: two-layer neural network (PRML 5.1 feed-forward functions, 5.2.1 parameter symmetries, 5.3 error backpropagation, 5.5.2 early stopping).
// One input x, M tanh hidden units, one linear output: a_j = w_j x + b_j, z_j = tanh(a_j), y = sum_j v_j z_j + c.
// Error E(w) = (1/2N) sum_n (y_n - t_n)^2, so the reported MSE is 2E. Data are the noisy sine samples of the regression module.
const NN_MAX=10000,NN_KS=Array.from({length:81},(_,i)=>Math.round(10**(i*.05))),NN_MARK=new Set(NN_KS);
const nnK=p=>NN_KS[clamp(Math.round(p.logiter/.05),0,80)];
// Engine-independent tanh. Math.tanh/log/cos may differ by one ulp between browsers, and long training runs amplify such
// differences into different local minima. Only +, -, *, / and Math.round are used here, which IEEE 754 makes exact.
const NN_P2=(()=>{const a=[1];for(let i=1;i<100;i++)a.push(a[i-1]/2);return a})();
function nnExpm1Neg(x){// e^x - 1 for -60 <= x <= 0
 const n=Math.round(x/.6931471805599453),r=x-n*.6931471803691238-n*1.9082149292705877e-10;let q=1/6227020800;for(let i=12;i>=1;i--)q=q*r+NN_INV_FACT[i];const em1=q*r;return n===0?em1:NN_P2[-n]*(1+em1)-1}
const NN_INV_FACT=(()=>{const a=[1];for(let i=1;i<=13;i++)a.push(a[i-1]/i);return a})();
function nnTanh(a){const x=a<0?-a:a;if(x>=30)return a<0?-1:1;const t=nnExpm1Neg(-2*x),y=-t/(2+t);return a<0?-y:y}
const nnRound=v=>Math.round(v*1e9)/1e9;
// Initial weights: w_j ~ N(0, 4^2); b_j = -w_j c_j with c_j ~ U(0,1) puts each tanh step inside the data range; v_j ~ N(0, 1/M); c = 0.
function nnInit(M,init){const r=rng(init*7919+313),w=[],b=[],v=[];for(let j=0;j<M;j++){const wj=nnRound(4*normal(r)),cj=r();w.push(wj);b.push(nnRound(-wj*cj));v.push(nnRound(normal(r)/Math.sqrt(M)))}return{w,b,v,c:0}}
const nnCopy=n=>({w:[...n.w],b:[...n.b],v:[...n.v],c:n.c});
function nnHidden(n,x){return n.w.map((w,j)=>nnTanh(w*x+n.b[j]))}
function nnPredict(n,x){let y=n.c;for(let j=0;j<n.w.length;j++)y+=n.v[j]*nnTanh(n.w[j]*x+n.b[j]);return y}
function nnLoss(n,pts){let s=0;for(const q of pts)s+=(nnPredict(n,q.x)-q.y)**2;return s/(2*pts.length)}
// Backpropagation (PRML 5.53-5.67 with tanh hidden units and a linear output): delta_k = y - t, delta_j = (1 - z_j^2) v_j delta_k.
function nnBackprop(n,pts){const M=n.w.length,N=pts.length,g={w:Array(M).fill(0),b:Array(M).fill(0),v:Array(M).fill(0),c:0};let E=0;for(const q of pts){const z=nnHidden(n,q.x);let y=n.c;for(let j=0;j<M;j++)y+=n.v[j]*z[j];const dk=y-q.y;E+=dk*dk/(2*N);g.c+=dk/N;for(let j=0;j<M;j++){g.v[j]+=dk*z[j]/N;const dj=(1-z[j]*z[j])*n.v[j]*dk;g.w[j]+=dj*q.x/N;g.b[j]+=dj/N}}return{E,g}}
const nnFlat=n=>[...n.w,...n.b,...n.v,n.c];
const nnUnflat=(M,a)=>({w:a.slice(0,M),b:a.slice(M,2*M),v:a.slice(2*M,3*M),c:a[3*M]});
// Finite-difference gradient (PRML 5.68 forward, 5.69 central) for checking backpropagation.
function nnNumGrad(n,pts,eps,central=true){const M=n.w.length,a=nnFlat(n),E0=central?0:nnLoss(n,pts);return a.map((_,i)=>{const up=[...a];up[i]+=eps;if(!central)return(nnLoss(nnUnflat(M,up),pts)-E0)/eps;const dn=[...a];dn[i]-=eps;return(nnLoss(nnUnflat(M,up),pts)-nnLoss(nnUnflat(M,dn),pts))/(2*eps)})}
// Sign flip of hidden unit j (PRML 5.2.1): tanh(-a) = -tanh(a), so negating w_j, b_j and v_j leaves y(x) unchanged.
function nnFlip(n,j){const m=nnCopy(n);m.w[j]=-m.w[j];m.b[j]=-m.b[j];m.v[j]=-m.v[j];return m}
const nnSci=x=>{if(!(x>0))return'0';let e=Math.floor(Math.log10(x)),m=x/10**e;if(fmt(m,1)==='10.0'){m=1;e++}return fmt(m,1)+T`\times10^{${e}}`};
const nnSymmetry=M=>{let f=2**M;for(let i=2;i<=M;i++)f*=i;return f};
// Full-batch gradient descent w <- w - eta grad E for NN_MAX iterations; snapshots at the iteration counts the slider can show.
const nnCache=new Map();
function nnRun(p,seed){const key=[p.M,p.rate,p.n,p.noise,p.init,seed].join();if(nnCache.has(key))return nnCache.get(key);
 const raw=regressionData(p,seed),round=d=>d.map(q=>({x:nnRound(q.x),y:nnRound(q.y)})),data={train:round(raw.train),valid:round(raw.valid)},net=nnInit(p.M,p.init),snaps=new Map(),rec=k=>snaps.set(k,{net:nnCopy(net),train:2*nnLoss(net,data.train),valid:2*nnLoss(net,data.valid)});let diverged=0;rec(0);
 // Same arithmetic as nnBackprop, unrolled into flat arrays because this loop runs NN_MAX times per setting.
 const M=p.M,N=data.train.length,xs=data.train.map(q=>q.x),ts=data.train.map(q=>q.y),z=new Float64Array(M),gw=new Float64Array(M),gb=new Float64Array(M),gv=new Float64Array(M);
 for(let k=1;k<=NN_MAX;k++){gw.fill(0);gb.fill(0);gv.fill(0);let gc=0;for(let n=0;n<N;n++){const x=xs[n];let y=net.c;for(let j=0;j<M;j++){z[j]=nnTanh(net.w[j]*x+net.b[j]);y+=net.v[j]*z[j]}const dk=y-ts[n];gc+=dk/N;for(let j=0;j<M;j++){gv[j]+=dk*z[j]/N;const dj=(1-z[j]*z[j])*net.v[j]*dk;gw[j]+=dj*x/N;gb[j]+=dj/N}}
  let big=Math.abs(net.c-=p.rate*gc);for(let j=0;j<M;j++){net.w[j]-=p.rate*gw[j];net.b[j]-=p.rate*gb[j];net.v[j]-=p.rate*gv[j];big=Math.max(big,Math.abs(net.w[j]),Math.abs(net.b[j]),Math.abs(net.v[j]))}if(!(big<1e6)){diverged=k;break}if(NN_MARK.has(k))rec(k)}
 const run={data,snaps,diverged};if(nnCache.size>40)nnCache.delete(nnCache.keys().next().value);nnCache.set(key,run);return run}
const nnAt=(run,k)=>run.snaps.get(k)||null;
defaults.nn={M:3,logiter:3,rate:.3,init:1,n:12,noise:.25,logeps:-3};
topics.nn={name:'单隐层神经网络',source:'PDF 第 267–312 页',steps:['把 S 形曲线加起来','用梯度下降训练','反向传播与梯度检验','提前停止','不同初值与对称性']};
state.params.nn=structuredClone(defaults.nn);
controlSpecs.nn=[['M','隐单元个数 $M$',1,10,1,0,''],['logiter','迭代次数 $k$',0,4,.05,0,'iterint'],['rate','学习率 $\\eta$',.05,1,.05,2,''],['init','初值编号',1,20,1,0,''],['n','训练样本数 $N$',6,30,1,0,''],['noise','噪声标准差 $\\sigma$',0,.5,.05,2,''],['logeps','差分步长 $\\varepsilon$',-8,-1,.5,1,'exp10']];
presetBank.nn=[['只有 1 个隐单元',{M:1}],['10 个隐单元',{M:10}],['学习率过大',{M:10,rate:1}]];
lessons.nn=[
 {title:'两层网络：把几条 S 形曲线加起来',p:[T`回归模块用多项式拟合正弦规律，基函数 $1,x,x^2,\dots$ 是固定的。神经网络换一种做法：基函数本身带参数，由数据来调。本页的网络有一个输入 $x$、$M$ 个隐单元和一个输出：每个隐单元先算 $a_j=w_jx+b_j$，再经过 $z_j=\tanh(a_j)$；输出 $y=\sum_j v_jz_j+c$。`,T`$\tanh$ 是一条从 $-1$ 升到 $1$ 的 S 形曲线。$w_j$ 决定它有多陡（符号决定朝哪边升），台阶中心在 $a_j=0$，即 $x=-b_j/w_j$；$v_j$ 决定它的幅度。几条这样的曲线加起来，就能拼出正弦的起伏。激活函数必须是非线性的：若 $z_j=a_j$，整个网络合并同类项后仍是 $x$ 的一次函数。`],example:{title:'例子：两个隐单元在 x = 0.5 处的输出',p:[T`取 $w=(4,6)$、$b=(-2,-1)$、$v=(1,0.5)$、$c=-0.2$。在 $x=0.5$：$a_1=0$，$z_1=\tanh0=0$；$a_2=2$，$z_2=\tanh2=0.964$。`,T`输出 $y=1\times0+0.5\times0.964-0.2=0.282$。$M$ 个隐单元共有 $3M+1$ 个参数。本页默认 $M=3$，共 $10$ 个参数，而训练样本只有 $12$ 个。`]},eq:[T`a_j=w_jx+b_j,\qquad z_j=\tanh(a_j)`,T`y(x,\mathbf w)=\sum_{j=1}^{M}v_jz_j+c`,T`\tanh(a)=\frac{e^{a}-e^{-a}}{e^{a}+e^{-a}}`],terms:[T`本页记号与 PRML 5.62–5.64 式（笔记第 289 页）的对应：$w_j=w^{(1)}_{j1}$，$b_j=w^{(1)}_{j0}$，$v_j=w^{(2)}_{1j}$，$c=w^{(2)}_{10}$。按笔记第 269 页的数法，这是“两层网络”（只数带参数的层）。回归问题的输出取恒等函数（笔记第 272 页）。紫色细线是各隐单元的贡献 $v_jz_j(x)$，蓝色粗线是它们的和再加 $c$。图中网络已训练 $1000$ 次，训练方法见下一步。`],try:'把隐单元个数 M 从 1 调到 6，观察紫色细线的条数，以及蓝色曲线能弯几次。',deeper:T`不限制隐单元个数时，两层网络能以任意精度逼近有界区间上的连续函数（万能近似，笔记第 271 页）。这只说明合适的权重“存在”，不说明用有限的数据和梯度下降一定能找到它们。`},
 {title:'用梯度下降训练',p:[T`训练就是调整全部 $3M+1$ 个参数，使误差 $E(\mathbf w)=\frac1{2N}\sum_n\bigl(y(x_n,\mathbf w)-t_n\bigr)^2$ 变小。和梯度下降模块一样，每次沿负梯度走一小步：$\mathbf w\leftarrow\mathbf w-\eta\nabla E$。这里每一步都用全部 $N=12$ 个样本，即批量梯度下降。`,T`不同之处是：$E$ 不再是参数的二次函数，没有闭式解，等高线也不是椭圆。初始权重是随机的，所以训练前的曲线（紫色虚线）和正弦没有关系。随着迭代，蓝色曲线逐渐弯向样本。`],example:{title:'例子：误差随迭代下降',p:[T`默认设置（$M=3$、$\eta=0.3$）下，训练 MSE 从初始的 $0.483$ 降到第 $10$ 次的 $0.156$、第 $100$ 次的 $0.107$、第 $1000$ 次的 $0.055$。`,T`下降先快后慢：从第 $100$ 次到第 $1000$ 次，多用了 $900$ 次迭代，MSE 只减少约一半。MSE 等于 $2E$，即平均平方误差，和回归模块的读数含义相同。`]},eq:[T`E(\mathbf w)=\frac{1}{2N}\sum_{n=1}^{N}\bigl(y(x_n,\mathbf w)-t_n\bigr)^2`,T`\mathbf w^{(k+1)}=\mathbf w^{(k)}-\eta\,\nabla E\bigl(\mathbf w^{(k)}\bigr)`,T`\mathrm{MSE}=2E`],terms:[T`PRML 的误差是 $\frac12\sum_n(\cdot)^2$（5.11 式），不除以 $N$。本页除以 $N$，只相当于把学习率缩小 $N$ 倍，不改变最优点。梯度计算和参数更新是两个独立的步骤（笔记第 287 页），梯度怎么算见下一步。学习率过大时训练会发散。`],try:'把迭代次数从 1 拖到 1000，观察蓝色曲线如何离开紫色虚线、弯向样本，以及训练 MSE 的变化。',deeper:'迭代次数滑块是对数刻度。页面对每组参数从同一个初值训练 10000 次并记录中间结果，拖动滑块只是查看不同时刻。实际训练常用 mini-batch 和更好的优化方法（笔记第 286 页）；这里为了结果可复现，只用最简单的批量梯度下降。'},
 {title:'反向传播：用链式法则一次算出全部梯度',p:[T`梯度下降要用到 $E$ 对每个参数的偏导。对一个样本 $E_n=\frac12(y_n-t_n)^2$：先前向算出 $a_j$、$z_j$、$y$，再从输出往回算“误差信号”。输出端 $\delta_k=y-t$；隐单元 $\delta_j=(1-z_j^2)\,v_j\,\delta_k$，其中 $1-z_j^2$ 是 $\tanh$ 的导数。`,T`每个参数的偏导 = 它所连接的下一层单元的 $\delta$ × 这条连线输入端的值：$\partial E_n/\partial v_j=\delta_kz_j$，$\partial E_n/\partial w_j=\delta_jx$，偏置的输入看作 $1$。全部 $W$ 个偏导只需一次前向、一次反向，计算量为 $O(W)$。`],example:{title:'例子：一个样本、一个隐单元',p:[T`取 $w=2$、$b=-0.5$、$v=1.5$、$c=0$，样本 $x=0.5$、$t=1$。前向：$a=0.5$，$z=\tanh0.5=0.462$，$y=1.5\times0.462=0.693$。`,T`反向：$\delta_k=0.693-1=-0.307$，$\delta_j=(1-0.462^2)\times1.5\times(-0.307)=-0.362$，所以 $\partial E_n/\partial w=\delta_jx=-0.181$，$\partial E_n/\partial v=\delta_kz=-0.142$。用 $\varepsilon=0.01$ 的中心差分算得 $-0.18098$，与反向传播相差约 $7\times10^{-6}$；前向差分得 $-0.1788$，相差约 $2\times10^{-3}$。`]},eq:[T`\delta_k=y-t,\qquad\delta_j=(1-z_j^2)\,v_j\,\delta_k`,T`\frac{\partial E_n}{\partial v_j}=\delta_kz_j,\qquad\frac{\partial E_n}{\partial c}=\delta_k`,T`\frac{\partial E_n}{\partial w_j}=\delta_jx,\qquad\frac{\partial E_n}{\partial b_j}=\delta_j`,T`\frac{\partial E}{\partial w_j}\approx\frac{E(w_j+\varepsilon)-E(w_j-\varepsilon)}{2\varepsilon}`],terms:[T`PRML 5.65–5.67 式（笔记第 289 页）。中心差分是 PRML 5.69 式，误差为 $O(\varepsilon^2)$；前向差分（5.68 式）误差为 $O(\varepsilon)$（笔记第 290–292 页）。差分法每个参数都要重新计算 $E$，全部参数共 $O(W^2)$，所以只用来检查反向传播是否写对。图中蓝线是 $E$ 沿某个第一层权重 $w_j$ 的切片（其他参数不动，$j$ 取当前梯度最大的那个），橙色虚线是以反向传播结果为斜率的切线。默认在第 $1$ 次迭代后的权重处检验。`],try:'在更多参数中把差分步长 ε 从 10⁻³ 调到 10⁻¹，再调到 10⁻⁸，观察图下方两种差分的相对误差。',deeper:T`$\varepsilon$ 太大时截断误差大，太小时计算机的舍入误差变大（笔记第 292 页），所以相对误差在中间某个 $\varepsilon$ 附近最小。本页的 $E$ 是各 $E_n$ 的平均，梯度也是各样本梯度的平均。`},
 {title:'训练越久不一定越好：提前停止',p:[T`训练误差随迭代一直下降，但我们关心的是新数据上的误差。图中蓝线是 $12$ 个训练样本上的 MSE，橙线是 $100$ 个独立验证样本上的 MSE。开始时两者一起下降；之后训练误差继续下降，验证误差却回升，网络开始拟合噪声。`,T`提前停止：在验证误差最小的时刻停下，使用那时的权重。笔记第 312 页给出一种解释：在二次误差的近似下，训练次数 $\tau$ 与学习率 $\eta$ 的乘积起到正则化系数倒数的作用，$\alpha\approx(\tau\eta)^{-1}$。训练越久，相当于正则化越弱。`],example:{title:'例子：默认设置下的最佳停止点',p:[T`$M=3$ 时，验证 MSE 在第 $1413$ 次迭代达到最小值 $0.070$，此时训练 MSE 为 $0.037$。`,T`继续训练到第 $10000$ 次，训练 MSE 降到 $0.014$，验证 MSE 却升到 $0.165$。噪声标准差为 $0.25$，即噪声方差 $0.0625$；训练 MSE 远低于它，说明网络在记住噪声。`]},eq:[T`\tau^\ast=\arg\min_{\tau}\ \mathrm{MSE}_{\text{valid}}\bigl(\mathbf w^{(\tau)}\bigr)`,T`\alpha\approx(\tau\eta)^{-1}`],terms:[T`横轴是迭代次数的常用对数：$0,1,2,3,4$ 分别对应 $1,10,100,1000,10000$ 次。紫色竖线是当前迭代次数，青色点是验证误差最小处。$\alpha\approx(\tau\eta)^{-1}$ 是笔记在二次误差近似下的结论（PRML 5.5.2 节），这里只作定性参考。验证样本不参与训练，否则就不能代表新数据。`],try:'拖动迭代次数，让紫色竖线对准青色点；再把隐单元个数 M 改成 1，观察两条曲线都停在较高的位置（欠拟合）。',deeper:T`隐单元太少会欠拟合，太多会过拟合；但由于存在局部极小，验证误差不是 $M$ 的简单函数（笔记第 310 页，图 5.10），比较不同 $M$ 时应多试几个初值。权重衰减 $\lambda\|\mathbf w\|^2$ 也能抑制过拟合，但对神经网络，它在数据缩放下不再一致（笔记第 310–311 页）。`},
 {title:'不同初值，停在不同的地方',p:[T`神经网络的误差曲面不是碗形，有许多驻点（梯度为零的点），梯度下降停在哪里取决于初值。图中五条曲线来自同一批数据、同样的学习率和迭代次数，只是初始权重不同。`,T`有些不同只是表面的。$\tanh$ 是奇函数，把某个隐单元的 $w_j$、$b_j$、$v_j$ 同时取反，输出完全不变；交换两个隐单元的全部参数，输出也不变。$M$ 个隐单元共有 $M!\,2^M$ 组等价的权重，每个极小点在权重空间中都有这么多份。`],example:{title:'例子：两个隐单元',p:[T`$M=2$ 时，等价权重有 $2!\times2^2=8$ 组；$M=10$ 时有 $10!\times2^{10}\approx3.7\times10^{9}$ 组。`,T`默认数据下，$M=2$ 训练 $10000$ 次：五个初值中四个的训练 MSE 为 $0.043$，一个为 $0.038$；验证 MSE 则在 $0.096$ 到 $0.190$ 之间。训练误差几乎相同的解，在样本之间的走势可能很不一样。`]},eq:[T`\tanh(-a)=-\tanh(a)`,T`(-v_j)\tanh(-a_j)=v_j\tanh(a_j)`,T`\text{等价权重组数}=M!\,2^{M}`],terms:[T`PRML 5.2.1 节（笔记第 272 页）。笔记第 276–277 页指出：误差函数非凸，落在局部极小很常见，但局部极小往往也能给出可用的结果；不放心时可以用多个初值各训练一次，从中选最好的。图下方的“取反检验”把第一个隐单元的参数取反后重新计算输出，最大差值应为 $0$。`],try:'在更多参数中改变初值编号，观察五条曲线和图下方的误差范围；再把 M 调到 3，比较训练误差和验证误差各自的分散程度。',deeper:T`笔记第 286 页提到：数据足够多、训练足够充分时，不同初值得到的模型表现应当相近，但参数本身可以完全不同。所以不要用单个权重的数值去解释物理含义。`}
];
quizBank.nn=[
 question(T`把隐单元的激活函数换成恒等函数 $z_j=a_j$，网络输出 $y(x)$ 会变成什么？`,[[T`$x$ 的 $M$ 次多项式`,T`每个隐单元都是 $x$ 的一次函数，加起来仍是一次函数，次数不会升高。`],[T`$x$ 的一次函数`,T`$y=\sum_jv_j(w_jx+b_j)+c=\bigl(\sum_jv_jw_j\bigr)x+\bigl(\sum_jv_jb_j+c\bigr)$。`],[T`正弦函数`,T`网络没有任何周期性的部件，换成恒等函数后更不可能。`],[T`仍能逼近任意连续函数`,T`万能近似要求激活函数是非线性的。`]],1,T`把 $z_j=w_jx+b_j$ 代入 $y$，合并同类项。`,T`观察紫色细线：每条都是 S 形而不是直线，所以它们的和能够弯曲。`,{M:3,logiter:3}),
 question(T`$M=10$ 时把学习率 $\eta$ 从 $0.3$ 增大到 $1$，批量梯度下降会怎样？`,[[T`收敛更快，结果更好`,T`步长有上限，超过后每一步都会越过谷底并越走越远。`],[T`和 $\eta=0.3$ 的结果完全一样`,T`学习率决定每一步走多远，结果会不同。`],[T`速度不变，只是曲线更平滑`,T`学习率不改变模型的形式，只改变每一步的大小。`],[T`参数越来越大，训练发散`,T`本例（默认数据和初值）在第 $9$ 次迭代时参数已超过 $10^6$。与梯度下降模块相同：步长超过曲率允许的范围就会发散。`]],3,T`回想梯度下降模块：学习率超过 $2/\lambda_{\max}$ 时会发生什么？`,T`点击预设“学习率过大”（$M=10$、$\eta=1$），再把迭代次数调到 $10$ 以上，图下方显示训练在第几次迭代发散。`,{logiter:0}),
 question(T`隐单元用 $\tanh$、输出为线性时，隐单元的误差信号 $\delta_j$ 等于？`,[[T`$(1-z_j^2)\,v_j\,\delta_k$`,T`链式法则：$\partial E_n/\partial a_j=\delta_k\cdot\partial a_k/\partial z_j\cdot\partial z_j/\partial a_j=\delta_kv_j(1-z_j^2)$。`],[T`$v_j\,\delta_k$`,T`漏掉了 $\tanh$ 的导数 $1-z_j^2$。`],[T`$(1-z_j)\,\delta_k$`,T`$\tanh$ 的导数是 $1-z_j^2$，并且还要乘以连线权重 $v_j$。`],[T`$z_j\,\delta_k$`,T`这是 $\partial E_n/\partial v_j$，不是 $\delta_j$。`]],0,T`$\delta_j=\partial E_n/\partial a_j$，从 $a_j$ 到 $E_n$ 要经过 $z_j$ 和 $y$。`,T`图下方反向传播与中心差分的结果在前几位有效数字上相同。`,{logiter:0}),
 question(T`训练 MSE 一直下降，验证 MSE 先降后升。提前停止应使用哪个时刻的权重？`,[[T`训练的最后一次迭代`,T`那时训练误差最小，但验证误差已经回升，网络在拟合噪声。`],[T`训练 MSE 首次低于噪声方差时`,T`这个时刻与验证误差最小的时刻没有必然联系，而且噪声方差通常未知。`],[T`验证 MSE 最小的时刻`,T`验证样本没有参与训练，它的误差最能代表新数据上的表现。`],[T`两条误差曲线相交时`,T`训练误差通常一直低于验证误差，两条曲线不一定相交。`]],2,T`我们关心的是哪一批数据上的误差？`,T`拖动迭代次数，让紫色竖线对准青色点，图下方的验证 MSE 达到最小。`,{logiter:4}),
 question(T`$M=3$ 个 $\tanh$ 隐单元，只考虑“取反”和“交换”两种对称性，共有多少组权重给出完全相同的输出函数？`,[[T`$6$`,T`$3!=6$ 只计算了交换，还要乘以取反的 $2^3$。`],[T`$48$`,T`交换有 $3!=6$ 种，每个隐单元可取反或不取反有 $2^3=8$ 种，共 $6\times8=48$ 种。`],[T`$9$`,T`组合方式是相乘：$3!\times2^3$，不是 $3^2$。`],[T`$8$`,T`$2^3=8$ 只计算了取反，还要乘以交换的 $3!$。`]],1,T`两种对称性可以同时使用，所以组数相乘。`,T`图下方显示 $M=2$ 时为 $8$；把 $M$ 调到 $3$，显示 $48$。取反检验的最大差值为 $0$。`,{M:2,logiter:4})
];
quizBank.nn.forEach((q,i)=>q.id='nn-'+i);
derivations.nn=[['输出端的误差信号',T`\delta_k=\frac{\partial E_n}{\partial a_k}=\frac{\partial}{\partial y}\,\frac12(y-t)^2=y-t`,T`输出取恒等函数 $y=a_k$，所以 $\partial y/\partial a_k=1$（笔记第 289 页）。`],['tanh 的导数',T`\frac{\mathrm d}{\mathrm da}\,\frac{\sinh a}{\cosh a}=\frac{\cosh^2a-\sinh^2a}{\cosh^2a}=1-\tanh^2a`,T`用到 $\cosh^2a-\sinh^2a=1$。所以 $h'(a_j)=1-z_j^2$，可以直接用前向时算好的 $z_j$。`],['隐单元的误差信号',T`\delta_j=\frac{\partial E_n}{\partial a_k}\,\frac{\partial a_k}{\partial z_j}\,\frac{\partial z_j}{\partial a_j}=\delta_k\,v_j\,(1-z_j^2)`,T`多个输出时对所有输出求和，$\delta_j=h'(a_j)\sum_kw_{kj}\delta_k$（PRML 5.56 式，笔记第 288 页）。本页只有一个输出。`],['参数的偏导',T`\frac{\partial E_n}{\partial w_j}=\frac{\partial E_n}{\partial a_j}\,\frac{\partial a_j}{\partial w_j}=\delta_jx,\qquad\frac{\partial E_n}{\partial b_j}=\delta_j`,T`$a_j=w_jx+b_j$（PRML 5.53 式，笔记第 287 页）。$E$ 是 $E_n$ 的平均，梯度也取平均。`],['中心差分的误差',T`E(w+\varepsilon)-E(w-\varepsilon)=2\varepsilon E'(w)+\frac{\varepsilon^3}{3}E'''(w)+O(\varepsilon^5)`,T`两个泰勒展开相减，偶数阶项抵消。除以 $2\varepsilon$，误差为 $\frac{\varepsilon^2}{6}E'''(w)=O(\varepsilon^2)$（笔记第 290–291 页）。`]];
assemblyConnections.nn=[
 {title:'用网络拟合非线性的力–深度曲线',body:[T`插入时，接触力随插入深度的变化往往是非线性的：自由移动阶段几乎为零，接触后迅速上升。单输入单输出的两层网络可以用几个 S 形台阶拼出这种曲线，台阶位置 $-b_j/w_j$ 由数据决定。`,T`这是本网站的教学设想，未用真实装配数据验证。网络只描述训练数据覆盖的深度范围，范围之外的输出没有依据。`],more:[['与回归模块对照',T`多项式的基函数固定在整个区间上；网络的台阶可以集中在力变化剧烈的位置。代价是训练不再有闭式解，而且结果依赖初值。`],['先看数据量',T`本页 $12$ 个样本、$10$ 个参数，训练久了已经能把噪声记住。真实标定时，样本数应明显多于参数个数，或者配合提前停止、正则化。`]]},
 {title:'用独立数据决定何时停止',body:[T`从装配试验中留出一部分数据不参与训练，作为验证集，按验证误差选择停止时刻和隐单元个数。`,T`验证集应覆盖实际工况，例如不同零件批次、速度和温度。若验证数据与训练数据来自同一段连续采集，两者高度相关，验证误差会偏乐观。`],more:[['验证集不能反复使用',T`用同一个验证集反复调整许多设置，等于间接用它训练。最后应再用一批从未使用过的数据评估。`],['保存停止点的权重',T`训练时记录验证误差最小时的权重，最终使用这组权重，而不是训练结束时的权重。`]]},
 {title:'实现梯度之前先做差分检验',body:[T`自己推导并实现梯度时，例如在标定或力控代码中加入新的误差项，可以先用中心差分逐个参数检查。本页图下方给出了两种差分与反向传播的相对误差。`,T`中心差分的误差随 $\varepsilon^2$ 下降，但 $\varepsilon$ 太小时会被舍入误差淹没。可以像本页一样试几个 $\varepsilon$，看相对误差在哪里最小。`],more:[['只在开发时检验',T`差分法的计算量是 $O(W^2)$。确认梯度正确后，训练时只用反向传播。`],['检验点要有代表性',T`在梯度接近零的点（例如训练收敛后）检验，相对误差会被舍入误差主导。本页默认在第 $1$ 次迭代后检验，此时梯度还比较大。`]]},
 {title:'多个初值，比较再选',body:[T`网络的结果依赖初值。可以用多个随机初值各训练一次，按验证误差选择，同时看它们的分散程度，判断结果是否可靠（笔记第 277、286 页）。`,T`本页 $M=2$ 时，五个初值的验证 MSE 相差约一倍。若不同初值给出的预测差别很大，说明数据还不足以确定模型，应先补充数据。`],more:[['权重不能直接解释',T`由于 $M!\,2^M$ 的对称性，两次训练得到的权重可以完全不同而输出相同。不要用单个权重的数值解释物理意义。`],['记录随机种子',T`为了能复现结果，应记录初值使用的随机种子。本页的“初值编号”就是这个作用。`]]},
 {title:'输入的单位会影响训练',body:[T`本页输入 $x$ 在 $0$ 到 $1$ 之间。若把插入深度改用 $\mathrm{mm}$ 记录（例如 $0$ 到 $20\,\mathrm{mm}$），网络只要把 $w_j$ 缩小 $20$ 倍就能表示同样的函数，但误差曲面的曲率随之改变，同样的学习率可能发散或变慢。这是本页的推演，未做实验验证。`,T`常见做法是先把输入、输出缩放到相近的数值范围再训练，作用与梯度下降模块中“居中”类似。`],more:[['权重衰减与缩放',T`对全部权重使用同一个系数的权重衰减，换单位后不再等价。笔记第 311 页给出的办法是对第一层和第二层分别设置系数。`],['训练与使用时缩放一致',T`缩放系数由训练数据算出，使用网络时要原样沿用，不能对每批新数据重新计算。`]]}
];
function nnPlot(){
 const p=current(),step=state.step,k=nnK(p),run=nnRun(p,state.seed),snap=nnAt(run,k),blue=color('blue'),teal=color('teal'),orange=color('orange'),purple=color('purple'),muted=color('muted'),ink=color('ink');
 const divText=run.diverged?T`\text{第 }${run.diverged}\text{ 次迭代发散}`:'';
 const curve=(net,col,width,dash)=>polyline(Array.from({length:301},(_,i)=>{const x=i/300;return[f.X(x),f.Y(nnPredict(net,x))]}),col,width,dash);
 let f,h,legend='',r;
 if(step===3){
  const ks=NN_KS.filter((q,i)=>i===NN_KS.indexOf(q)&&run.snaps.has(q)),tr=ks.map(q=>[Math.log10(q),run.snaps.get(q).train]),va=ks.map(q=>[Math.log10(q),run.snaps.get(q).valid]);
  const top=Math.max(.2,...tr.map(q=>q[1]),...va.map(q=>q[1])),ymax=Math.min(1,niceStep(0,top*1.1,4)*Math.ceil(top*1.1/niceStep(0,top*1.1,4)));
  f=frame(0,4,0,ymax,T`\log_{10}k`,T`\mathrm{MSE}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=polyline(tr.map(([a,b])=>[X(a),Y(b)]),blue,2.3)+polyline(va.map(([a,b])=>[X(a),Y(b)]),orange,2.3);
  const best=va.reduce((m,q,i)=>q[1]<va[m][1]?i:m,0);
  h+='<line class="current-iter" x1="'+fmt(X(Math.log10(k)),2)+'" x2="'+fmt(X(Math.log10(k)),2)+'" y1="'+f.U+'" y2="'+f.B+'" stroke="'+purple+'" stroke-width="1.6" stroke-dasharray="6 4"/>';
  if(va.length)h+=dot(fmt(X(va[best][0]),2),fmt(Y(va[best][1]),2),5,teal);
  h+='</g>';
  legend=legendItem('训练 MSE',blue)+legendItem('验证 MSE',orange)+legendItem('当前迭代次数',purple,'dashed')+legendItem('验证误差最小处',teal,'point');
  if(top>ymax)legend+='<span>部分曲线超出纵轴范围</span>';
  r=readout(T`第 ${k} 次迭代`,snap?T`\text{训练 }${fmt(snap.train,3)},\ \text{验证 }${fmt(snap.valid,3)}`:divText)+readout('验证误差最小处',va.length?T`k=${ks[best]},\ \mathrm{MSE}=${fmt(va[best][1],3)}`:divText)+readout('噪声方差',T`\sigma^2=${fmt(p.noise**2,4)}`);
  return{f,h,legend,r};
 }
 if(step===2){
  if(!snap){f=frame(-1,1,0,1,T`w_1`,T`E(\mathbf w)`);return{f,h:f.h,legend:'',r:readout('训练状态',divText)}}
  // Slice E along the first-layer weight w_j with the largest |dE/dw_j|, so the backpropagated slope is visible.
  const net=snap.net,pts=run.data.train,bp=nnBackprop(net,pts),gb=nnFlat(bp.g),j=net.w.reduce((m,_,i)=>Math.abs(bp.g.w[i])>Math.abs(bp.g.w[m])?i:m,0),wj=net.w[j],at=s=>{const m=nnCopy(net);m.w[j]=wj+s;return nnLoss(m,pts)},ss=Array.from({length:201},(_,i)=>-1+i*.01),es=ss.map(at);
  const lo=Math.min(...es),hi=Math.max(...es),pad=Math.max(.01,(hi-lo)*.12),wl=T`w_{${j+1}}`;
  f=frame(wj-1,wj+1,Math.max(0,lo-pad),hi+pad,wl,T`E(\mathbf w)`);const {X,Y}=f;
  const eps=10**p.logeps,gc=nnNumGrad(net,pts,eps,true),gf=nnNumGrad(net,pts,eps,false),norm=a=>Math.hypot(...a),rel=g=>norm(g.map((x,i)=>x-gb[i]))/Math.max(norm(gb),1e-300),gj=bp.g.w[j];
  h=f.h+'<g clip-path="url(#plot-clip)">'+polyline(ss.map((s,i)=>[X(wj+s),Y(es[i])]),blue,2.3)+polyline([[X(wj-1),Y(bp.E-gj)],[X(wj+1),Y(bp.E+gj)]],orange,1.8,'6 4')+dot(fmt(X(wj),2),fmt(Y(bp.E),2),4.5,ink)+'</g>';
  legend=legendItem(T`$E$ 沿 $w_{${j+1}}$ 的切片`,blue)+legendItem('反向传播给出的切线',orange,'dashed')+legendItem(T`第 ${k} 次迭代的 $w_{${j+1}}$`,ink,'point');
  r=readout(T`$\partial E/\partial w_{${j+1}}$：反向传播 / 中心差分`,T`${sci(gj,5)}\ /\ ${sci(gc[j],5)}`)+readout(T`全部 ${gb.length} 个参数的相对误差`,T`\text{中心 }${nnSci(rel(gc))},\ \text{前向 }${nnSci(rel(gf))}`)+readout('差分步长',T`\varepsilon=10^{${fmt(p.logeps,1).replace(/\.0$/,'')}}`);
  return{f,h,legend,r};
 }
 f=frame(0,1,-2,2,T`x`,T`t,\ y(x)`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 h+=polyline(Array.from({length:240},(_,i)=>{const x=i/239;return[X(x),Y(Math.sin(2*PI*x))]}),muted,1.5,'5 4');
 legend=legendItem('训练样本',blue,'point')+legendItem('真实规律',muted,'dashed');
 let out=false;const check=net=>{for(let i=0;i<=100;i++)if(Math.abs(nnPredict(net,i/100))>2)out=true};
 if(step===4){
  const cols=[blue,orange,teal,purple,color('red')],runs=cols.map((_,i)=>nnRun({...p,init:p.init+i},state.seed)),snaps=runs.map(q=>nnAt(q,k));
  snaps.forEach((s,i)=>{if(s){h+=curve(s.net,cols[i],1.9);check(s.net)}});
  h+=run.data.train.map(q=>dot(fmt(X(q.x),2),fmt(Y(q.y),2),3.4,ink)).join('')+'</g>';
  legend=legendItem('训练样本',ink,'point')+legendItem('真实规律',muted,'dashed')+snaps.map((s,i)=>legendItem('初值 '+(p.init+i)+(s?'':'（发散）'),cols[i])).join('');
  const ok=snaps.filter(Boolean),range=key=>ok.length?T`${fmt(Math.min(...ok.map(s=>s[key])),3)}\sim${fmt(Math.max(...ok.map(s=>s[key])),3)}`:T`\text{发散}`;
  const flipDiff=snap?Math.max(...Array.from({length:101},(_,i)=>Math.abs(nnPredict(nnFlip(snap.net,0),i/100)-nnPredict(snap.net,i/100)))):NaN;
  r=readout(T`五个初值的训练 MSE`,range('train'))+readout(T`五个初值的验证 MSE`,range('valid'))+readout(T`等价权重组数 / 取反检验`,T`M!\,2^M=${nnSymmetry(p.M)},\ \max|\Delta y|=${snap?sci(flipDiff,1):'—'}`);
 }else{
  if(step===1&&!run.diverged)h+=curve(run.snaps.get(0).net,purple,1.6,'2 4');
  if(snap&&step===0)snap.net.v.forEach((v,j)=>{h+=polyline(Array.from({length:201},(_,i)=>{const x=i/200;return[X(x),Y(v*nnTanh(snap.net.w[j]*x+snap.net.b[j]))]}),purple,1.1)});
  if(snap){h+=curve(snap.net,blue,2.4);check(snap.net)}
  h+=run.data.train.map(q=>dot(fmt(X(q.x),2),fmt(Y(q.y),2),3.4,blue)).join('')+'</g>';
  if(step===0)legend+=legendItem(T`各隐单元的贡献 $v_jz_j(x)$`,purple)+legendItem(T`网络输出 $y(x)$`,blue);
  else legend+=(run.diverged?'':legendItem('训练前（随机初值）',purple,'dashed'))+legendItem(T`第 ${k} 次迭代的输出`,blue);
  if(step===0)r=readout('参数个数',T`W=3M+1=${3*p.M+1}`)+readout('训练样本数',T`N=${run.data.train.length}`)+readout(T`第 ${k} 次迭代的训练 MSE`,snap?fmt(snap.train,3):divText);
  else r=readout('迭代次数',T`k=${k}`)+readout('训练 MSE',snap?fmt(snap.train,3):divText)+readout('验证 MSE',snap?fmt(snap.valid,3):divText);
 }
 if(out)legend+='<span>部分曲线超出纵轴范围</span>';
 if([...run.data.train].some(q=>Math.abs(q.y)>2))legend+='<span>部分样本超出纵轴范围</span>';
 return{f,h,legend,r};
}
// ---- Module 8: Gaussian mixtures and EM (PRML 9.2 mixtures of Gaussians, 9.2.2 EM for Gaussian mixtures, 9.3 latent-variable view, 9.4 lower bound).
// Data: N one-dimensional peak insertion forces (N) from two part batches, z_n = 1 with probability pi1, x_n ~ N(mu_k, sigma_k^2).
const GMM_MU1=10,GMM_S1=1,GMM_MAX=50,GMM_SMIN=1e-3;
const gmmTrue=p=>({pi:[p.pi1,1-p.pi1],mu:[GMM_MU1,GMM_MU1+p.d],s:[GMM_S1,p.s2]});
function gmmData(p,seed){const r=rng(seed+515),t=gmmTrue(p);return Array.from({length:p.n},()=>{const z=r()<t.pi[0]?0:1;return{x:nnRound(t.mu[z]+t.s[z]*normal(r)),z}})}
// Engine-independent e^x for x <= 0 (same reason as nnTanh: EM results must match in every browser).
const GMM_P2=(()=>{const a=[1];for(let i=1;i<=1100;i++)a.push(a[i-1]/2);return a})();
function gmmExpNeg(x){if(x<-745)return 0;const n=Math.round(x/.6931471805599453),r=x-n*.6931471803691238-n*1.9082149292705877e-10;let q=1/6227020800;for(let i=12;i>=1;i--)q=q*r+NN_INV_FACT[i];const e=1+q*r;return n>=0?e*(n===0?1:2):-n<=1022?GMM_P2[-n]*e:GMM_P2[1022]*(GMM_P2[-n-1022]*e)}
// Weighted component densities pi_k N(x | mu_k, sigma_k^2), computed relative to the largest exponent so small sigma does not overflow.
function gmmTerms(m,x){const a=m.mu.map((mu,k)=>-.5*((x-mu)/m.s[k])**2),top=Math.max(...a);return{top,w:a.map((v,k)=>m.pi[k]*gmmExpNeg(v-top)/(Math.sqrt(2*PI)*m.s[k]))}}
const gmmDensity=(m,x)=>{const t=gmmTerms(m,x);return t.w.reduce((s,v)=>s+v,0)*gmmExpNeg(t.top)};
// Responsibilities gamma(z_k) = pi_k N_k / sum_j pi_j N_j (PRML 9.13).
function gmmResp(m,x){const t=gmmTerms(m,x),s=t.w.reduce((a,b)=>a+b,0);return t.w.map(v=>v/s)}
// ln p(X) = sum_n ln sum_k pi_k N(x_n | mu_k, sigma_k^2) (PRML 9.14).
function gmmLogLik(m,data){let L=0;for(const q of data){const t=gmmTerms(m,q.x);L+=t.top+Math.log(t.w.reduce((a,b)=>a+b,0))}return L}
// Initial values: init = 0 puts both components at the sample mean (a fixed point of EM); otherwise two different random samples are the means.
function gmmInit(data,init){const N=data.length,mean=data.reduce((s,q)=>s+q.x,0)/N,sd=Math.sqrt(data.reduce((s,q)=>s+(q.x-mean)**2,0)/N);if(init===0)return{pi:[.5,.5],mu:[mean,mean],s:[sd,sd]};const r=rng(init*104729+17),i=Math.floor(r()*N);let j=Math.floor(r()*(N-1));if(j>=i)j++;return{pi:[.5,.5],mu:[data[i].x,data[j].x],s:[sd,sd]}}
// One EM step: E step gamma_nk, M step mu_k, sigma_k^2, pi_k from the weighted data (PRML 9.17, 9.19, 9.22), sigma floored at GMM_SMIN.
function gmmStep(m,data){const N=data.length,K=m.mu.length,G=data.map(q=>gmmResp(m,q.x)),Nk=Array(K).fill(0),mu=Array(K).fill(0),v=Array(K).fill(0);G.forEach((g,n)=>{for(let k=0;k<K;k++){Nk[k]+=g[k];mu[k]+=g[k]*data[n].x}});for(let k=0;k<K;k++)mu[k]/=Nk[k];G.forEach((g,n)=>{for(let k=0;k<K;k++)v[k]+=g[k]*(data[n].x-mu[k])**2});return{pi:Nk.map(a=>a/N),mu,s:v.map((a,k)=>Math.max(GMM_SMIN,Math.sqrt(a/Nk[k]))),Nk}}
const gmmCache=new Map();
function gmmRun(p,seed){const key=[p.d,p.pi1,p.s2,p.n,p.init,seed].join();if(gmmCache.has(key))return gmmCache.get(key);const data=gmmData(p,seed);let m=gmmInit(data,p.init);const models=[m],ll=[gmmLogLik(m,data)];for(let k=1;k<=GMM_MAX;k++){m=gmmStep(m,data);models.push(m);ll.push(gmmLogLik(m,data))}const run={data,models,ll};if(gmmCache.size>40)gmmCache.delete(gmmCache.keys().next().value);gmmCache.set(key,run);return run}

// Singularity demo (PRML 9.2.1): broad component = single-Gaussian fit to all data with weight (N-1)/N, narrow component of width s on the largest reading with weight 1/N.
function gmmSpike(data,s){const N=data.length,mean=data.reduce((a,q)=>a+q.x,0)/N,sd=Math.sqrt(data.reduce((a,q)=>a+(q.x-mean)**2,0)/N),top=Math.max(...data.map(q=>q.x));return{pi:[1-1/N,1/N],mu:[mean,top],s:[sd,s]}}
defaults.gmm={iter:0,d:4,pi1:.6,init:4,x0:12,logsig:0,s2:1.5,n:200};
topics.gmm={name:'高斯混合与 EM',source:'PDF 第 563–603 页',steps:['两批数据混在一起','责任度','EM 迭代','对数似然只升不降','奇异性']};
state.params.gmm=structuredClone(defaults.gmm);
controlSpecs.gmm=[['iter','EM 迭代次数 $k$',0,50,1,0,''],['d','两批均值之差 $\\Delta\\mu$',0,6,.1,1,'N'],['pi1','第一批占比 $\\pi_1$',.1,.9,.05,2,''],['init','初值编号（0 为对称初值）',0,20,1,0,''],['x0','查询读数 $x$',6,20,.1,1,'N'],['logsig','塌缩分量的标准差 $s\\,/\\,\\mathrm N$',-20,0,.5,1,'exp10'],['s2','第二批标准差 $\\sigma_2$',.5,3,.1,1,'N'],['n','样本数 $N$',20,400,10,0,'']];
presetBank.gmm=[['两批分得很开',{d:6}],['两批靠得很近',{d:1.5}],['对称初值',{init:0}]];
lessons.gmm=[
 {title:'两批零件混在一起：混合模型',p:[T`假设插入力峰值来自两批零件：第一批均值 $10\,\mathrm N$、标准差 $1\,\mathrm N$；第二批均值 $14\,\mathrm N$、标准差 $1.5\,\mathrm N$；第一批占 $60\%$。记录时没有标注批次，只看到读数 $x$。这批读数的分布就是两个高斯的加权和：$p(x)=\pi_1\mathcal N(x\mid\mu_1,\sigma_1^2)+\pi_2\mathcal N(x\mid\mu_2,\sigma_2^2)$。`,T`可以把它想成两步生成：先以概率 $\pi_k$ 抽出批次 $z$，再从这一批的高斯中抽出读数。$z$ 看不到，称为隐变量。混合系数 $\pi_k$ 非负且和为 $1$，所以 $p(x)$ 仍是概率密度。`],example:{title:T`例子：$x=12\,\mathrm N$ 处的密度`,p:[T`第一批：$\mathcal N(12\mid10,1^2)=0.0540$，乘以 $\pi_1=0.6$ 得 $0.0324$。第二批：$\mathcal N(12\mid14,1.5^2)=0.1093$，乘以 $\pi_2=0.4$ 得 $0.0437$。`,T`混合密度 $p(12)=0.0324+0.0437=0.0761\,\mathrm N^{-1}$。直方图的高度是“落在每个 $0.5\,\mathrm N$ 区间的样本比例 ÷ 区间宽度”，所以能和密度曲线直接比较。`]},eq:[T`p(x)=\sum_{k=1}^{K}\pi_k\,\mathcal N(x\mid\mu_k,\sigma_k^2)`,T`0\le\pi_k\le1,\qquad\sum_{k=1}^{K}\pi_k=1`,T`p(x)=\sum_{z}p(z)\,p(x\mid z)`],terms:[T`PRML 9.7、9.9、9.12 式（笔记第 570 页，9-015）。蓝线和橙线是两批各自的加权密度 $\pi_k\mathcal N_k$，深色线是它们的和，灰色直方图是 $N=200$ 个合成读数。本页的 $x$ 是一维读数；PRML 讨论多维情形，均值换成向量、方差换成协方差阵，公式结构相同。`],try:'把两批均值之差 Δμ 从 4 调到 1，观察两个峰何时合成一个峰；再改变第一批占比 π₁。',deeper:T`先抽 $z$ 再抽 $x$ 的方法叫祖先采样（笔记第 571 页，9-017）。如果记录了批次 $z$，就是完整数据，每批各自求均值和方差即可；难处在于 $z$ 缺失。`},
 {title:'责任度：这个读数来自哪一批',p:[T`给定读数 $x$，它来自第 $k$ 批的后验概率由贝叶斯公式得到：$\gamma_k(x)=\pi_k\mathcal N(x\mid\mu_k,\sigma_k^2)/p(x)$。PRML 称它为责任度：分量 $k$ 对“解释这个读数”承担的份额。两个责任度之和为 $1$。`,T`这和二分类模块的后验概率是同一件事：那里类别已知，用来训练；这里类别看不到，责任度是对缺失标签的“软”猜测。两批的方差不同时，$\gamma_1=0.5$ 的分界点不在两个均值的正中间。`],example:{title:T`例子：$x=12\,\mathrm N$ 更可能来自第二批`,p:[T`上一步算得两项为 $0.0324$ 和 $0.0437$，所以 $\gamma_1=0.0324/0.0761=0.43$，$\gamma_2=0.57$。`,T`$12$ 恰好在 $10$ 和 $14$ 的正中间，却更像第二批，因为第二批更分散。$\gamma_1=0.5$ 的分界点在 $x\approx11.9\,\mathrm N$，偏向方差较小的第一批。`]},eq:[T`\gamma_k(x)=p(z=k\mid x)`,T`\gamma_k(x)=\frac{\pi_k\,\mathcal N(x\mid\mu_k,\sigma_k^2)}{\sum_j\pi_j\,\mathcal N(x\mid\mu_j,\sigma_j^2)}`,T`\gamma_1(x)+\gamma_2(x)=1`],terms:[T`PRML 9.13 式（笔记第 570–571 页，9-016）。图中蓝线和橙线分别是 $\gamma_1(x)$、$\gamma_2(x)$，紫色竖线是查询读数 $x$。这一步用的是生成数据的真实参数；下一步参数未知，要从数据中估计。`],try:T`在更多参数中拖动查询读数 $x$，观察图下方的两项和责任度；再把第二批标准差 $\sigma_2$ 调成 $1\,\mathrm N$，看分界点移到哪里。`,deeper:T`方差相等时，$\ln(\gamma_1/\gamma_2)$ 是 $x$ 的一次函数，$\gamma_1(x)$ 是 sigmoid 曲线，与二分类模块相同；方差不等时是二次函数，最多有两个分界点。`},
 {title:'EM：先猜标签，再按猜测重新估计',p:[T`参数未知时，直接最大化对数似然 $\ln p(X)=\sum_n\ln\sum_k\pi_k\mathcal N(x_n\mid\mu_k,\sigma_k^2)$ 没有闭式解，因为对数里面有求和。EM 从一组初值出发，交替两步：$\mathrm E$ 步用当前参数算每个读数的责任度 $\gamma_{nk}$；$\mathrm M$ 步把 $\gamma_{nk}$ 当作权重，用加权读数重新算均值、方差和混合系数。`,T`$\mathrm M$ 步的公式和单个高斯的最大似然估计一样，只是每个读数按 $\gamma_{nk}$ 分给各个分量；$N_k=\sum_n\gamma_{nk}$ 是分量 $k$ 的“有效样本数”。图中的初值把两个均值都放在第二批附近，迭代几十次后，其中一个分量移到了第一批。`],example:{title:'例子：四个读数的一次迭代',p:[T`读数 $9,10,13,15\,\mathrm N$，初值 $\mu=(9,15)$、$\sigma=(2,2)$、$\pi=(0.5,0.5)$。$\mathrm E$ 步：$\gamma_{n1}=0.989,\ 0.953,\ 0.182,\ 0.011$。`,T`$\mathrm M$ 步：$N_1=2.135$，$\mu_1=(9\times0.989+10\times0.953+13\times0.182+15\times0.011)/2.135=9.82$，$\pi_1=2.135/4=0.53$；同样算得 $\mu_2=13.96$。对数似然从 $-9.57$ 升到 $-8.04$。`]},eq:[T`\gamma_{nk}=\frac{\pi_k\,\mathcal N(x_n\mid\mu_k,\sigma_k^2)}{\sum_j\pi_j\,\mathcal N(x_n\mid\mu_j,\sigma_j^2)}`,T`N_k=\sum_n\gamma_{nk},\qquad\mu_k^{\text{new}}=\frac{1}{N_k}\sum_n\gamma_{nk}\,x_n`,T`(\sigma_k^{\text{new}})^2=\frac{1}{N_k}\sum_n\gamma_{nk}\,(x_n-\mu_k^{\text{new}})^2`,T`\pi_k^{\text{new}}=\frac{N_k}{N}`],terms:[T`第一式是 $\mathrm E$ 步，其余是 $\mathrm M$ 步：PRML 9.17、9.19、9.22 式（笔记第 574–577 页，9-023 至 9-025）。先算 $\mu_k^{\text{new}}$，再用它算方差（9-026）。图中每个读数画成蓝、橙两个重叠的点，不透明度分别是 $\gamma_{n1}$ 和 $\gamma_{n2}$；曲线是当前参数下的加权分量密度。本页给 $\sigma_k$ 设了 $0.001\,\mathrm N$ 的下限，原因见第 5 步。`],try:'把迭代次数从 0 拖到 50，观察两个分量如何分开、读数的颜色如何变化；再在更多参数中换几个初值编号。',deeper:T`K-means 是 EM 的硬分配极限：各分量方差相同并趋于 $0$ 时，责任度变成 $0$ 或 $1$，每个读数只归最近的均值，$\mathrm M$ 步就是求各类的平均（笔记第 584–586 页，9-037）。笔记第 577 页提到，可以先跑一遍 K-means，用它的结果作为 EM 的初值。`},
 {title:'对数似然只升不降',p:[T`EM 每次迭代都不会让对数似然下降。原因（PRML 9.4 节）：对任意分布 $q(Z)$，$\ln p(X\mid\theta)=\mathcal L(q,\theta)+\mathrm{KL}(q\|p)$，KL 散度非负，所以 $\mathcal L$ 是下界。$\mathrm E$ 步取 $q=p(Z\mid X,\theta^{\text{old}})$，下界贴住对数似然；$\mathrm M$ 步把下界抬高，对数似然至少抬高同样多。`,T`只升不降不等于找到了最好的解。图中几条曲线来自不同初值：多数最后到达同一个值（两个分量的编号可能互换）；有的先在一个平台停很久才继续上升；“对称初值”（编号 $0$）让两个分量完全相同，此后它们一直相同，对数似然停在较低的值。`],example:{title:'例子：默认初值的上升过程',p:[T`初值编号 $4$ 时，对数似然从 $-616.73$ 升到第 $1$ 次的 $-442.71$，然后在 $-442$ 到 $-438$ 之间缓慢爬升（第 $5$ 次为 $-438.70$），第 $10$ 次为 $-420.06$，第 $35$ 次达到 $-416.61$。`,T`对称初值：两个均值都取样本均值 $11.71\,\mathrm N$，对数似然始终是 $-444.45$，比上面的结果低约 $28$。`]},eq:[T`\ln p(X\mid\theta)=\mathcal L(q,\theta)+\mathrm{KL}(q\,\|\,p)`,T`p=p(Z\mid X,\theta),\qquad\mathrm{KL}(q\,\|\,p)\ge0`,T`\mathcal L(q,\theta)=\sum_{Z}q(Z)\ln\frac{p(X,Z\mid\theta)}{q(Z)}`,T`\ln p(X\mid\theta^{\text{new}})\ge\ln p(X\mid\theta^{\text{old}})`],terms:[T`PRML 9.70–9.72 式（笔记第 601–603 页，9-051 至 9-053）。纵轴是全部 $N$ 个读数的对数似然 $\ln p(X)$（自然对数），紫色竖线是当前迭代次数，虚线是对称初值。分量编号互换得到的是同一个模型，$K$ 个分量共有 $K!$ 种编号（笔记第 572–573 页，9-019）。`],try:'在更多参数中改变初值编号，看哪些初值先停在平台上；再把 Δμ 调到 1.5，看各条曲线的终点是否仍然相同。',deeper:T`对称初值是 EM 的不动点：两个分量参数相同时，每个读数的责任度都等于 $\pi_k$，$\mathrm M$ 步算出的两个均值、方差也相同。所以初值不能完全对称；实际中常用 K-means 的结果作初值（笔记第 577 页），本页用随机选取的两个读数。`},
 {title:'奇异性：一个分量缩成一个点',p:[T`高斯混合的最大似然有一个陷阱：让某个分量的均值正好落在一个读数 $x_\ast$ 上，再把它的标准差 $s$ 缩小，这个读数处的密度 $\pi_2/(\sqrt{2\pi}\,s)$ 趋于无穷，而其余读数由另一个分量描述，密度保持有限。总的对数似然随 $s\to0$ 无界增大，“最大似然解”不存在。`,T`单个高斯没有这个问题：方差缩小时，一个点的密度变大，但其余所有点的密度更快地趋于 $0$。混合模型总有另一个分量兜底，所以读数再多也不能避免（笔记第 571–572 页）。`],example:{title:'例子：每缩小 10 倍，对数似然增加 2.30',p:[T`宽分量用全部读数的均值 $11.71$ 和标准差 $2.23\,\mathrm N$，系数 $199/200$；窄分量放在最大读数 $17.48\,\mathrm N$ 上，系数 $1/200$。`,T`$s$ 每缩小 $10$ 倍，对数似然增加 $\ln10\approx2.30$。$s=10^{-4}\,\mathrm N$ 时为 $-437.39$，仍低于 EM 的结果 $-416.60$；但 $s$ 小于约 $10^{-13}\,\mathrm N$ 后就会超过它，而这样的模型显然没有意义。`]},eq:[T`\pi_2\,\mathcal N(x_\ast\mid x_\ast,s^2)=\frac{\pi_2}{\sqrt{2\pi}\,s}\;\xrightarrow{\;s\to0\;}\;\infty`,T`\ln p(X)\approx C-\ln s\qquad(s\ \text{很小})`],terms:[T`笔记第 571–572 页（9-018，并指出书上 9.15 式有误）。横轴是 $\log_{10}s$，蓝线是对数似然，橙色虚线是 EM 结果的对数似然，紫色点是当前的 $s$。图中的两个分量是为演示而人为设定的，不是 EM 的结果。`],try:'在更多参数中把塌缩分量的标准差 s 从 1 拖到 10⁻²⁰，观察蓝线在哪里越过橙色虚线。',deeper:T`常见的应对：给方差设下限（本页 EM 用 $0.001\,\mathrm N$）；发现某个分量塌缩时，把它的均值重置到随机位置、方差设为较大的值后继续迭代（笔记第 572 页）；或者用贝叶斯方法给参数加先验（笔记第 564、577 页，PRML 第 10 章）。`}
];
quizBank.gmm=[
 question(T`混合系数 $\pi_k$ 满足什么条件，$p(x)=\sum_k\pi_k\mathcal N(x\mid\mu_k,\sigma_k^2)$ 才是概率密度？`,[[T`每个 $\pi_k$ 都等于 $1/K$`,T`各分量的权重可以不同，本页第一批占 $0.6$。`],[T`$\pi_k$ 可以是任意正数`,T`和不为 $1$ 时，$p(x)$ 的积分不等于 $1$。`],[T`$\pi_k\ge0$ 且 $\sum_k\pi_k=1$`,T`每个高斯的积分为 $1$，加权后的积分等于 $\sum_k\pi_k=1$，且密度非负。`],[T`$\pi_k$ 等于各分量的方差`,T`方差决定分量的宽窄，与权重无关。`]],2,T`对 $p(x)$ 在整条实轴上积分。`,T`把第一批占比 $\pi_1$ 从 $0.6$ 调到 $0.9$，橙色曲线变矮，图下方 $\pi_1+\pi_2$ 仍为 $1$。`,{iter:0}),
 question(T`$x=12\,\mathrm N$ 处 $\pi_1\mathcal N_1=0.0324$，$\pi_2\mathcal N_2=0.0437$。责任度 $\gamma_1(12)$ 约为？`,[[T`$0.43$`,T`$0.0324/(0.0324+0.0437)=0.43$。`],[T`$0.5$`,T`$12$ 在两个均值正中间，但两批的方差和占比都不同，后验不是各一半。`],[T`$0.0324$`,T`这是加权密度，还要除以两项之和才是概率。`],[T`$0.60$`,T`这是先验 $\pi_1$，没有用到读数的信息。`]],0,T`贝叶斯公式：后验 = 本项 ÷ 各项之和。`,T`把查询读数 $x$ 设为 $12$，图下方的责任度为 $0.43$ 和 $0.57$。`,{x0:12}),
 question(T`EM 的 $\mathrm M$ 步中，分量 $k$ 的新均值怎样计算？`,[[T`所有读数的普通平均`,T`普通平均对两个分量给出同一个值，分量无法分开。`],[T`以 $\gamma_{nk}$ 为权重的加权平均`,T`$\mu_k=\frac1{N_k}\sum_n\gamma_{nk}x_n$，每个读数按属于分量 $k$ 的程度计入。`],[T`离 $\mu_k$ 最近的那个读数`,T`$\mathrm M$ 步用全部读数，不只挑一个。`],[T`$\gamma_{nk}$ 最大的那个读数`,T`只取一个读数会丢掉其余信息，也不是最大似然的结果。`]],1,T`对 $\ln p(X)$ 求关于 $\mu_k$ 的偏导并令其为 $0$。`,T`把迭代次数从 $0$ 调到 $1$，比较图下方的均值与初值。`,{iter:0}),
 question(T`EM 迭代过程中，对数似然 $\ln p(X)$ 会怎样变化？`,[[T`每次至少增加一个固定的量`,T`增量越来越小，并可能在平台上停留很久。`],[T`可能上下波动`,T`$\mathrm E$ 步让下界贴住对数似然，$\mathrm M$ 步抬高下界，所以不会下降。`],[T`一定收敛到全局最大值`,T`对称初值的例子说明，EM 可能停在较差的不动点。`],[T`不会下降，但可能停在较差的不动点`,T`这是下界分解 $\ln p=\mathcal L+\mathrm{KL}$ 的结论；本页对称初值停在 $-444.45$。`]],3,T`$\mathrm{KL}\ge0$，$\mathrm E$ 步之后 $\mathrm{KL}=0$。`,T`图中所有曲线都不下降；对称初值的虚线一直是水平的。`,{iter:50}),
 question(T`某个分量的均值落在一个读数上、标准差 $s\to0$ 时，对数似然会怎样？`,[[T`趋于正无穷`,T`这个读数处的密度 $\pi_2/(\sqrt{2\pi}s)\to\infty$，其余读数由另一个分量兜底，保持有限。`],[T`趋于 $0$`,T`对数似然是对数，不会因为分量变窄而趋于 $0$。`],[T`保持不变`,T`$s$ 每缩小 $10$ 倍，对数似然增加约 $2.30$。`],[T`趋于负无穷`,T`单个高斯会这样，因为其余读数的密度趋于 $0$；混合模型有另一个分量兜底。`]],0,T`分开看那一个读数和其余读数的密度。`,T`把 $s$ 拖到 $10^{-20}$，蓝线一直上升，并越过橙色虚线。`,{logsig:0})
];
quizBank.gmm.forEach((q,i)=>q.id='gmm-'+i);
derivations.gmm=[['责任度（贝叶斯公式）',T`\gamma_{nk}=p(z_n=k\mid x_n)=\frac{p(z_n=k)\,p(x_n\mid z_n=k)}{\sum_jp(z_n=j)\,p(x_n\mid z_n=j)}`,T`$p(z=k)=\pi_k$，$p(x\mid z=k)=\mathcal N(x\mid\mu_k,\sigma_k^2)$（笔记第 570–571 页，9-016）。`],['均值的更新',T`\frac{\partial\ln p(X)}{\partial\mu_k}=\sum_n\gamma_{nk}\,\frac{x_n-\mu_k}{\sigma_k^2}=0\;\Rightarrow\;\mu_k=\frac{1}{N_k}\sum_n\gamma_{nk}\,x_n`,T`对 $\ln\sum_j\pi_j\mathcal N_j$ 求导时，分式正好组成 $\gamma_{nk}$（笔记第 574 页，9-023；笔记指出书上 9.16 式漏了协方差的逆）。`],['方差的更新',T`\frac{\partial\ln p(X)}{\partial\sigma_k^2}=\sum_n\gamma_{nk}\Bigl[\frac{(x_n-\mu_k)^2}{2\sigma_k^4}-\frac{1}{2\sigma_k^2}\Bigr]=0`,T`解得 $\sigma_k^2=\frac1{N_k}\sum_n\gamma_{nk}(x_n-\mu_k)^2$。这是一维情形；多维时对 $\boldsymbol\Sigma_k^{-1}$ 求导，得到 PRML 9.19 式（笔记第 575–576 页，9-024）。`],['混合系数的更新',T`\sum_n\frac{\gamma_{nk}}{\pi_k}+\lambda=0\;\Rightarrow\;\lambda=-N,\qquad\pi_k=\frac{N_k}{N}`,T`用拉格朗日乘子处理 $\sum_k\pi_k=1$：两边乘以 $\pi_k$ 再对 $k$ 求和，得 $\lambda=-N$（笔记第 576–577 页，9-025）。`],['下界分解',T`\ln p(X\mid\theta)=\sum_Zq(Z)\ln\frac{p(X,Z\mid\theta)}{q(Z)}-\sum_Zq(Z)\ln\frac{p(Z\mid X,\theta)}{q(Z)}`,T`用 $p(X,Z)=p(Z\mid X)\,p(X)$ 和 $\sum_Zq(Z)=1$ 即可验证。第二项就是 $\mathrm{KL}(q\|p)\ge0$，所以第一项 $\mathcal L(q,\theta)$ 是下界（笔记第 601–602 页，9-051、9-052）。`]];
assemblyConnections.gmm=[
 {title:'两批零件混在一起的插入力',body:[T`若来料来自两个供应商或两台机床，插入力峰值可能呈双峰分布。用单个高斯描述，会把两批之间的差异当成很大的随机误差；用两个分量的混合模型，可以分别估计每批的均值和分散程度。`,T`这是本网站的教学设想，未用真实装配数据验证。双峰也可能来自其他原因，例如两种不同的接触状态。`],more:[['先看直方图',T`先画读数的直方图，确认是否有多个峰。两个分量很接近时，直方图可能只有一个峰，EM 仍能拟合，但结果对初值和噪声更敏感。`],['分量数要事先指定',T`分量数 $K$ 需要人为给定，笔记第 569 页提到这是混合模型的难点。可以比较不同 $K$ 在独立数据上的对数似然。`]]},
 {title:'责任度用作软标签',body:[T`每个读数的责任度给出它属于各批的概率。可以只对 $\gamma$ 接近 $1$ 的读数下结论，例如判为第二批并送去复检；$\gamma$ 在 $0.5$ 附近的读数留给人工或其他传感器判断。`,T`这与二分类模块的“拒绝选项”思路相同，阈值应按错判代价选择。这部分是教学推演，未经验证。`],more:[['部分零件已知批次',T`如果一部分零件已知批次，可以把它们的 $\gamma$ 固定为 $0$ 或 $1$，其余继续用 EM 估计。这是本页的推演，笔记中没有展开。`],['方差不同的影响',T`本页第 2 步说明：两批方差不同时，分界点偏向方差较小的一批。`]]},
 {title:'多组初值，比较对数似然',body:[T`EM 只保证对数似然不下降。可以用几组不同的初值各跑一次，选对数似然最高的结果，并检查各组结果是否一致。`,T`编号互换的结果是同一个模型，比较前先按均值排序。`],more:[['停止条件',T`笔记第 579 页（9-031）给出两种停止条件：参数变化小于阈值，或 $Q$ 函数的变化小于阈值。本页固定迭代 $50$ 次。`],['用 K-means 作初值',T`先用 K-means 得到中心，再作为 EM 的初值，可以减少迭代次数（笔记第 577 页）。`]]},
 {title:'防止分量塌缩',body:[T`实际读数常有重复值（传感器量化）或个别异常值，EM 可能把一个分量缩到这些点上，方差趋于 $0$。`,T`常用做法是给方差设下限，或发现塌缩后重新初始化该分量（笔记第 572 页）。下限取多大，例如与传感器分辨率同一量级，属于工程判断。`],more:[['量化读数要特别小心',T`若力传感器分辨率为 $0.01\,\mathrm N$，多个读数可能完全相同，一个分量就能塌缩在这个值上，见第 5 步。`],['看每个分量的有效样本数',T`$N_k$ 很小（例如只有一两个读数）的分量通常不可信。`]]},
 {title:'多种假设的定位不确定性',body:[T`混合模型可以描述多峰的不确定性，例如视觉定位时零件可能处在两个对称位姿之一。每个分量代表一种假设，责任度就是各假设的后验概率。`,T`这是本网站的类比，未经验证。连续跟踪时，各假设的概率随新观测更新，与贝叶斯更新模块的思路一致。`],more:[['隐变量随时间变化',T`若批次或接触状态随时间切换，需要隐马尔可夫模型（PRML 第 13 章）。笔记第 586 页提到，书中的伯努利混合讨论为它打下基础。`],['与 PCA 的区别',T`PCA 用一个高斯描述数据的主方向。数据有两个聚集区时，对整体做 PCA 得到的主方向可能落在两团之间，没有明确的物理意义。`]]}
];

// Largest log-likelihood reached by EM from random initial values 1-4, the reference line of the singularity chart.
function gmmBest(p,seed){return Math.max(...[1,2,3,4].map(i=>gmmRun({...p,init:i},seed).ll[GMM_MAX]))}
// log10 s at which the collapsed component's log-likelihood first exceeds a target (it decreases monotonically in s).
function gmmCrossing(data,target){const at=ls=>gmmLogLik(gmmSpike(data,10**ls),data);if(at(0)>=target)return 0;let lo=-60,hi=0;for(let i=0;i<60;i++){const m=(lo+hi)/2;if(at(m)>=target)lo=m;else hi=m}return(lo+hi)/2}
const gmmSpikeCache=new Map();
function gmmPlot(){
 const p=current(),step=state.step,run=gmmRun(p,state.seed),data=run.data,N=data.length,blue=color('blue'),orange=color('orange'),teal=color('teal'),purple=color('purple'),muted=color('muted'),ink=color('ink'),truth=gmmTrue(p);
 const vline=(X,f,x,col)=>'<line class="current-iter" x1="'+fmt(X(x),2)+'" x2="'+fmt(X(x),2)+'" y1="'+f.U+'" y2="'+f.B+'" stroke="'+col+'" stroke-width="1.6" stroke-dasharray="6 4"/>';
 const muS=a=>T`(${a.map(v=>fmt(v,2)).join(',\\ ')})`;
 let f,h,legend='',r;
 if(step===3){
  const start=Math.max(1,p.init),inits=[start,start+1,start+2,start+3],cols=[blue,orange,teal,color('red')],runs=inits.map(i=>gmmRun({...p,init:i},state.seed)),sym=gmmRun({...p,init:0},state.seed);
  const later=[...runs,sym].flatMap(q=>q.ll.slice(1)),top=Math.max(...later),low=Math.min(...later),pad=Math.max(1,(top-low)*.08);
  f=frame(0,GMM_MAX,low-pad,top+pad,T`k`,T`\ln p(X)`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=polyline(sym.ll.map((v,k)=>[X(k),Y(v)]),muted,2,'6 4');
  runs.forEach((q,i)=>{h+=polyline(q.ll.map((v,k)=>[X(k),Y(v)]),cols[i],2.2)});
  h+=vline(X,f,p.iter,purple)+'</g>';
  legend=inits.map((i,j)=>legendItem('初值 '+i,cols[j])).join('')+legendItem('对称初值（编号 0）',muted,'dashed')+legendItem('当前迭代次数',purple,'dashed')+'<span>第 0 次的值低于纵轴范围</span>';
  const fin=runs.map(q=>q.ll[GMM_MAX]);
  r=readout(T`第 ${p.iter} 次迭代，初值 ${start}`,T`\ln p(X)=${fmt(runs[0].ll[p.iter],2)}`)+readout(T`四个初值第 ${GMM_MAX} 次的值`,T`${fmt(Math.min(...fin),2)}\sim${fmt(Math.max(...fin),2)}`)+readout('对称初值',T`${fmt(sym.ll[GMM_MAX],2)}`);
  return{f,h,legend,r};
 }
 if(step===4){
  const key=[p.d,p.pi1,p.s2,p.n,state.seed].join();if(!gmmSpikeCache.has(key)){const best=gmmBest(p,state.seed),ls=Array.from({length:201},(_,i)=>-20+i*.1);if(gmmSpikeCache.size>20)gmmSpikeCache.clear();gmmSpikeCache.set(key,{best,ls,vals:ls.map(v=>gmmLogLik(gmmSpike(data,10**v),data)),cross:gmmCrossing(data,best)})}
  const {best,ls,vals,cross}=gmmSpikeCache.get(key),cur=gmmLogLik(gmmSpike(data,10**p.logsig),data);
  const top=Math.max(best,...vals),low=Math.min(best,...vals),pad=Math.max(1,(top-low)*.08);
  f=frame(-20,0,low-pad,top+pad,T`\log_{10}(s\,/\,\mathrm N)`,T`\ln p(X)`);const {X,Y}=f;
  h=f.h+'<g clip-path="url(#plot-clip)">'+polyline([[X(-20),Y(best)],[X(0),Y(best)]],orange,1.8,'6 4')+polyline(ls.map((v,i)=>[X(v),Y(vals[i])]),blue,2.3)+dot(fmt(X(p.logsig),2),fmt(Y(cur),2),5,purple)+'</g>';
  legend=legendItem('一个分量塌缩到最大读数上',blue)+legendItem('EM 结果（初值 1–4 中最高）',orange,'dashed')+legendItem('当前的 s',purple,'point');
  const slope=gmmLogLik(gmmSpike(data,1e-19),data)-gmmLogLik(gmmSpike(data,1e-20),data);
  r=readout(T`$s=10^{${fmt(p.logsig,1).replace(/\.0$/,'')}}\,\mathrm N$ 时`,T`\ln p(X)=${fmt(cur,2)}`)+readout('EM 结果',T`${fmt(best,2)}`)+readout('超过 EM 结果所需的 s / 每缩小 10 倍',T`s<10^{${fmt(cross,1)}}\,\mathrm N,\ +${fmt(-slope,2)}`);
  return{f,h,legend,r};
 }
 const xs=data.map(q=>q.x),xmin=Math.floor(Math.min(GMM_MU1-3.5*GMM_S1,...xs)),xmax=Math.ceil(Math.max(truth.mu[1]+3.5*truth.s[1],...xs)),grid=Array.from({length:401},(_,i)=>xmin+(xmax-xmin)*i/400);
 const comp=(m,k,x)=>m.pi[k]*pdf(x,m.mu[k],m.s[k]**2);
 if(step===1){
  const g=grid.map(x=>gmmResp(truth,x)),gx=gmmResp(truth,p.x0),cuts=[];for(let i=1;i<grid.length;i++){const a=g[i-1][0]-.5,b=g[i][0]-.5;if(a*b<=0&&a!==b)cuts.push(grid[i-1]+(grid[i]-grid[i-1])*a/(a-b))}
  f=frame(xmin,xmax,0,1,T`x\,/\,\mathrm N`,T`\gamma_k(x)`);const {X,Y}=f;
  h=f.h+'<g clip-path="url(#plot-clip)">'+polyline(grid.map((x,i)=>[X(x),Y(g[i][0])]),blue,2.3)+polyline(grid.map((x,i)=>[X(x),Y(g[i][1])]),orange,2.3)+vline(X,f,p.x0,purple)+dot(fmt(X(p.x0),2),fmt(Y(gx[0]),2),5,blue)+dot(fmt(X(p.x0),2),fmt(Y(gx[1]),2),5,orange)+'</g>';
  legend=legendItem(T`$\gamma_1(x)$：来自第一批`,blue)+legendItem(T`$\gamma_2(x)$：来自第二批`,orange)+legendItem('查询读数 x',purple,'dashed');
  r=readout(T`$x=${fmt(p.x0,1)}$ 处的两项`,T`\pi_1\mathcal N_1=${fmt(comp(truth,0,p.x0),4)},\ \pi_2\mathcal N_2=${fmt(comp(truth,1,p.x0),4)}`)+readout('责任度',T`\gamma_1=${fmt(gx[0],2)},\ \gamma_2=${fmt(gx[1],2)}`)+readout(T`$\gamma_1=0.5$ 的分界点`,cuts.length?cuts.map(c=>fmt(c,2)).join(',\\ ')+T`\,\mathrm N`:T`\text{无}`);
  return{f,h,legend,r};
 }
 // Histogram scaled as a density: count / (N * bin width), comparable with p(x).
 const bw=.5,bins=Array.from({length:Math.round((xmax-xmin)/bw)},()=>0);xs.forEach(x=>{const i=Math.min(bins.length-1,Math.floor((x-xmin)/bw));bins[i]++});
 const model=step===2?run.models[p.iter]:truth,dens=grid.map(x=>comp(model,0,x)+comp(model,1,x));
 const hmax=Math.max(...bins)/(N*bw),top=Math.max(hmax,...dens),ymax=top*(step===2?1.32:1.15);
 f=frame(xmin,xmax,0,ymax,T`x\,/\,\mathrm N`,T`p(x)\,/\,\mathrm N^{-1}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 bins.forEach((c,i)=>{if(c){const x0=X(xmin+i*bw),x1=X(xmin+(i+1)*bw),y=Y(c/(N*bw));h+='<rect x="'+fmt(x0,2)+'" y="'+fmt(y,2)+'" width="'+fmt(x1-x0,2)+'" height="'+fmt(f.B-y,2)+'" fill="'+muted+'" fill-opacity=".22"/>'}});
 h+=polyline(grid.map(x=>[X(x),Y(comp(model,0,x))]),blue,2.1)+polyline(grid.map(x=>[X(x),Y(comp(model,1,x))]),orange,2.1)+polyline(grid.map((x,i)=>[X(x),Y(dens[i])]),ink,2.4);
 if(step===2){
  // Each reading drawn as two overlapping dots whose opacities are its responsibilities.
  data.forEach((q,n)=>{const g=gmmResp(model,q.x),y=Y(top*(1.1+.15*((n*.6180339887)%1)));h+=dot(fmt(X(q.x),2),fmt(y,2),3,blue,fmt(g[0],3))+dot(fmt(X(q.x),2),fmt(y,2),3,orange,fmt(g[1],3))});
  h+='</g>';
  legend=legendItem('读数直方图',muted)+legendItem(T`$\pi_1\mathcal N_1$（当前估计）`,blue)+legendItem(T`$\pi_2\mathcal N_2$（当前估计）`,orange)+legendItem(T`$p(x)$`,ink)+'<span>上方圆点：每个读数，蓝橙深浅为责任度</span>';
  r=readout(T`第 ${p.iter} 次迭代的对数似然`,fmt(run.ll[p.iter],2))+readout(T`均值 $\mu$（N）`,muS(model.mu))+readout(T`标准差 $\sigma$（N）/ 混合系数 $\pi$`,muS(model.s)+T`,\ `+muS(model.pi));
  return{f,h,legend,r};
 }
 h+='</g>';
 legend=legendItem('读数直方图（合成数据）',muted)+legendItem(T`$\pi_1\mathcal N(x\mid\mu_1,\sigma_1^2)$`,blue)+legendItem(T`$\pi_2\mathcal N(x\mid\mu_2,\sigma_2^2)$`,orange)+legendItem(T`$p(x)$`,ink);
 const n1=data.filter(q=>q.z===0).length;
 r=readout('混合系数',T`\pi_1=${fmt(truth.pi[0],2)},\ \pi_2=${fmt(truth.pi[1],2)}`)+readout(T`均值 / 标准差（N）`,T`\mu=${muS(truth.mu)},\ \sigma=${muS(truth.s)}`)+readout('样本中来自第一批的个数',T`${n1}\,/\,${N}`);
 return{f,h,legend,r};
}
// ---- Module 9: Kernel methods and Gaussian processes (PRML 6.1 dual representation, 6.2 constructing kernels, 6.4 Gaussian processes).
// Kernel k(x, x') = exp(-(x - x')^2 / (2 l^2)) (PRML 6.23 with sigma -> l); data are the regression module's noisy sine samples, rounded to 1e-9.
const GP_X0=-.3,GP_X1=1.3,GP_JITTER=1e-6;
const gpK=(a,b,l)=>gmmExpNeg(-.5*((a-b)/l)**2);
// Cholesky factor L of a symmetric positive definite matrix (C = L L^T); uses only +, -, x, / and sqrt, so every engine gives the same bits.
function gpChol(A){const n=A.length,L=Array.from({length:n},()=>new Float64Array(n));for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let s=A[i][j];for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];if(i===j){if(!(s>0))throw Error('matrix is not positive definite');L[i][i]=Math.sqrt(s)}else L[i][j]=s/L[j][j]}return L}
function gpForward(L,b){const n=L.length,y=new Float64Array(n);for(let i=0;i<n;i++){let s=b[i];for(let j=0;j<i;j++)s-=L[i][j]*y[j];y[i]=s/L[i][i]}return y}
function gpBack(L,y){const n=L.length,x=new Float64Array(n);for(let i=n-1;i>=0;i--){let s=y[i];for(let j=i+1;j<n;j++)s-=L[j][i]*x[j];x[i]=s/L[i][i]}return x}
function gpData(p,seed){const d=regressionData({n:p.n,noise:p.noise},seed),r=q=>({x:nnRound(q.x),y:nnRound(q.y)});return{train:d.train.map(r),valid:d.valid.map(r)}}
const gpCache=new Map();
// GP regression with C_N = K + sigma^2 I (PRML 6.62): a = C_N^{-1} t is also the kernel ridge solution with lambda = sigma^2 (PRML 6.8).
function gpFitData(train,l,s2){const N=train.length,t=train.map(q=>q.y),C=train.map((a,i)=>train.map((b,j)=>gpK(a.x,b.x,l)+(i===j?s2:0))),L=gpChol(C),z=gpForward(L,t),a=gpBack(L,z);let fit=0,logdet=0;for(let i=0;i<N;i++){fit+=z[i]*z[i];logdet+=2*Math.log(L[i][i])}
 const predict=x=>{const k=train.map(q=>gpK(x,q.x,l)),v=gpForward(L,k);let m=0,vv=0;for(let i=0;i<N;i++){m+=a[i]*k[i];vv+=v[i]*v[i]}const vf=Math.max(0,1-vv);return{m,vf,vt:vf+s2}};
 return{a,L,C,predict,fit:-.5*fit,complexity:-.5*logdet,evidence:-.5*fit-.5*logdet-.5*N*Math.log(2*PI)}}
function gpFit(p,seed){const key=[p.logell,p.logsn,p.n,p.noise,seed].join();if(gpCache.has(key))return gpCache.get(key);const data=gpData(p,seed),l=10**p.logell,s2=(10**p.logsn)**2,f=gpFitData(data.train,l,s2),mse=arr=>arr.reduce((s,q)=>s+(f.predict(q.x).m-q.y)**2,0)/arr.length,run={data,l,s2,...f,train:mse(data.train),valid:mse(data.valid)};if(gpCache.size>60)gpCache.delete(gpCache.keys().next().value);gpCache.set(key,run);return run}
// Samples of f on a grid from the prior N(0, K) (PRML 6.53-6.54); a 1e-6 diagonal jitter keeps the Cholesky factor stable for long length scales.
const GP_GRID=Array.from({length:81},(_,i)=>GP_X0+(GP_X1-GP_X0)*i/80);
function gpPrior(l,seed,count){const K=GP_GRID.map((a,i)=>GP_GRID.map((b,j)=>gpK(a,b,l)+(i===j?GP_JITTER:0))),L=gpChol(K),r=rng(seed+4411);return Array.from({length:count},()=>{const u=GP_GRID.map(()=>nnRound(normal(r)));return GP_GRID.map((_,i)=>{let s=0;for(let j=0;j<=i;j++)s+=L[i][j]*u[j];return s})})}
// ln p(t | l) over log10 l in [-2, 0] for the current data and noise level (PRML 6.69).
function gpEvidenceCurve(p,seed){const key=['ev',p.logsn,p.n,p.noise,seed].join();if(gpCache.has(key))return gpCache.get(key);const data=gpData(p,seed),s2=(10**p.logsn)**2,rows=Array.from({length:81},(_,i)=>{const lg=-2+i*.025,f=gpFitData(data.train,10**lg,s2),mse=data.valid.reduce((s,q)=>s+(f.predict(q.x).m-q.y)**2,0)/data.valid.length;return{lg,evidence:f.evidence,fit:f.fit,complexity:f.complexity,valid:mse}});gpCache.set(key,rows);return rows}
defaults.gp={logell:-1,logsn:-.6,n:12,x0:.5,noise:.25};
topics.gp={name:'核方法与高斯过程',source:'PDF 第 344–394 页',steps:['核函数','对偶表示','函数的先验','预测与不确定度','选长度尺度']};
state.params.gp=structuredClone(defaults.gp);
controlSpecs.gp=[['logell','长度尺度 $\\ell$',-2,0,.05,2,'pow10'],['logsn','假设的噪声标准差 $\\sigma$（$\\lambda=\\sigma^2$）',-2,0,.05,2,'pow10'],['n','训练样本数 $N$',4,30,1,0,''],['x0','查询点 $x_\\ast$',-.3,1.3,.05,2,''],['noise','数据的噪声标准差',0,.5,.05,2,'']];
presetBank.gp=[['长度尺度很短',{logell:-1.7}],['长度尺度很长',{logell:0}],['ℓ = 0.25',{logell:-.6}]];
lessons.gp=[
 {title:'核函数：两个输入有多相似',p:[T`回归模块先选好基函数 $\phi_j(x)$，再求权重 $\mathbf w$。核方法换一个角度：只规定任意两个输入之间的相似度 $k(x,x')$，预测由这些相似度决定。本页用高斯核 $k(x,x')=\exp\bigl(-(x-x')^2/(2\ell^2)\bigr)$：两个输入相同时为 $1$，相距越远越接近 $0$，长度尺度 $\ell$ 决定“多远算远”。`,T`核函数等于某个特征映射的内积 $k(x,x')=\boldsymbol\phi(x)^{\mathrm T}\boldsymbol\phi(x')$。高斯核对应的特征向量是无限维的，所以直接算 $k$ 比先算 $\boldsymbol\phi$ 再求内积省事得多。合法的核必须保证：任取一组输入，核矩阵 $K_{nm}=k(x_n,x_m)$ 都是半正定的。`],example:{title:T`例子：$\ell=0.1$ 时的相似度`,p:[T`$k(0.5,0.6)=e^{-0.5}=0.61$，$k(0.5,0.7)=e^{-2}=0.14$，$k(0.5,0.8)=e^{-4.5}=0.011$。相距 $3\ell$ 时，相似度只剩约 $1\%$。`,T`默认的 $12$ 个训练点中，只有 $2$ 个与 $x_\ast=0.5$ 的相似度超过 $0.5$；把 $\ell$ 调到 $0.3$，会增加到 $8$ 个。`]},eq:[T`k(x,x')=\exp\Bigl(-\frac{(x-x')^2}{2\ell^2}\Bigr)`,T`k(x,x')=\boldsymbol\phi(x)^{\mathrm T}\boldsymbol\phi(x')`,T`K_{nm}=k(x_n,x_m)`],terms:[T`PRML 6.23 式（笔记第 351 页，6-009；书中用 $\sigma$ 表示带宽，本页记作 $\ell$，把 $\sigma$ 留给噪声）。蓝线是 $k(x,x_\ast)$ 随 $x$ 的变化，紫色竖线是查询点 $x_\ast$，青色点是各训练输入与 $x_\ast$ 的相似度。高斯核与高斯密度形状相同，但没有归一化系数，不是概率密度（笔记第 351 页）。`],try:T`把长度尺度 $\ell$ 从 $0.1$ 调到 $0.3$，数一数相似度超过 $0.5$ 的训练点；再在更多参数中移动查询点 $x_\ast$。`,deeper:T`可以用简单的核构造新核：两个核之和、之积、乘以正数仍是核，指数函数作用在核上也仍是核（PRML 6.13–6.22，笔记第 350 页）。高斯核就可以这样构造出来（笔记第 351 页）。`},
 {title:'对偶表示：用核函数做回归',p:[T`带正则项的最小二乘 $J(\mathbf w)=\frac12\sum_n\{\mathbf w^{\mathrm T}\boldsymbol\phi(x_n)-t_n\}^2+\frac\lambda2\mathbf w^{\mathrm T}\mathbf w$ 的解可以改写成只含核函数的形式：$\mathbf a=(\mathbf K+\lambda\mathbf I)^{-1}\mathbf t$，$y(x)=\sum_na_n\,k(x,x_n)$。权重 $\mathbf w$ 不见了，预测是 $N$ 座以训练点为中心的“小山”之和。`,T`代价是要解一个 $N\times N$ 的方程组，而参数形式只需 $M\times M$；好处是可以使用无限维的特征。离开所有训练点后，每座小山都趋于 $0$，预测也回到 $0$。$\lambda$ 的作用和回归模块的岭参数相同：$\lambda$ 越小，曲线越贴近训练点。`],example:{title:'例子：两个训练点',p:[T`$x=0,\ 0.1$，$t=(1,\ 0.5)$，$\ell=0.1$，$\lambda=0.1$。$k(0,0.1)=0.6065$，$\mathbf K+\lambda\mathbf I=\begin{pmatrix}1.1&0.6065\\0.6065&1.1\end{pmatrix}$，解得 $\mathbf a=(0.946,\ -0.067)$。`,T`在 $x=0.05$：两个核值都是 $e^{-0.125}=0.8825$，$y(0.05)=(0.946-0.067)\times0.8825=0.776$。`]},eq:[T`\mathbf a=(\mathbf K+\lambda\mathbf I_N)^{-1}\mathbf t`,T`y(x)=\mathbf k(x)^{\mathrm T}\mathbf a=\sum_{n=1}^{N}a_n\,k(x,x_n)`,T`\mathbf k(x)=\bigl(k(x,x_1),\dots,k(x,x_N)\bigr)^{\mathrm T}`],terms:[T`PRML 6.8、6.9 式（笔记第 346–348 页，6-004）。蓝线是 $y(x)$，细紫线是各项 $a_n\,k(x,x_n)$，灰色虚线是真实规律 $\sin2\pi x$。相邻训练点的系数常常一正一负，大部分相互抵消。本页把 $\lambda$ 取作假设的噪声方差 $\sigma^2$，这样第 4 步高斯过程的预测均值与这里完全相同。`],try:T`把 $\sigma$（即 $\sqrt\lambda$）调到 $0.01$，比较训练误差和验证误差；再把 $\ell$ 调短到 $0.02$，看曲线在训练点之间的样子。`,deeper:T`支持向量机也用对偶表示，但只有一部分 $a_n$ 不为零（PRML 第 7 章）。这里的 $a_n$ 一般都不为零，每次预测都要用到全部训练点。`},
 {title:'高斯过程：直接给函数设先验',p:[T`再换一个角度：不给权重设先验，而是直接给函数值设先验。高斯过程规定：任取有限个输入 $x_1,\dots,x_N$，函数值 $(f(x_1),\dots,f(x_N))$ 服从均值为 $\mathbf 0$、协方差为 $\mathbf K$ 的多元高斯分布。图中每条曲线是从这个先验中抽出的一个函数。`,T`核函数就是两个函数值的协方差：$k(x,x')=\operatorname{cov}[f(x),f(x')]$。本页 $k(x,x)=1$，所以每一点的函数值标准差都是 $1$。两点越近，函数值越相关，曲线越平滑；$\ell$ 越长，曲线起伏越慢。`],example:{title:T`例子：$\ell=0.1$ 时的相关程度`,p:[T`$f(0.5)$ 与 $f(0.6)$ 的相关系数为 $0.61$，与 $f(0.8)$ 只有 $0.011$，几乎独立。`,T`每一点的函数值约有 $95\%$ 落在 $\pm1.96$ 之内，就是图中的灰色带。`]},eq:[T`f(x)\sim\mathcal{GP}\bigl(0,\,k(x,x')\bigr)`,T`\bigl(f(x_1),\dots,f(x_N)\bigr)^{\mathrm T}\sim\mathcal N(\mathbf 0,\mathbf K)`,T`\operatorname{cov}[f(x),f(x')]=k(x,x')`],terms:[T`PRML 6.4.1–6.4.2 节（笔记第 383–388 页，6-027）。五条曲线是同一先验的五个样本，在 $81$ 个等距点上抽取；为保证数值稳定，核矩阵对角线加了 $10^{-6}$，这是本页的实现细节。灰色带是 $\pm1.96$ 的范围。`],try:T`把 $\ell$ 分别调到 $0.02$ 和 $1$，比较样本曲线；再点“换一组样本”抽另外五条。`,deeper:T`权重空间视角：若 $f(x)=\mathbf w^{\mathrm T}\boldsymbol\phi(x)$、$\mathbf w\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma_p)$，则 $f$ 是核为 $\boldsymbol\phi(x)^{\mathrm T}\boldsymbol\Sigma_p\boldsymbol\phi(x')$ 的高斯过程（笔记第 385–386 页）。两种视角给出同样的预测（笔记第 389–392 页）。`},
 {title:'高斯过程回归：预测值和不确定度',p:[T`观测值等于函数值加噪声：$t_n=f(x_n)+\varepsilon_n$，噪声方差 $\sigma^2$（PRML 记作 $\beta^{-1}$）。训练观测与新点的观测构成联合高斯分布，用高斯条件分布的公式，就得到新点的预测分布：均值 $m(x)=\mathbf k^{\mathrm T}\mathbf C_N^{-1}\mathbf t$，方差 $\sigma^2(x)=c-\mathbf k^{\mathrm T}\mathbf C_N^{-1}\mathbf k$。`,T`均值与第 2 步的核回归在 $\lambda=\sigma^2$ 时完全相同；新的是方差。在训练点附近，预测方差只比噪声方差略大；远离数据时，方差回到先验的 $k(x,x)+\sigma^2$。方差的公式里没有 $\mathbf t$，只取决于输入的位置和超参数。`],example:{title:'例子：数据内与数据外',p:[T`默认设置（$N=12$，$\ell=0.1$，$\sigma=0.25$）下，$x=0.5$ 处 $m=-0.11$，预测标准差 $0.33$。`,T`$x=1.15$ 已在数据范围之外：$m=0.01$，标准差 $0.99$，几乎回到先验的 $\sqrt{1+0.063}=1.03$。`]},eq:[T`m(x)=\mathbf k^{\mathrm T}\mathbf C_N^{-1}\mathbf t`,T`\sigma^2(x)=c-\mathbf k^{\mathrm T}\mathbf C_N^{-1}\mathbf k`,T`\mathbf C_N=\mathbf K+\sigma^2\mathbf I,\qquad c=k(x,x)+\sigma^2`],terms:[T`PRML 6.62、6.66、6.67 式（笔记第 389–390 页，6-031、6-033）。蓝线是 $m(x)$；浅色带是 $m\pm2\sigma(x)$，含噪声，对应新的观测值；深色带只含函数本身的不确定度。紫色竖线是查询点 $x_\ast$。`],try:T`在更多参数中拖动查询点 $x_\ast$，比较训练点附近和数据范围外的标准差；再把样本数 $N$ 减到 $4$。`,deeper:T`计算量主要在分解 $\mathbf C_N$，为 $O(N^3)$；参数形式的贝叶斯线性回归是 $O(M^3)$（笔记第 392 页）。数据很多时，要用稀疏近似等方法。`},
 {title:'用边缘似然选长度尺度',p:[T`$\ell$ 和 $\sigma$ 称为超参数。高斯过程可以直接写出训练观测的边缘似然 $p(\mathbf t\mid\ell,\sigma)=\mathcal N(\mathbf t\mid\mathbf 0,\mathbf C_N)$。选使它最大的超参数，称为第二类最大似然。图中固定 $\sigma$，扫描 $\ell$。`,T`对数边缘似然的第一项 $-\frac12\mathbf t^{\mathrm T}\mathbf C_N^{-1}\mathbf t$ 衡量拟合，第二项 $-\frac12\ln|\mathbf C_N|$ 惩罚过于灵活的模型（这是常见的解释，笔记中没有展开）。它只用训练数据，不需要单独的验证集。`],example:{title:'例子：从 0.1 到 0.25',p:[T`默认数据下，$\ell=0.1$ 时 $\ln p=-9.29$，验证误差 $0.112$；$\ell=0.25$ 时 $\ln p$ 最大，为 $-6.44$，验证误差降到 $0.072$。`,T`验证误差最小处在 $\ell\approx0.28$（$0.071$），与边缘似然选出的值很接近。若把假设的噪声改成 $\sigma=0.05$，最佳 $\ell$ 缩短到 $0.089$，最大值也降到 $-9.54$。`]},eq:[T`\ln p(\mathbf t\mid\ell)=-\tfrac12\mathbf t^{\mathrm T}\mathbf C_N^{-1}\mathbf t`,T`\qquad-\tfrac12\ln|\mathbf C_N|-\tfrac N2\ln(2\pi)`,T`\frac{\partial\ln p}{\partial\theta}=-\frac12\operatorname{Tr}\Bigl(\mathbf C_N^{-1}\frac{\partial\mathbf C_N}{\partial\theta}\Bigr)`,T`\qquad+\frac12\mathbf t^{\mathrm T}\mathbf C_N^{-1}\frac{\partial\mathbf C_N}{\partial\theta}\mathbf C_N^{-1}\mathbf t`],terms:[T`PRML 6.4.3 节（笔记第 392–393 页，6-035、6-036）。横轴是 $\log_{10}\ell$，蓝线是对数边缘似然，紫色点是当前的 $\ell$，青色点是最大处。本页在 $81$ 个 $\ell$ 上直接比较；实际中常用第二式的梯度做优化。`],try:T`把 $\ell$ 拖到蓝线最高处，再回到第 4 步看预测曲线；然后把假设的噪声 $\sigma$ 调到 $0.05$，看最高点移到哪里。`,deeper:T`输入有多个维度时，可以每一维用一个长度尺度。学出来后，长度尺度很长的那一维对输出影响很小，这叫自动相关性确定（ARD，笔记第 393–394 页）。`}
];
quizBank.gp=[
 question(T`高斯核 $\ell=0.1$，$k(0.5,0.8)$ 约为多少？`,[[T`$0.011$`,T`$(0.3)^2/(2\times0.01)=4.5$，$e^{-4.5}=0.011$。`],[T`$0.30$`,T`这是两个输入之差，不是核值。`],[T`$0.61$`,T`这是相距 $0.1$（一个 $\ell$）时的值。`],[T`$1$`,T`只有两个输入相同时核值才是 $1$。`]],0,T`先算 $(x-x')^2/(2\ell^2)$。`,T`把查询点设为 $0.5$，看 $x=0.8$ 处蓝线的高度。`,{x0:.5}),
 question(T`远离所有训练点时（例如 $x=1.3$），高斯核回归的预测值趋于？`,[[T`最后一个训练点的观测值`,T`预测是各项 $a_nk(x,x_n)$ 之和，不会停在某个观测值上。`],[T`$0$`,T`每个 $k(x,x_n)$ 都趋于 $0$，所以 $y(x)=\sum_na_nk(x,x_n)$ 也趋于 $0$。`],[T`训练观测值的平均`,T`本页的模型没有常数项，远处不会回到平均值。`],[T`正无穷`,T`核值有界，预测不会发散。`]],1,T`看 $y(x)=\sum_na_n\,k(x,x_n)$ 中每一项的变化。`,T`看图中 $x>1.1$ 的部分，蓝线和细紫线都回到 $0$。`,{logell:-1}),
 question(T`长度尺度 $\ell$ 变长后，从高斯过程先验抽出的函数会怎样？`,[[T`起伏更快`,T`$\ell$ 越长，相距较远的两点仍然高度相关，函数变化更慢。`],[T`每一点的方差变大`,T`本页 $k(x,x)=1$，与 $\ell$ 无关。`],[T`不受影响`,T`$\ell$ 决定协方差随距离衰减的快慢，直接影响函数形状。`],[T`起伏更慢、更平滑`,T`相关系数 $k(x,x')$ 随距离衰减得更慢。`]],3,T`比较 $\ell=0.1$ 和 $\ell=0.3$ 时 $k(0.5,0.6)$ 的大小。`,T`把 $\ell$ 从 $0.1$ 调到 $1$，五条曲线都变得平缓。`,{logell:-1}),
 question(T`高斯过程的预测方差 $\sigma^2(x)$ 与训练观测值 $\mathbf t$ 有什么关系？`,[[T`$\mathbf t$ 的数值越大，方差越大`,T`6.67 式中没有 $\mathbf t$。`],[T`等于训练残差的平方`,T`方差由核与噪声方差算出，不用残差。`],[T`与 $\mathbf t$ 无关，只取决于输入位置和超参数`,T`$\sigma^2(x)=c-\mathbf k^{\mathrm T}\mathbf C_N^{-1}\mathbf k$，其中只有输入和超参数。`],[T`总等于噪声方差 $\sigma^2$`,T`远离数据时方差会回到先验方差，比 $\sigma^2$ 大得多。`]],2,T`看 6.67 式由哪些量组成。`,T`把查询点移到 $1.15$，标准差接近 $1.03$；在训练点附近只有约 $0.3$。`,{x0:1.15}),
 question(T`用边缘似然 $p(\mathbf t\mid\ell)$ 选长度尺度，主要好处是什么？`,[[T`只用训练数据，不需要另外留验证集`,T`边缘似然由训练观测直接算出，复杂度项会惩罚过于灵活的模型。`],[T`保证验证误差最小`,T`本页最大处在 $\ell=0.25$，验证误差最小处在 $0.28$，接近但不相同。`],[T`让训练误差最小`,T`训练误差最小的是很短的 $\ell$，那时模型过拟合。`],[T`不用计算 $\mathbf C_N$`,T`边缘似然本身就要用 $\mathbf C_N^{-1}$ 和 $\ln|\mathbf C_N|$。`]],0,T`看对数边缘似然的公式里用到哪些数据。`,T`把 $\ell$ 拖到蓝线最高处，图下方的验证误差接近最小值。`,{logell:-1})
];
quizBank.gp.forEach((q,i)=>q.id='gp-'+i);
derivations.gp=[['对偶解',T`\frac{\partial J}{\partial\mathbf a}=\mathbf K\mathbf K\mathbf a-\mathbf K\mathbf t+\lambda\mathbf K\mathbf a=\mathbf 0\;\Rightarrow\;\mathbf a=(\mathbf K+\lambda\mathbf I)^{-1}\mathbf t`,T`把 $\mathbf w=\boldsymbol\Phi^{\mathrm T}\mathbf a$ 代入 $J(\mathbf w)$，得到只含 $\mathbf K=\boldsymbol\Phi\boldsymbol\Phi^{\mathrm T}$ 的式子，再对 $\mathbf a$ 求导（笔记第 346–348 页，6-004）。`],['预测只含核函数',T`y(x)=\boldsymbol\phi(x)^{\mathrm T}\boldsymbol\Phi^{\mathrm T}\mathbf a=\mathbf k(x)^{\mathrm T}(\mathbf K+\lambda\mathbf I_N)^{-1}\mathbf t`,T`$\mathbf k(x)$ 的第 $n$ 个元素是 $\boldsymbol\phi(x)^{\mathrm T}\boldsymbol\phi(x_n)=k(x,x_n)$（PRML 6.9 式，笔记第 348 页）。`],['核矩阵半正定',T`\mathbf u^{\mathrm T}\mathbf K\mathbf u=\sum_{n,m}u_nu_m\,\boldsymbol\phi(x_n)^{\mathrm T}\boldsymbol\phi(x_m)=\Bigl\|\sum_nu_n\boldsymbol\phi(x_n)\Bigr\|^2\ge0`,T`这是本页的简短推导。高斯过程还要求 $\mathbf C_N=\mathbf K+\sigma^2\mathbf I$ 正定：$\mathbf K$ 的特征值非负、$\sigma^2>0$ 即可（笔记第 389 页，6-032）。`],['预测分布',T`\begin{pmatrix}\mathbf t\\t_{N+1}\end{pmatrix}\sim\mathcal N\Bigl(\mathbf 0,\begin{pmatrix}\mathbf C_N&\mathbf k\\\mathbf k^{\mathrm T}&c\end{pmatrix}\Bigr)`,T`按第 2 章的高斯条件分布公式，得 $m=\mathbf k^{\mathrm T}\mathbf C_N^{-1}\mathbf t$、$\sigma^2=c-\mathbf k^{\mathrm T}\mathbf C_N^{-1}\mathbf k$（PRML 6.66、6.67 式，笔记第 389 页）。笔记第 390–392 页证明它与贝叶斯线性回归的预测分布相同。`],['边缘似然的梯度',T`\frac{\partial}{\partial\theta}\mathbf C_N^{-1}=-\mathbf C_N^{-1}\frac{\partial\mathbf C_N}{\partial\theta}\mathbf C_N^{-1},\qquad\frac{\partial}{\partial\theta}\ln|\mathbf C_N|=\operatorname{Tr}\Bigl(\mathbf C_N^{-1}\frac{\partial\mathbf C_N}{\partial\theta}\Bigr)`,T`用附录 C.21、C.22 的这两个公式，对 $\ln p(\mathbf t\mid\theta)$ 逐项求导即可（笔记第 392–393 页，6-036）。`]];
assemblyConnections.gp=[
 {title:'机械臂定位误差图',body:[T`机械臂在工作空间不同位置的定位误差往往随位置平滑变化。在若干位置测量误差，用高斯过程插值，可以得到整张误差图，并给出每处的不确定度。`,T`长度尺度大致对应误差变化的空间尺度。这是本网站的教学设想，未用真实机械臂数据验证。`],more:[['先确认误差是平滑的',T`若误差由齿隙等突变因素主导，高斯核的平滑假设不成立，需要换核或分段建模。`],['输入不止一维',T`实际误差依赖多个关节角，可以每一维用一个长度尺度（ARD），见第 5 步“再想深一步”。`]]},
 {title:'下一次测量放在哪里',body:[T`第 4 步中，预测标准差最大的地方正是数据最少的地方。标定时可以优先在这些位置补测，用较少的测量覆盖整个工作范围。`,T`这是本页的教学推演，属于主动采样的思路；真实标定还要考虑测量成本和可达性。`],more:[['方差不依赖测量值',T`预测方差只取决于输入位置（6.67 式），所以可以在测量之前就规划好测点。`],['噪声方差决定下限',T`即使在测点上，预测标准差也不低于传感器噪声 $\sigma$。`]]},
 {title:'平滑力–深度曲线',body:[T`插入过程中的力读数可以看作深度的函数加上传感器噪声。核回归可以给出平滑曲线，$\lambda=\sigma^2$ 对应传感器噪声方差。`,T`力曲线在接触瞬间可能有突变，单一长度尺度的高斯核会把突变抹平。这部分是教学推演，未经验证。`],more:[['用边缘似然选平滑程度',T`第 5 步的方法可以在没有验证集时选长度尺度。`],['噪声方差可以先标定',T`静止时记录一段读数估计传感器方差，可作为 $\sigma^2$ 的初值。`]]},
 {title:'不要在数据范围外做判断',body:[T`远离数据时，高斯过程的均值回到先验均值 $0$，不确定度回到先验水平。新工况超出训练范围时，模型会用很大的不确定度提示这一点。`,T`把这个不确定度作为“是否需要人工确认”的信号，是本页的推演，阈值需按具体任务确定。`],more:[['先验均值可以不是 0',T`若有标称模型，可以把它作为先验均值，只用高斯过程学残差。笔记中没有展开，属于本页的补充。`],['与多项式拟合对比',T`回归模块的多项式拟合只给出一个预测值，没有不确定度；在数据范围外，高阶多项式往往很快偏离。`]]},
 {title:'数据多时的计算量',body:[T`高斯过程每次更新都要分解 $N\times N$ 矩阵，计算量为 $O(N^3)$（笔记第 392 页）。机器人运行中持续采集数据时，直接使用会越来越慢。`,T`常用做法有滑动窗口、只保留有代表性的点或稀疏近似。具体选择属于工程判断。`],more:[['与参数模型对比',T`若特征维数 $M$ 远小于 $N$，参数形式的贝叶斯线性回归只需 $O(M^3)$。`],['在线更新',T`新增一个点时，可以在原有分解上做增量更新，而不必从头计算。`]]}
];
function gpPlot(){
 const p=current(),step=state.step,l=10**p.logell,blue=color('blue'),teal=color('teal'),orange=color('orange'),purple=color('purple'),muted=color('muted'),ink=color('ink'),red=color('red');
 const vline=(f,x,col)=>'<line class="current-iter" x1="'+fmt(f.X(x),2)+'" x2="'+fmt(f.X(x),2)+'" y1="'+f.U+'" y2="'+f.B+'" stroke="'+col+'" stroke-width="1.6" stroke-dasharray="6 4"/>';
 const ellT=v=>T`\ell=${fmt(v,v<.1?3:2)}`;
 const grid=Array.from({length:241},(_,i)=>GP_X0+(GP_X1-GP_X0)*i/240);
 let f,h,legend='',r;
 if(step===4){
  const rows=gpEvidenceCurve(p,state.seed),best=rows.reduce((m,q)=>q.evidence>m.evidence?q:m),bestV=rows.reduce((m,q)=>q.valid<m.valid?q:m),run=gpFit(p,state.seed);
  const top=Math.max(...rows.map(q=>q.evidence),run.evidence),low=Math.min(...rows.map(q=>q.evidence),run.evidence),pad=Math.max(.5,(top-low)*.08);
  f=frame(-2,0,low-pad,top+pad,T`\log_{10}\ell`,T`\ln p(\mathbf t\mid\ell)`);const {X,Y}=f;
  h=f.h+'<g clip-path="url(#plot-clip)">'+polyline(rows.map(q=>[X(q.lg),Y(q.evidence)]),blue,2.3)+dot(fmt(X(best.lg),2),fmt(Y(best.evidence),2),5.5,teal)+dot(fmt(X(p.logell),2),fmt(Y(run.evidence),2),5,purple)+'</g>';
  legend=legendItem('对数边缘似然',blue)+legendItem(T`当前的 $\ell$`,purple,'point')+legendItem('最大处',teal,'point');
  r=readout(T`当前 $${ellT(l)}$`,T`\ln p=${fmt(run.evidence,2)},\ \text{验证 }${fmt(run.valid,3)}`)+readout('边缘似然最大处',T`${ellT(10**best.lg)},\ \ln p=${fmt(best.evidence,2)},\ \text{验证 }${fmt(best.valid,3)}`)+readout('验证误差最小处',T`${ellT(10**bestV.lg)},\ ${fmt(bestV.valid,3)}`);
  return{f,h,legend,r};
 }
 if(step===2){
  f=frame(GP_X0,GP_X1,-3,3,T`x`,T`f(x)`);const {X,Y}=f;const samples=gpPrior(l,state.seed,5),cols=[blue,orange,teal,purple,red];
  h=f.h+'<polygon points="'+[[X(GP_X0),Y(1.96)],[X(GP_X1),Y(1.96)],[X(GP_X1),Y(-1.96)],[X(GP_X0),Y(-1.96)]].map(q=>q.map(v=>fmt(v,2)).join(',')).join(' ')+'" fill="'+muted+'" fill-opacity=".12"/><g clip-path="url(#plot-clip)">';
  samples.forEach((s,i)=>{h+=polyline(s.map((v,j)=>[X(GP_GRID[j]),Y(v)]),cols[i],1.9)});h+='</g>';
  legend=legendItem('先验的五个样本函数',blue)+legendItem('±1.96 范围',muted);
  if(samples.some(s=>s.some(v=>Math.abs(v)>3)))legend+='<span>部分曲线超出纵轴范围</span>';
  r=readout('每点的先验标准差',T`\sqrt{k(x,x)}=1`)+readout(T`$f(x)$ 与 $f(x+0.1)$ 的相关系数`,fmt(gpK(0,.1,l),3))+readout('长度尺度',ellT(l));
  return{f,h,legend,r};
 }
 const run=gpFit(p,state.seed),train=run.data.train;
 if(step===0){
  f=frame(GP_X0,GP_X1,0,1.08,T`x`,T`k(x,x_\ast)`);const {X,Y}=f;
  h=f.h+'<g clip-path="url(#plot-clip)">'+polyline(grid.map(x=>[X(x),Y(gpK(x,p.x0,l))]),blue,2.4)+vline(f,p.x0,purple)+train.map(q=>dot(fmt(X(q.x),2),fmt(Y(gpK(q.x,p.x0,l)),2),4,teal)).join('')+'</g>';
  legend=legendItem(T`$k(x,x_\ast)$`,blue)+legendItem(T`查询点 $x_\ast$`,purple,'dashed')+legendItem('训练输入与查询点的相似度',teal,'point');
  r=readout(T`$k(x_\ast,x_\ast+0.1)$ / $k(x_\ast,x_\ast+0.3)$`,T`${fmt(gpK(0,.1,l),3)}\ /\ ${fmt(gpK(0,.3,l),3)}`)+readout('相似度超过 0.5 的训练点',T`${train.filter(q=>gpK(q.x,p.x0,l)>.5).length}\,/\,${train.length}`)+readout('长度尺度',ellT(l));
  return{f,h,legend,r};
 }
 f=frame(GP_X0,GP_X1,-2.5,2.5,T`x`,T`t,\ y(x)`);const {X,Y}=f;h=f.h;
 const pred=grid.map(x=>run.predict(x)),band=(key,op)=>{const up=grid.map((x,i)=>[X(x),Y(pred[i].m+2*Math.sqrt(pred[i][key]))]),dn=grid.map((x,i)=>[X(x),Y(pred[i].m-2*Math.sqrt(pred[i][key]))]).reverse();return'<polygon points="'+[...up,...dn].map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+blue+'" fill-opacity="'+op+'"/>'};
 h+='<g clip-path="url(#plot-clip)">';
 if(step===3)h+=band('vt','.10')+band('vf','.16');
 h+=polyline(grid.filter(x=>x>=0&&x<=1).map(x=>[X(x),Y(Math.sin(2*PI*x))]),muted,1.5,'5 4');
 if(step===1)train.forEach((q,n)=>{h+=polyline(grid.map(x=>[X(x),Y(run.a[n]*gpK(x,q.x,l))]),purple,1)});
 h+=polyline(grid.map((x,i)=>[X(x),Y(pred[i].m)]),blue,2.4)+train.map(q=>dot(fmt(X(q.x),2),fmt(Y(q.y),2),3.6,ink)).join('');
 if(step===3){const q=run.predict(p.x0);h+=vline(f,p.x0,purple)+dot(fmt(X(p.x0),2),fmt(Y(q.m),2),5,purple)}
 h+='</g>';
 legend=legendItem('训练样本',ink,'point')+legendItem(T`真实规律 $\sin2\pi x$`,muted,'dashed');
 if(step===1){
  legend+=legendItem(T`各项 $a_n\,k(x,x_n)$`,purple)+legendItem(T`核回归 $y(x)$`,blue);
  if(train.some((q,n)=>Math.abs(run.a[n])>2.5))legend+='<span>部分曲线超出纵轴范围</span>';
  r=readout(T`$\lambda=\sigma^2$`,fmt(run.s2,4))+readout(T`系数 $|a_n|$ 的最大值`,fmt(Math.max(...Array.from(run.a,Math.abs)),2))+readout('训练 / 验证误差（MSE）',T`${fmt(run.train,3)}\ /\ ${fmt(run.valid,3)}`);
 }else{
  const q=run.predict(p.x0);
  legend+=legendItem(T`预测均值 $m(x)$`,blue)+'<span>'+rich(T`浅色带：$m\pm2\sigma(x)$，含噪声；深色带：只含函数的不确定度`)+'</span>';
  r=readout(T`$x_\ast=${fmt(p.x0,2)}$ 处的预测`,T`m=${fmt(q.m,3)},\ \sigma=${fmt(Math.sqrt(q.vt),3)}`)+readout(T`先验标准差 $\sqrt{1+\sigma^2}$`,fmt(Math.sqrt(1+run.s2),3))+readout('训练 / 验证误差（MSE）',T`${fmt(run.train,3)}\ /\ ${fmt(run.valid,3)}`);
 }
 return{f,h,legend,r};
}
// ---- Support vector machine (PRML 7.1): maximum margin, dual and support vectors, soft margin, hinge loss, Gaussian kernel.
const SVM_HARD_C=1e5,SVM_X=[-3.2,3.2],SVM_Y=[-2.6,2.6];
// Two-feature data sets; standard normals are fixed per seed and rounded to 1e-9, labels t = +1 / -1.
function svmPts(seed,off,n,make){const r=rng(seed+off),out=[];for(let i=0;i<2*n;i++){const t=i<n?1:-1,u=nnRound(normal(r)),v=nnRound(normal(r)),w=nnRound(r());out.push({...make(t,u,v,w),t})}return out.map(q=>({x:nnRound(q.x),y:nnRound(q.y),t:q.t}))}
// Separable set: class centres at +/-(sep/2)(0.8, 0.6), spread 0.55.
const svmSep=(p,seed)=>svmPts(seed,2717,14,(t,u,v)=>({x:t*p.sep/2*.8+.55*u,y:t*p.sep/2*.6+.55*v}));
// Overlapping set: centres at +/-(0.8, 0.6), spread s.
const svmOver=(p,seed,off=3307,n=25)=>svmPts(seed,off,n,(t,u,v)=>({x:t*.8+p.spread*u,y:t*.6+p.spread*v}));
// Ring set: class +1 near the origin, class -1 on a ring of radius 1.8.
const svmRing=(seed,off=4111,n=30)=>svmPts(seed,off,n,(t,u,v,w)=>{if(t>0)return{x:.55*u,y:.55*v};const a=2*PI*w,rad=1.8+.25*u;return{x:rad*Math.cos(a),y:rad*Math.sin(a)}});
const svmLinK=(a,b)=>a.x*b.x+a.y*b.y;
const svmRbfK=l=>(a,b)=>gmmExpNeg(-((a.x-b.x)**2+(a.y-b.y)**2)/(2*l*l));
// Dual (PRML 7.32-7.33): maximise sum a - 1/2 sum a_n a_m t_n t_m k(x_n, x_m), 0 <= a_n <= C, sum a_n t_n = 0.
// Solved by SMO with the maximal violating pair; only +, -, x and / are used, so every engine gives the same result.
function svmSolve(pts,kern,C,tol=1e-10){const N=pts.length,t=pts.map(q=>q.t),K=pts.map(a=>pts.map(b=>kern(a,b))),a=new Float64Array(N),G=new Float64Array(N).fill(-1);let it=0;
 for(;it<200000;it++){let i=-1,j=-1,m=-Infinity,M=Infinity;for(let k=0;k<N;k++){const v=-t[k]*G[k];if((t[k]>0?a[k]<C:a[k]>0)&&v>m){m=v;i=k}if((t[k]>0?a[k]>0:a[k]<C)&&v<M){M=v;j=k}}
  if(i<0||j<0||m-M<tol)break;
  const eta=Math.max(1e-12,K[i][i]+K[j][j]-2*K[i][j]);let lam=(m-M)/eta;lam=Math.min(lam,t[i]>0?C-a[i]:a[i],t[j]>0?a[j]:C-a[j]);
  a[i]+=t[i]*lam;a[j]-=t[j]*lam;for(let k=0;k<N;k++)G[k]+=t[k]*lam*(K[k][i]-K[k][j]);}
 // Bias from the free support vectors, averaged as in PRML 7.37; without free ones, the middle of the feasible interval.
 const eps=1e-8*C;let s=0,c=0,m=-Infinity,M=Infinity;for(let k=0;k<N;k++){const v=-t[k]*G[k];if(a[k]>eps&&a[k]<C-eps){s+=v;c++}if(t[k]>0?a[k]<C:a[k]>0)m=Math.max(m,v);if(t[k]>0?a[k]>0:a[k]<C)M=Math.min(M,v)}
 const b=c?s/c:(m+M)/2,dual=a.reduce((q,v)=>q+v,0)-.5*a.reduce((q,v,k)=>q+v*(G[k]+1),0);
 return{a,b,K,t,C,iter:it,dual,f:x=>{let y=b;for(let k=0;k<N;k++)if(a[k]>0)y+=a[k]*t[k]*kern(x,pts[k]);return y}}}
const svmCache=new Map();
function svmCached(key,fn){if(svmCache.has(key))return svmCache.get(key);const v=fn();if(svmCache.size>60)svmCache.delete(svmCache.keys().next().value);svmCache.set(key,v);return v}
// Linear models report w, the margin 1/|w| and per-point t*y, slack xi and type.
function svmLinear(pts,C){const s=svmSolve(pts,svmLinK,C),w=[0,0];pts.forEach((q,k)=>{w[0]+=s.a[k]*q.t*q.x;w[1]+=s.a[k]*q.t*q.y});const nw=Math.hypot(w[0],w[1]),z=pts.map(q=>q.t*(w[0]*q.x+w[1]*q.y+s.b)),eps=1e-6*Math.max(1,C);
 return{...s,pts,w,nw,margin:1/nw,z,xi:z.map(v=>Math.max(0,1-v)),sv:pts.map((_,k)=>s.a[k]>eps),primal:.5*nw*nw+C*z.reduce((q,v)=>q+Math.max(0,1-v),0)}}
function svmHard(p,seed){return svmCached(['hard',p.sep,seed].join(),()=>svmLinear(svmSep(p,seed),SVM_HARD_C))}
function svmSoft(p,seed){return svmCached(['soft',p.logC,p.spread,seed].join(),()=>svmLinear(svmOver(p,seed),10**p.logC))}
// Best margin for a fixed normal direction (theta in degrees): the line sits in the middle of the gap between the two classes' projections.
function svmDirMargin(pts,theta){const c=Math.cos(theta*PI/180),s=Math.sin(theta*PI/180),pr=pts.map(q=>c*q.x+s*q.y),pos=Math.min(...pr.filter((_,k)=>pts[k].t>0)),neg=Math.max(...pr.filter((_,k)=>pts[k].t<0));return{c,s,margin:(pos-neg)/2,mid:(pos+neg)/2,near:pts.map((_,k)=>pts[k].t>0?Math.abs(pr[k]-pos)<1e-9:Math.abs(pr[k]-neg)<1e-9)}}
// Gaussian-kernel SVM on the ring data, with accuracy on 400 fresh validation points.
function svmKernel(p,seed){return svmCached(['rbf',p.logC,p.logell,seed].join(),()=>{const pts=svmRing(seed),l=10**p.logell,C=10**p.logC,s=svmSolve(pts,svmRbfK(l),C),eps=1e-6*Math.max(1,C),valid=svmRing(seed,5023,200),acc=d=>d.filter(q=>q.t*s.f(q)>0).length/d.length;return{...s,pts,l,sv:pts.map((_,k)=>s.a[k]>eps),train:acc(pts),valid:acc(valid)}})}
// Line segments of {y(x) = level} on a grid by marching squares (each cell split into two triangles, so no ambiguous cases).
function svmContour(f,level,nx,ny,X0=SVM_X,Y0=SVM_Y){const xs=Array.from({length:nx+1},(_,i)=>X0[0]+(X0[1]-X0[0])*i/nx),ys=Array.from({length:ny+1},(_,j)=>Y0[0]+(Y0[1]-Y0[0])*j/ny),v=xs.map(x=>ys.map(y=>f({x,y})-level)),segs=[];
 const tri=(P)=>{const cross=[];for(let e=0;e<3;e++){const A=P[e],B=P[(e+1)%3];if((A[2]<0)!==(B[2]<0)){const r=A[2]/(A[2]-B[2]);cross.push([A[0]+r*(B[0]-A[0]),A[1]+r*(B[1]-A[1])])}}if(cross.length===2)segs.push(cross)};
 for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){const a=[xs[i],ys[j],v[i][j]],b=[xs[i+1],ys[j],v[i+1][j]],c=[xs[i+1],ys[j+1],v[i+1][j+1]],d=[xs[i],ys[j+1],v[i][j+1]];tri([a,b,c]);tri([a,c,d])}
 return{segs,v,xs,ys}}
function svmPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const cls=q=>q.t>0?blue:orange,ring=(X,Y,q,col,r=7.5)=>'<circle cx="'+fmt(X(q.x),2)+'" cy="'+fmt(Y(q.y),2)+'" r="'+r+'" fill="none" stroke="'+col+'" stroke-width="1.8"/>';
 const pts2=(X,Y,pts)=>pts.map(q=>dot(fmt(X(q.x),2),fmt(Y(q.y),2),4.2,cls(q))).join('');
 // Line {c x + s y = d} drawn as a long segment; the clip path trims it to the plot.
 const line=(X,Y,c,s,d,col,w,dash)=>{const n=Math.hypot(c,s),x0=c*d/(n*n),y0=s*d/(n*n),ux=-s/n,uy=c/n;return polyline([[X(x0-40*ux),Y(y0-40*uy)],[X(x0+40*ux),Y(y0+40*uy)]],col,w,dash)};
 const classLegend=legendItem(T`$t=+1$`,blue,'point')+legendItem(T`$t=-1$`,orange,'point');
 let f,h,legend='',r;
 if(step===3){
  const s=svmSoft(p,state.seed),zs=s.z,lo=-2.5,hi=3,grid=Array.from({length:276},(_,i)=>lo+(hi-lo)*i/275);
  f=frame(lo,hi,0,4,T`z=t\,y(\mathbf x)`,T`E(z)`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=polyline(grid.map(z=>[X(z),Y((1-z)**2)]),teal,1.6,'6 4')+polyline([[X(lo),Y(1)],[X(0),Y(1)],[X(0),Y(0)],[X(hi),Y(0)]],ink,1.8)+polyline(grid.map(z=>[X(z),Y(Math.log1p(Math.exp(-z))/Math.LN2)]),red,2)+polyline(grid.map(z=>[X(z),Y(Math.max(0,1-z))]),blue,2.6);
  zs.forEach((z,k)=>{h+=dot(fmt(X(clamp(z,lo,hi)),2),fmt(Y(.12+.18*((k*.6180339887)%1)),2),3.4,cls(s.pts[k]),.85)});h+='</g>';
  legend=legendItem(T`合页误差 $[1-z]_+$`,blue)+legendItem(T`logistic 误差 $\ln(1+e^{-z})/\ln2$`,red)+legendItem('误分类 0/1',ink)+legendItem(T`平方误差 $(1-z)^2$`,teal,'dashed')+'<span>底部圆点：当前软间隔模型下各样本的 z</span>';
  const N=zs.length,zero=zs.filter(z=>z>=1-1e-6).length;
  r=readout(T`$z\ge1$、合页误差为 0 的样本`,T`${zero}\,/\,${N}`)+readout(T`平均合页误差 $\frac1N\sum\xi_n$`,fmt(s.xi.reduce((a,b)=>a+b,0)/N,3))+readout(T`误分类（$z<0$）`,T`${zs.filter(z=>z<0).length}\,/\,${N}`);
  return{f,h,legend,r};
 }
 if(step===4){
  const k=svmKernel(p,state.seed);f=frame(SVM_X[0],SVM_X[1],SVM_Y[0],SVM_Y[1],T`x_1`,T`x_2`,true);const {X,Y}=f,nx=40,ny=Math.max(8,Math.round(nx*(f.ymax-f.ymin)/(f.xmax-f.xmin)));
  const c0=svmContour(k.f,0,nx,ny,[f.xmin,f.xmax],[f.ymin,f.ymax]);h=f.h+'<g clip-path="url(#plot-clip)">';
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){const v=(c0.v[i][j]+c0.v[i+1][j]+c0.v[i][j+1]+c0.v[i+1][j+1])/4,x0=X(c0.xs[i]),x1=X(c0.xs[i+1]),y0=Y(c0.ys[j+1]),y1=Y(c0.ys[j]);h+='<rect x="'+fmt(x0,2)+'" y="'+fmt(y0,2)+'" width="'+fmt(x1-x0+.4,2)+'" height="'+fmt(y1-y0+.4,2)+'" fill="'+(v>0?blue:orange)+'" fill-opacity=".08"/>'}
  const segs=(c,col,w,dash)=>c.segs.map(sg=>polyline(sg.map(q=>[X(q[0]),Y(q[1])]),col,w,dash)).join('');
  h+=segs(svmContour(k.f,1,nx,ny,[f.xmin,f.xmax],[f.ymin,f.ymax]),muted,1.4,'5 4')+segs(svmContour(k.f,-1,nx,ny,[f.xmin,f.xmax],[f.ymin,f.ymax]),muted,1.4,'5 4')+segs(c0,ink,2.2,'');
  h+=pts2(X,Y,k.pts)+k.pts.map((q,i)=>k.sv[i]?ring(X,Y,q,ink):'').join('')+'</g>';
  legend=classLegend+legendItem(T`分界线 $y(\mathbf x)=0$`,ink)+legendItem(T`$y(\mathbf x)=\pm1$`,muted,'dashed')+legendItem('支持向量（圆圈）',ink,'dashed')+'<span>浅色底：模型判为哪一类</span>';
  const nsv=k.sv.filter(Boolean).length;
  r=readout(T`长度尺度 $\ell$ / $C$`,T`${fmt(k.l,2)}\ /\ ${fmt(k.C,2)}`)+readout('支持向量',T`${nsv}\,/\,${k.pts.length}`)+readout('训练 / 验证准确率',T`${fmt(100*k.train,1)}\%\ /\ ${fmt(100*k.valid,1)}\%`);
  return{f,h,legend,r};
 }
 if(step===0){
  const pts=svmSep(p,state.seed),d=svmDirMargin(pts,p.theta),best=svmHard(p,state.seed);
  f=frame(SVM_X[0],SVM_X[1],SVM_Y[0],SVM_Y[1],T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  if(d.margin>0){const band=[-1,1].map(e=>[d.mid+e*d.margin]),cx=d.c,sx=d.s,P=(v,u)=>[X(cx*v-sx*u),Y(sx*v+cx*u)];h+='<polygon points="'+[P(band[0],-40),P(band[0],40),P(band[1],40),P(band[1],-40)].map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+purple+'" fill-opacity=".09"/>'}
  h+=line(X,Y,d.c,d.s,d.mid-d.margin,purple,1.3,'5 4')+line(X,Y,d.c,d.s,d.mid+d.margin,purple,1.3,'5 4')+line(X,Y,d.c,d.s,d.mid,purple,2.4,'');
  h+=pts2(X,Y,pts)+pts.map((q,i)=>d.near[i]?ring(X,Y,q,purple):'').join('')+'</g>';
  legend=classLegend+legendItem('当前方向下的分界线',purple)+legendItem('离分界线最近的点（圆圈）',purple,'dashed');
  const ang=Math.atan2(best.w[1],best.w[0])*180/PI;
  r=readout(T`法向量方向 $\theta=${fmt(p.theta,0)}^\circ$ 的间隔`,d.margin>0?fmt(d.margin,3):T`\text{分不开}`)+readout('间隔最大的方向',T`\theta=${fmt((ang+360)%180,1)}^\circ`)+readout('最大间隔',fmt(best.margin,3));
  return{f,h,legend,r};
 }
 const s=step===1?svmHard(p,state.seed):svmSoft(p,state.seed);
 f=frame(SVM_X[0],SVM_X[1],SVM_Y[0],SVM_Y[1],T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 {const n=s.nw,c=s.w[0],sn=s.w[1],P=(v,u)=>[X((c*v-sn*u)/n),Y((sn*v+c*u)/n)],lv=e=>(e-s.b)/n;h+='<polygon points="'+[P(lv(-1),-40),P(lv(-1),40),P(lv(1),40),P(lv(1),-40)].map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+muted+'" fill-opacity=".12"/>'}
 h+=line(X,Y,s.w[0],s.w[1],-1-s.b,muted,1.4,'5 4')+line(X,Y,s.w[0],s.w[1],1-s.b,muted,1.4,'5 4')+line(X,Y,s.w[0],s.w[1],-s.b,ink,2.4,'');
 h+=pts2(X,Y,s.pts);
 s.pts.forEach((q,i)=>{if(step===2&&s.z[i]<0)h+=ring(X,Y,q,red,10.5);if(s.sv[i])h+=ring(X,Y,q,ink)});
 // Label each support vector with its a_n; try four corners so that labels of nearby points do not collide.
 if(step===1){const boxes=[];s.pts.forEach((q,i)=>{if(!s.sv[i])return;const txt='a='+fmt(s.a[i],2),w=txt.length*6.6,px=X(q.x),py=Y(q.y);
  const c=[[10,-9,0],[10,17,0],[-10,-9,1],[-10,17,1]].map(([dx,dy,end])=>({x:px+dx,y:py+dy,end,l:end?px+dx-w:px+dx,t:py+dy-11})).find(o=>boxes.every(b=>o.l+w<b.l||b.l+w<o.l||o.t+13<b.t||b.t+13<o.t))||{x:px+10,y:py-9,end:0,l:px+10,t:py-20};
  boxes.push(c);h+='<text class="tick-label" x="'+fmt(c.x,2)+'" y="'+fmt(c.y,2)+'"'+(c.end?' text-anchor="end"':'')+' fill="'+ink+'">'+txt+'</text>'})}
 h+='</g>';
 legend=classLegend+legendItem(T`分界线 $y(\mathbf x)=0$`,ink)+legendItem(T`间隔边界 $y(\mathbf x)=\pm1$`,muted,'dashed')+legendItem('支持向量（圆圈）',ink,'dashed');
 const nsv=s.sv.filter(Boolean).length,N=s.pts.length;
 if(step===1){
  const sa=Array.from(s.a).reduce((a,b)=>a+b,0);
  if(Math.min(...s.z)<1-1e-6)legend+='<span>当前数据已不能完全分开</span>';
  r=readout(T`$\|\mathbf w\|$ / 间隔 $1/\|\mathbf w\|$`,T`${fmt(s.nw,3)}\ /\ ${fmt(s.margin,3)}`)+readout(T`支持向量 / $\sum a_n$`,T`${nsv}\ /\ ${fmt(sa,3)}`)+readout(T`$\|\mathbf w\|^2$`,fmt(s.nw*s.nw,3));
 }else{
  legend+=legendItem('被分错的点（红圈）',red,'dashed');
  const mis=s.z.filter(v=>v<0).length,inside=s.z.filter(v=>v>=0&&v<1-1e-6).length;
  r=readout(T`$C$ / 间隔 $1/\|\mathbf w\|$`,T`${fmt(s.C,2)}\ /\ ${fmt(s.margin,3)}`)+readout('支持向量',T`${nsv}\,/\,${N}`)+readout(T`间隔内 / 分错 / $\sum\xi_n$`,T`${inside}\ /\ ${mis}\ /\ ${fmt(s.xi.reduce((a,b)=>a+b,0),2)}`);
 }
 return{f,h,legend,r};
}
defaults.svm={theta:60,logC:0,logell:-.3,sep:3.5,spread:.8};
topics.svm={name:'支持向量机',source:'PDF 第 411–434、441–443 页',steps:['间隔：离分界线最近的点','最大间隔与支持向量','软间隔：允许少数越界','合页误差','核函数：弯曲的分界线']};
state.params.svm=structuredClone(defaults.svm);
controlSpecs.svm=[['theta','分界线法向量的方向 $\\theta$',0,179,1,0,'deg'],['logC','惩罚系数 $C$',-2,2,.1,2,'pow10'],['logell','高斯核的长度尺度 $\\ell$',-1,.5,.05,2,'pow10'],['sep','可分数据两类中心的距离',2.2,5,.1,1,''],['spread','软间隔数据的类内标准差',.4,1.4,.05,2,'']];
presetBank.svm=[['间隔最大的方向',{theta:22}],['C 很大',{logC:2}],['长度尺度很短',{logell:-1}]];
lessons.svm=[
 {title:'间隔：分界线离最近的点有多远',p:[T`两类样本（蓝、橙）可以用一条直线分开，但能分开的直线有无数条。支持向量机挑选的标准是间隔：分界线到所有样本中最近那个点的距离。间隔越大，分界线两侧留的余地越大，新样本稍有偏差也不容易分错。`,T`图中紫线是给定法向量方向 $\theta$ 后、放在两类正中间的分界线，紫色带的半宽就是这个方向能得到的间隔，圆圈标出离它最近的点。转动 $\theta$，间隔随之变化，其中有一个方向使间隔最大。`],example:{title:'例子：不同方向的间隔',p:[T`默认数据中，$\theta=60^\circ$ 时间隔为 $0.605$，$\theta=0^\circ$ 时为 $0.756$，$\theta=90^\circ$ 时只有 $0.170$。`,T`间隔最大的方向约在 $\theta=22^\circ$，最大间隔为 $0.912$。决定它的只有离分界线最近的几个点，其余点移动一些也没有影响。`]},eq:[T`d_n=\frac{t_n\,y(\mathbf x_n)}{\|\mathbf w\|}=\frac{t_n(\mathbf w^{\mathrm T}\mathbf x_n+b)}{\|\mathbf w\|}`,T`\arg\max_{\mathbf w,b}\Bigl\{\frac1{\|\mathbf w\|}\min_n\bigl[t_n(\mathbf w^{\mathrm T}\mathbf x_n+b)\bigr]\Bigr\}`],terms:[T`PRML 7.2、7.3 式（笔记第 419 页 7-003，第 422–423 页 7-006）。$d_n$ 是第 $n$ 个点到分界线的距离，$t_n=\pm1$ 是类别标签；分对时 $t_ny(\mathbf x_n)>0$。先取最近的点（min），再让这个最小距离最大（max）。本页只用特征本身，$\boldsymbol\phi(\mathbf x)=\mathbf x$；数据是合成的。`],try:T`慢慢转动方向 $\theta$，观察紫色带何时最宽；点“间隔最大的方向”预设对照。`,deeper:T`笔记第 420 页给出一个来源：用高斯核做 Parzen 密度估计再分类，核宽度趋于 $0$ 时，分界线只由离它最近的点决定，这就是支持向量的雏形（7-005）。`},
 {title:'最大间隔：只靠几个支持向量',p:[T`把 $\mathbf w$、$b$ 同时放大 $k$ 倍，分界线不变，所以可以规定最近的点满足 $t_n(\mathbf w^{\mathrm T}\mathbf x_n+b)=1$。这样间隔等于 $1/\|\mathbf w\|$，最大化间隔就变成：在所有点都满足 $t_ny(\mathbf x_n)\ge1$ 的条件下，让 $\frac12\|\mathbf w\|^2$ 最小。这是一个凸二次规划，局部最优就是全局最优。`,T`用拉格朗日乘子 $a_n\ge0$ 转成对偶问题后，解有一个特点：只有正好落在间隔边界上的点 $a_n>0$，其余点 $a_n=0$，对分界线毫无贡献。这些 $a_n>0$ 的点叫支持向量。去掉任何一个非支持向量重新求解，结果完全不变。`],example:{title:'例子：三个支持向量',p:[T`默认数据 $28$ 个点中只有 $3$ 个支持向量，$a_n=0.260,\ 0.342$（蓝）和 $0.602$（橙），满足 $\sum a_nt_n=0.260+0.342-0.602=0$。`,T`$\|\mathbf w\|=1.097$，间隔 $1/\|\mathbf w\|=0.912$，与第 1 步转方向找到的最大间隔相同。还有 $\sum a_n=\|\mathbf w\|^2=1.203$（本页由对偶问题推出）。`]},eq:[T`\min_{\mathbf w,b}\ \tfrac12\|\mathbf w\|^2\quad\text{s.t.}\quad t_n(\mathbf w^{\mathrm T}\mathbf x_n+b)\ge1`,T`\tilde L(\mathbf a)=\sum_na_n`,T`\qquad-\tfrac12\sum_n\sum_ma_na_mt_nt_m\,k(\mathbf x_n,\mathbf x_m)`,T`a_n\ge0,\qquad\sum_na_nt_n=0`,T`a_n\{t_ny(\mathbf x_n)-1\}=0`],terms:[T`PRML 7.6、7.10–7.12、7.16 式（笔记第 424–428 页，7-007 至 7-010）。第二、三行是对偶问题，要求最大；最后一行是 KKT 条件：约束取等号（点在边界上）时 $a_n$ 才能非零。实线是分界线 $y(\mathbf x)=0$，虚线是间隔边界 $y(\mathbf x)=\pm1$，圆圈是支持向量，旁边标出 $a_n$。本页用 SMO 方法求解对偶问题，$C$ 取 $10^5$ 近似硬间隔，这是实现细节。`],try:T`在更多参数中减小“两类中心的距离”，看间隔变窄、各 $a_n$ 变大；再增大它，看支持向量是否变成 $2$ 个。`,deeper:T`$b$ 可以用任意一个支持向量算出，PRML 7.18 式对所有支持向量取平均，数值上更稳定（笔记第 428–429 页，7-011）。对偶问题的变量有 $N$ 个，原问题只有 $M$ 个，好处是可以换成核函数（7-009）。`},
 {title:'软间隔：允许少数点越界',p:[T`两类有重叠时找不到能完全分开的直线；即使能分开，为了几个离群点把间隔压得很窄也不划算。软间隔给每个点一个松弛变量 $\xi_n\ge0$：在间隔外 $\xi_n=0$，进入间隔但分对 $0<\xi_n\le1$，分错 $\xi_n>1$。目标改为 $\frac12\|\mathbf w\|^2+C\sum_n\xi_n$。`,T`$C$ 是惩罚系数，作用像正则化系数的倒数。$C$ 小：容忍越界，间隔宽，支持向量多；$C$ 大：尽量不越界，间隔窄，容易被个别点牵着走。$C\to\infty$ 就回到硬间隔。`],example:{title:T`例子：$C$ 从 $0.1$ 到 $100$`,p:[T`$50$ 个点，$C=1$ 时间隔 $0.479$，$12$ 个支持向量：$9$ 个 $a_n=C$（$7$ 个在间隔内、$2$ 个分错），$3$ 个正好在边界上，$\sum\xi_n=6.04$。`,T`$C=0.1$ 时间隔 $0.989$、支持向量 $22$ 个；$C=10$ 时 $0.233$、$7$ 个；$C=100$ 时 $0.151$、$6$ 个。$\sum\xi_n$ 是分错个数的上界。`]},eq:[T`\min\ \tfrac12\|\mathbf w\|^2+C\sum_{n=1}^N\xi_n`,T`\text{s.t.}\quad t_ny(\mathbf x_n)\ge1-\xi_n,\qquad\xi_n\ge0`,T`0\le a_n\le C,\qquad\sum_na_nt_n=0`],terms:[T`PRML 7.20、7.21、7.33 式（笔记第 430–434 页，7-013 至 7-017）。对偶问题与硬间隔只差一个上限 $a_n\le C$。$a_n=0$：在间隔外，不是支持向量；$0<a_n<C$：正好在边界上；$a_n=C$：在间隔内或分错（7-017）。红圈是分错的点，黑圈是支持向量。`],try:T`把 $C$ 从 $0.01$ 拖到 $100$，数支持向量和红圈；再在更多参数中增大类内标准差，看重叠加重后的变化。`,deeper:T`笔记指出松弛变量法对离群点敏感（第 431 页）。$\nu$-SVM 用参数 $\nu\in(0,1]$ 代替 $C$：$\nu$ 是间隔错误比例的上界、支持向量比例的下界，更容易设定（PRML 7.38–7.41，笔记第 434 页，7-018）。`},
 {title:'合页误差：远处的点不再起作用',p:[T`把软间隔的目标换个写法：$\xi_n=[1-t_ny(\mathbf x_n)]_+$（取正部），于是目标等于 $\sum_nE_{\mathrm{SV}}(t_ny_n)+\lambda\|\mathbf w\|^2$。横轴 $z=t\,y(\mathbf x)$ 越大表示分得越对、越有把握。$E_{\mathrm{SV}}(z)=[1-z]_+$ 叫合页误差，形状像一扇合页。`,T`$z\ge1$ 的点误差为 $0$，梯度也为 $0$，对模型毫无影响，所以解是稀疏的。logistic 回归的误差 $\ln(1+e^{-z})$ 处处大于 $0$，所有点都有贡献。平方误差在 $z>1$ 反而增大，会惩罚分得“太对”的点，不适合分类。`],example:{title:'例子：几个 z 值的误差',p:[T`$z=-1$（分错）：合页误差 $2$，缩放后的 logistic 误差 $1.895$；$z=0$：两者都是 $1$；$z=1$：合页 $0$，logistic $0.452$；$z=2$：合页 $0$，logistic $0.183$。`,T`$C=1$ 的模型下，$50$ 个点中有 $41$ 个 $z\ge1$，合页误差为 $0$；平均合页误差 $0.121$。`]},eq:[T`E_{\mathrm{SV}}(z)=[1-z]_+=\max(0,\,1-z)`,T`\sum_{n=1}^NE_{\mathrm{SV}}\bigl(t_ny(\mathbf x_n)\bigr)+\lambda\|\mathbf w\|^2`,T`\lambda=\frac1{2C}`,T`E_{\mathrm{LR}}(z)=\ln\bigl(1+e^{-z}\bigr)/\ln2`],terms:[T`PRML 7.1.2 节与图 7.5（笔记第 441–443 页，7-021）。logistic 误差除以 $\ln2$，使它过点 $(0,1)$，便于比较。黑色折线是误分类个数（0/1 误差），合页误差和 logistic 误差都可以看作它的连续上界。底部圆点是当前软间隔模型下每个样本的 $z$。`],try:T`回到第 3 步把 $C$ 调到 $100$，再回来看底部圆点：$z<1$ 的点变少了吗？`,deeper:T`$C$ 越小，$\lambda=1/(2C)$ 越大，正则化越强。PRML 7.19 式的 $E_\infty$（分错误差无穷大）对应硬间隔（笔记第 429–430 页，7-012）。`},
 {title:'核函数：弯曲的分界线',p:[T`对偶问题和预测都只用到内积，把 $\mathbf x_n^{\mathrm T}\mathbf x_m$ 换成核函数 $k(\mathbf x_n,\mathbf x_m)$，就相当于在高维特征空间里找最大间隔，回到原平面上分界线就是弯的。这里用高斯核：一类在中间，另一类围成一圈，直线无法分开。`,T`预测 $y(\mathbf x)=\sum_na_nt_nk(\mathbf x,\mathbf x_n)+b$ 只对支持向量求和。长度尺度 $\ell$ 太短时每个点各管一小块，分界线绕着训练点打转，训练全对但新样本分错多；适中时分界线接近一个圆。`],example:{title:T`例子：$\ell=0.5$ 与 $\ell=0.1$`,p:[T`$C=1$、$\ell=0.5$：$60$ 个训练点中 $31$ 个支持向量，训练准确率 $93.3\%$，在 $400$ 个新样本上 $94.5\%$。`,T`$\ell=0.1$：$59$ 个都是支持向量，训练准确率 $100\%$，新样本只有 $86.5\%$，这是过拟合。`]},eq:[T`y(\mathbf x)=\sum_{n\in\mathcal S}a_nt_n\,k(\mathbf x,\mathbf x_n)+b`,T`k(\mathbf x,\mathbf x')=\exp\Bigl(-\frac{\|\mathbf x-\mathbf x'\|^2}{2\ell^2}\Bigr)`],terms:[T`PRML 7.13 式（笔记第 428 页，7-011）；高斯核同核方法模块。$\mathcal S$ 是支持向量的集合。实线是 $y(\mathbf x)=0$，虚线是 $y(\mathbf x)=\pm1$，浅色底表示模型的判别结果，圆圈是支持向量。验证样本与训练样本来自同一合成分布。`],try:T`把长度尺度 $\ell$ 从 $0.5$ 调到 $0.1$，看分界线和支持向量个数；再把 $C$ 调到 $100$，比较准确率。`,deeper:T`多于两类时，可以每类训练一个“这一类对其余”的分类器，或每两类训练一个，再投票（笔记第 443 页，7-022）。SVM 的输出不是概率；需要概率时，可以在输出后接一个 logistic 函数再拟合（PRML 7.43）。`}
];
quizBank.svm=[
 question(T`支持向量机的“间隔”指什么？`,[[T`两类样本中心之间的距离`,T`中心距离与分界线无关。`],[T`分界线到所有样本中最近那个点的距离`,T`先取最近的点，再让这个距离最大（7.3 式）。`],[T`所有样本到分界线的平均距离`,T`平均距离会被远处的点主导，不是间隔。`],[T`分错的样本个数`,T`那是误差，不是间隔。`]],1,T`看 7.3 式中的 $\min_n$。`,T`转动方向 $\theta$，圆圈标出的最近点决定了紫色带的宽度。`,{theta:60}),
 question(T`去掉一个不是支持向量的样本，重新训练硬间隔 SVM，结果会怎样？`,[[T`间隔变大`,T`只有支持向量才影响解。`],[T`支持向量增加`,T`其他点的约束本来就没起作用。`],[T`分界线完全不变`,T`该点的 $a_n=0$，对 $\mathbf w=\sum a_nt_n\mathbf x_n$ 没有贡献（7.16 式）。`],[T`间隔变小`,T`去掉点不会让约束更紧。`]],2,T`非支持向量的 $a_n$ 是多少？`,T`默认数据中去掉一个非支持向量后，间隔仍为 $0.912$。`,{}),
 question(T`软间隔 SVM 中把 $C$ 调大，通常会怎样？`,[[T`间隔变宽，支持向量变多`,T`这是 $C$ 变小的情况。`],[T`对偶问题不再有约束`,T`仍有 $0\le a_n\le C$ 和 $\sum a_nt_n=0$。`],[T`所有点都变成支持向量`,T`$C$ 小时支持向量才多。`],[T`越界的惩罚变重，间隔变窄，支持向量变少`,T`默认数据 $C=1$ 时间隔 $0.479$、$12$ 个支持向量，$C=100$ 时 $0.151$、$6$ 个。`]],3,T`$C$ 乘在 $\sum\xi_n$ 前面。`,T`把 $C$ 从 $1$ 调到 $100$，看间隔和支持向量个数。`,{logC:0}),
 question(T`合页误差 $[1-z]_+$ 为什么会得到稀疏解？`,[[T`$z\ge1$ 的样本误差和梯度都为 $0$，对解没有贡献`,T`这些样本可以丢掉，解只依赖少数点（笔记第 443 页）。`],[T`它比 logistic 误差小`,T`$z<0$ 时它比缩放后的 logistic 误差大。`],[T`它是平方误差`,T`平方误差在 $z>1$ 时会增大。`],[T`它只对分错的样本为 $0$`,T`正好相反，分错的样本误差最大。`]],0,T`看 $z>1$ 一侧的曲线。`,T`底部圆点中，$z\ge1$ 的点都落在合页误差为 $0$ 的平段上。`,{}),
 question(T`高斯核 SVM 的长度尺度 $\ell$ 太短时会出现什么？`,[[T`分界线变成直线`,T`$\ell$ 很长时才接近线性。`],[T`几乎所有点都成为支持向量，训练全对但新样本准确率下降`,T`默认数据 $\ell=0.1$：$59/60$ 个支持向量，训练 $100\%$，验证 $86.5\%$。`],[T`训练准确率下降到 50%`,T`训练准确率反而最高。`],[T`支持向量数变为 0`,T`至少要有支持向量才能确定分界线。`]],1,T`$\ell$ 短意味着每个点只影响很小的邻域。`,T`把 $\ell$ 调到 $0.1$，看分界线绕着各点打转。`,{logell:-.3})
];
quizBank.svm.forEach((q,i)=>q.id='svm-'+i);
derivations.svm=[['把间隔写成约束',T`t_n(\mathbf w^{\mathrm T}\mathbf x_n+b)\ge1\ \Rightarrow\ \max\frac1{\|\mathbf w\|}\iff\min\tfrac12\|\mathbf w\|^2`,T`$\mathbf w$、$b$ 同乘 $k$ 不改变分界线，所以令最近点的函数间隔为 $1$；最大化 $1/\|\mathbf w\|$ 等价于最小化 $\frac12\|\mathbf w\|^2$（笔记第 423–425 页）。`],['对偶问题',T`\frac{\partial L}{\partial\mathbf w}=0\Rightarrow\mathbf w=\sum_na_nt_n\mathbf x_n,\qquad\frac{\partial L}{\partial b}=0\Rightarrow\sum_na_nt_n=0`,T`代回拉格朗日函数 $L=\frac12\|\mathbf w\|^2-\sum_na_n\{t_ny(\mathbf x_n)-1\}$，消去 $\mathbf w$、$b$，得到只含 $\mathbf a$ 的 7.10 式（笔记第 426–427 页）。`],['支持向量与稀疏',T`a_n\{t_ny(\mathbf x_n)-1\}=0`,T`KKT 互补条件：$t_ny(\mathbf x_n)>1$ 的点必有 $a_n=0$（笔记第 428 页，7-010）。`],['间隔与 a 的关系（本页推导）',T`\|\mathbf w\|^2=\sum_n\sum_ma_na_mt_nt_m\mathbf x_n^{\mathrm T}\mathbf x_m=\sum_na_nt_n(y(\mathbf x_n)-b)=\sum_na_n`,T`硬间隔时，$a_n>0$ 的点都满足 $t_ny(\mathbf x_n)=1$，即 $y(\mathbf x_n)=t_n$；再用 $\sum a_nt_n=0$ 消去 $b$。所以间隔 $=1/\sqrt{\sum a_n}$。`],['软间隔的上限',T`\frac{\partial L}{\partial\xi_n}=C-a_n-\mu_n=0,\ \ \mu_n\ge0\ \Rightarrow\ 0\le a_n\le C`,T`$\mu_n$ 是 $\xi_n\ge0$ 的乘子。再结合 $\mu_n\xi_n=0$ 可分三种情况讨论（笔记第 432–434 页，7-016、7-017）。`]];
assemblyConnections.svm=[
 {title:'按两项测量判断零件合格',body:[T`例如用直径偏差和圆度两项测量把零件分成合格与不合格。最大间隔的分界线离两类都尽量远，测量稍有误差时也不容易判错。`,T`真实质检中两类数量往往很不平衡，不合格品很少，需要对两类用不同的 $C$。这是本页的教学推演，未用真实数据验证。`],more:[['只需记住支持向量',T`判定新零件时只用到支持向量，存储和计算都很少。`],['边界上的样本最有价值',T`支持向量正是最难判的零件，值得人工复查或补充测量。`]]},
 {title:'抓取成功与失败的分界',body:[T`把抓取位置偏差、夹爪开度等作为特征，记录成功与失败的样本，用 SVM 找出成功区域的边界。`,T`成功区域通常不是半平面，需要核函数。特征如何选、边界是否平滑，都要按具体任务验证；这是工程联想。`],more:[['间隔就是安全余量',T`离分界线越远越有把握，可以只在 $y(\mathbf x)$ 足够大时才执行抓取。`],['软间隔应对标注噪声',T`失败可能有偶然原因，软间隔不会为个别样本扭曲边界。`]]},
 {title:'选 C 和长度尺度',body:[T`$C$ 和 $\ell$ 都要用验证数据来选：第 5 步中 $\ell=0.1$ 训练全对、验证最差。常见做法是在对数网格上搜索。`,T`本页的验证集与训练集来自同一分布；实际工况变化时，验证数据也要覆盖新工况。`],more:[['先把特征标准化',T`高斯核依赖距离，单位不同的特征要先缩放，否则单位大的特征说了算（参见 PCA 模块“单位会改变结果”）。`],['支持向量比例是个信号',T`几乎所有点都是支持向量时，往往说明 $\ell$ 太短或数据重叠严重。`]]},
 {title:'输出不是概率',body:[T`SVM 给出的是 $y(\mathbf x)$ 的符号和大小，不是“合格的概率”。需要概率做决策（比如按代价设阈值）时，要另外校准。`,T`PRML 7.43 在输出后接一个 logistic 函数再拟合；本页没有实现这一步。`],more:[['与 logistic 回归对比',T`二分类模块的 logistic 回归直接输出后验概率，但所有样本都参与训练（第 4 步）。`],['阈值可以平移',T`改变判定阈值 $y(\mathbf x)>c$ 可以在漏检和误检之间权衡。`]]},
 {title:'多于两类时',body:[T`零件有多种类型时，可以每类训练一个“这一类对其余”的 SVM，或每两类训练一个再投票（笔记第 443 页）。`,T`前者可能出现一个样本同时被几类认领，需要比较各分类器的输出大小来决定。`],more:[['计算量',T`一对一需要 $K(K-1)/2$ 个分类器，但每个只用两类数据，训练反而可能更快。`],['类别是否真的可分',T`若两类零件的测量分布高度重叠，任何分类器都无能为力，应考虑增加测量项目。`]]}
];
// ---- Graphical models (PRML 8.1-8.4): factorisation, explaining away, three junction types, MRF image denoising, messages on a chain.
// Fuel system of PRML 8.2.1 (figure 8.21): battery B, fuel F, gauge G; p(G = 1 | B, F) for (B, F) = (1, 1), (1, 0), (0, 1), (0, 0).
const PGM_G1=[[.1,.2],[.2,.8]];
// Joint p(B, F, G) = p(B) p(F) p(G | B, F) (PRML 8.5); index [b][f][g].
function pgmJoint(p){const pb=[1-p.pB,p.pB],pf=[1-p.pF,p.pF];return[0,1].map(b=>[0,1].map(f=>{const g1=PGM_G1[b][f];return[pb[b]*pf[f]*(1-g1),pb[b]*pf[f]*g1]}))}
// p(F = 0 | evidence) by summing the joint; evidence values are 0/1 or null for unobserved.
function pgmFuel(p,ev={}){const J=pgmJoint(p);let num=0,den=0;for(const b of[0,1])for(const f of[0,1])for(const g of[0,1]){if(ev.b!=null&&b!==ev.b)continue;if(ev.g!=null&&g!==ev.g)continue;den+=J[b][f][g];if(f===0)num+=J[b][f][g]}return num/den}
// Three-node junctions with fixed tables: tail-to-tail a<-c->b, head-to-tail a->c->b, head-to-head a->c<-b.
// Returns |p(a=1 | b=1, obs) - p(a=1 | b=0, obs)| (zero means a and b are independent given what is observed).
const PGM_TAB={pc:.5,pa:.4,pb:.5,ac:[.2,.8],bc:[.3,.9],ca:[.15,.85],cab:[[.05,.7],[.7,.95]]};
function pgmJunction(kind,obsC){const T=PGM_TAB,P=(a,b,c)=>{const be=(q,v)=>v?q:1-q;if(kind==='tt')return be(T.pc,c)*be(T.ac[c],a)*be(T.bc[c],b);if(kind==='ht')return be(T.pa,a)*be(T.ca[a],c)*be(T.bc[c],b);return be(T.pa,a)*be(T.pb,b)*be(T.cab[a][b],c)};
 const cond=(b,c)=>{let n=0,d=0;for(const a of[0,1])for(const cc of[0,1]){if(c!=null&&cc!==c)continue;const v=P(a,b,cc);d+=v;if(a)n+=v}return n/d};
 if(!obsC)return Math.abs(cond(1,null)-cond(0,null));return Math.max(Math.abs(cond(1,1)-cond(0,1)),Math.abs(cond(1,0)-cond(0,0)))}
// Binary test image (+1 = part, -1 = background): a ring with a bar, on a W x H grid.
const PGM_W=48,PGM_H=32;
const PGM_IMG=(()=>{const a=[];for(let j=0;j<PGM_H;j++)for(let i=0;i<PGM_W;i++){const dx=i-17,dy=j-16,r2=dx*dx+dy*dy,ring=r2<=121&&r2>=25,bar=i>=26&&i<=42&&j>=13&&j<=19;a.push(ring||bar?1:-1)}return a})();
function pgmNoisy(noise,seed){const r=rng(seed+8081);return PGM_IMG.map(v=>r()<noise?-v:v)}
// ICM on E(x, y) = h sum x_i - beta sum_{i~j} x_i x_j - eta sum x_i y_i (PRML 8.42, h = 0): sweep in raster order, set each x_i to the lower-energy value, until no change.
function pgmICM(y,beta,eta,maxSweeps=20){const x=y.slice(),W=PGM_W,H=PGM_H;let sweeps=0,changed=1;
 while(changed&&sweeps<maxSweeps){changed=0;sweeps++;for(let j=0;j<H;j++)for(let i=0;i<W;i++){const k=j*W+i;let s=0;if(i>0)s+=x[k-1];if(i<W-1)s+=x[k+1];if(j>0)s+=x[k-W];if(j<H-1)s+=x[k+W];const q=beta*s+eta*y[k],v=q>0?1:q<0?-1:x[k];if(v!==x[k]){x[k]=v;changed++}}}
 return{x,sweeps}}
function pgmEnergy(x,y,beta,eta){let e=0;for(let j=0;j<PGM_H;j++)for(let i=0;i<PGM_W;i++){const k=j*PGM_W+i;if(i<PGM_W-1)e-=beta*x[k]*x[k+1];if(j<PGM_H-1)e-=beta*x[k]*x[k+PGM_W];e-=eta*x[k]*y[k]}return e}
const pgmErr=x=>x.reduce((s,v,k)=>s+(v!==PGM_IMG[k]),0)/x.length;
const pgmCache=new Map();
function pgmDenoise(p,seed){const key=[p.beta,p.eta,p.noise,seed].join();if(pgmCache.has(key))return pgmCache.get(key);const y=pgmNoisy(p.noise,seed),r=pgmICM(y,p.beta,p.eta),out={y,x:r.x,sweeps:r.sweeps,errY:pgmErr(y),errX:pgmErr(r.x),eY:pgmEnergy(y,y,p.beta,p.eta),eX:pgmEnergy(r.x,y,p.beta,p.eta)};if(pgmCache.size>40)pgmCache.delete(pgmCache.keys().next().value);pgmCache.set(key,out);return out}
// Chain of N nodes with K states, psi(a, b) = 1 if a = b else e^{-J} (PRML 8.49); x_1 and x_N are observed (clamped).
const PGM_N=8,PGM_K=3,PGM_EV=[0,2];
function pgmChain(J){const off=gmmExpNeg(-J),psi=(a,b)=>a===b?1:off,N=PGM_N,K=PGM_K,ind=(n,k)=>n===0?(k===PGM_EV[0]?1:0):n===N-1?(k===PGM_EV[1]?1:0):1;
 const al=[Array.from({length:K},(_,k)=>ind(0,k))],be=[];for(let n=1;n<N;n++)al.push(Array.from({length:K},(_,k)=>{let s=0;for(let j=0;j<K;j++)s+=psi(j,k)*al[n-1][j];return s*ind(n,k)}));
 be[N-1]=Array.from({length:K},()=>1);for(let n=N-2;n>=0;n--)be[n]=Array.from({length:K},(_,k)=>{let s=0;for(let j=0;j<K;j++)s+=psi(k,j)*ind(n+1,j)*be[n+1][j];return s});
 // alpha here already includes the evidence indicator of node n, so the marginal is alpha * beta normalised (PRML 8.54).
 const marg=al.map((a,n)=>{const v=a.map((x,k)=>x*be[n][k]),z=v.reduce((s,q)=>s+q,0);return v.map(q=>q/z)}),Z=al[N-1].reduce((s,v,k)=>s+v*be[N-1][k],0);
 return{al,be,marg,Z,psi,ind}}
// Brute-force marginals over all K^N configurations, for checking.
function pgmChainBrute(J){const c=pgmChain(J),N=PGM_N,K=PGM_K,m=Array.from({length:N},()=>new Array(K).fill(0));let Z=0;for(let code=0;code<K**N;code++){const x=[];let t=code;for(let n=0;n<N;n++){x.push(t%K);t=Math.floor(t/K)}let w=1;for(let n=0;n<N;n++)w*=c.ind(n,x[n]);for(let n=1;n<N;n++)w*=c.psi(x[n-1],x[n]);if(!w)continue;Z+=w;x.forEach((v,n)=>m[n][v]+=w)}return{marg:m.map(r=>r.map(v=>v/Z)),Z}}
function pgmPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),teal=color('teal'),purple=color('purple'),ink=color('ink'),muted=color('muted'),panel=color('panel'),line=color('line');
 const f=frame(0,1,0,1,'',''),W=f.W,H=f.H,small=W<520,txt=(x,y,s,anchor='middle',col=ink,size=12,italic=false)=>'<text x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;fill:'+col+(italic?';font-style:italic':'')+'">'+s+'</text>';
 const node=(x,y,r,label,obs)=>'<circle cx="'+fmt(x,1)+'" cy="'+fmt(y,1)+'" r="'+r+'" fill="'+(obs?muted:panel)+'" fill-opacity="'+(obs?.45:1)+'" stroke="'+ink+'" stroke-width="1.6"/>'+txt(x,y+5,label,'middle',ink,Math.round(r*.75),true);
 const arrow=(x1,y1,x2,y2,r)=>{const d=Math.hypot(x2-x1,y2-y1),ux=(x2-x1)/d,uy=(y2-y1)/d,ax=x1+ux*r,ay=y1+uy*r,bx=x2-ux*(r+2),by=y2-uy*(r+2),hx=bx-ux*9,hy=by-uy*9;return'<line x1="'+fmt(ax,1)+'" y1="'+fmt(ay,1)+'" x2="'+fmt(hx,1)+'" y2="'+fmt(hy,1)+'" stroke="'+ink+'" stroke-width="1.5"/><polygon points="'+[[bx,by],[hx-uy*4.5,hy+ux*4.5],[hx+uy*4.5,hy-ux*4.5]].map(q=>q.map(v=>fmt(v,1)).join(',')).join(' ')+'" fill="'+ink+'"/>'};
 // Vertical bars in a box [x0, x1] x [y0, y1] with values in [0, top]; labels under the bars, values above them.
 const bars=(x0,x1,y0,y1,vals,labels,cols,top,digits=3)=>{const n=vals.length,bw=(x1-x0)/n;let s='<line x1="'+fmt(x0,1)+'" x2="'+fmt(x1,1)+'" y1="'+fmt(y1,1)+'" y2="'+fmt(y1,1)+'" stroke="'+line+'"/>';vals.forEach((v,i)=>{const h=(y1-y0)*v/top,x=x0+i*bw+bw*.18,w=bw*.64;s+='<rect x="'+fmt(x,1)+'" y="'+fmt(y1-h,1)+'" width="'+fmt(w,1)+'" height="'+fmt(h,1)+'" fill="'+cols[i%cols.length]+'" fill-opacity=".8"/>'+txt(x+w/2,y1-h-6,fmt(v,digits),'middle',ink,small?10:12)+txt(x+w/2,y1+16,labels[i],'middle',muted,small?10:12)});return s};
 let h='',legend='',r;
 if(step===0||step===1){
  const gx=small?W*.5:W*.22,gyy=small?H*.18:H*.45,R=small?18:24,sp=small?52:Math.min(80,W*.09),obsG=step===1,obsB=false;
  h+=node(gx-sp,gyy-sp*.7,R,'B',obsB)+node(gx+sp,gyy-sp*.7,R,'F',false)+node(gx,gyy+sp*.6,R,'G',obsG)+arrow(gx-sp,gyy-sp*.7,gx,gyy+sp*.6,R)+arrow(gx+sp,gyy-sp*.7,gx,gyy+sp*.6,R);
  const x0=small?28:W*.44,x1=W-18,y0=small?H*.42:H*.14,y1=H-48;
  if(step===0){
   const J=pgmJoint(p),vals=[],labels=[];for(const b of[1,0])for(const f of[1,0])for(const g of[1,0]){vals.push(J[b][f][g]);labels.push(''+b+f+g)}
   h+=bars(x0,x1,y0,y1,vals,labels,[blue,blue,orange,orange,teal,teal,purple,purple],Math.max(...vals)*1.15)+txt((x0+x1)/2,y1+36,'B F G 的取值','middle',muted,12);
   legend='<span>'+rich(T`左：$B\to G\leftarrow F$（电池、油箱、油量表）；右：$8$ 种取值的联合概率`)+'</span>';
   const pG0=1-[0,1].reduce((s,b)=>s+J[b][0][1]+J[b][1][1],0);
   r=readout(T`$p(G=0)$`,fmt(pG0,3))+readout('参数个数：完整联合表 / 按图分解',T`7\ /\ 1+1+4=6`)+readout(T`$p(G=1\mid B=1,F=1)$`,'0.8');
  }else{
   const v=[pgmFuel(p),pgmFuel(p,{g:0}),pgmFuel(p,{g:0,b:0}),pgmFuel(p,{g:0,b:1})];
   h+=bars(x0,x1,y0,y1,v,small?['无','G=0','+B=0','+B=1']:['无观测','G=0','G=0, B=0','G=0, B=1'],[muted,orange,blue,purple],Math.max(...v)*1.2)+txt((x0+x1)/2,y1+36,'已知的条件','middle',muted,12);
   legend='<span>'+rich(T`柱高：油箱为空的概率 $p(F=0\mid\cdot)$；灰色结点 $G$ 表示已观察`)+'</span>';
   r=readout(T`$p(F=0)$ → $p(F=0\mid G=0)$`,T`${fmt(v[0],3)}\to${fmt(v[1],3)}`)+readout(T`再知道 $B=0$（电池没电）`,fmt(v[2],3))+readout(T`再知道 $B=1$（电池有电）`,fmt(v[3],3));
  }
  return{f,h,legend,r};
 }
 if(step===2){
  const kinds=[['tt','尾对尾'],['ht','头对尾'],['hh','头对头']],cw=W/3,R=small?13:22,s=small?26:Math.min(72,cw*.22);
  kinds.forEach(([k,name],i)=>{const cx=cw*(i+.5);h+=txt(cx,24,name,'middle',ink,small?12:14);
   [0,1].forEach(o=>{const cy=H*(o?.66:.3),A=[cx-s*1.3,cy+s*.5],B=[cx+s*1.3,cy+s*.5],C=[cx,cy-s*.45];
    h+=node(A[0],A[1],R,'a',false)+node(B[0],B[1],R,'b',false)+node(C[0],C[1],R,'c',o===1);
    if(k==='tt')h+=arrow(C[0],C[1],A[0],A[1],R)+arrow(C[0],C[1],B[0],B[1],R);else if(k==='ht')h+=arrow(A[0],A[1],C[0],C[1],R)+arrow(C[0],C[1],B[0],B[1],R);else h+=arrow(A[0],A[1],C[0],C[1],R)+arrow(B[0],B[1],C[0],C[1],R);
    const d=pgmJunction(k,o);h+=txt(cx,cy+s*.5+R+18,d<1e-12?'独立':'相关','middle',d<1e-12?teal:orange,small?11:13)+txt(cx,cy+s*.5+R+34,'差 '+fmt(d,3),'middle',muted,small?10:11)});
  });
  h+=txt(8,H*.3-s*1.4,small?'':'c 未观察','start',muted,12)+txt(8,H*.66-s*1.4,small?'':'c 已观察','start',muted,12);
  legend='<span>'+rich(T`上行：$c$ 未观察；下行：灰色 $c$ 已观察。“差”为 $|p(a=1\mid b=1)-p(a=1\mid b=0)|$，为 $0$ 即独立`)+'</span>';
  r=readout('尾对尾、头对尾',T`\text{观察 }c\text{ 后阻断}`)+readout('头对头',T`\text{观察 }c\text{ 后打通}`)+readout(T`头对头，$c$ 未观察时`,T`\text{差}=${fmt(pgmJunction('hh',0),3)}`);
  return{f,h,legend,r};
 }
 if(step===3){
  const d=pgmDenoise(p,state.seed),gap=small?8:18,pw=Math.min((W-4*gap)/3,(H-70)*PGM_W/PGM_H),ph=pw*PGM_H/PGM_W,cs=pw/PGM_W,top=Math.max(30,(H-ph)/2-6);
  const img=(arr,x0)=>{let s='<rect x="'+fmt(x0,1)+'" y="'+fmt(top,1)+'" width="'+fmt(pw,1)+'" height="'+fmt(ph,1)+'" fill="'+orange+'" fill-opacity=".18" stroke="'+line+'"/>';for(let j=0;j<PGM_H;j++){let i=0;while(i<PGM_W){if(arr[j*PGM_W+i]>0){let e=i;while(e+1<PGM_W&&arr[j*PGM_W+e+1]>0)e++;s+='<rect x="'+fmt(x0+i*cs,2)+'" y="'+fmt(top+j*cs,2)+'" width="'+fmt((e-i+1)*cs+.3,2)+'" height="'+fmt(cs+.3,2)+'" fill="'+blue+'" shape-rendering="crispEdges"/>';i=e+1}else i++}}return s};
  const xs=[0,1,2].map(i=>gap+i*(pw+gap)+(W-3*pw-4*gap)/2);
  h+=img(PGM_IMG,xs[0])+img(d.y,xs[1])+img(d.x,xs[2]);
  const cap=['原图','加噪 '+fmt(100*d.errY,1)+'%','ICM 恢复 '+fmt(100*d.errX,1)+'%'];xs.forEach((x,i)=>{h+=txt(x+pw/2,top+ph+20,cap[i],'middle',ink,small?10:13)});
  legend='<span>蓝色像素 +1（零件），浅色 −1（背景）；百分比是与原图不同的像素比例</span>';
  r=readout(T`$\beta$ / $\eta$ / 噪声比例`,T`${fmt(p.beta,2)}\ /\ ${fmt(p.eta,2)}\ /\ ${fmt(100*p.noise,0)}\%`)+readout('错误像素：加噪 → 恢复',T`${fmt(100*d.errY,1)}\%\to${fmt(100*d.errX,1)}\%`)+readout('能量 / 扫描次数',T`${fmt(d.eY,1)}\to${fmt(d.eX,1)}\ /\ ${d.sweeps}`);
  return{f,h,legend,r};
 }
 const c=pgmChain(p.J),N=PGM_N,cols=[blue,orange,teal],dx=(W-40)/N,R=small?11:16,cy=H*.72,bh=H*.42,by=cy-R-16;
 for(let n=0;n<N;n++){const cx=20+dx*(n+.5);if(n)h+='<line x1="'+fmt(cx-dx+R,1)+'" x2="'+fmt(cx-R,1)+'" y1="'+fmt(cy,1)+'" y2="'+fmt(cy,1)+'" stroke="'+ink+'" stroke-width="1.5"/>';
  const ev=n===0||n===N-1;h+=node(cx,cy,R,'x'+'<tspan font-size="'+(small?8:11)+'" dy="4">'+(n+1)+'</tspan>',ev);
  const bw=Math.min(dx*.22,14);c.marg[n].forEach((v,k)=>{const x=cx+(k-1.5)*bw*1.15,hh=bh*v;h+='<rect x="'+fmt(x,1)+'" y="'+fmt(by-hh,1)+'" width="'+fmt(bw,1)+'" height="'+fmt(hh,1)+'" fill="'+cols[k]+'" fill-opacity=".85"/>'});
  h+='<line x1="'+fmt(cx-bw*1.9,1)+'" x2="'+fmt(cx+bw*1.9,1)+'" y1="'+fmt(by,1)+'" y2="'+fmt(by,1)+'" stroke="'+line+'"/>'}
 h+=txt(20+dx*.5,cy+R+20,small?'=1':'观测=1','middle',muted,small?10:12)+txt(20+dx*(N-.5),cy+R+20,small?'=3':'观测=3','middle',muted,small?10:12);
 legend=legendItem('状态 1',blue)+legendItem('状态 2',orange)+legendItem('状态 3',teal)+'<span>柱高：各结点的边缘概率；灰色结点已观察</span>';
 const m=c.marg[3];
 r=readout(T`耦合强度 $J$`,fmt(p.J,2))+readout(T`$p(x_4)$`,T`(${m.map(v=>fmt(v,2)).join(',\\ ')})`)+readout('逐项求和 / 消息传递的乘法次数',T`3^8=${PGM_K**PGM_N}\ \text{项}\ /\ 2\times7\times9=126`);
 return{f,h,legend,r};
}
defaults.pgm={pB:.9,beta:1,J:2,pF:.9,eta:2.1,noise:.1};
topics.pgm={name:'概率图模型',source:'PDF 第 485–528 页',steps:['有向图：把联合分布拆开','解释消除','三种连接与条件独立','马尔可夫随机场：图像去噪','链上的消息传递']};
state.params.pgm=structuredClone(defaults.pgm);
controlSpecs.pgm=[['pB','电池有电的概率 $p(B=1)$',.05,.99,.01,2,''],['beta','相邻像素的耦合 $\\beta$',0,3,.05,2,''],['J','链上相邻结点的耦合 $J$',0,5,.1,1,''],['pF','油箱有油的概率 $p(F=1)$',.05,.99,.01,2,''],['eta','像素与观测的耦合 $\\eta$',0,3,.05,2,''],['noise','翻转的像素比例',0,.3,.01,2,'']];
presetBank.pgm=[['电池常没电',{pB:.5}],['β = 0.5',{beta:.5}],['β = 2',{beta:2}]];
lessons.pgm=[
 {title:'有向图：把联合分布拆成小块',p:[T`一辆车的油量表 $G$ 读数取决于电池 $B$ 和油箱 $F$。三个变量各取 $0$ 或 $1$，完整的联合分布有 $2^3=8$ 个概率。图模型用箭头表示“谁直接影响谁”：$B\to G\leftarrow F$，联合分布就按箭头拆开：$p(B,F,G)=p(B)\,p(F)\,p(G\mid B,F)$。`,T`每个结点只需要一张“给定父结点时”的小表。变量多时差别很大：$M$ 个 $K$ 状态变量连成一条链，完整联合表要 $K^M-1$ 个参数，按链拆开只需约 $MK^2$ 个。图还直接显示了哪些变量之间没有直接关系，后面几步都从这里出发。`],example:{title:'例子：油量表读数为 0 的概率',p:[T`$p(B=1)=p(F=1)=0.9$；$p(G=1\mid B,F)$ 在 $(1,1),(1,0),(0,1),(0,0)$ 时分别为 $0.8,\,0.2,\,0.2,\,0.1$。`,T`$p(G=0)=0.2\times0.81+0.8\times0.09+0.8\times0.09+0.9\times0.01=0.315$。不能把四个条件概率直接相加，那会大于 $1$（笔记第 500 页）。`]},eq:[T`p(\mathbf x)=\prod_{k=1}^Kp(x_k\mid\mathrm{pa}_k)`,T`p(B,F,G)=p(B)\,p(F)\,p(G\mid B,F)`],terms:[T`PRML 8.5 式（笔记第 487 页）；参数个数的比较见笔记第 485 页；油量表例子是 PRML 8.2.1 节图 8.21（笔记第 500 页，8-025）。$\mathrm{pa}_k$ 是 $x_k$ 的父结点。右图 $8$ 根柱子是 $B,F,G$ 各种取值的联合概率，标签依次为 $B$、$F$、$G$ 的值。`],try:T`把电池有电的概率 $p(B=1)$ 从 $0.9$ 调到 $0.5$，看哪些柱子变高，$p(G=0)$ 怎样变化。`,deeper:T`图中没有 $B$ 与 $F$ 之间的箭头，所以 $p(B,F)=p(B)p(F)$：不观察任何量时，电池和油箱相互独立。下一步会看到，观察到 $G$ 之后情况就变了。`},
 {title:'解释消除：多知道一个原因，另一个原因变得不太可能',p:[T`油量表读数为 $0$ 时，油箱空的概率从 $0.1$ 升到 $0.257$，这很自然。如果再知道电池也没电，读数为 $0$ 已经被电池“解释”了，油箱空的概率反而降到 $0.111$。这叫解释消除（explaining away）。`,T`原本独立的 $B$ 和 $F$，在观察到它们的共同结果 $G$ 后变得相关。这是图模型中最反直觉的一点：观察一个结点，可能让原来无关的两个变量产生联系。`],example:{title:'例子：三种已知条件',p:[T`$p(F=0)=0.1$；$p(F=0\mid G=0)=0.257$；$p(F=0\mid G=0,B=0)=0.111$（PRML 8.30–8.33 式，笔记第 500 页）。`,T`若知道电池有电（$B=1$），读数为 $0$ 更可能是油箱空：$p(F=0\mid G=0,B=1)=0.308$。`]},eq:[T`p(F=0\mid G=0)`,T`\qquad=\frac{p(G=0\mid F=0)\,p(F=0)}{p(G=0)}`,T`\qquad=0.81\times0.1/0.315=0.257`,T`p(F=0\mid G=0,B=0)`,T`\quad=\frac{p(G{=}0\mid B{=}0,F{=}0)\,p(F{=}0)}{\sum_Fp(G{=}0\mid B{=}0,F)\,p(F)}`],terms:[T`PRML 8.30–8.33 式（笔记第 500 页，8-025）。柱子从左到右依次是不同已知条件下 $p(F=0\mid\cdot)$；本页直接对联合分布求和得到，与笔记中的 $0.315$、$0.81$、$0.257$、$0.111$ 一致。`],try:T`把 $p(B=1)$ 调到 $0.5$（电池常没电），看“$G=0$”这根柱子变矮多少；再在更多参数中改 $p(F=1)$。`,deeper:T`解释消除来自头对头连接：$G$ 的两个父结点在 $G$ 被观察后不再独立。观察 $G$ 的任何后代（比如司机的抱怨）也有同样效果（笔记第 497 页）。`},
 {title:'三种连接：何时观察能“阻断”联系',p:[T`任意三个结点 $a$、$c$、$b$ 的连接只有三种：尾对尾 $a\leftarrow c\rightarrow b$（共同原因）、头对尾 $a\rightarrow c\rightarrow b$（链条）、头对头 $a\rightarrow c\leftarrow b$（共同结果）。图中每一列是一种连接，上行 $c$ 未观察，下行 $c$ 已观察（灰色）。`,T`尾对尾和头对尾：$c$ 未观察时 $a$、$b$ 相关，观察 $c$ 就把联系切断。头对头正相反：$c$ 未观察时 $a$、$b$ 独立，观察 $c$（或它的后代）反而把它们连起来。把这三条规则用到路径上的每个结点，就能判断任意两组变量是否条件独立，称为 d 分离。`],example:{title:'例子：用数字检验独立',p:[T`对每种连接，本页用一组固定的概率表计算 $|p(a=1\mid b=1)-p(a=1\mid b=0)|$：为 $0$ 表示知道 $b$ 对判断 $a$ 毫无帮助，即独立。`,T`尾对尾：未观察 $c$ 时差为 $0.375$，观察 $c$ 后为 $0$；头对尾：$0.409\to0$；头对头：$0\to0.428$。`]},eq:[T`\text{尾对尾：}\ a\perp\!\!\!\perp b\mid c,\qquad\text{但 }a\not\perp\!\!\!\perp b`,T`\text{头对尾：}\ a\perp\!\!\!\perp b\mid c,\qquad\text{但 }a\not\perp\!\!\!\perp b`,T`\text{头对头：}\ a\perp\!\!\!\perp b,\qquad\text{但 }a\not\perp\!\!\!\perp b\mid c`],terms:[T`PRML 8.2.1 节图 8.15–8.20（笔记第 492–499 页，8-021 至 8-024）；d 分离的判断规则见笔记第 501–502 页。三张概率表是本页设定的教学数字，只用于展示“差是否为 $0$”。`],try:T`对照上下两行，找出哪一种连接在观察 $c$ 后从“独立”变成“相关”。`,deeper:T`笔记的比喻：尾对尾和头对尾的结点像绳子上的结，观察它就剪断绳子；头对头结点本来是断开的，观察它或它的后代才把绳子接上（第 499 页）。一个结点的马尔可夫毯是它的父结点、子结点和子结点的其他父结点（第 508 页）。`},
 {title:'马尔可夫随机场：让相邻像素“商量”',p:[T`无向图不规定方向，只说哪些变量直接相互作用。去噪例子中，每个像素 $x_i\in\{-1,+1\}$ 与上下左右四个邻居相连，也与自己的带噪观测 $y_i$ 相连。能量 $E=-\beta\sum x_ix_j-\eta\sum x_iy_i$ 越低越可能：$\beta$ 鼓励相邻像素相同，$\eta$ 鼓励与观测一致。`,T`ICM（迭代条件众数）每次只看一个像素，把它设为使能量更低的值，反复扫描直到不再变化。它简单但只能找到局部最优。噪点周围的邻居大多与它不同，$\beta$ 足够大时邻居的“多数意见”就能把它纠正过来。`],example:{title:T`例子：$10\%$ 的像素被翻转`,p:[T`$\beta=1$、$\eta=2.1$：错误像素从 $9.3\%$ 降到 $4.0\%$，扫描 $2$ 遍收敛；$\beta=2$ 时降到 $1.7\%$。`,T`$\beta=0.5$ 时一个像素也不改：即使四个邻居都反对，$0.5\times4=2<2.1=\eta$，观测仍占上风。`]},eq:[T`E(\mathbf x,\mathbf y)=h\sum_ix_i-\beta\sum_{\{i,j\}}x_ix_j`,T`\qquad-\eta\sum_ix_iy_i`,T`p(\mathbf x,\mathbf y)=\frac1Z\exp\{-E(\mathbf x,\mathbf y)\}`,T`x_i\leftarrow\operatorname{sign}\Bigl(\beta\sum_{j\in\mathrm{ne}(i)}x_j+\eta\,y_i\Bigr)`],terms:[T`PRML 8.42、8.43 式（笔记第 516–518 页，8-044）。本页取 $h=0$；$\beta=1$、$\eta=2.1$ 与 PRML 正文的设定相同，笔记中没有列出。第三式是 ICM 对单个像素的更新（$h=0$ 时），平局时保持原值。图像是本页画的 $48\times32$ 合成图案。`],try:T`把 $\beta$ 从 $0.5$ 慢慢调到 $0.55$，看恢复结果何时开始变化；再在更多参数中把噪声比例调到 $0.2$。`,deeper:T`ICM 是贪心算法。对这种能量函数，图割（graph cuts）可以保证找到全局最优，恢复效果更好（笔记第 518 页）。下一步的 max-sum 算法也可以用于求最可能的状态。`},
 {title:'链上的消息传递：把指数级求和变成线性',p:[T`求链上某个结点的边缘分布 $p(x_n)$，直接对其余变量求和要处理 $K^{N-1}$ 种组合。利用链的结构，可以从左往右逐个消去变量，得到“消息” $\mu_\alpha(x_n)$；从右往左得到 $\mu_\beta(x_n)$。两者相乘再归一化就是 $p(x_n)$。`,T`本页 $8$ 个结点、每个 $3$ 种状态，相邻结点状态相同时势函数为 $1$，不同时为 $e^{-J}$。两端已观察：$x_1$ 为状态 $1$，$x_8$ 为状态 $3$。观察到的信息沿着链传播并逐渐减弱：靠左的结点偏向状态 $1$，靠右的偏向状态 $3$。`],example:{title:T`例子：$J=2$`,p:[T`$p(x_2)=(0.76,\,0.10,\,0.14)$，$p(x_4)=(0.46,\,0.19,\,0.35)$。与逐个枚举 $3^8=6561$ 种组合的结果相同（差 $<10^{-14}$）。`,T`消息传递每个方向 $7$ 步、每步 $3\times3$ 次乘法，共 $126$ 次。$J=0$ 时中间结点全是 $(0.33,0.33,0.33)$：没有耦合，两端的观察传不过来。`]},eq:[T`p(x_n)=\frac1Z\,\mu_\alpha(x_n)\,\mu_\beta(x_n)`,T`\mu_\alpha(x_n)=\sum_{x_{n-1}}\psi_{n-1,n}(x_{n-1},x_n)\,\mu_\alpha(x_{n-1})`,T`\mu_\beta(x_n)=\sum_{x_{n+1}}\psi_{n,n+1}(x_n,x_{n+1})\,\mu_\beta(x_{n+1})`],terms:[T`PRML 8.54–8.57 式（笔记第 524–528 页，8-052 至 8-054）。直接求和为 $O(K^N)$，消息传递为 $O(NK^2)$（笔记第 524–525 页）。观察到的结点只取观测值，相当于在消息中乘一个指示函数。柱子是各结点的边缘概率，灰色结点已观察。`],try:T`把耦合强度 $J$ 从 $0$ 调到 $5$，看两端的“影响力”能传多远。`,deeper:T`消息存下来可以重复使用：求全部 $N$ 个结点的边缘分布只要正反各算一遍，不必每个结点重算（笔记第 528 页）。在树结构上推广就是和积算法；把求和换成取最大值，就得到求最可能状态的 max-sum 算法。卡尔曼滤波的前向计算也是这种消息传递。`}
];
quizBank.pgm=[
 question(T`按图 $B\to G\leftarrow F$，联合分布 $p(B,F,G)$ 应写成？`,[[T`$p(B)\,p(F)\,p(G\mid B,F)$`,T`每个结点乘以“给定父结点”的条件概率（8.5 式）。`],[T`$p(G)\,p(B\mid G)\,p(F\mid G)$`,T`这对应箭头从 $G$ 指出的图。`],[T`$p(B)\,p(F)\,p(G)$`,T`这假设三者都独立，忽略了 $G$ 依赖 $B$、$F$。`],[T`$p(B\mid F)\,p(F\mid G)\,p(G)$`,T`这是一条链，与图不符。`]],0,T`看每个结点有哪些父结点。`,T`右图 8 根柱子之和为 1，每根等于三项之积。`,{}),
 question(T`油量表读数为 0 时油箱空的概率是 0.257；如果再知道电池没电，这个概率会？`,[[T`升高，因为又多了一个坏消息`,T`电池没电已经解释了读数为 0。`],[T`不变，因为电池和油箱独立`,T`它们只在不观察 $G$ 时独立。`],[T`降到 0.111，这叫解释消除`,T`PRML 8.33 式（笔记第 500 页）。`],[T`变为 0`,T`两者同时为空仍有可能。`]],2,T`想一想读数为 0 有哪两种原因。`,T`比较第二根和第三根柱子。`,{pB:.9}),
 question(T`哪一种连接在观察中间结点 $c$ 之后，$a$ 与 $b$ 从独立变为相关？`,[[T`尾对尾 $a\leftarrow c\rightarrow b$`,T`尾对尾正好相反：观察 $c$ 后变独立。`],[T`头对尾 $a\rightarrow c\rightarrow b$`,T`观察 $c$ 会阻断链条。`],[T`三种都会`,T`只有一种是这样。`],[T`头对头 $a\rightarrow c\leftarrow b$`,T`观察共同结果会把两个原因连起来（解释消除）。`]],3,T`回想油量表的例子属于哪种连接。`,T`看第三列：上行“独立”，下行“相关”。`,{}),
 question(T`图像去噪中 $\eta=2.1$，为什么 $\beta=0.5$ 时 ICM 一个像素也不改？`,[[T`噪声比例太低`,T`$10\%$ 的像素被翻转，噪声并不少。`],[T`四个邻居全部反对时 $0.5\times4=2$，仍小于 $\eta=2.1$`,T`邻居的影响 $\beta\sum x_j$ 最多为 $4\beta$，压不过观测项 $\eta y_i$。`],[T`ICM 没有收敛`,T`第一遍扫描就没有改动，已经收敛。`],[T`能量函数没有下界`,T`像素只取 $\pm1$，能量有界。`]],1,T`比较邻居项 $\beta\sum x_j$ 的最大值和观测项 $\eta$。`,T`点“β = 0.5”预设，再把 $\beta$ 调到 $0.55$，看恢复结果开始变化。`,{}),
 question(T`链上有 $N$ 个结点、每个 $K$ 种状态，用消息传递求一个结点的边缘分布，计算量是多少？`,[[T`$O(K^N)$`,T`这是直接对所有组合求和。`],[T`$O(N^K)$`,T`没有这种形式。`],[T`$O(NK^2)$`,T`每次消去一个变量需要 $K\times K$ 次运算，共约 $N$ 次（笔记第 525 页）。`],[T`$O(N)$，与 $K$ 无关`,T`每一步都要对 $K$ 个状态、$K$ 个取值求和。`]],2,T`每传一步消息，要对 $x_{n-1}$ 的 $K$ 个值、$x_n$ 的 $K$ 个值求和。`,T`图下方给出了枚举项数和消息传递的乘法次数。`,{})
];
quizBank.pgm.forEach((q,i)=>q.id='pgm-'+i);
derivations.pgm=[['按箭头分解',T`p(a,b,c)=p(c\mid a,b)\,p(a,b)=p(c\mid a,b)\,p(b\mid a)\,p(a)`,T`任何联合分布都可以用乘法规则这样展开；图中缺少的箭头表示某些条件概率可以去掉一个条件，于是得到 8.5 式（笔记第 487 页）。`],['油量表：p(G = 0)',T`p(G=0)=\sum_{B,F}p(G=0\mid B,F)\,p(B)\,p(F)=0.315`,T`再由贝叶斯公式得 $p(F=0\mid G=0)=0.81\times0.1/0.315=0.257$（笔记第 500 页）。`],['尾对尾在观察 c 后独立',T`p(a,b\mid c)=\frac{p(c)\,p(a\mid c)\,p(b\mid c)}{p(c)}=p(a\mid c)\,p(b\mid c)`,T`未观察时 $p(a,b)=\sum_cp(a\mid c)p(b\mid c)p(c)$，一般不等于 $p(a)p(b)$（笔记第 492–493 页，8-021）。`],['头对头在不观察 c 时独立',T`p(a,b)=\sum_cp(a)\,p(b)\,p(c\mid a,b)=p(a)\,p(b)`,T`观察 $c$ 后 $p(a,b\mid c)=p(a)p(b)p(c\mid a,b)/p(c)$，一般不能分解（笔记第 496–497 页，8-023）。`],['链上的变量消元',T`\sum_{x_1}\psi_{1,2}(x_1,x_2)\,\mu_\alpha(x_1)=\mu_\alpha(x_2)`,T`把与 $x_1$ 有关的因子单独求和，结果只依赖 $x_2$；依次向右即得全部 $\mu_\alpha$（笔记第 524–526 页）。`]];
assemblyConnections.pgm=[
 {title:'故障诊断里的解释消除',body:[T`装配线停机可能由送料不足或夹具故障引起。若已确认夹具故障，送料不足的可能性就应下调，这正是第 2 步的解释消除。`,T`按图写出各部件与报警之间的条件概率，就能系统地算出各故障的后验概率。概率数字需要从维修记录估计；这是教学推演。`],more:[['多一个传感器的价值',T`在头对头结构中增加对某个原因的直接检测，最能减少对另一个原因的误判。`],['后代也有影响',T`报警的后续现象（如下游工位空闲）同样会让各原因相关。`]]},
 {title:'用图检查模型假设',body:[T`画出“哪些量直接影响哪些量”，就能看出模型假设了哪些独立性，例如“给定零件位置后，两个相机的读数独立”。`,T`这些假设是否成立要用数据检验；图本身不能证明独立。`],more:[['共同原因',T`两个相机都受同一光照影响时是尾对尾结构，不给定光照，它们的误差就相关。`],['链条结构',T`指令 → 电机 → 位置是头对尾，已知电机状态后，指令对位置不再提供额外信息。`]]},
 {title:'视觉检测中的去噪',body:[T`二值化后的零件轮廓图常有孤立噪点。马尔可夫随机场利用“相邻像素通常相同”的先验去除它们，比单独处理每个像素更可靠。`,T`细小的真实结构（如细槽）也可能被当作噪点抹掉，$\beta$ 不宜过大。这是教学推演，未用真实图像验证。`],more:[['β 与 η 的含义',T`$\beta$ 表示对平滑的信任，$\eta$ 表示对传感器的信任。传感器越可靠，$\eta$ 应越大。`],['与中值滤波对比',T`$3\times3$ 中值滤波也能去孤立噪点，但没有明确的能量和参数含义。`]]},
 {title:'沿装配序列传播信息',body:[T`装配工序可以看成一条链：每道工序的状态受上一道影响。已知首尾两道工序的检测结果，中间工序的状态分布可以用消息传递高效算出（第 5 步）。`,T`真实工序间的关系需要从数据中学习；这是本页的类比。`],more:[['计算量线性增长',T`工序再多，消息传递的计算量也只按工序数线性增加。`],['耦合越弱，影响越短',T`$J$ 小时首尾的信息很快衰减，中间工序需要自己的检测。`]]},
 {title:'与卡尔曼滤波和 HMM 的关系',body:[T`卡尔曼滤波模块的“预测—更新”就是链上的前向消息传递：每个时刻的估计就是消息 $\mu_\alpha$，只不过变量是连续的高斯分布。`,T`HMM 的前向—后向算法与第 5 步完全对应：$\alpha$ 和 $\beta$ 就是两个方向的消息（PRML 第 13 章）。`],more:[['平滑需要后向消息',T`卡尔曼平滑用到将来的读数，对应从右往左的 $\mu_\beta$。`],['离散与连续',T`离散变量用求和，连续变量用积分；高斯分布的积分有闭式解。`]]}
];
// ---- Variational inference (PRML 10.1): ln p = L(q) + KL, factorised Gaussian, KL(q||p) versus KL(p||q), coordinate updates, unknown mean and precision.
// Part position z (mm): prior 0.6 N(-1.5, 0.5^2) + 0.4 N(1.5, 0.5^2) (two slots), reading x = z + noise with sigma = 1.
const VI_PI=[.6,.4],VI_MU=[-1.5,1.5],VI_S0=.5,VI_SIG=1,VI_LN2PI=Math.log(2*PI);
// Exact posterior p(z | x): again a two-component mixture; also ln p(x).
function viPost(x){const v0=VI_S0*VI_S0,s2=VI_SIG*VI_SIG,pv=1/(1/v0+1/s2),c=v0+s2,lw=VI_MU.map((m,k)=>Math.log(VI_PI[k])-.5*(VI_LN2PI+Math.log(c))-(x-m)*(x-m)/(2*c)),mx=Math.max(...lw),e=lw.map(v=>gmmExpNeg(v-mx)),se=e[0]+e[1];
 return{w:e.map(v=>v/se),m:VI_MU.map(m=>pv*(m/v0+x/s2)),v:pv,lnpx:mx+Math.log(se)}}
// ln p(z | x) and its derivative, computed stably.
function viLogp(P,z){const l=P.m.map((m,k)=>Math.log(P.w[k])-.5*(VI_LN2PI+Math.log(P.v))-(z-m)*(z-m)/(2*P.v)),mx=Math.max(l[0],l[1]),e=l.map(v=>gmmExpNeg(v-mx)),se=e[0]+e[1];return{lp:mx+Math.log(se),d:(e[0]*(P.m[0]-z)+e[1]*(P.m[1]-z))/(P.v*se)}}
const viPdf=(P,z)=>P.w[0]*gmmExpNeg(-((z-P.m[0])**2)/(2*P.v))/Math.sqrt(2*PI*P.v)+P.w[1]*gmmExpNeg(-((z-P.m[1])**2)/(2*P.v))/Math.sqrt(2*PI*P.v);
// Expectations under q = N(m, s^2) by Simpson's rule on eps in [-8, 8] (z = m + s eps).
const VI_E=(()=>{const n=320,h=16/n,a=[];for(let i=0;i<=n;i++){const e=-8+i*h;a.push([e,(i===0||i===n?1:i%2?4:2)*h/3*gmmExpNeg(-e*e/2)/Math.sqrt(2*PI)])}return a})();
// KL(q || p) = -H[q] - E_q[ln p(z | x)]; gradient with respect to m and u = ln s.
function viKL(P,m,s){let El=0,gm=0,gs=0;for(const[e,w]of VI_E){const r=viLogp(P,m+s*e);El+=w*r.lp;gm+=w*r.d;gs+=w*r.d*e}const H=.5*(VI_LN2PI+1)+Math.log(s);return{kl:-H-El,gm:-gm,gu:-1-s*gs}}
// Lower bound L(q) = ln p(x) - KL (PRML 10.2-10.4).
function viBound(x,m,s){const P=viPost(x),k=viKL(P,m,s).kl;return{P,kl:k,L:P.lnpx-k,lnpx:P.lnpx}}
// Minimise KL(q || p) from a starting (m, s) by gradient descent with backtracking: reaches the nearest local optimum.
function viFitQP(x,m0,s0){const P=viPost(x);let m=m0,u=Math.log(s0),f=viKL(P,m,Math.exp(u)),it=0,step=.2;
 for(;it<3000;it++){const g2=f.gm*f.gm+f.gu*f.gu;if(g2<1e-14)break;let mm,uu,ff;for(;;){mm=m-step*f.gm;uu=u-step*f.gu;ff=viKL(P,mm,Math.exp(uu));if(ff.kl<=f.kl-.3*step*g2||step<1e-9)break;step/=2}m=mm;u=uu;f=ff;step=Math.min(.4,step*1.5)}
 return{m,s:Math.exp(u),kl:f.kl,it}}
// Minimising KL(p || q) over Gaussians matches the mean and variance of p (PRML 10.17 in one dimension).
function viFitPQ(x){const P=viPost(x),mean=P.w[0]*P.m[0]+P.w[1]*P.m[1],ez2=P.w[0]*(P.v+P.m[0]**2)+P.w[1]*(P.v+P.m[1]**2),s=Math.sqrt(ez2-mean*mean);return{m:mean,s,kl:viKL(P,mean,s).kl}}
const viCache=new Map();
function viCached(key,fn){if(viCache.has(key))return viCache.get(key);const v=fn();if(viCache.size>60)viCache.delete(viCache.keys().next().value);viCache.set(key,v);return v}
// Two-dimensional Gaussian with unit variances and correlation rho, mean (0, 0) (PRML 10.10-10.15).
// Factorised q: means m_j, variances 1/Lambda_jj = 1 - rho^2; each update sets m1 = rho m2 or m2 = rho m1.
function viMeanField(rho,k,start=[-2,2]){const path=[start.slice()];let m=start.slice();for(let i=0;i<k;i++){m=i%2===0?[rho*m[1],m[1]]:[m[0],rho*m[0]];path.push(m.slice())}
 const v=1-rho*rho,kl=mm=>.5*((mm[0]*mm[0]-2*rho*mm[0]*mm[1]+mm[1]*mm[1])/v-Math.log(v));
 // KL(q || p) for q = N(m, v I), p = N(0, Sigma): (1/2)[tr(Sigma^-1 vI) + m' Sigma^-1 m - 2 + ln|Sigma| - ln|vI|] = (1/2)(m' Sigma^-1 m - ln v).
 return{path,m,v,kls:path.map(kl)}}
// Unknown mean and precision of a Gaussian (PRML 10.21-10.30), prior mu0 = 0, lambda0 = 0.1, a0 = b0 = 0.1.
const VI_P0={mu0:0,l0:.1,a0:.1,b0:.1};
function viGaussData(N,seed){const r=rng(seed+6151),x=[];for(let i=0;i<50;i++)x.push(nnRound(1+.5*normal(r)));return x.slice(0,N)}
function viGaussStats(x){const N=x.length,xb=x.reduce((s,v)=>s+v,0)/N,S=x.reduce((s,v)=>s+(v-xb)*(v-xb),0);return{N,xb,S,x}}
// Exact posterior: normal-gamma with lambda' = l0 + N, mu' = (l0 mu0 + N xb)/(l0 + N), a' = a0 + N/2, b' = b0 + S/2 + l0 N (xb - mu0)^2 / (2 (l0 + N)).
function viExact(st,p0=VI_P0){const{N,xb,S}=st,l=p0.l0+N;return{mu:(p0.l0*p0.mu0+N*xb)/l,l,a:p0.a0+N/2,b:p0.b0+S/2+p0.l0*N*(xb-p0.mu0)**2/(2*l)}}
// Factorised q(mu) q(tau) = N(mu | muN, 1/lamN) Gam(tau | aN, bN), updated alternately from an initial guess; aN = a0 + (N + 1)/2 (corrected 10.29, notes page 634).
function viVB(st,k,init={mu:.4,sd:.25,Et:12},p0=VI_P0){const{N,xb,x}=st,aN=p0.a0+(N+1)/2,muN=(p0.l0*p0.mu0+N*xb)/(p0.l0+N);
 let q={mu:init.mu,lam:1/(init.sd*init.sd),a:aN,b:aN/init.Et};const hist=[{...q}];
 for(let i=0;i<k;i++){if(i%2===0){const Et=q.a/q.b;q={...q,mu:muN,lam:(p0.l0+N)*Et}}else{const e2=1/q.lam;let s=p0.l0*((q.mu-p0.mu0)**2+e2);for(const v of x)s+=(v-q.mu)**2+e2;q={...q,b:p0.b0+s/2}}hist.push({...q})}
 return{q,hist,aN}}
function viPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const txt=(x,y,s,col,anchor='middle',size=13)=>'<text x="'+fmt(x,2)+'" y="'+fmt(y,2)+'" text-anchor="'+anchor+'" style="fill:'+col+';font-size:'+size+'px">'+s+'</text>';
 const fill=(pts,col,op)=>'<polygon points="'+pts.map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+col+'" fill-opacity="'+op+'"/>';
 const gpdf=(z,m,s)=>gmmExpNeg(-((z-m)**2)/(2*s*s))/(s*Math.sqrt(2*PI));
 let f,h,legend='',r;
 // One-dimensional pictures: posterior p(z | x) and Gaussian q's.
 if(step===0||step===2){
  const P=viPost(p.x),lo=-4,hi=4,zs=Array.from({length:321},(_,i)=>lo+(hi-lo)*i/320),pz=zs.map(z=>viPdf(P,z));
  const qs=step===0?[{m:p.m,s:p.s,col:red,w:2.6,dash:''}]:(()=>{const a=viCached(['qp',p.x,p.m,p.s].join(),()=>viFitQP(p.x,p.m,p.s)),b=viFitPQ(p.x);return[{m:p.m,s:p.s,col:muted,w:1.6,dash:'5 4'},{...a,col:red,w:2.6,dash:''},{...b,col:blue,w:2.4,dash:'8 4'}]})();
  const top=Math.max(...pz,...qs.map(q=>1/(q.s*Math.sqrt(2*PI))))*(step===0?1.75:1.12);
  f=frame(lo,hi,0,top,T`z\,/\,\mathrm{mm}`,T`\text{概率密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=fill([[X(lo),Y(0)],...zs.map((z,i)=>[X(z),Y(pz[i])]),[X(hi),Y(0)]],teal,.16)+polyline(zs.map((z,i)=>[X(z),Y(pz[i])]),teal,2.4);
  qs.forEach(q=>{h+=polyline(zs.map(z=>[X(z),Y(gpdf(z,q.m,q.s))]),q.col,q.w,q.dash)});
  h+='</g>';
  legend=legendItem(T`真实后验 $p(z\mid x)$`,teal);
  if(step===0){
   const b=viBound(p.x,p.m,p.s),a=f.L+40,c=f.R-40,v0=-6,v1=0,V=v=>a+(clamp(v,v0,v1)-v0)/(v1-v0)*(c-a),y0=f.U+34;
   h+='<line x1="'+a+'" x2="'+c+'" y1="'+y0+'" y2="'+y0+'" stroke="'+muted+'" stroke-width="1.4"/>';
   for(let t=v0;t<=v1;t++)h+='<line x1="'+fmt(V(t),2)+'" x2="'+fmt(V(t),2)+'" y1="'+(y0-4)+'" y2="'+(y0+4)+'" stroke="'+muted+'"/>';
   h+='<line x1="'+fmt(V(b.L),2)+'" x2="'+fmt(V(b.lnpx),2)+'" y1="'+y0+'" y2="'+y0+'" stroke="'+orange+'" stroke-width="7" stroke-opacity=".75"/>';
   h+=dot(fmt(V(b.L),2),y0,5.5,red)+dot(fmt(V(b.lnpx),2),y0,5.5,ink);
   h+=txt(V(b.lnpx),y0-12,'ln p(x)',ink)+txt(V(b.L),y0+22,b.L<v0?'L(q) < −6':'L(q)',red)+txt(a,y0+22,'−6',muted)+txt(c,y0+22,'0',muted);
   legend+=legendItem(T`近似分布 $q(z)=\mathcal N(m,s^2)$`,red)+legendItem(T`上方数轴：橙色线段长度 = $\mathrm{KL}(q\Vert p)$`,orange);
   r=readout(T`证据 $\ln p(x)$（固定）`,fmt(b.lnpx,3))+readout(T`下界 $\mathcal L(q)$`,fmt(b.L,3))+readout(T`差距 $\mathrm{KL}(q\Vert p)$`,fmt(b.kl,3));
  }else{
   const a=qs[1],b=qs[2];
   legend+=legendItem('起点',muted,'dashed')+legendItem(T`从起点最小化 $\mathrm{KL}(q\Vert p)$`,red)+legendItem(T`最小化 $\mathrm{KL}(p\Vert q)$`,blue,'dashed');
   r=readout(T`$\mathrm{KL}(q\Vert p)$ 的结果 $m$ / $s$`,T`${fmt(a.m,2)}\ /\ ${fmt(a.s,2)}`)+readout(T`$\mathrm{KL}(p\Vert q)$ 的结果 $m$ / $s$`,T`${fmt(b.m,2)}\ /\ ${fmt(b.s,2)}`)+readout(T`两者的 $\mathrm{KL}(q\Vert p)$`,T`${fmt(a.kl,3)}\ /\ ${fmt(b.kl,3)}`);
  }
  return{f,h,legend,r};
 }
 // Two-dimensional Gaussian p with unit variances and correlation rho.
 if(step===1||step===3){
  const rho=p.rho,ell=(c,cx=0,cy=0)=>Array.from({length:121},(_,i)=>{const t=2*PI*i/120,u=c*Math.sqrt(1+rho)*Math.cos(t)/Math.SQRT2,w=c*Math.sqrt(1-rho)*Math.sin(t)/Math.SQRT2;return[cx+u+w,cy+u-w]});
  const circ=(rad,cx,cy)=>Array.from({length:121},(_,i)=>{const t=2*PI*i/120;return[cx+rad*Math.cos(t),cy+rad*Math.sin(t)]});
  f=frame(-3,3,-3,3,T`z_1`,T`z_2`,true);const {X,Y}=f,P=pts=>pts.map(q=>[X(q[0]),Y(q[1])]);h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=fill(P(ell(2)),teal,.08)+polyline(P(ell(1)),teal,2.4)+polyline(P(ell(2)),teal,1.6);
  const sq=Math.sqrt(1-rho*rho);
  if(step===1){
   h+=polyline(P(circ(1,0,0)),blue,2,'8 4')+polyline(P(circ(2,0,0)),blue,1.3,'8 4')+polyline(P(circ(sq,0,0)),red,2.6)+polyline(P(circ(2*sq,0,0)),red,1.6)+dot(fmt(X(0),2),fmt(Y(0),2),4,ink)+'</g>';
   legend=legendItem(T`真实分布 $p(\mathbf z)$（1 倍、2 倍标准差椭圆）`,teal)+legendItem(T`最小化 $\mathrm{KL}(q\Vert p)$ 的 $q_1q_2$`,red)+legendItem(T`最小化 $\mathrm{KL}(p\Vert q)$ 的 $q_1q_2$`,blue,'dashed');
   r=readout(T`相关系数 $\rho$`,fmt(rho,2))+readout(T`$q$ 的标准差 $\sqrt{1-\rho^2}$`,fmt(sq,3))+readout(T`真实边缘标准差 / 最窄方向`,T`1.000\ /\ ${fmt(Math.sqrt(1-rho),3)}`);
  }else{
   const mf=viMeanField(rho,Math.round(p.k)),cur=mf.m;
   h+=polyline(P(mf.path),orange,2)+mf.path.map((q,i)=>dot(fmt(X(q[0]),2),fmt(Y(q[1]),2),i===mf.path.length-1?5.5:3.6,orange,i===mf.path.length-1?1:.75)).join('');
   h+=polyline(P(circ(sq,cur[0],cur[1])),red,2.4)+polyline(P(circ(2*sq,cur[0],cur[1])),red,1.4)+dot(fmt(X(0),2),fmt(Y(0),2),4,ink)+'</g>';
   legend=legendItem(T`真实分布 $p(\mathbf z)$`,teal)+legendItem(T`$q$ 的均值 $(m_1,m_2)$ 的轨迹`,orange)+legendItem(T`第 $k$ 次更新后的 $q_1q_2$`,red)+'<span>'+rich(T`起点 $(-2,2)$；奇数次更新 $m_1$，偶数次更新 $m_2$`)+'</span>';
   const kk=Math.round(p.k),kl=mf.kls[kk];
   r=readout(T`第 $${kk}$ 次更新后的均值`,T`(${fmt(cur[0],3)},\ ${fmt(cur[1],3)})`)+readout(T`每次更新距离缩小为 $\rho$ 倍`,T`\rho=${fmt(rho,2)}`)+readout(T`$\mathrm{KL}(q\Vert p)$：起点 → 现在`,T`${fmt(mf.kls[0],2)}\to${fmt(kl,3)}`);
  }
  return{f,h,legend,r};
 }
 // Unknown mean and precision: exact normal-gamma posterior versus the factorised q after k updates.
 const st=viGaussStats(viGaussData(Math.round(p.N),state.seed)),E=viExact(st),kk=Math.round(p.k),vb=viCached(['vb',p.N,state.seed].join(),()=>viVB(st,12)),q=vb.hist[kk];
 const sdE=Math.sqrt(E.b/(E.l*(E.a-1))),EtE=E.a/E.b,sdT=Math.sqrt(E.a)/E.b;
 let m0=E.mu-4*sdE,m1=E.mu+4*sdE,t1=EtE+4.5*sdT;
 // Axes cover the exact posterior and the centres of every q in the history (wide early q's are partly clipped).
 vb.hist.forEach(s=>{m0=Math.min(m0,s.mu-.15);m1=Math.max(m1,s.mu+.15);t1=Math.max(t1,1.3*s.a/s.b)});
 f=frame(m0,m1,0,t1,T`\mu`,T`\tau`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 const lpE=g=>{const tau=Math.max(g.y,1e-9),tm=(E.a-.5)/E.b;return (E.a-.5)*Math.log(tau/tm)-E.b*(tau-tm)-E.l*tau*(g.x-E.mu)**2/2};
 const lpQ=g=>{const tau=Math.max(g.y,1e-9),tm=(q.a-1)/q.b;return (q.a-1)*Math.log(tau/tm)-q.b*(tau-tm)-q.lam*(g.x-q.mu)**2/2};
 const nx=70,ny=60,X0=[f.xmin,f.xmax],Y0=[f.ymin,f.ymax],segs=(fn,lev,col,w,dash)=>svmContour(fn,lev,nx,ny,X0,Y0).segs.map(sg=>polyline(sg.map(z=>[X(z[0]),Y(z[1])]),col,w,dash)).join('');
 h+=segs(lpE,-.5,teal,2.4,'')+segs(lpE,-2,teal,1.5,'')+segs(lpQ,-.5,red,2.4,'')+segs(lpQ,-2,red,1.5,'');
 h+=dot(fmt(X(E.mu),2),fmt(Y(EtE),2),4,teal)+dot(fmt(X(q.mu),2),fmt(Y(q.a/q.b),2),4.5,red)+'</g>';
 legend=legendItem(T`真实后验 $p(\mu,\tau\mid\mathcal D)$`,teal)+legendItem(T`分解近似 $q(\mu)\,q(\tau)$`,red)+'<span>内外两圈：密度为峰值的 0.61 与 0.14 倍</span>';
 const what=kk===0?T`\text{初始猜测}`:kk%2?T`\text{更新 }q(\mu)`:T`\text{更新 }q(\tau)`;
 r=readout(T`第 $${kk}$ 步（$N=${st.N}$）`,what)+readout(T`$\mathbb E[\tau]$：$q$ / 真实`,T`${fmt(q.a/q.b,2)}\ /\ ${fmt(EtE,2)}`)+readout(T`$\mu$ 的标准差：$q$ / 真实`,T`${fmt(1/Math.sqrt(q.lam),3)}\ /\ ${fmt(sdE,3)}`);
 return{f,h,legend,r};
}
defaults.vi={m:0,s:1,rho:.8,x:.3,k:4,N:10};
topics.vi={name:'变分推断',source:'PDF 第 608–638 页',steps:['下界与 KL：ln p = L + KL','平均场：用独立分布近似','KL(q‖p) 与 KL(p‖q)','轮流更新：坐标上升','未知均值与精度'],};
state.params.vi=structuredClone(defaults.vi);
controlSpecs.vi=[['m','近似分布的均值 $m$',-3.5,3.5,.05,2,''],['s','近似分布的标准差 $s$',.2,2,.01,2,''],['rho','相关系数 $\\rho$',0,.95,.01,2,''],['x','读数 $x$',-2,2,.05,2,''],['k','更新次数 $k$',0,12,1,0,''],['N','样本数 $N$',2,50,1,0,'']];
presetBank.vi=[['q 对准右峰',{m:1.24,s:.47}],['ρ = 0.95',{rho:.95}],['N = 3',{N:3}]];
lessons.vi=[
 {title:'下界与 KL：后验算不出来时怎么办',p:[T`零件位置 $z$ 可能在两个槽位之一（$-1.5$ 或 $+1.5$ mm），读数 $x=z+$ 噪声。贝叶斯推断要的是后验 $p(z\mid x)$，绿色曲线有两个峰。真实问题里后验往往没有闭式，积分也算不动，于是改为找一个简单的分布 $q(z)$ 去近似它（红色，高斯）。`,T`关键恒等式：$\ln p(x)=\mathcal L(q)+\mathrm{KL}(q\Vert p)$。左边与 $q$ 无关；$\mathrm{KL}\ge0$，所以 $\mathcal L(q)$ 是 $\ln p(x)$ 的下界。$\mathcal L$ 只用到联合分布 $p(x,z)$，不需要后验，能算；把 $\mathcal L$ 往上推，就等于把 $q$ 推近后验。上方数轴上橙色线段的长度就是 KL。`],example:{title:'例子：读数 x = 0.3',p:[T`后验是两个高斯的混合：权重 $0.42$、$0.58$，峰在 $-1.14$、$1.26$ mm，标准差 $0.45$；$\ln p(x)=-1.975$。`,T`$q=\mathcal N(0,1^2)$：$\mathcal L=-2.640$，$\mathrm{KL}=0.665$，两者相加正好是 $-1.975$。把 $q$ 移到右峰（$m=1.24$，$s=0.47$）：$\mathcal L$ 升到 $-2.512$，KL 降到 $0.537$。KL 降不到 $0$，因为单个高斯画不出两个峰。`]},eq:[T`\ln p(x)=\mathcal L(q)+\mathrm{KL}(q\Vert p)`,T`\mathcal L(q)=\int q(z)\ln\frac{p(x,z)}{q(z)}\,dz`,T`\mathrm{KL}(q\Vert p)=-\int q(z)\ln\frac{p(z\mid x)}{q(z)}\,dz`],terms:[T`PRML 10.2–10.4 式（笔记第 618 页，10-004）；与第 9 章 EM 的下界分解相同（笔记第 601–603 页）。EM 令 $q$ 等于精确后验；后验算不出来时，只能在一族简单分布里找最好的 $q$。两个槽位、噪声标准差 $1$ mm 的设定是本页的例子，后验和 $\ln p(x)$ 有闭式，便于核对。`],try:T`拖动 $m$ 和 $s$，看橙色线段何时最短；再点“q 对准右峰”预设。`,deeper:T`为什么叫“变分”：$\mathcal L$ 是函数 $q$ 的函数（泛函），在函数空间里找它的最大值就是变分问题（笔记第 610–618 页）。实际做法是限制 $q$ 的形式，把它变成普通的参数优化。`},
 {title:'平均场：用相互独立的分布去近似',p:[T`最常用的限制是让 $q$ 拆成几个独立因子的乘积：$q(\mathbf z)=\prod_jq_j(\mathbf z_j)$，称为平均场近似。可以证明，固定其他因子时最好的 $q_j$ 满足 $\ln q_j^\star=\mathbb E_{i\ne j}[\ln p(\mathbf x,\mathbf z)]+$ 常数（10.9 式）。`,T`看一个能算清楚的例子：真实分布是相关的二维高斯（绿色椭圆，两个方差都是 $1$，相关系数 $\rho$）。分解近似 $q_1(z_1)q_2(z_2)$ 的均值正确，但方差只有 $1-\rho^2$（红色圆），整体偏窄。若改为最小化 $\mathrm{KL}(p\Vert q)$，得到的方差是边缘方差 $1$（蓝色虚线圆），又会把概率放到 $p$ 很小的地方。`],example:{title:'例子：ρ = 0.8（笔记中的数值）',p:[T`协方差 $\begin{pmatrix}1&0.8\\0.8&1\end{pmatrix}$，精度矩阵 $\Lambda_{11}=\Lambda_{22}=25/9$。分解近似的方差 $\Lambda_{11}^{-1}=9/25=0.36$，标准差 $0.6$，而真实边缘标准差是 $1$（笔记第 624–625 页）。`,T`椭圆长轴方向的标准差 $\sqrt{1.8}=1.34$，短轴 $\sqrt{0.2}=0.45$。红色圆的半径 $0.6$ 介于两者之间，接近短轴而远小于长轴：沿长轴方向的不确定度被严重低估。`]},eq:[T`\ln q_j^\star(\mathbf z_j)=\mathbb E_{i\ne j}[\ln p(\mathbf x,\mathbf z)]+\text{const}`,T`q_1^\star(z_1)=\mathcal N\!\left(z_1\mid m_1,\ \Lambda_{11}^{-1}\right)`,T`m_1=\mu_1-\Lambda_{11}^{-1}\Lambda_{12}\left(\mathbb E[z_2]-\mu_2\right)`],terms:[T`PRML 10.9 式（笔记第 619–621 页，10-005）；二维高斯例子 10.10–10.15 式与图 10.2（笔记第 621–625 页，10-006、10-007）；$\mathrm{KL}(p\Vert q)$ 的结果是边缘分布，10.17 式（笔记第 625 页）。$q_1$、$q_2$ 是高斯并不是假设出来的，而是由 10.9 式推出的。`],try:T`把 $\rho$ 从 $0.8$ 调到 $0.95$，看红色圆缩小多少；再调到 $0$，三者重合。`,deeper:T`平均场近似通常会低估不确定度，这是它最需要记住的缺点。若某几个变量强相关，可以把它们放进同一个因子 $\mathbf z_j$（10.5 式允许 $\mathbf z_j$ 是向量，笔记第 619 页），代价是计算更复杂。`},
 {title:'KL(q‖p) 与 KL(p‖q)：锁定一个峰还是盖住全部',p:[T`KL 不对称。$\mathrm{KL}(q\Vert p)=\int q\ln(q/p)$：在 $p\approx0$ 的地方若 $q$ 不为 $0$，$\ln(q/p)$ 很大，所以 $q$ 必须躲开 $p$ 很小的区域。双峰之间的低谷正是这样的区域，结果 $q$ 只能贴住一个峰（红色）。`,T`$\mathrm{KL}(p\Vert q)=\int p\ln(p/q)$ 反过来：只要 $p$ 不为 $0$，$q$ 就不能太小，所以 $q$ 要盖住两个峰（蓝色虚线），在高斯族里就是匹配 $p$ 的均值和方差。它的均值落在两峰之间的低谷，那里的真实概率很小。`],example:{title:'例子：读数 x = 0.3 的双峰后验',p:[T`从左边出发（$m=-1.5$，$s=0.6$）最小化 $\mathrm{KL}(q\Vert p)$，停在左峰：$m=-1.11$，$s=0.48$，KL $=0.846$；从右边出发停在右峰：$m=1.24$，$s=0.47$，KL $=0.537$。两个都是局部最优，落在哪个取决于起点。从正中间出发还会停在一个横跨两峰的宽解（$m=0.20$，$s=1.12$，KL $=0.604$）。`,T`最小化 $\mathrm{KL}(p\Vert q)$：$m=0.25$，$s=1.27$，正是后验的均值和标准差。`]},eq:[T`\mathrm{KL}(q\Vert p)=\int q(z)\ln\frac{q(z)}{p(z\mid x)}\,dz`,T`\mathrm{KL}(p\Vert q)=\int p(z\mid x)\ln\frac{p(z\mid x)}{q(z)}\,dz`,T`\min_q\mathrm{KL}(p\Vert q):\ \ m=\mathbb E_p[z],\ \ s^2=\mathrm{var}_p[z]`],terms:[T`“$p\to0$ 时 $q$ 必须 $\to0$”的分析见笔记第 625–627 页（10-008）；双峰例子与图 10.3 见笔记第 627 页（10-009）：变分推断会集中到某一个峰，具体哪一个与初值有关。最后一行是高斯族中最小化 $\mathrm{KL}(p\Vert q)$ 的结果（一维的 10.17 式）。红线由本页从滑块位置出发做梯度下降得到。`],try:T`把起点 $m$ 从 $-1.5$ 慢慢拖到 $2$，看红线在哪里从左峰跳到右峰；再在更多参数里把读数 $x$ 调到 $-1$，看后验变成单峰。`,deeper:T`期望传播（EP，10.7 节）最小化的是 $\mathrm{KL}(p\Vert q)$ 一类的量，适合需要覆盖全部可能的场合；变分推断最小化 $\mathrm{KL}(q\Vert p)$。笔记第 627 页提醒：覆盖全部看似更全面，但均值可能落在概率很小的地方，不一定是更好的近似。`},
 {title:'轮流更新：每次只改一个因子',p:[T`10.9 式中 $q_1$ 的最优解依赖 $q_2$，反之亦然。做法是轮流更新：固定 $q_2$ 求最好的 $q_1$，再固定 $q_1$ 求最好的 $q_2$……每一步都让 $\mathrm{KL}(q\Vert p)$ 不增，直到不再变化。`,T`在二维高斯例子里（均值为 $0$，方差为 $1$），更新式化简为 $m_1\leftarrow\rho\,m_2$、$m_2\leftarrow\rho\,m_1$。从 $(-2,2)$ 出发，橙色折线沿坐标轴方向一步一步走向中心；$\rho$ 越大，椭圆越扁，走得越慢。`],example:{title:'例子：ρ = 0.8，从 (−2, 2) 出发',p:[T`第 1 次：$m_1=0.8\times2=1.6$；第 2 次：$m_2=0.8\times1.6=1.28$；第 3 次：$m_1=1.024$；第 4 次：$m_2=0.819$。每一轮（两次更新）距离缩小为 $\rho^2=0.64$ 倍。`,T`$\mathrm{KL}(q\Vert p)$ 从 $20.5$ 依次降为 $2.51$、$1.79$、$1.33$……最后收敛到 $-\tfrac12\ln(1-\rho^2)=0.511$，不是 $0$：分解近似永远画不出斜的椭圆。`]},eq:[T`m_1\leftarrow\mu_1-\Lambda_{11}^{-1}\Lambda_{12}\,(m_2-\mu_2)=\rho\,m_2`,T`m_2\leftarrow\mu_2-\Lambda_{22}^{-1}\Lambda_{21}\,(m_1-\mu_1)=\rho\,m_1`,T`\mathrm{KL}_{\min}=-\tfrac12\ln(1-\rho^2)`],terms:[T`轮流更新 10.13、10.15 式与“非奇异时唯一解是 $m=\mu$”见笔记第 623–624 页。化简为 $\rho\,m$（方差为 $1$ 时 $-\Lambda_{12}/\Lambda_{11}=\rho$）、每轮缩小 $\rho^2$ 以及最小 KL 的公式是本页推导，已用程序核对。用下界不下降来检查推导和程序，见笔记第 652 页。`],try:T`把更新次数 $k$ 从 $0$ 调到 $12$；再把 $\rho$ 调到 $0.95$，看要走多少步。`,deeper:T`这与高斯–赛德尔迭代解线性方程组完全相同。变量之间相关越强，坐标方向的更新越“绕远路”；这也是吉布斯采样（下一模块）在强相关时混合慢的原因。`},
 {title:'未知均值和精度：在两个因子之间来回',p:[T`传感器读数 $x_1,\dots,x_N$ 服从 $\mathcal N(\mu,\tau^{-1})$，均值 $\mu$ 和精度 $\tau$（方差的倒数）都未知。精确后验是正态–伽马分布（绿色等高线），$\mu$ 与 $\tau$ 相关：$\tau$ 越大，$\mu$ 的分布越窄，所以等高线上窄下宽。`,T`平均场取 $q(\mu)q(\tau)$：$q(\mu)$ 是高斯，$q(\tau)$ 是伽马分布，两者都是由 10.9 式推出的。从一个很差的初始猜测（红色，$\mathbb E[\tau]=12$）开始，奇数步更新 $q(\mu)$，偶数步更新 $q(\tau)$，红色等高线几步就落到绿色上。因为 $q$ 是“正放”的椭圆，它画不出上窄下宽的形状。`],example:{title:'例子：N = 10 个合成读数',p:[T`读数均值 $\bar x=1.297$。第 1 步 $q(\mu)$ 的均值跳到 $1.284$，但用了错误的 $\mathbb E[\tau]=12$，标准差只有 $0.091$；第 2 步 $\mathbb E[\tau]$ 修正为 $3.97$；再往后 $3.74$、$3.725$……收敛。`,T`收敛后 $\mathbb E[\tau]=3.72$，与精确后验相同；但 $\mu$ 的标准差 $q$ 给出 $0.163$，精确值是 $0.182$，低估约 $10\%$。`]},eq:[T`q(\mu)=\mathcal N(\mu\mid\mu_N,\lambda_N^{-1})`,T`\lambda_N=(\lambda_0+N)\,\mathbb E[\tau]`,T`\mu_N=\frac{\lambda_0\mu_0+N\bar x}{\lambda_0+N}`,T`q(\tau)=\mathrm{Gam}(\tau\mid a_N,b_N)`,T`a_N=a_0+\frac{N+1}{2}`,T`b_N=b_0+\tfrac12\,\mathbb E_\mu\Big[\lambda_0(\mu-\mu_0)^2`,T`\qquad+\sum_{n=1}^N(x_n-\mu)^2\Big]`],terms:[T`PRML 10.21–10.30 式（笔记第 631–635 页，10-011、10-012）；迭代过程与图 10.4（笔记第 635–636 页，10-013）。笔记指出书上 10.29 式有误，$a_N$ 应为 $a_0+(N+1)/2$（第 634 页）；10.33 式的分母应为 $N$ 而不是 $N-1$（第 638 页）。先验 $\mu_0=0$、$\lambda_0=a_0=b_0=0.1$ 与数据（真实均值 $1$、标准差 $0.5$）是本页设定。`],try:T`把更新次数 $k$ 从 $0$ 一步步调到 $8$；再用“N = 3”预设，看样本少时绿色和红色差多少。`,deeper:T`$\mathbb E[\tau]=3.72$ 对应标准差 $1/\sqrt{3.72}\approx0.52$，接近生成数据用的 $0.5$。样本越多，后验越集中，$\mu$ 与 $\tau$ 的相关越弱，分解近似也越准：$N=50$ 时两者的标准差是 $0.078$ 与 $0.080$。`}
];
quizBank.vi=[
 question(T`$\ln p(x)=-1.975$，某个 $q$ 的下界 $\mathcal L(q)=-2.640$，则 $\mathrm{KL}(q\Vert p)$ 是？`,[[T`$0.665$`,T`$\mathrm{KL}=\ln p(x)-\mathcal L(q)=-1.975+2.640$。`],[T`$4.615$`,T`这是两者绝对值之和，但 $\ln p$ 与 $\mathcal L$ 同号。`],[T`$-0.665$`,T`KL 不会是负数。`],[T`算不出来，必须先求后验`,T`由恒等式 10.2 直接相减即可。`]],0,T`用 $\ln p(x)=\mathcal L(q)+\mathrm{KL}(q\Vert p)$。`,T`第 1 步默认就是这个 $q$，看三个读数。`,{}),
 question(T`真实分布是方差为 $1$、相关系数 $\rho=0.8$ 的二维高斯，平均场近似 $q_1q_2$ 的标准差是？`,[[T`$1$`,T`这是边缘标准差，是 $\mathrm{KL}(p\Vert q)$ 的结果。`],[T`$0.8$`,T`与 $\rho$ 本身无关。`],[T`$0.36$`,T`这是方差 $1-\rho^2$，不是标准差。`],[T`$0.6$`,T`方差 $\Lambda_{11}^{-1}=1-\rho^2=0.36$，标准差 $0.6$（笔记第 624–625 页）。`]],3,T`$q_1$ 的方差是 $\Lambda_{11}^{-1}$。`,T`第 2 步的第二个读数。`,{}),
 question(T`后验有两个分得很开的峰，用高斯 $q$ 最小化 $\mathrm{KL}(q\Vert p)$，结果通常是？`,[[T`盖住两个峰，均值在中间`,T`这是最小化 $\mathrm{KL}(p\Vert q)$ 的特点。`],[T`精确等于后验`,T`单个高斯画不出两个峰。`],[T`贴住其中一个峰，具体哪个取决于初值`,T`$p\approx0$ 的低谷处 $q$ 必须接近 $0$（笔记第 627 页）。`],[T`方差趋于无穷`,T`那样 $q$ 会落在 $p\approx0$ 的地方，KL 很大。`]],2,T`想一想 $\ln(q/p)$ 在 $p\approx0$ 时有多大。`,T`拖动起点 $m$，看红线停在哪个峰。`,{m:-1.5,s:.6}),
 question(T`二维高斯例子中 $\rho=0.8$，先更新 $m_1$ 再更新 $m_2$ 算一轮；每轮之后 $m_2$ 变为原来的几倍？`,[[T`$0.8$`,T`这是一次更新的倍数；一轮有两次。`],[T`$0.64$`,T`$m_1=\rho m_2$，再 $m_2=\rho m_1=\rho^2m_2$。`],[T`$0.36$`,T`这是 $1-\rho^2$，是 $q$ 的方差。`],[T`$1$，均值不变`,T`均值会一步步走向 $(0,0)$。`]],1,T`把两条更新式连起来代入。`,T`$k=2$ 时 $m_2=1.28$，$k=4$ 时 $0.819$，比值是 $0.64$。`,{k:4}),
 question(T`未知均值和精度的例子中，与精确后验相比，平均场 $q(\mu)$ 给出的 $\mu$ 的标准差？`,[[T`偏大，因为近似更保守`,T`数值上 $0.163<0.182$。`],[T`完全相同`,T`$\mathbb E[\tau]$ 几乎相同，但 $\mu$ 的标准差不同。`],[T`取决于初值`,T`收敛后与初值无关。`],[T`偏小，因为忽略了 $\mu$ 与 $\tau$ 的相关`,T`平均场近似通常低估不确定度。`]],3,T`回想第 2 步红色圆和绿色椭圆的关系。`,T`把 $k$ 调到 $8$，比较第三个读数；再用“N = 3”预设。`,{k:8})
];
derivations.vi=[['恒等式 ln p = L + KL',T`\ln p(x)=\int q\ln\frac{p(x,z)}{q}\,dz+\int q\ln\frac{q}{p(z\mid x)}\,dz`,T`因为 $\int q\,dz=1$，$\ln p(x)=\int q\ln p(x)\,dz$；再把 $p(x)=p(x,z)/p(z\mid x)$ 代入并乘除 $q$ 即得（笔记第 618 页，及第 601–603 页）。`],['最优因子',T`\mathcal L=\int q_j\,\mathbb E_{i\ne j}[\ln p]\,d\mathbf z_j-\int q_j\ln q_j\,d\mathbf z_j+\text{const}`,T`右边是 $-\mathrm{KL}(q_j\Vert\tilde p)$ 加常数，其中 $\ln\tilde p=\mathbb E_{i\ne j}[\ln p]$，所以 $q_j=\tilde p$ 时最大，得 10.9 式（笔记第 619–621 页）。`],['二维高斯的 q₁',T`\ln q_1^\star=-\tfrac12\Lambda_{11}z_1^2+z_1\Lambda_{11}\{\mu_1-\Lambda_{11}^{-1}\Lambda_{12}(\mathbb E[z_2]-\mu_2)\}`,T`这是 $z_1$ 的二次式，所以 $q_1$ 是高斯，方差 $\Lambda_{11}^{-1}$，均值即花括号内的量（10.11–10.13 式，笔记第 622–623 页）。`],['方差为 1 时的化简',T`\Lambda=\frac{1}{1-\rho^2}\begin{pmatrix}1&-\rho\\-\rho&1\end{pmatrix}\ \Rightarrow\ m_1=\rho\,m_2`,T`$\Lambda_{11}^{-1}=1-\rho^2$；$\mathrm{KL}(q\Vert p)=\tfrac12(\mathbf m^{\mathsf T}\Sigma^{-1}\mathbf m-\ln(1-\rho^2))$，$\mathbf m=0$ 时为最小值。本页推导。`],['q(τ) 的形状参数',T`\ln q^\star(\tau)=\Big(a_0-1+\frac{N+1}{2}\Big)\ln\tau-b_N\tau+\text{const}`,T`$p(\tau)$ 贡献 $(a_0-1)\ln\tau$，$p(\mu\mid\tau)$ 贡献 $\tfrac12\ln\tau$，似然贡献 $\tfrac N2\ln\tau$，所以 $a_N=a_0+(N+1)/2$（笔记第 633–634 页）。`]];
assemblyConnections.vi=[
 {title:'两个槽位的零件定位',body:[T`零件可能放在两个槽位之一时，位置后验是双峰的。若用单个高斯做变分近似，它会锁定一个槽位并显得很有把握（第 3 步），另一个槽位的可能性被完全忽略。`,T`抓取前应检查是否存在多个解，例如从不同起点各算一次。这是教学推演。`],more:[['多次初始化',T`从不同的 $m$ 出发得到不同的局部最优，比较各自的 $\mathcal L$，取大的。`],['换成混合分布',T`让 $q$ 本身是两个高斯的混合，就能同时表示两个槽位，代价是计算更复杂。`]]},
 {title:'标定参数相关时，误差范围偏窄',body:[T`机械臂标定中，连杆长度与零位偏差常常强相关。平均场近似给出的每个参数的标准差会偏小（第 2 步），用它设定安全裕度会过于乐观。`,T`$\rho=0.95$ 时近似标准差只有真实边缘标准差的 $0.31$ 倍。这里的相关系数是假设值，未用真实标定数据验证。`],more:[['把相关参数放进同一个因子',T`10.5 式允许一个因子包含多个变量，强相关的参数一起建模就不会低估。`],['用采样核对',T`对关键参数，可用 MCMC（下一模块）抽样核对变分结果的不确定度。`]]},
 {title:'用下界检查推导和程序',body:[T`每次更新后 $\mathcal L(q)$ 都不应下降。若下降了，要么推导有错，要么程序有错（笔记第 652 页）。这比只看结果是否“合理”可靠得多。`,T`下界的变化小于某个阈值时就可以停止迭代。`],more:[['与 EM 的关系',T`EM 的 E 步令 $q$ 等于精确后验，使 KL 为 $0$；变分推断在后验算不出时退而求其次（笔记第 618 页）。`],['用下界比较模型',T`$\mathcal L$ 近似 $\ln p(x)$，可用来比较不同模型（笔记第 638–639 页，10.1.4 节）。`]]},
 {title:'同时估计读数偏差和噪声',body:[T`第 5 步就是一个简化的传感器标定：同时估计读数的均值 $\mu$ 和精度 $\tau$，并给出两者的不确定度。读数越多，红色等高线越小。`,T`真实传感器的噪声可能随时间变化或不服从高斯分布，需要另行检验。这是教学推演。`],more:[['精度与标准差',T`$\tau=1/\sigma^2$；$\mathbb E[\tau]=3.72$ 对应 $\sigma\approx0.52$ mm。`],['样本少时先验更重要',T`$N=3$ 时先验对结果影响明显，先验的选择要有依据。`]]},
 {title:'与采样方法的取舍',body:[T`变分推断是确定性近似：速度快、结果可复现，但近似分布的形式限制了精度，误差不会随计算时间增加而消失。MCMC 是随机近似：计算量大，但时间足够时可以任意接近精确结果（笔记第 609 页）。`,T`实时性要求高、模型很大时多用变分；需要准确的不确定度时多用采样。这一取舍是常见经验，不是定理。`],more:[['可以结合使用',T`先用变分推断得到大致位置，再用采样细化。`],['近似误差看不见',T`变分推断不会告诉你自己错了多少；第 5 步中 $\mu$ 的标准差偏小 $10\%$，单看 $q$ 是发现不了的。`]]}
];
// ---- Sampling and MCMC (PRML 11.1-11.3): Monte Carlo averages, rejection sampling, Metropolis, Gibbs, mixing between modes.
// One-dimensional target: part position z with p(z) = 0.6 N(-d/2, 0.5^2) + 0.4 N(d/2, 0.5^2); p~ is the same without normalisation.
const MC_W=[.6,.4],MC_S=.5;
const mcMeans=d=>[-d/2,d/2];
// Unnormalised target p~(z) = exp(-(z - mu)^2 / (2 s^2)) weighted, so Z_p = sqrt(2 pi) s.
function mcPt(z,d){const m=mcMeans(d);return MC_W[0]*gmmExpNeg(-((z-m[0])**2)/(2*MC_S*MC_S))+MC_W[1]*gmmExpNeg(-((z-m[1])**2)/(2*MC_S*MC_S))}
const MC_ZP=Math.sqrt(2*PI)*MC_S;
// Exact mean and variance of z under p, and P(z > 0).
function mcMoments(d){const m=mcMeans(d),mean=MC_W[0]*m[0]+MC_W[1]*m[1],ez2=MC_S*MC_S+MC_W[0]*m[0]**2+MC_W[1]*m[1]**2;return{mean,v:ez2-mean*mean}}
// Direct samples (pick a slot, then a normal): runs x L values.
function mcDirect(d,L,runs,seed){const out=[];for(let r=0;r<runs;r++){const g=rng(seed+3301+97*r),m=mcMeans(d),a=[];for(let l=0;l<L;l++){const k=g()<MC_W[0]?0:1;a.push(nnRound(m[k]+MC_S*normal(g)))}out.push(a)}return out}
// Running means of each run.
const mcRunning=a=>{let s=0;return a.map((v,i)=>(s+=v)/(i+1))};
// Rejection sampling with proposal q = N(0, sq^2): k = max p~/q on a fine grid (times 1.0001 for safety), then accept if u k q(z0) <= p~(z0).
function mcRejectK(d,sq){let k=0;for(let i=0;i<=4000;i++){const z=-8+16*i/4000;k=Math.max(k,mcPt(z,d)/(gmmExpNeg(-z*z/(2*sq*sq))/(sq*Math.sqrt(2*PI))))}return k*1.0001}
function mcReject(d,sq,n,seed){const k=mcRejectK(d,sq),g=rng(seed+4409),pts=[];for(let i=0;i<n;i++){const z=nnRound(sq*normal(g)),q=gmmExpNeg(-z*z/(2*sq*sq))/(sq*Math.sqrt(2*PI)),u=nnRound(g())*k*q;pts.push({z,u,acc:u<=mcPt(z,d)})}return{k,pts,rate:MC_ZP/k,acc:pts.filter(p=>p.acc).length/n}}
// Correlated 2-D Gaussian, unit variances, correlation rho: log density up to a constant.
const mcLp2=(z,rho)=>-(z[0]*z[0]-2*rho*z[0]*z[1]+z[1]*z[1])/(2*(1-rho*rho));
// Metropolis with an isotropic Gaussian proposal of standard deviation h (PRML 11.33).
function mcMetro2(rho,h,n,start,seed){const g=rng(seed+5507),path=[start.slice()],tried=[];let z=start.slice(),lp=mcLp2(z,rho),acc=0;
 for(let t=0;t<n;t++){const c=[nnRound(z[0]+h*normal(g)),nnRound(z[1]+h*normal(g))],lc=mcLp2(c,rho),u=nnRound(g()),ok=Math.log(Math.max(u,1e-300))<lc-lp;tried.push({c,ok});if(ok){z=c;lp=lc;acc++}path.push(z.slice())}
 return{path,tried,acc:acc/n}}
// Gibbs: z1 | z2 ~ N(rho z2, 1 - rho^2), then z2 | z1 (PRML 11.3); the path records both half-steps.
function mcGibbs2(rho,n,start,seed){const g=rng(seed+6607),sd=Math.sqrt(1-rho*rho),path=[start.slice()],full=[start.slice()];let z=start.slice();
 for(let t=0;t<n;t++){z=[nnRound(rho*z[1]+sd*normal(g)),z[1]];path.push(z.slice());z=[z[0],nnRound(rho*z[0]+sd*normal(g))];path.push(z.slice());full.push(z.slice())}
 return{path,full}}
// Sample statistics of a list of 2-D points: means, variances and correlation.
function mcStats2(pts){const n=pts.length,m=[0,1].map(i=>pts.reduce((s,p)=>s+p[i],0)/n),c=(i,j)=>pts.reduce((s,p)=>s+(p[i]-m[i])*(p[j]-m[j]),0)/n;return{m,v:[c(0,0),c(1,1)],r:c(0,1)/Math.sqrt(c(0,0)*c(1,1))}}
// Metropolis on the one-dimensional two-slot target.
function mcMetro1(d,h,n,z0,seed){const g=rng(seed+7703),zs=[z0];let z=z0,lp=Math.log(mcPt(z,d)),acc=0,sw=0;
 for(let t=0;t<n;t++){const c=nnRound(z+h*normal(g)),pc=mcPt(c,d),lc=pc>0?Math.log(pc):-Infinity,u=nnRound(g());if(Math.log(Math.max(u,1e-300))<lc-lp){if((c>0)!==(z>0))sw++;z=c;lp=lc;acc++}zs.push(z)}
 return{zs,acc:acc/n,switches:sw,right:zs.slice(1).filter(v=>v>0).length/n}}
// Exact P(z > 0) under the two-slot target.
function mcRightProb(d){const m=mcMeans(d),Phi=x=>{const t=x/Math.SQRT2;let s=0;const n=400,h=Math.abs(t)/n;for(let i=0;i<=n;i++)s+=(i===0||i===n?1:i%2?4:2)*gmmExpNeg(-((i*h)**2));s*=h/3*2/Math.sqrt(PI);return .5+.5*Math.sign(t)*s};return MC_W[0]*(1-Phi(-m[0]/MC_S))+MC_W[1]*(1-Phi(-m[1]/MC_S))}
const mcCache=new Map();
function mcCached(key,fn){if(mcCache.has(key))return mcCache.get(key);const v=fn();if(mcCache.size>60)mcCache.delete(mcCache.keys().next().value);mcCache.set(key,v);return v}
function mcmcPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const fill=(pts,col,op)=>'<polygon points="'+pts.map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+col+'" fill-opacity="'+op+'"/>';
 const n=Math.round(p.n),seed=state.seed;
 let f,h,legend='',r;
 if(step===0){
  const runs=mcCached(['direct',p.d,seed].join(),()=>mcDirect(p.d,2000,8,seed)).map(a=>mcRunning(a.slice(0,n))),mo=mcMoments(p.d),sd=Math.sqrt(mo.v),lo=mo.mean-Math.max(2.2*sd/Math.sqrt(3),...runs.map(a=>mo.mean-Math.min(...a.slice(2)))),hi=mo.mean+Math.max(2.2*sd/Math.sqrt(3),...runs.map(a=>Math.max(...a.slice(2))-mo.mean));
  f=frame(1,n,lo,hi,T`\text{样本数 }L`,T`\hat f=\tfrac1L\sum z^{(l)}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  const Ls=Array.from({length:200},(_,i)=>1+(n-1)*i/199);
  h+=fill([...Ls.map(L=>[X(L),Y(mo.mean+2*sd/Math.sqrt(L))]),...Ls.slice().reverse().map(L=>[X(L),Y(mo.mean-2*sd/Math.sqrt(L))])],blue,.1);
  h+=polyline([[X(1),Y(mo.mean)],[X(n),Y(mo.mean)]],ink,1.6,'6 4');
  runs.forEach((a,k)=>{h+=polyline(a.map((v,i)=>[X(i+1),Y(v)]),k===0?orange:muted,k===0?2.4:1.1)});h+='</g>';
  legend=legendItem(T`真实均值 $\mathbb E[z]$`,ink,'dashed')+legendItem('第 1 组样本的累计平均',orange)+legendItem('另外 7 组',muted)+'<span>'+rich(T`浅蓝带：$\mathbb E[z]\pm2\sigma/\sqrt L$`)+'</span>';
  const est=runs.map(a=>a[n-1]),spread=Math.sqrt(est.reduce((s,v)=>s+(v-mo.mean)**2,0)/est.length);
  r=readout(T`真实均值 / 第 1 组估计（$L=${n}$）`,T`${fmt(mo.mean,3)}\ /\ ${fmt(est[0],3)}`)+readout(T`理论标准差 $\sigma/\sqrt L$`,fmt(sd/Math.sqrt(n),3))+readout('8 组估计与真值的均方根偏差',fmt(spread,3));
  return{f,h,legend,r};
 }
 if(step===1){
  const R=mcCached(['rej',p.d,p.sq,n,seed].join(),()=>mcReject(p.d,p.sq,n,seed)),lo=-4.5,hi=4.5,zs=Array.from({length:301},(_,i)=>lo+(hi-lo)*i/300),kq=z=>R.k*gmmExpNeg(-z*z/(2*p.sq*p.sq))/(p.sq*Math.sqrt(2*PI)),top=Math.max(...zs.map(kq))*1.08;
  f=frame(lo,hi,0,top,T`z\,/\,\mathrm{mm}`,T`u`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=fill([[X(lo),Y(0)],...zs.map(z=>[X(z),Y(mcPt(z,p.d))]),[X(hi),Y(0)]],teal,.14);
  h+=R.pts.map(q=>q.acc?'':dot(fmt(X(q.z),2),fmt(Y(q.u),2),2.4,muted,.55)).join('')+R.pts.map(q=>q.acc?dot(fmt(X(q.z),2),fmt(Y(q.u),2),2.8,blue,.9):'').join('');
  h+=polyline(zs.map(z=>[X(z),Y(mcPt(z,p.d))]),teal,2.4)+polyline(zs.map(z=>[X(z),Y(kq(z))]),purple,2.2,'7 4')+'</g>';
  legend=legendItem(T`目标 $\tilde p(z)$（未归一化）`,teal)+legendItem(T`包络 $k\,q(z)$`,purple,'dashed')+legendItem('接受的点',blue,'point')+legendItem('拒绝的点',muted,'point');
  r=readout(T`提议标准差 $\sigma_q$ / 常数 $k$`,T`${fmt(p.sq,2)}\ /\ ${fmt(R.k,2)}`)+readout(T`理论接受率 $Z_p/k$`,T`${fmt(100*R.rate,1)}\%`)+readout(T`这 ${n} 个点的接受率`,T`${fmt(100*R.acc,1)}\%`);
  return{f,h,legend,r};
 }
 if(step===2||step===3){
  const rho=p.rho,start=[p.z0,p.z0],ell=c=>Array.from({length:121},(_,i)=>{const t=2*PI*i/120,u=c*Math.sqrt(1+rho)*Math.cos(t)/Math.SQRT2,w=c*Math.sqrt(1-rho)*Math.sin(t)/Math.SQRT2;return[u+w,u-w]});
  f=frame(-3.5,3.5,-3.5,3.5,T`z_1`,T`z_2`,true);const {X,Y}=f,P=pts=>pts.map(q=>[X(q[0]),Y(q[1])]);h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=fill(P(ell(2)),teal,.08)+polyline(P(ell(1)),teal,2.2)+polyline(P(ell(2)),teal,1.4);
  if(step===2){
   const M=mcCached(['mh2',rho,p.h,n,p.z0,seed].join(),()=>mcMetro2(rho,p.h,n,start,seed)),st=mcStats2(M.path.slice(1));
   h+=M.tried.map(q=>q.ok?'':dot(fmt(X(q.c[0]),2),fmt(Y(q.c[1]),2),2.2,red,.45)).join('')+polyline(P(M.path),orange,1.4)+M.path.map(q=>dot(fmt(X(q[0]),2),fmt(Y(q[1]),2),2.4,orange,.8)).join('')+dot(fmt(X(start[0]),2),fmt(Y(start[1]),2),5,ink)+'</g>';
   legend=legendItem(T`目标 $p(\mathbf z)$（1、2 倍标准差）`,teal)+legendItem('链的轨迹（接受的位置）',orange)+legendItem('被拒绝的提议',red,'point')+legendItem('起点',ink,'point');
   r=readout(T`步长 $h$ / 最窄方向标准差 $\sqrt{1-\rho}$`,T`${fmt(p.h,2)}\ /\ ${fmt(Math.sqrt(1-rho),2)}`)+readout('接受率',T`${fmt(100*M.acc,1)}\%`)+readout(T`样本均值（真值 $0,0$）`,T`(${fmt(st.m[0],2)},\ ${fmt(st.m[1],2)})`);
  }else{
   const G=mcCached(['gibbs',rho,n,p.z0,seed].join(),()=>mcGibbs2(rho,n,start,seed)),st=mcStats2(G.full.slice(1)),show=G.path.slice(0,Math.min(G.path.length,2*Math.min(n,60)+1));
   h+=G.full.map(q=>dot(fmt(X(q[0]),2),fmt(Y(q[1]),2),2.4,blue,.55)).join('')+polyline(P(show),orange,1.6)+dot(fmt(X(start[0]),2),fmt(Y(start[1]),2),5,ink)+'</g>';
   legend=legendItem(T`目标 $p(\mathbf z)$`,teal)+legendItem('前 60 轮的折线（先横后竖）',orange)+legendItem('每轮结束时的样本',blue,'point')+legendItem('起点',ink,'point');
   r=readout(T`条件标准差 $\sqrt{1-\rho^2}$ / 长轴 $\sqrt{1+\rho}$`,T`${fmt(Math.sqrt(1-rho*rho),2)}\ /\ ${fmt(Math.sqrt(1+rho),2)}`)+readout(T`近似独立需间隔约 $(L/l)^2$ 轮`,fmt(1/(1-rho),1))+readout(T`样本均值 / 相关系数（真值 $0,0$ / $${fmt(rho,2)}$）`,T`(${fmt(st.m[0],2)},\ ${fmt(st.m[1],2)})\ /\ ${fmt(st.r,2)}`);
  }
  return{f,h,legend,r};
 }
 const M=mcCached(['mh1',p.d,p.h,n,p.z0,seed].join(),()=>mcMetro1(p.d,p.h,n,p.z0,seed)),m=[-p.d/2,p.d/2],lo=Math.min(-4,...M.zs),hi=Math.max(4,...M.zs);
 f=frame(0,n,lo,hi,T`\text{步数 }t`,T`z^{(t)}\,/\,\mathrm{mm}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 h+=fill([[X(0),Y(0)],[X(n),Y(0)],[X(n),Y(hi)],[X(0),Y(hi)]],blue,.05)+m.map(v=>polyline([[X(0),Y(v)],[X(n),Y(v)]],teal,1.4,'6 4')).join('')+polyline(M.zs.map((v,t)=>[X(t),Y(v)]),orange,1.3)+'</g>';
 legend=legendItem('链的位置',orange)+legendItem('两个槽位的中心',teal,'dashed')+'<span>'+rich(T`浅色区域：$z>0$（右槽）`)+'</span>';
 r=readout(T`步长 $h$ / 接受率`,T`${fmt(p.h,2)}\ /\ ${fmt(100*M.acc,1)}\%`)+readout('在两槽之间跳转的次数',String(M.switches))+readout('落在右槽的比例：链 / 真实',T`${fmt(M.right,3)}\ /\ ${fmt(mcRightProb(p.d),3)}`);
 return{f,h,legend,r};
}
defaults.mcmc={n:300,h:.3,rho:.9,sq:1.5,d:3,z0:-2};
topics.mcmc={name:'采样与 MCMC',source:'PDF 第 720–772 页',steps:['蒙特卡洛：用样本平均代替积分','拒绝采样','Metropolis：随机游走','吉布斯采样','多峰与混合'],};
state.params.mcmc=structuredClone(defaults.mcmc);
controlSpecs.mcmc=[['n','样本数 / 步数',10,2000,10,0,''],['h','提议的步长 $h$',.05,3,.05,2,''],['rho','相关系数 $\\rho$',0,.95,.01,2,''],['sq','拒绝采样提议的标准差 $\\sigma_q$',1,4,.05,2,''],['d','两个槽位的距离 $d$',0,5,.1,1,''],['z0','起点',-3,3,.1,1,'']];
presetBank.mcmc=[['步长 h = 1',{h:1}],['ρ = 0.5',{rho:.5}],['2000 步',{n:2000}]];
lessons.mcmc=[
 {title:'蒙特卡洛：用样本平均代替积分',p:[T`很多量是期望 $\mathbb E[f]=\int f(z)p(z)\,dz$，积分算不出来时，就从 $p(z)$ 抽 $L$ 个样本，用平均值 $\hat f=\frac1L\sum f(z^{(l)})$ 代替。$\hat f$ 是无偏的，方差是 $\mathrm{var}[f]/L$：样本数翻 $4$ 倍，误差才减半。`,T`这里用变分推断模块的“两个槽位”分布：零件位置 $z$ 以 $0.6$ 的概率在左槽、$0.4$ 在右槽。图中 $8$ 组独立样本的累计平均都在向真实均值靠拢，浅蓝带是 $\pm2$ 倍理论标准差。这一步的样本是直接按“先选槽、再加高斯噪声”抽的；后面几步讨论分布复杂、不能直接抽时怎么办。`],example:{title:'例子：平均位置 E[z] = −0.3 mm',p:[T`$\mathbb E[z]=0.6\times(-1.5)+0.4\times1.5=-0.3$，$\sigma=1.55$。第 1 组样本的累计平均：$L=10$ 时 $-1.18$，$100$ 时 $-0.41$，$1000$ 时 $-0.33$，$2000$ 时 $-0.32$。`,T`$L=300$ 时理论标准差 $1.55/\sqrt{300}=0.090$；$8$ 组估计在 $-0.44$ 到 $-0.18$ 之间，与此相符。`]},eq:[T`\mathbb E[f]=\int f(z)\,p(z)\,dz`,T`\mathbb E[f]\approx\hat f=\frac1L\sum_{l=1}^Lf(z^{(l)})`,T`\mathbb E[\hat f]=\mathbb E[f],\qquad\mathrm{var}[\hat f]=\frac1L\,\mathrm{var}[f]`],terms:[T`PRML 11.1–11.3 式（笔记第 720–723 页，11-002、11-003）。笔记还提醒：精度取决于“有效”样本数，样本之间相关时需要更多样本（第 723–724 页，11-004）。两个槽位的分布与变分推断模块相同，是本页的例子。`],try:T`把样本数从 $10$ 拖到 $2000$，看 $8$ 条线怎样收拢；再看第三个读数是否接近第二个。`,deeper:T`误差 $\propto1/\sqrt L$ 与维数无关，这是蒙特卡洛的长处。难点在于高维、复杂的 $p(z)$ 很难直接抽出独立样本，这正是本章其余部分要解决的问题。`},
 {title:'拒绝采样：撒点，留下落在曲线下的',p:[T`只知道未归一化的 $\tilde p(z)$ 时，找一个容易抽样的提议分布 $q(z)$ 和常数 $k$，使 $kq(z)\ge\tilde p(z)$ 处处成立（紫色虚线盖住绿色）。先从 $q$ 抽 $z_0$，再在 $[0,kq(z_0)]$ 上均匀抽 $u_0$：点落在绿色曲线下就接受（蓝点），否则拒绝（灰点）。接受的点的 $z$ 恰好服从 $p(z)$。`,T`接受率是绿色面积与紫色面积之比 $Z_p/k$。$q$ 太窄或太宽，$k$ 都要变大，浪费的点就多。维数高时问题更严重：即使 $q$ 只比 $p$ 宽 $1\%$，$1000$ 维时 $k=1.01^{1000}\approx2\times10^4$，两万个点才接受一个。`],example:{title:'例子：提议标准差 1.5',p:[T`$k=3.96$，$Z_p=\sqrt{2\pi}\times0.5=1.25$，理论接受率 $31.7\%$；图中 $300$ 个点接受了 $91$ 个（$30.3\%$）。`,T`$\sigma_q=1$ 时 $k=6.74$，接受率 $18.6\%$；$\sigma_q=4$ 时 $19.4\%$。`]},eq:[T`p(z)=\frac{\tilde p(z)}{Z_p},\qquad\tilde p(z)\le k\,q(z)`,T`p(\text{接受})=\int\frac{\tilde p(z)}{kq(z)}\,q(z)\,dz=\frac{Z_p}{k}`],terms:[T`PRML 11.13–11.14 式（笔记第 730–731 页，11-012，含“接受的样本服从 $p$”的证明）；高维时 $k$ 随维数指数增长、$1.01^{1000}\approx20959$ 的例子见笔记第 739–740 页（11-016）。本页的 $k$ 在 $[-8,8]$ 的细网格上取 $\tilde p/q$ 的最大值再放大 $0.01\%$。`],try:T`在更多参数中拖动 $\sigma_q$，找接受率最高的位置；再把两个槽位的距离 $d$ 调大。`,deeper:T`拒绝采样每次都从头抽，样本相互独立，这是优点；代价是需要一个处处盖住 $\tilde p$ 的 $q$，而且维数一高就几乎抽不到样本。MCMC 换了思路：不再要求盖住，而是让样本一步一步“走”过去。`},
 {title:'Metropolis：走一步，看看要不要留下',p:[T`从当前位置 $\mathbf z^{(\tau)}$ 出发，按对称的提议分布（这里是步长 $h$ 的高斯）随机试走一步到 $\mathbf z^\ast$。若新位置的密度更高就一定接受；更低时以概率 $\tilde p(\mathbf z^\ast)/\tilde p(\mathbf z^{(\tau)})$ 接受，否则留在原地，并把原地再记一次。只用到 $\tilde p$ 的比值，不需要 $Z_p$。`,T`链走够久之后，各处出现的频率与 $p$ 成正比。步长是关键：太小，几乎每步都被接受，但走得极慢；太大，大多跳到密度低处被拒绝，原地不动。目标是相关系数 $\rho$ 的二维高斯时，书上建议步长与最窄方向的标准差 $\sqrt{1-\rho}$ 同一量级。`],example:{title:'例子：ρ = 0.9，从 (−2, −2) 出发走 300 步',p:[T`$h=0.1$：接受率 $88\%$，但样本均值 $(-1.71,-1.89)$，几乎没离开起点。$h=0.3$：接受率 $70\%$，均值 $(-0.46,-0.40)$。`,T`$h=1$：接受率 $29\%$，均值 $(-0.01,-0.11)$。$h=3$：接受率只有 $6.7\%$，红点遍布椭圆外。`]},eq:[T`A(\mathbf z^\ast,\mathbf z^{(\tau)})=\min\!\left(1,\ \frac{\tilde p(\mathbf z^\ast)}{\tilde p(\mathbf z^{(\tau)})}\right)`,T`p(\mathbf z)\,T(\mathbf z,\mathbf z')=p(\mathbf z')\,T(\mathbf z',\mathbf z)`],terms:[T`Metropolis 接受率 11.33 式与“拒绝时把原样本再记一次”见笔记第 759–762 页（11-030）；细致平衡（第二行）保证 $p$ 是稳态分布，提议不对称时用 Metropolis–Hastings 的 11.44 式（笔记第 764–765 页，11-035）。随机游走走过的距离只按 $\sqrt\tau$ 增长（第 763–764 页，11-031）；步长取最窄方向标准差的量级（第 766 页，11-036）。起点在低密度处时要丢掉开头一段（预热，第 762 页）。`],try:T`把步长 $h$ 从 $0.1$ 拖到 $3$，同时看接受率和样本均值；再点“2000 步”预设。`,deeper:T`相邻样本高度相关，所以 $300$ 步远不等于 $300$ 个独立样本。常见做法是每隔若干步取一个样本，笔记给出的经验间隔是 $(\sigma_{\max}/\sigma_{\min})^2$ 的量级（第 766 页）。`},
 {title:'吉布斯采样：一次只动一个坐标',p:[T`吉布斯采样轮流从条件分布中抽样：固定 $z_2$，从 $p(z_1\mid z_2)$ 抽新的 $z_1$；再固定 $z_1$，从 $p(z_2\mid z_1)$ 抽新的 $z_2$。不需要调步长，也不会被拒绝，它相当于接受率恒为 $1$ 的 Metropolis–Hastings。`,T`对相关系数 $\rho$ 的二维高斯，$p(z_1\mid z_2)=\mathcal N(\rho z_2,\,1-\rho^2)$。轨迹只能横着走、竖着走（橙色折线），每一步的长度约为条件标准差 $l=\sqrt{1-\rho^2}$，而分布沿长轴伸展到 $L=\sqrt{1+\rho}$。$\rho$ 越接近 $1$，椭圆越细长，阶梯越碎，走遍整个分布越慢。`],example:{title:'例子：ρ = 0.9，300 轮',p:[T`条件标准差 $l=0.44$，长轴 $L=1.38$，$(L/l)^2=10$：大约每 $10$ 轮才得到一个近似独立的样本。$300$ 轮的样本均值 $(-0.16,-0.15)$，相关系数 $0.92$。`,T`$\rho=0.5$ 时 $(L/l)^2=2$；$\rho=0.95$ 时 $20$。`]},eq:[T`z_1^{(\tau+1)}\sim p\big(z_1\mid z_2^{(\tau)}\big)`,T`z_2^{(\tau+1)}\sim p\big(z_2\mid z_1^{(\tau+1)}\big)`,T`p(z_1\mid z_2)=\mathcal N\big(z_1\mid\rho z_2,\ 1-\rho^2\big)`,T`(L/l)^2=\frac{1+\rho}{1-\rho^2}=\frac1{1-\rho}`],terms:[T`吉布斯采样 11.46–11.48 式与“每步都是 $p$ 的有效样本”的论证见笔记第 766–768 页（11-037）；它是接受率为 $1$ 的 MH（第 767–768 页）；步长约为 $l$、近似独立需约 $(L/l)^2$ 步，笔记注明这是经验结果（第 768–769 页，11-038）。条件分布的公式与 $1/(1-\rho)$ 的化简是本页按方差为 $1$ 的情形写出的。`],try:T`把 $\rho$ 从 $0.5$ 调到 $0.95$，看阶梯变碎；与变分推断第 4 步的“轮流更新”比较：吉布斯是抽样，那里是取均值。`,deeper:T`强相关时可以旋转坐标去掉相关，或者把相关的变量放在一起抽（块吉布斯，笔记第 771 页）。过松弛（over-relaxation）让新样本落到均值另一侧，减少来回打转（第 769–770 页）。`},
 {title:'多峰与混合：链会被困在一个峰里',p:[T`回到“两个槽位”的一维分布。两个峰之间的低谷密度极低，小步长的 Metropolis 很难跨过去：链可能几百步都待在左槽，统计出来的“在右槽的概率”严重偏低，而单看轨迹并不会报错。`,T`步长加大后，跳跃更频繁，比例接近真实的 $0.40$，但接受率下降。槽位靠得越近（$d$ 越小），越容易混合。实际中常从多个起点各跑一条链，比较结果是否一致。`],example:{title:'例子：从 −2 出发走 2000 步',p:[T`$h=0.3$：接受率 $81\%$，只跳转 $5$ 次，在右槽的比例 $0.066$（真实 $0.400$）。`,T`$h=1$：跳转 $66$ 次，比例 $0.304$；$h=2$：跳转 $174$ 次，比例 $0.365$，接受率 $39\%$。`]},eq:[T`\frac1T\sum_{t=1}^T\mathbb 1\big[z^{(t)}>0\big]`,T`\qquad\xrightarrow{T\to\infty}\ P(z>0)=0.400`,T`A=\min\!\left(1,\ \frac{\tilde p(z^\ast)}{\tilde p(z^{(t)})}\right)`],terms:[T`“$T\to\infty$”只有在链能到达所有区域（可遍历）时才成立（笔记第 764 页，11-033）。变分推断面对多峰时会锁定一个峰（变分推断第 3 步），MCMC 理论上不会，但有限步数下同样可能只看到一个峰。真实比例 $0.400$ 由正态分布函数算出；链的数字由本页程序给出。`],try:T`点“2000 步”预设，把步长 $h$ 从 $0.3$ 拖到 $2$；再在更多参数中把起点改到 $+2$，或把距离 $d$ 调到 $1$。`,deeper:T`针对多峰的改进有并行回火、哈密顿蒙特卡洛等（本页未实现）。书中的切片采样（11.4 节）可以自动调整步长（笔记第 771–773 页）。`}
];
quizBank.mcmc=[
 question(T`用 $L$ 个独立样本的平均估计 $\mathbb E[f]$，要把标准差减半，$L$ 需要变为原来的几倍？`,[[T`$2$ 倍`,T`标准差 $\propto1/\sqrt L$，$2$ 倍只缩小到 $0.71$。`],[T`$4$ 倍`,T`$\mathrm{var}[\hat f]=\mathrm{var}[f]/L$，标准差 $\propto1/\sqrt L$。`],[T`$\sqrt2$ 倍`,T`方向反了。`],[T`与 $L$ 无关`,T`11.3 式中有 $1/L$。`]],1,T`看 $\mathrm{var}[\hat f]$ 与 $L$ 的关系。`,T`比较 $L=300$ 与 $L=1200$ 时的第二个读数。`,{}),
 question(T`拒绝采样中 $Z_p=1.25$、$k=3.96$，理论接受率约为？`,[[T`$3.16$`,T`接受率不会超过 $1$。`],[T`$100\%$`,T`只有 $kq=\tilde p$ 时才是。`],[T`$31.7\%$`,T`$Z_p/k=1.25/3.96$（11.14 式）。`],[T`$1/k=25\%$`,T`还要乘上 $Z_p$。`]],2,T`接受率是两条曲线下面积之比。`,T`第 2 步默认参数的第二个读数。`,{}),
 question(T`Metropolis 算法中，若试走的新位置密度比当前低一半，会怎样？`,[[T`一定拒绝`,T`那样链永远不会走向低密度处，样本分布就错了。`],[T`以 $0.5$ 的概率接受，否则留在原地并再记一次当前位置`,T`$A=\min(1,0.5)$（11.33 式）。`],[T`一定接受`,T`只有密度不降时才一定接受。`],[T`丢弃这一步，不记录任何样本`,T`拒绝时要把当前位置再记一次（笔记第 760 页）。`]],1,T`看接受率公式。`,T`把步长调大，红点（被拒绝的提议）大多在椭圆外。`,{}),
 question(T`对 $\rho=0.9$ 的二维高斯做吉布斯采样，为什么比 $\rho=0.5$ 慢？`,[[T`条件分布更难抽样`,T`两种情况都是一维高斯。`],[T`接受率更低`,T`吉布斯采样的接受率恒为 $1$。`],[T`每步只能沿坐标轴移动约 $\sqrt{1-\rho^2}$，而分布沿斜的长轴伸展`,T`近似独立约需 $(L/l)^2=1/(1-\rho)$ 轮：$10$ 对 $2$（笔记第 768–769 页）。`],[T`起点离均值更远`,T`两种情况起点相同。`]],2,T`比较条件标准差和长轴长度。`,T`看第二个读数随 $\rho$ 的变化。`,{}),
 question(T`两个槽位分开很远时，小步长 Metropolis 跑 2000 步，在右槽的比例只有 $0.066$（真实 $0.40$），最可能的原因是？`,[[T`接受率太低`,T`小步长时接受率高达 $81\%$。`],[T`细致平衡不成立`,T`算法本身满足细致平衡，问题出在有限步数。`],[T`真实概率算错了`,T`$0.400$ 可以直接由正态分布函数算出。`],[T`链很少跨过两峰之间的低谷，还没有混合好`,T`$2000$ 步只跳转了 $5$ 次。`]],3,T`数一数轨迹在两槽之间跳了几次。`,T`把步长调到 $2$，看比例和跳转次数。`,{n:2000})
];
derivations.mcmc=[['样本平均的方差',T`\mathrm{var}[\hat f]=\frac1{L^2}\sum_{l=1}^L\mathrm{var}[f(z^{(l)})]=\frac1L\,\mathrm{var}[f]`,T`样本独立，交叉项的协方差为 $0$（笔记第 722–723 页）。`],['拒绝采样得到 p',T`\frac{q(z)\,\frac{\tilde p(z)}{kq(z)}}{\int q(z)\frac{\tilde p(z)}{kq(z)}\,dz}=\frac{\tilde p(z)/k}{Z_p/k}=p(z)`,T`分子是“抽到 $z$ 且被接受”的密度，分母是总接受率（笔记第 730–731 页）。`],['Metropolis 满足细致平衡',T`p(\mathbf z)\,q(\mathbf z'\mid\mathbf z)\min\!\Big(1,\frac{p(\mathbf z')}{p(\mathbf z)}\Big)=q(\mathbf z'\mid\mathbf z)\min\big(p(\mathbf z),p(\mathbf z')\big)`,T`右边对 $\mathbf z$、$\mathbf z'$ 对称（$q$ 对称），所以 $p(\mathbf z)T(\mathbf z,\mathbf z')=p(\mathbf z')T(\mathbf z',\mathbf z)$（笔记第 760–761、765 页）。`],['吉布斯是接受率为 1 的 MH',T`\frac{p(\mathbf z^\ast)\,p(z_k\mid\mathbf z_{\setminus k})}{p(\mathbf z)\,p(z_k^\ast\mid\mathbf z_{\setminus k})}=\frac{p(\mathbf z_{\setminus k})}{p(\mathbf z_{\setminus k})}=1`,T`提议 $q=p(z_k^\ast\mid\mathbf z_{\setminus k})$ 只改第 $k$ 个分量，$\mathbf z_{\setminus k}$ 不变（PRML 11.49 式，笔记第 767–768 页）。`],['二维高斯的条件分布',T`p(z_1\mid z_2)\propto\exp\!\Big(-\frac{z_1^2-2\rho z_1z_2}{2(1-\rho^2)}\Big)\ \Rightarrow\ \mathcal N(\rho z_2,\,1-\rho^2)`,T`对 $z_1$ 配方即得；一般情形见 PRML 2.81–2.82 式。`]];
assemblyConnections.mcmc=[
 {title:'用仿真估计装配成功率',body:[T`装配成功率是一个期望：$\mathbb E[\mathbb 1(\text{成功})]$。在仿真中随机抽取零件公差和定位误差，统计成功比例，就是第 1 步的蒙特卡洛估计。`,T`要把成功率估计到 $\pm1\%$（两倍标准差），成功率约 $90\%$ 时需要约 $3600$ 次仿真。仿真模型本身是否可信需要另行验证；这是教学推演。`],more:[['样本数怎么定',T`标准差 $\sqrt{p(1-p)/L}$；$p=0.9$、$L=3600$ 时为 $0.005$。`],['稀有失败',T`失败率很低时，直接抽样很难见到失败，需要重要性采样等方法（PRML 11.1.4）。`]]},
 {title:'从复杂的误差分布中抽样',body:[T`实测的定位误差分布往往不是高斯（例如两个工位各有偏差）。只要能写出未归一化的密度，就能用拒绝采样或 MCMC 抽样，作为仿真的输入。`,T`这里的两槽分布是假设的；实际分布需要从测量数据估计。`],more:[['拒绝采样何时可用',T`维数低（一两维）、能找到盖住目标的 $q$ 时最简单，样本独立。`],['维数高时',T`改用 MCMC，并检查接受率和混合情况。`]]},
 {title:'标定参数的后验抽样',body:[T`机械臂标定的参数后验通常没有闭式。用 Metropolis 抽样，可以得到参数的均值和不确定度，再传递到末端位置误差。`,T`参数强相关时（第 3、4 步的细长椭圆）链混合很慢，需要更长的链或重新参数化。这是教学推演。`],more:[['步长怎么调',T`先粗跑一段，调 $h$ 使接受率落在常见的 $20\%$ 到 $50\%$ 之间（经验做法，非定理）。`],['预热与间隔',T`丢掉开头一段，再每隔若干步取一个样本（笔记第 761–762 页）。`]]},
 {title:'检查链是否混合',body:[T`第 5 步说明：链的轨迹看起来“正常”，结果却可能严重偏差。实用的检查包括：从不同起点跑多条链，比较各自的统计量；画轨迹图看是否在各区域之间来回。`,T`这些检查只能发现问题，不能证明已经收敛。`],more:[['多条链',T`若各链的均值差别远大于链内的波动，说明还没有混合。`],['与变分推断对比',T`变分推断会锁定一个峰；MCMC 有限步数下也可能只看到一个峰。`]]},
 {title:'与变分推断和 ICM 的关系',body:[T`吉布斯采样“每次只动一个坐标”的结构，与变分推断的轮流更新、图模型模块中的 ICM 去噪完全相同。区别在于：ICM 每次取最优值，变分推断更新分布的参数，吉布斯从条件分布中抽样。`,T`抽样保留了不确定性，代价是需要很多步。`],more:[['ICM 与吉布斯',T`把吉布斯的“抽样”换成“取最可能的值”就是 ICM（笔记第 771 页）。`],['马尔可夫毯',T`在图模型中，$p(z_k\mid\mathbf z_{\setminus k})$ 只依赖 $z_k$ 的马尔可夫毯，计算很便宜（笔记第 771 页）。`]]}
];
// ---- Kalman filter for a linear dynamical system (PRML 13.3, 13.3.1).
// Hidden position z_n (mm) follows a random walk z_n = z_{n-1} + w_n, w_n ~ N(0, Gamma); readings x_n = z_n + v_n, v_n ~ N(0, Sigma) (PRML 13.75-13.77 with A = C = 1).
const KF_N=40,KF_Z1SD=3;
// Standard normal draws are fixed per seed and only scaled by the parameters, so changing a noise level keeps the same random shapes.
function kfData(p,seed){const r=rng(seed+1316),z=[],x=[];let cur=0;for(let n=0;n<KF_N;n++){const w=nnRound(normal(r)),v=nnRound(normal(r));cur=n===0?KF_Z1SD*w:cur+p.q*w;z.push(cur);x.push(cur+p.r*v)}return{z,x}}
// Kalman filter with assumed process variance gammaF and the true Sigma; the first step updates the prior N(0, s0^2) directly.
function kfFilter(x,gammaF,sigma,v0){const rows=[];let mu=0,V=v0;for(let n=0;n<x.length;n++){const muP=mu,P=n===0?v0:V+gammaF,K=P/(P+sigma),innov=x[n]-muP;mu=muP+K*innov;V=(1-K)*P;rows.push({prevMu:n===0?0:rows[n-1].mu,prevV:n===0?v0:rows[n-1].V,muP,P,K,innov,mu,V})}return rows}
// Steady state for A = C = 1: P solves P^2 - Gamma P - Gamma Sigma = 0 (this page's derivation from 13.88, 13.90, 13.92).
function kfSteady(gamma,sigma){const P=(gamma+Math.sqrt(gamma*gamma+4*gamma*sigma))/2,K=P/(P+sigma);return{P,K,V:(1-K)*P}}
// Long-run error variance of a fixed gain K applied to the true system: E = ((1-K)^2 Gamma + K^2 Sigma) / (1 - (1-K)^2) (this page's derivation).
const kfErrVar=(K,gamma,sigma)=>((1-K)**2*gamma+K*K*sigma)/(1-(1-K)**2);
const kfCache=new Map();
function kfRun(p,seed){const key=[p.q,p.r,p.s0,p.logqf,seed].join();if(kfCache.has(key))return kfCache.get(key);const data=kfData(p,seed),gamma=p.q*p.q,sigma=p.r*p.r,gammaF=gamma*10**p.logqf,rows=kfFilter(data.x,gammaF,sigma,p.s0*p.s0),rms=a=>Math.sqrt(a.reduce((s,v)=>s+v*v,0)/a.length),run={data,rows,gamma,sigma,gammaF,rawRms:rms(data.x.map((v,i)=>v-data.z[i])),filtRms:rms(rows.map((q,i)=>q.mu-data.z[i]))};if(kfCache.size>60)kfCache.delete(kfCache.keys().next().value);kfCache.set(key,run);return run}
// Error of the filter on the current sequence and in theory, as the assumed process variance is scaled by 10^lf, lf in [-2, 2].
function kfTuneCurve(p,seed){const key=['tune',p.q,p.r,p.s0,seed].join();if(kfCache.has(key))return kfCache.get(key);const data=kfData(p,seed),gamma=p.q*p.q,sigma=p.r*p.r,rows=Array.from({length:81},(_,i)=>{const lf=-2+i*.05,gf=gamma*10**lf,f=kfFilter(data.x,gf,sigma,p.s0*p.s0),st=kfSteady(gf,sigma);return{lf,K:st.K,selfSd:Math.sqrt(st.V),theory:Math.sqrt(kfErrVar(st.K,gamma,sigma)),rms:Math.sqrt(f.reduce((s,q,n)=>s+(q.mu-data.z[n])**2,0)/f.length)}});kfCache.set(key,rows);return rows}
function kalmanPlot(){
 const p=current(),step=state.step,run=kfRun(p,state.seed),{z,x}=run.data,rows=run.rows,k=p.k,row=rows[k-1],blue=color('blue'),teal=color('teal'),orange=color('orange'),purple=color('purple'),muted=color('muted');
 const vline=(f,v,col)=>'<line class="current-iter" x1="'+fmt(f.X(v),2)+'" x2="'+fmt(f.X(v),2)+'" y1="'+f.U+'" y2="'+f.B+'" stroke="'+col+'" stroke-width="1.6" stroke-dasharray="6 4"/>';
 const mmT=v=>T`${fmt(v,2)}\,\mathrm{mm}`,st=kfSteady(run.gammaF,run.sigma);
 let f,h,legend='',r;
 if(step===4){
  const curve=kfTuneCurve(p,state.seed),cur=curve.reduce((m,q)=>Math.abs(q.lf-p.logqf)<Math.abs(m.lf-p.logqf)?q:m),top=Math.max(run.rawRms,...curve.map(q=>Math.max(q.theory,q.rms,q.selfSd)))*1.1;
  f=frame(-2,2,0,top,T`\log_{10}(\Gamma_{\text{假设}}/\Gamma)`,T`\text{误差标准差}\,/\,\mathrm{mm}`);const {X,Y}=f;
  h=f.h+'<g clip-path="url(#plot-clip)">'+polyline([[X(-2),Y(run.rawRms)],[X(2),Y(run.rawRms)]],muted,1.6,'6 4')+polyline(curve.map(q=>[X(q.lf),Y(q.selfSd)]),orange,2,'6 4')+polyline(curve.map(q=>[X(q.lf),Y(q.rms)]),purple,1.5)+polyline(curve.map(q=>[X(q.lf),Y(q.theory)]),blue,2.4)+dot(fmt(X(p.logqf),2),fmt(Y(cur.theory),2),5.5,blue)+vline(f,p.logqf,muted)+'</g>';
  legend=legendItem('理论长期误差',blue)+legendItem(T`滤波器自报的 $\sqrt{V_\infty}$`,orange,'dashed')+legendItem('这条序列的均方根误差',purple)+legendItem('直接用读数',muted,'dashed');
  r=readout(T`假设的 $\Gamma$ 为真实值的 ${fmt(10**p.logqf,2)} 倍`,T`K_\infty=${fmt(st.K,3)}`)+readout('理论误差 / 自报标准差',T`${mmT(Math.sqrt(kfErrVar(st.K,run.gamma,run.sigma)))}\ /\ ${mmT(Math.sqrt(st.V))}`)+readout('这条序列：滤波 / 直接用读数',T`${mmT(run.filtRms)}\ /\ ${mmT(run.rawRms)}`);
  return{f,h,legend,r};
 }
 if(step===1||step===2){
  const ds=step===1?[{m:row.prevMu,v:row.prevV,col:blue},{m:row.muP,v:row.P,col:orange}]:[{m:row.muP,v:row.P,col:orange},{m:x[k-1],v:run.sigma,col:purple,dash:'6 4'},{m:row.mu,v:row.V,col:blue}];
  const lo=Math.min(z[k-1],...ds.map(d=>d.m-3.2*Math.sqrt(d.v))),hi=Math.max(z[k-1],...ds.map(d=>d.m+3.2*Math.sqrt(d.v))),ymax=Math.max(...ds.map(d=>pdf(d.m,d.m,d.v)))*1.15;
  f=frame(lo,hi,0,ymax,T`z\,/\,\mathrm{mm}`,T`p(z)\,/\,\mathrm{mm}^{-1}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  ds.forEach(d=>{h+=polyline(Array.from({length:400},(_,i)=>{const t=lo+(hi-lo)*i/399;return[X(t),Y(pdf(t,d.m,d.v))]}),d.col,2.3,d.dash||'')});
  h+=vline(f,z[k-1],teal)+'</g>';
  if(step===1){
   legend=legendItem(k===1?T`先验 $\mathcal N(\mu_0,V_0)$`:T`第 ${k-1} 步的估计`,blue)+legendItem(T`第 ${k} 步的预测`,orange)+legendItem(T`真实位置 $z_{${k}}$`,teal,'dashed');
   if(k===1)legend+='<span>第 1 步没有预测，直接用先验，两条线重合</span>';
   r=readout(k===1?'先验':T`第 ${k-1} 步的估计`,T`\mu=${mmT(row.prevMu)},\ V=${fmt(row.prevV,2)}`)+readout(T`预测方差 $P_{${k-1}}$`,k===1?T`V_0=${fmt(row.P,2)}`:T`${fmt(row.prevV,2)}+${fmt(run.gammaF,2)}=${fmt(row.P,2)}`)+readout('标准差：估计 → 预测',T`${mmT(Math.sqrt(row.prevV))}\to${mmT(Math.sqrt(row.P))}`);
  }else{
   legend=legendItem('预测',orange)+legendItem(T`读数 $x_{${k}}$ 的似然`,purple,'dashed')+legendItem('更新后的估计',blue)+legendItem(T`真实位置 $z_{${k}}$`,teal,'dashed');
   r=readout(T`卡尔曼增益 $K_{${k}}$`,T`${fmt(row.P,2)}/(${fmt(row.P,2)}+${fmt(run.sigma,2)})=${fmt(row.K,3)}`)+readout('预测 → 读数 → 估计',T`${fmt(row.muP,2)}\to${fmt(x[k-1],2)}\to${mmT(row.mu)}`)+readout(T`方差 $V_{${k}}$ / 真实位置`,T`${fmt(row.V,2)}\ /\ ${mmT(z[k-1])}`);
  }
  return{f,h,legend,r};
 }
 const band=step===3,lo0=Math.min(...z,...x,...(band?rows.map(q=>q.mu-2*Math.sqrt(q.V)).slice(1):[])),hi0=Math.max(...z,...x,...(band?rows.map(q=>q.mu+2*Math.sqrt(q.V)).slice(1):[])),pad=(hi0-lo0)*.06;
 f=frame(.5,KF_N+.5,lo0-pad,hi0+pad,T`n`,T`z_n,\ x_n\,/\,\mathrm{mm}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 if(band){const up=rows.map((q,n)=>[X(n+1),Y(q.mu+2*Math.sqrt(q.V))]),dn=rows.map((q,n)=>[X(n+1),Y(q.mu-2*Math.sqrt(q.V))]).reverse();h+='<polygon points="'+[...up,...dn].map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+blue+'" fill-opacity=".13"/>'}
 h+=polyline(z.map((v,n)=>[X(n+1),Y(v)]),teal,2.2);
 if(band)h+=polyline(rows.map((q,n)=>[X(n+1),Y(q.mu)]),blue,2.4);
 h+=x.map((v,n)=>dot(fmt(X(n+1),2),fmt(Y(v),2),3.4,purple)).join('')+vline(f,k,muted)+'</g>';
 legend=legendItem(T`真实位置 $z_n$（合成数据）`,teal)+legendItem(T`读数 $x_n$`,purple,'point');
 if(band){
  legend+=legendItem(T`估计 $\mu_n$`,blue)+'<span>'+rich(T`浅蓝带：$\mu_n\pm2\sqrt{V_n}$`)+'</span>';
  const ss=kfSteady(run.gamma,run.sigma);
  r=readout(T`第 ${k} 步的增益 / 稳态增益`,T`K_{${k}}=${fmt(row.K,3)}\ /\ K_\infty=${fmt(st.K,3)}`)+readout(T`均方根误差：滤波 / 直接用读数`,T`${mmT(run.filtRms)}\ /\ ${mmT(run.rawRms)}`)+readout(T`滤波器的稳态标准差 $\sqrt{V_\infty}$`,mmT(Math.sqrt(st.V)));
 }else{
  const mean=x.reduce((s,v)=>s+v,0)/x.length;
  r=readout(T`$\Gamma$ / $\Sigma$`,T`${fmt(run.gamma,2)}\ /\ ${fmt(run.sigma,2)}\,\mathrm{mm}^2`)+readout(T`第 ${k} 步：真实位置 / 读数`,T`${fmt(z[k-1],2)}\ /\ ${mmT(x[k-1])}`)+readout(T`读数的均方根误差 / 全部读数平均`,T`${mmT(run.rawRms)}\ /\ ${mmT(mean)}`);
 }
 return{f,h,legend,r};
}
defaults.kalman={k:10,q:1,r:3,logqf:0,s0:10};
topics.kalman={name:'卡尔曼滤波',source:'PDF 第 923–928、933–934 页',steps:['隐藏的位置和读数','预测：不确定度变大','更新：用读数修正','滤波轨迹与稳态增益','噪声设错会怎样']};
state.params.kalman=structuredClone(defaults.kalman);
controlSpecs.kalman=[['k','查看的时刻 $n$',1,40,1,0,''],['q','每步位置变化的标准差 $\\sqrt\\Gamma$',.1,5,.1,1,'mm'],['r','读数噪声的标准差 $\\sqrt\\Sigma$',.2,10,.1,1,'mm'],['logqf','滤波器假设的 $\\Gamma$ 与真实值之比',-2,2,.05,2,'pow10'],['s0','初始标准差 $\\sqrt{V_0}$',.5,30,.5,1,'mm']];
presetBank.kalman=[['读数很准',{r:.5}],['位置几乎不动',{q:.2}],['低估位置变化（×0.01）',{logqf:-2}]];
lessons.kalman=[
 {title:'隐藏的位置和带噪声的读数',p:[T`一个零件的位置 $z_n$ 每一步都在缓慢漂移，我们看不到它，只能看到传感器读数 $x_n$。读数等于真实位置加上均值为 $0$ 的噪声。图中青线是真实位置，紫点是读数。任务是：每来一个新读数，就给出当前位置的最佳估计。`,T`若位置不变，把所有读数取平均就能抵消噪声（贝叶斯逐次更新模块正是这种情况）。但位置在变，旧读数反映的是过去的位置，全部平均反而会引入新的误差。只用最近几个读数又要决定“几个”和“各占多少权重”。线性动态系统用概率模型回答这个问题。`],example:{title:'例子：全部读数的平均跟不上位置',p:[T`默认数据中，位置从 $z_1=0.27\,\mathrm{mm}$ 漂到 $z_{40}=-4.13\,\mathrm{mm}$。$40$ 个读数的平均是 $-2.45\,\mathrm{mm}$，与当前位置差 $1.7\,\mathrm{mm}$。`,T`单个读数也不可靠：读数噪声标准差为 $3\,\mathrm{mm}$，$40$ 个读数相对真实位置的均方根误差是 $2.99\,\mathrm{mm}$。`]},eq:[T`z_n=A\,z_{n-1}+w_n,\qquad w_n\sim\mathcal N(0,\Gamma)`,T`x_n=C\,z_n+v_n,\qquad v_n\sim\mathcal N(0,\Sigma)`,T`z_1\sim\mathcal N(\mu_0,V_0)`],terms:[T`PRML 13.75–13.80 式（笔记第 925 页，13-051）；问题的提出见笔记第 923–924 页（13-046）。本页取一维、$A=C=1$：位置做随机游走，每步变化的方差为 $\Gamma$，读数噪声方差为 $\Sigma$。数据是合成的，单位 $\mathrm{mm}$ 是教学设定；真实初始位置取自 $\mathcal N(0,3^2)$。`],try:T`把“每步位置变化”调到 $0.2\,\mathrm{mm}$，再调到 $3\,\mathrm{mm}$，比较青线的样子；然后把读数噪声调到 $0.5\,\mathrm{mm}$，看紫点离青线多近。`,deeper:T`画成图模型，它是一条链：$z_{n-1}\to z_n\to x_n$。给定 $z_{n-1}$ 后，$z_n$ 与更早的读数 $x_1,\dots,x_{n-1}$ 条件独立（笔记第 928 页），所以只需记住上一步的估计就能递推，计算量随序列长度线性增长（笔记第 924 页，13-048）。隐状态是连续的，这是它与隐马尔可夫模型（HMM）的主要区别（13-047）：把 HMM 中对离散状态的求和换成积分即可。`},
 {title:'预测：位置又走了一步，不确定度变大',p:[T`假设已经根据前 $n-1$ 个读数得到 $z_{n-1}$ 的估计：均值 $\mu_{n-1}$，方差 $V_{n-1}$（蓝线）。位置接着随机走一步，新位置的均值仍是 $A\mu_{n-1}$，但多了一份方差 $\Gamma$：$P_{n-1}=AV_{n-1}A^{\mathrm T}+\Gamma$（橙线）。`,T`这一步还没有用到新读数 $x_n$，所以分布只会变宽，不会变窄。位置变化越大（$\Gamma$ 越大），预测越不确定，后面就越需要依靠新读数。`],example:{title:T`例子：从第 $9$ 步预测第 $10$ 步`,p:[T`默认数据下，第 $9$ 步的估计为 $\mu_9=1.98\,\mathrm{mm}$，$V_9=2.56\,\mathrm{mm}^2$（标准差 $1.60\,\mathrm{mm}$）。`,T`预测第 $10$ 步：均值仍为 $1.98\,\mathrm{mm}$，方差 $P_9=2.56+1=3.56\,\mathrm{mm}^2$，标准差增大到 $1.89\,\mathrm{mm}$。`]},eq:[T`p(z_n\mid x_1,\dots,x_{n-1})`,T`\qquad=\mathcal N(z_n\mid A\mu_{n-1},\,P_{n-1})`,T`P_{n-1}=A\,V_{n-1}A^{\mathrm T}+\Gamma`],terms:[T`PRML 13.88 式（笔记第 925–926 页，13-052）：这是两个高斯分布的卷积，结果仍是高斯分布。蓝线是 $z_{n-1}$ 的估计，橙线是预测的 $z_n$，青色竖线是真实的 $z_n$。第 $1$ 步之前没有估计，直接用先验 $\mathcal N(\mu_0,V_0)$，本页取 $\mu_0=0$。`],try:T`把“每步位置变化”从 $1\,\mathrm{mm}$ 调到 $3\,\mathrm{mm}$，看橙线比蓝线宽多少；再把时刻 $n$ 调到 $1$、$2$，看开始时的估计有多宽。`,deeper:T`一般情况下 $z$ 是向量，例如同时包含位置和速度，$A$ 描述它们一步之后的关系，$AV_{n-1}A^{\mathrm T}$ 就是协方差矩阵经过线性变换后的结果。`},
 {title:'更新：用新读数修正预测',p:[T`新读数 $x_n$ 到来后，把预测（橙线）与读数提供的信息（紫色虚线）相乘再归一化，得到新的估计（蓝线）。结果可以写成：新估计 = 预测 + $K_n\times$（读数 − 预测）。$K_n$ 叫卡尔曼增益，介于 $0$ 和 $1$ 之间。`,T`$A=C=1$ 时 $K_n=P_{n-1}/(P_{n-1}+\Sigma)$：预测越不确定（$P$ 大）或读数越准（$\Sigma$ 小），$K_n$ 越接近 $1$，越相信读数；反之越相信预测。更新后的方差 $V_n=(1-K_n)P_{n-1}$ 比预测和读数的方差都小。这和贝叶斯逐次更新模块的公式完全相同。`],example:{title:T`例子：第 $10$ 步的更新`,p:[T`预测 $1.98\,\mathrm{mm}$，$P_9=3.56$，$\Sigma=9$：$K_{10}=3.56/(3.56+9)=0.283$。读数 $x_{10}=3.00\,\mathrm{mm}$，比预测大 $1.02\,\mathrm{mm}$。`,T`新估计 $\mu_{10}=1.98+0.283\times1.02=2.27\,\mathrm{mm}$，方差 $V_{10}=(1-0.283)\times3.56=2.55\,\mathrm{mm}^2$。真实位置是 $2.81\,\mathrm{mm}$。`]},eq:[T`K_n=P_{n-1}C^{\mathrm T}\bigl(CP_{n-1}C^{\mathrm T}+\Sigma\bigr)^{-1}`,T`\mu_n=A\mu_{n-1}+K_n\bigl(x_n-CA\mu_{n-1}\bigr)`,T`V_n=(I-K_nC)\,P_{n-1}`],terms:[T`PRML 13.89、13.90、13.92 式（笔记第 926–927 页，13-052）。$x_n-CA\mu_{n-1}$ 是读数与预测之差，笔记称之为对误差的度量；$K_n$ 决定修正多少（笔记第 928 页）。橙线是预测，紫色虚线是读数给出的似然 $\mathcal N(x_n\mid z,\Sigma)$（按 $z$ 归一化后画出），蓝线是更新后的估计，青色竖线是真实位置。`],try:T`把读数噪声调到 $0.5\,\mathrm{mm}$，看蓝线几乎贴到读数上；调到 $10\,\mathrm{mm}$，看蓝线几乎不离开橙线。`,deeper:T`$c_n=\mathcal N(x_n\mid CA\mu_{n-1},\,\Sigma+CP_{n-1}C^{\mathrm T})$ 是新读数的预测分布（PRML 13.91 式，笔记第 926 页）。把所有 $c_n$ 相乘就是整个序列的似然，学习参数时会用到。`},
 {title:'滤波轨迹：增益很快稳定下来',p:[T`对每个时刻重复“预测—更新”，就得到整条估计轨迹（蓝线）和它的不确定度（浅蓝带，$\pm2\sqrt{V_n}$）。估计比读数平滑得多，又能跟上位置的变化。`,T`$A=C=1$ 且增益不变时，$\mu_n=K x_n+(1-K)\mu_{n-1}$：估计是过去所有读数的加权平均，越早的读数权重越小，按 $(1-K)$ 的幂衰减。笔记第 924 页说的“用概率模型确定权重系数”就是这个意思。位置变得快、读数准时 $K$ 大，近似直接用读数；位置变得慢、读数差时 $K$ 小，近似长时间平均（笔记第 928 页）。`],example:{title:'例子：默认设置下的增益和误差',p:[T`$K_1=0.917,\ K_2=0.507,\ K_3=0.382,\ \dots,\ K_{10}=0.283$，十步左右就接近稳态值 $K_\infty=0.282$。$10$ 步之前的读数只剩 $(1-0.282)^{10}=0.036$ 倍的权重。`,T`$40$ 步中，估计的均方根误差为 $1.59\,\mathrm{mm}$，直接用读数是 $2.99\,\mathrm{mm}$；理论稳态标准差 $\sqrt{V_\infty}=1.59\,\mathrm{mm}$。`]},eq:[T`\mu_n=K_nx_n+(1-K_n)\,\mu_{n-1}`,T`P_\infty^2-\Gamma P_\infty-\Gamma\Sigma=0`,T`P_\infty=\tfrac12\bigl(\Gamma+\sqrt{\Gamma^2+4\Gamma\Sigma}\bigr)`,T`K_\infty=\frac{P_\infty}{P_\infty+\Sigma}`],terms:[T`第一式由 PRML 13.89 式取 $A=C=1$ 得到。稳态公式是本页由 13.88、13.90、13.92 式联立推出的（见“推导”），笔记中没有给出。蓝线是 $\mu_n$，浅蓝带是 $\mu_n\pm2\sqrt{V_n}$，青线是真实位置，紫点是读数，竖虚线是当前时刻 $n$。`],try:T`点“读数很准”，再点“位置几乎不动”，比较两种情况下的 $K_\infty$ 和蓝线的样子；再把初始标准差调到 $0.5\,\mathrm{mm}$，看前几步的增益。`,deeper:T`滤波只用到 $x_1,\dots,x_n$，适合实时使用。若数据全部收集完再处理，可以再从后往前算一遍，用将来的读数修正过去的估计，这叫卡尔曼平滑（PRML 13.98–13.102 式，笔记第 933–934 页）。`},
 {title:'模型里的噪声设错会怎样',p:[T`滤波器需要知道 $\Gamma$ 和 $\Sigma$。实际中它们往往要估计，可能设错。图中横轴是滤波器假设的 $\Gamma$ 与真实值之比（对数刻度），蓝线是按增益算出的长期误差标准差，在比值为 $1$（真实值）处最小。`,T`假设的 $\Gamma$ 太小，滤波器以为位置几乎不动，增益太小，估计跟不上真实位置；太大则几乎直接用读数，噪声没有被平均掉。橙色虚线是滤波器自己报告的标准差 $\sqrt{V_\infty}$：设错时它与真实误差不符，偏小时尤其危险。`],example:{title:'例子：低估 100 倍',p:[T`假设的 $\Gamma$ 只有真实值的 $0.01$ 倍时，$K_\infty=0.033$。理论误差标准差 $3.83\,\mathrm{mm}$，比直接用读数（$3\,\mathrm{mm}$）还差；滤波器却自报 $0.54\,\mathrm{mm}$。`,T`高估 $100$ 倍时 $K_\infty=0.923$，误差 $2.78\,\mathrm{mm}$，接近直接用读数。默认数据这条序列的均方根误差分别是 $2.70$、$1.59$、$2.76\,\mathrm{mm}$。`]},eq:[T`e_n=z_n-\mu_n`,T`\qquad=(1-K)(e_{n-1}+w_n)-K\,v_n`,T`E(K)=\frac{(1-K)^2\,\Gamma+K^2\,\Sigma}{1-(1-K)^2}`],terms:[T`这两个式子是本页的推导，笔记中没有：用固定增益 $K$ 跟踪真实系统时，误差按第一式递推，第二式是它的长期方差。$K$ 取由真实 $\Gamma$、$\Sigma$ 算出的 $K_\infty$ 时，$E$ 最小且等于 $V_\infty$。紫线是默认这一条 $40$ 步序列的实际均方根误差，有随机波动。比值很小时增益只有约 $0.03$，滞后误差要几十步才积累到长期水平，$40$ 步还没到，所以左端紫线低于蓝线。灰色虚线是直接用读数的误差。`],try:T`把“滤波器假设的 $\Gamma$ 之比”调到 $0.01$，再回到第 4 步看蓝线如何落后于青线；然后调到 $100$，看蓝线如何跟着读数抖动。`,deeper:T`参数可以从数据中学习：把隐状态当作缺失数据，用 EM 算法估计 $A$、$\Gamma$、$C$、$\Sigma$ 等，$\mathrm E$ 步需要卡尔曼平滑的结果（PRML 13.3.2 节，笔记第 928–940 页）。`}
];
quizBank.kalman=[
 question(T`位置在不断变化时，为什么不能把所有读数取平均来估计当前位置？`,[[T`平均会放大读数噪声`,T`平均会减小噪声，问题不在噪声。`],[T`早期读数反映的是过去的位置，会把估计拉向过去`,T`默认数据中，$40$ 个读数平均为 $-2.45\,\mathrm{mm}$，当前位置是 $-4.13\,\mathrm{mm}$（笔记第 923 页）。`],[T`读数个数太少`,T`读数再多也没用，越早的读数越过时。`],[T`平均值不是高斯分布`,T`高斯变量的平均仍是高斯变量，这不是原因。`]],1,T`想一想第 $1$ 个读数和第 $40$ 个读数各对应哪个时刻的位置。`,T`在第 1 步把每步位置变化调大，看青线从左到右走了多远。`,{}),
 question(T`$V_9=2.56\,\mathrm{mm}^2$，$\Gamma=1\,\mathrm{mm}^2$，$A=1$。预测第 $10$ 步的方差 $P_9$ 是多少？`,[[T`$2.56$`,T`位置又随机走了一步，方差要加上 $\Gamma$。`],[T`$1.56$`,T`方差相加，不是相减。`],[T`$3.56$`,T`$P_9=AV_9A+\Gamma=2.56+1=3.56$。`],[T`$2.56\times1$`,T`这只是 $AV_9A$，漏了 $\Gamma$。`]],2,T`看 PRML 13.88 式。`,T`时刻 $n=10$ 时，橙线比蓝线宽，下方读数给出 $P_9$。`,{k:10}),
 question(T`$P_9=3.56$，$\Sigma=9$，$A=C=1$。卡尔曼增益 $K_{10}$ 约为多少？`,[[T`$0.28$`,T`$K=P/(P+\Sigma)=3.56/12.56=0.283$。`],[T`$0.40$`,T`这是 $P/\Sigma$，分母少了 $P$。`],[T`$0.72$`,T`这是 $1-K$，是预测所占的权重。`],[T`$2.53$`,T`这是 $\Sigma/P$，增益不会超过 $1$。`]],0,T`$K=P/(P+\Sigma)$。`,T`时刻 $n=10$ 时，下方读数给出 $K_{10}$。`,{k:10}),
 question(T`其他不变，读数噪声 $\Sigma$ 变大时，稳态增益 $K_\infty$ 和估计会怎样？`,[[T`$K_\infty$ 变大，估计更贴近读数`,T`读数更差时应更少相信读数。`],[T`$K_\infty$ 不变`,T`$K_\infty=P_\infty/(P_\infty+\Sigma)$ 与 $\Sigma$ 有关。`],[T`$K_\infty$ 变为 $0$，估计不再变化`,T`只要 $\Gamma>0$，$K_\infty$ 就大于 $0$。`],[T`$K_\infty$ 变小，估计更依赖过去，相当于平均更多读数`,T`与笔记第 928 页一致：位置变得慢、读数误差大时，更适合用多个读数的平均。`]],3,T`看增益公式中 $\Sigma$ 出现在哪里。`,T`把读数噪声从 $3\,\mathrm{mm}$ 调到 $10\,\mathrm{mm}$，看 $K_\infty$ 和蓝线。`,{}),
 question(T`滤波器假设的 $\Gamma$ 只有真实值的 $1/100$，会发生什么？`,[[T`估计更平滑也更准确`,T`更平滑，但跟不上位置变化，误差变大。`],[T`增益太小，估计跟不上位置变化，自报的不确定度却偏小`,T`$K_\infty=0.033$，误差标准差 $3.83\,\mathrm{mm}$，自报只有 $0.54\,\mathrm{mm}$。`],[T`没有影响，增益只取决于 $\Sigma$`,T`增益同时取决于 $\Gamma$ 和 $\Sigma$。`],[T`估计会直接等于读数`,T`那是 $\Gamma$ 设得很大时的情况。`]],1,T`$\Gamma$ 小意味着滤波器认为位置几乎不动。`,T`在更多参数中把比值调到 $0.01$，看蓝线和橙色虚线的差距。`,{logqf:0})
];
quizBank.kalman.forEach((q,i)=>q.id='kalman-'+i);
derivations.kalman=[['预测：高斯卷积',T`\int\mathcal N(z_n\mid Az_{n-1},\Gamma)\,\allowbreak\mathcal N(z_{n-1}\mid\mu_{n-1},V_{n-1})\,dz_{n-1}=\mathcal N(z_n\mid A\mu_{n-1},\,AV_{n-1}A^{\mathrm T}+\Gamma)`,T`$z_n=Az_{n-1}+w_n$ 是高斯变量的线性变换加独立高斯噪声，均值和方差分别相加（笔记第 925–926 页，13-052）。`],['更新：方差',T`V_n=\bigl(P_{n-1}^{-1}+C^{\mathrm T}\Sigma^{-1}C\bigr)^{-1}=(I-K_nC)\,P_{n-1}`,T`按 PRML 2.113–2.117 式写出 $p(z_n\mid x_n)$，再用附录 C.7 的矩阵求逆公式化简（笔记第 926–927 页）。一维时就是 $1/V=1/P+1/\Sigma$：精度相加。`],['更新：均值',T`\mu_n=V_n\bigl(C^{\mathrm T}\Sigma^{-1}x_n+P_{n-1}^{-1}A\mu_{n-1}\bigr)=A\mu_{n-1}+K_n\bigl(x_n-CA\mu_{n-1}\bigr)`,T`第一项用附录 C.5 化成 $K_nx_n$，第二项用 $V_nP_{n-1}^{-1}=I-K_nC$（笔记第 927 页）。`],['稳态（本页推导）',T`P=V+\Gamma,\quad V=\frac{P\,\Sigma}{P+\Sigma}\;\Rightarrow\;P^2-\Gamma P-\Gamma\Sigma=0`,T`$A=C=1$ 时，稳态下 $P_{n-1}$ 和 $V_n$ 不再随 $n$ 变化。取正根即得 $P_\infty$，再由 $K_\infty=P_\infty/(P_\infty+\Sigma)$、$V_\infty=(1-K_\infty)P_\infty$ 得到其余各量。`],['固定增益的误差（本页推导）',T`E=(1-K)^2(E+\Gamma)+K^2\Sigma\;\Rightarrow\;E=\frac{(1-K)^2\Gamma+K^2\Sigma}{1-(1-K)^2}`,T`对 $e_n=(1-K)(e_{n-1}+w_n)-Kv_n$ 两边求方差，$e_{n-1}$、$w_n$、$v_n$ 相互独立。对 $K$ 求导令其为 $0$，得到的 $K$ 正是 $K_\infty$。`]];
assemblyConnections.kalman=[
 {title:'移动机器人定位',body:[T`机器人用里程计推算位置（预测），再用激光或视觉定位修正（更新）。里程计误差逐步累积，对应 $\Gamma$；定位传感器的误差对应 $\Sigma$。笔记第 925 页提到卡尔曼滤波常用于实时轨迹定位。`,T`真实机器人的状态包含位置、朝向和速度，运动模型通常是非线性的，需要后面提到的扩展卡尔曼滤波。本页的一维随机游走是教学简化。`],more:[['预测步可以带控制输入',T`已知电机指令时，可以把它加进 $z_n=Az_{n-1}+Bu_n+w_n$。笔记中的模型没有 $Bu_n$，这是常见的扩展，属于本页补充。`],['定位丢失时',T`没有读数的时刻只做预测，$V$ 每步增加 $\Gamma$；一旦读数恢复，增益会变大，估计很快拉回。`]]},
 {title:'力传感器读数的实时平滑',body:[T`装配时接触力缓慢变化，力传感器读数有噪声。卡尔曼滤波可以逐个读数更新估计，不需要保存一段历史数据，延迟也比长窗口平均小。`,T`接触瞬间力会突变，随机游走模型对突变的跟踪会有滞后。这部分是教学推演，未用真实装配数据验证。`],more:[['与窗口平均对比',T`窗口平均对窗口内的读数权重相同；卡尔曼滤波的权重按 $(1-K)$ 的幂衰减，由 $\Gamma$ 和 $\Sigma$ 决定（第 4 步）。`],['突变检测',T`读数与预测之差 $x_n-\mu_{n-1}$ 连续偏大时，说明模型可能不再适用，可作为接触发生的信号。这是本页的推演。`]]},
 {title:'噪声参数从哪里来',body:[T`$\Sigma$ 可以让传感器对着静止目标记录一段读数来估计。$\Gamma$ 较难直接测量，常凭经验调整，或者从数据中学习。`,T`笔记第 925 页指出参数可以用 EM 算法学习（13-051）；第 5 步显示，$\Gamma$ 设错几倍时误差增加不多，设错百倍时问题明显。`],more:[['先保守一点',T`第 5 步中，高估 $\Gamma$ 的代价比低估小，而且自报的不确定度不会过于乐观。这是本页默认参数下的观察，不是普遍结论。`],['检查读数与预测之差',T`参数正确时，$x_n-\mu_{n-1}$ 的方差应接近 $P_{n-1}+\Sigma$（13.91 式）。明显偏大说明噪声设小了。`]]},
 {title:'状态不止一维',body:[T`常见的做法是把位置和速度放进同一个状态向量，$A=\begin{pmatrix}1&\Delta t\\0&1\end{pmatrix}$，$C=(1\ \ 0)$ 只读出位置。这样即使只测量位置，也能估计速度。`,T`公式与本页完全相同，只是 $P$、$V$、$K$ 变成矩阵（PRML 13.88–13.92 式）。这一例子是常见做法，笔记中没有给出。`],more:[['多个传感器',T`把几个传感器的读数堆成 $x_n$，$C$ 和 $\Sigma$ 相应变大，增益会自动按各自的精度分配权重。`],['矩阵求逆的规模',T`需要求逆的是 $CP_{n-1}C^{\mathrm T}+\Sigma$，其大小等于读数的维数，通常很小。`]]},
 {title:'模型不是线性高斯时',body:[T`运动或测量关系是非线性的，可以在当前估计处做一阶泰勒展开，这就是扩展卡尔曼滤波（EKF，笔记第 940–941 页）。`,T`分布明显不是高斯时（例如有多个可能位置），可以用一组样本代替高斯分布，这就是粒子滤波（笔记第 942 页起）。`],more:[['为什么保持高斯这么重要',T`线性高斯模型中，预测和更新后仍是高斯分布，只需记住均值和方差；读数换成混合高斯，分量个数会随时间成倍增加（笔记第 924 页）。`],['EKF 的局限',T`一阶近似在非线性强、不确定度大时可能不准，估计甚至会发散。`]]}
];
// ---- Combining models (PRML 14.2-14.4): committees and bagging, AdaBoost with decision stumps, classification trees.
// Bagging data: N = 20 noisy samples of sin(2 pi x), noise 0.3; base model: degree-7 polynomial with a small ridge (fit, predict).
const ENS_D=7,ENS_LAM=3e-3,ENS_GRID=Array.from({length:201},(_,i)=>i/200);
function ensRegSet(r){return Array.from({length:20},(_,i)=>{const x=nnRound((i+.1+.8*r())/20);return{x,y:nnRound(Math.sin(2*PI*x)+.3*normal(r))}})}
const ensRegData=seed=>ensRegSet(rng(seed+8807));
// M training sets: bootstrap replicas of the one data set (boot = 1: N indices drawn with replacement), or fresh independent
// data sets from the same source (boot = 0, the idealised case of PRML 14.2; the first one is the shown data set). Errors are measured against h(x) = sin(2 pi x) on a 201-point grid.
function ensBag(seed,M,boot){const data=ensRegData(seed),r=rng(seed+8911),N=data.length,fits=[],sets=[];
 for(let m=0;m<M;m++){let s;if(boot){s=[];for(let i=0;i<N;i++)s.push(data[Math.min(N-1,Math.floor(r()*N))])}else s=m===0?data:ensRegSet(rng(seed+9001+31*m));sets.push(s);fits.push(fit(s,ENS_D,ENS_LAM))}
 const h=ENS_GRID.map(x=>Math.sin(2*PI*x)),Y=fits.map(w=>ENS_GRID.map(x=>predict(w,x)));
 const err=ys=>ys.reduce((s,v,i)=>s+(v-h[i])**2,0)/ys.length;
 // Running results for every committee size 1..M.
 const avg=new Array(ENS_GRID.length).fill(0),curve=[];let sumE=0;
 for(let m=0;m<M;m++){Y[m].forEach((v,i)=>avg[i]+=v);sumE+=err(Y[m]);curve.push({m:m+1,eav:sumE/(m+1),ecom:err(avg.map(v=>v/(m+1)))})}
 const w0=fit(data,ENS_D,ENS_LAM),Y0=ENS_GRID.map(x=>predict(w0,x));
 return{data,sets,Y,Y0,h,curve,single:err(Y0)}}
const ensCache=new Map();
function ensCached(key,fn){if(ensCache.has(key))return ensCache.get(key);const v=fn();if(ensCache.size>40)ensCache.delete(ensCache.keys().next().value);ensCache.set(key,v);return v}
// Classification data in [-2, 2]^2: t = +1 inside the circle x1^2 + x2^2 < r2, -1 outside, a fraction flip of labels flipped.
function ensClsData(seed,n,off,flip=.05,r2=1.6){const r=rng(seed+off),out=[];for(let i=0;i<n;i++){const x=nnRound(4*r()-2),y=nnRound(4*r()-2);let t=x*x+y*y<r2?1:-1;if(r()<flip)t=-t;out.push({x,y,t})}return out}
const ensTrain=(seed,flip)=>ensClsData(seed,120,9203,flip),ensTest=(seed,flip)=>ensClsData(seed,2000,9311,flip);
// Best weighted decision stump: threshold halfway between sorted neighbours on x or y, either polarity.
function ensStump(pts,w){let best={err:Infinity};for(const f of['x','y']){const idx=pts.map((_,i)=>i).sort((a,b)=>pts[a][f]-pts[b][f]||a-b),tot=w.reduce((s,v)=>s+v,0);
  // err for "predict +1 when value > thr": weight of t = +1 at or below thr plus weight of t = -1 above.
  let abovePos=0;for(const i of idx)if(pts[i].t>0)abovePos+=w[i];let aboveNeg=tot-abovePos;let lowPos=0,lowNeg=0;
  for(let k=-1;k<idx.length;k++){if(k>=0){const i=idx[k];if(pts[i].t>0)lowPos+=w[i];else lowNeg+=w[i]}
   if(k>=0&&k<idx.length-1&&pts[idx[k]][f]===pts[idx[k+1]][f])continue;
   const thr=k<0?pts[idx[0]][f]-.01:k===idx.length-1?pts[idx[k]][f]+.01:(pts[idx[k]][f]+pts[idx[k+1]][f])/2;
   const e1=lowPos+(aboveNeg-lowNeg),e2=tot-e1;if(e1<best.err)best={f,thr,s:1,err:e1};if(e2<best.err)best={f,thr,s:-1,err:e2}}}
 return best}
const ensStumpPred=(st,q)=>(q[st.f]>st.thr?1:-1)*st.s;
// AdaBoost (PRML 14.15-14.19): weights start at 1/N; eps = weighted error; alpha = ln((1 - eps)/eps); misclassified weights times e^alpha.
function ensAda(seed,M,flip){const pts=ensTrain(seed,flip),N=pts.length;let w=new Array(N).fill(1/N);const rounds=[];
 for(let m=0;m<M;m++){const st=ensStump(pts,w),tot=w.reduce((s,v)=>s+v,0),eps=clamp(st.err/tot,1e-12,1-1e-12),alpha=Math.log((1-eps)/eps);rounds.push({...st,eps,alpha,w:w.slice()});w=w.map((v,i)=>ensStumpPred(st,pts[i])!==pts[i].t?v*Math.exp(alpha):v);const s=w.reduce((a,b)=>a+b,0);w=w.map(v=>v/s)}
 return{pts,rounds,wNext:w}}
// Ensemble score f(x) = sum alpha_m y_m(x) over the first m rounds.
const ensScore=(A,m,q)=>{let f=0;for(let i=0;i<m;i++)f+=A.rounds[i].alpha*ensStumpPred(A.rounds[i],q);return f};
// Training error, test error and mean exponential loss exp(-t f / 2) (PRML 14.20 with f_m = (1/2) sum alpha y) for m = 1..M.
function ensAdaCurve(seed,M,flip){const A=ensAda(seed,M,flip),test=ensTest(seed,flip),ftr=new Array(A.pts.length).fill(0),fte=new Array(test.length).fill(0),out=[];
 for(let m=0;m<M;m++){const R=A.rounds[m];A.pts.forEach((q,i)=>ftr[i]+=R.alpha*ensStumpPred(R,q));test.forEach((q,i)=>fte[i]+=R.alpha*ensStumpPred(R,q));
  out.push({m:m+1,train:A.pts.filter((q,i)=>q.t*ftr[i]<=0).length/A.pts.length,test:test.filter((q,i)=>q.t*fte[i]<=0).length/test.length,exp:A.pts.reduce((s,q,i)=>s+Math.exp(-q.t*ftr[i]/2),0)/A.pts.length})}
 return{A,out}}
// CART classification tree with the Gini index (PRML 14.33), grown greedily to a given depth; leaves predict the majority (ties: +1).
function ensGini(pts){if(!pts.length)return 0;const p=pts.filter(q=>q.t>0).length/pts.length;return 2*p*(1-p)}
function ensTree(pts,depth,box=[-2,2,-2,2]){const pos=pts.filter(q=>q.t>0).length,label=pos*2>=pts.length?1:-1;
 if(depth===0||pos===0||pos===pts.length||pts.length<2)return{leaf:true,label,box,n:pts.length};
 let best=null;const g0=ensGini(pts);
 for(const f of['x','y']){const s=pts.slice().sort((a,b)=>a[f]-b[f]);for(let k=0;k<s.length-1;k++){if(s[k][f]===s[k+1][f])continue;const L=s.slice(0,k+1),R=s.slice(k+1),g=(L.length*ensGini(L)+R.length*ensGini(R))/s.length;if(!best||g<best.g-1e-12)best={f,thr:(s[k][f]+s[k+1][f])/2,g}}}
 if(!best||best.g>=g0-1e-12)return{leaf:true,label,box,n:pts.length};
 const lb=best.f==='x'?[box[0],best.thr,box[2],box[3]]:[box[0],box[1],box[2],best.thr],rb=best.f==='x'?[best.thr,box[1],box[2],box[3]]:[box[0],box[1],best.thr,box[3]];
 return{leaf:false,f:best.f,thr:best.thr,gain:g0-best.g,left:ensTree(pts.filter(q=>q[best.f]<=best.thr),depth-1,lb),right:ensTree(pts.filter(q=>q[best.f]>best.thr),depth-1,rb)}}
const ensTreePred=(T,q)=>T.leaf?T.label:ensTreePred(q[T.f]<=T.thr?T.left:T.right,q);
const ensLeaves=T=>T.leaf?[T]:[...ensLeaves(T.left),...ensLeaves(T.right)];
function ensTreeEval(seed,depth,flip){const tr=ensTrain(seed,flip),te=ensTest(seed,flip),T=ensTree(tr,depth),acc=d=>d.filter(q=>ensTreePred(T,q)===q.t).length/d.length;return{T,tr,leaves:ensLeaves(T),train:acc(tr),test:acc(te)}}
function ensPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red'),line=color('line');
 const seed=state.seed,bag=boot=>ensCached(['bag',boot,seed].join(),()=>ensBag(seed,50,boot)),ada=()=>ensCached(['ada',p.flip,seed].join(),()=>ensAdaCurve(seed,150,p.flip));
 const circle=(X,Y)=>polyline(Array.from({length:121},(_,i)=>{const t=2*PI*i/120,r=Math.sqrt(1.6);return[X(r*Math.cos(t)),Y(r*Math.sin(t))]}),teal,1.8,'6 4');
 const rect=(X,Y,x0,x1,y0,y1,col,op,stroke='')=>{const o=stroke?0:.6;return'<rect x="'+fmt(X(x0)-o/2,2)+'" y="'+fmt(Y(y1)-o/2,2)+'" width="'+fmt(X(x1)-X(x0)+o,2)+'" height="'+fmt(Y(y0)-Y(y1)+o,2)+'" fill="'+col+'" fill-opacity="'+op+'"'+(stroke?' stroke="'+stroke+'" stroke-width="1"':'')+'/>'};
 let f,h,legend='',r;
 if(step===0){
  const M=Math.round(p.M),B=bag(p.boot),Ys=B.Y.slice(0,M),avg=ENS_GRID.map((_,i)=>Ys.reduce((s,y)=>s+y[i],0)/M),c=B.curve[M-1];
  f=frame(0,1,-1.8,1.8,T`x`,T`t`);const {X,Y}=f,P=ys=>ys.map((v,i)=>[X(ENS_GRID[i]),Y(v)]);h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=Ys.map(ys=>polyline(P(ys),muted,1,'')).join('').replace(/stroke-width="1"/g,'stroke-width="1" stroke-opacity=".55"');
  h+=polyline(P(B.h),teal,2.4)+polyline(P(avg),orange,3)+B.data.map(q=>dot(fmt(X(q.x),2),fmt(Y(q.y),2),3.6,ink,.85)).join('')+'</g>';
  legend=legendItem(T`真实曲线 $h(x)=\sin2\pi x$`,teal)+legendItem(T`$M$ 个模型 $y_m(x)$`,muted)+legendItem(T`委员会平均 $y_\mathrm{COM}(x)$`,orange)+legendItem(p.boot?'原始数据（自助采样从这 20 个点中抽）':'第 1 组数据（其余各组另行抽取）',ink,'point');
  r=readout(T`单个模型的平均误差 $E_\mathrm{AV}$`,fmt(c.eav,3))+readout(T`委员会的误差 $E_\mathrm{COM}$`,fmt(c.ecom,3))+readout(p.boot?'用全部 20 个点只拟合一次的误差':T`$E_\mathrm{COM}/E_\mathrm{AV}$`,p.boot?fmt(B.single,3):fmt(c.ecom/c.eav,3));
  return{f,h,legend,r};
 }
 if(step===1){
  const M=Math.round(p.M),Bi=bag(0),Bb=bag(1),lg=v=>Math.log10(Math.max(v,1e-6)),all=[...Bi.curve,...Bb.curve].flatMap(c=>[lg(c.ecom),lg(c.eav/c.m)]),lo=Math.floor(Math.min(...all)*2)/2,hi=Math.ceil(Math.max(...all)*2)/2;
  f=frame(1,50,lo,hi,T`\text{委员会人数 }M`,T`\log_{10}E`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  const cur=p.boot?1:0,lines=(B,col,k)=>polyline(B.curve.map(c=>[X(c.m),Y(lg(c.ecom))]),col,k===cur?3:1.4)+polyline(B.curve.map(c=>[X(c.m),Y(lg(c.eav/c.m))]),col,k===cur?2:1.2,'6 4');
  h+=polyline([[X(M),Y(lo)],[X(M),Y(hi)]],line,1.2)+lines(Bi,blue,0)+lines(Bb,orange,1)+'</g>';
  legend=legendItem(T`独立新数据：$E_\mathrm{COM}$`,blue)+legendItem(T`自助采样：$E_\mathrm{COM}$`,orange)+'<span>'+rich(T`虚线：误差互不相关时的理论值 $E_\mathrm{AV}/M$`)+'</span>';
  const c=(p.boot?Bb:Bi).curve[M-1];
  r=readout(T`当前方式，$M=${M}$ 时的 $E_\mathrm{COM}$`,fmt(c.ecom,4))+readout(T`理论值 $E_\mathrm{AV}/M$`,fmt(c.eav/M,4))+readout(T`$E_\mathrm{COM}$ 是理论值的几倍`,fmt(c.ecom/(c.eav/M),1));
  return{f,h,legend,r};
 }
 if(step===2){
  const m=Math.round(p.m),C=ada(),A=C.A,R=A.rounds[m-1],o=C.out[m-1],N=A.pts.length,n=100,cs=4/n;
  f=frame(-2,2,-2,2,T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  // The ensemble is a sum of stumps, so f(x1, x2) = g(x1) + k(x2): tabulate both parts on the grid, then merge runs of equal sign.
  const gx=Array.from({length:n},(_,i)=>{const x=-2+(i+.5)*cs;let s=0;for(let l=0;l<m;l++){const S=A.rounds[l];if(S.f==='x')s+=S.alpha*ensStumpPred(S,{x})}return s}),ky=Array.from({length:n},(_,j)=>{const y=-2+(j+.5)*cs;let s=0;for(let l=0;l<m;l++){const S=A.rounds[l];if(S.f==='y')s+=S.alpha*ensStumpPred(S,{y})}return s});
  // Cells are drawn opaque inside a translucent group, so the small overlaps between neighbouring rows leave no seams.
  let hb='',ho='';for(let j=0;j<n;j++){let i=0;while(i<n){const sg=gx[i]+ky[j]>0;let e=i;while(e+1<n&&(gx[e+1]+ky[j]>0)===sg)e++;const c=rect(X,Y,-2+i*cs,-2+(e+1)*cs,-2+j*cs,-2+(j+1)*cs,sg?blue:orange,1);if(sg)hb+=c;else ho+=c;i=e+1}}
  h+='<g opacity=".16">'+hb+'</g><g opacity=".1">'+ho+'</g>';
  h+=circle(X,Y);
  h+=A.pts.map((q,i)=>'<circle cx="'+fmt(X(q.x),2)+'" cy="'+fmt(Y(q.y),2)+'" r="'+fmt(clamp(1.6+3.2*Math.sqrt(R.w[i]*N),2,18),2)+'" fill="'+(q.t>0?blue:orange)+'" fill-opacity=".55" stroke="'+(q.t>0?blue:orange)+'" stroke-width="1.2"/>').join('');
  h+=(R.f==='x'?polyline([[X(R.thr),Y(-2)],[X(R.thr),Y(2)]],purple,2.4,'8 5'):polyline([[X(-2),Y(R.thr)],[X(2),Y(R.thr)]],purple,2.4,'8 5'))+'</g>';
  legend=legendItem(T`$t=+1$（圆内）`,blue,'point')+legendItem(T`$t=-1$（圆外）`,orange,'point')+legendItem(T`第 $m$ 个决策桩`,purple,'dashed')+legendItem('真实边界',teal,'dashed')+'<span>'+rich(T`圆的大小：训练第 $m$ 个桩时的权重 $w_n^{(m)}$；底色：前 $m$ 个桩合起来的判断`)+'</span>';
  r=readout(T`第 $${m}$ 个桩的 $\epsilon_m$ / $\alpha_m$`,T`${fmt(R.eps,3)}\ /\ ${fmt(R.alpha,3)}`)+readout('前 m 个桩合起来：训练 / 测试错误率'.replace('m',String(m)),T`${fmt(100*o.train,1)}\%\ /\ ${fmt(100*o.test,1)}\%`)+readout(T`最大权重是平均权重的几倍`,fmt(Math.max(...R.w)*N,2));
  return{f,h,legend,r};
 }
 if(step===3){
  const m=Math.round(p.m),C=ada(),o=C.out[m-1],R=C.A.rounds[m-1];
  f=frame(1,150,0,1,T`\text{提升的轮数 }m`,T`\text{比例 / 误差}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=polyline([[X(m),Y(0)],[X(m),Y(1)]],line,1.2)+C.A.rounds.map((S,i)=>dot(fmt(X(i+1),2),fmt(Y(S.eps),2),1.8,muted,.7)).join('');
  h+=polyline([[X(1),Y(.5)],[X(150),Y(.5)]],muted,1,'3 4')+polyline(C.out.map(q=>[X(q.m),Y(q.exp)]),purple,2.4)+polyline(C.out.map(q=>[X(q.m),Y(q.train)]),blue,2.4)+polyline(C.out.map(q=>[X(q.m),Y(q.test)]),orange,2.4)+'</g>';
  legend=legendItem('训练错误率',blue)+legendItem('测试错误率（2000 个新点）',orange)+legendItem(T`平均指数误差 $\frac1N\sum e^{-t_nf_m(\mathbf x_n)}$`,purple)+legendItem(T`每轮的 $\epsilon_m$`,muted,'point');
  r=readout(T`$m=${m}$：训练 / 测试错误率`,T`${fmt(100*o.train,1)}\%\ /\ ${fmt(100*o.test,1)}\%`)+readout('平均指数误差',fmt(o.exp,3))+readout(T`这一轮误差乘上的因子 $2\sqrt{\epsilon_m(1-\epsilon_m)}$`,fmt(2*Math.sqrt(R.eps*(1-R.eps)),3));
  return{f,h,legend,r};
 }
 const d=Math.round(p.depth),E=ensCached(['tree',d,p.flip,seed].join(),()=>ensTreeEval(seed,d,p.flip));
 f=frame(-2,2,-2,2,T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 h+=E.leaves.map(L=>rect(X,Y,L.box[0],L.box[1],L.box[2],L.box[3],L.label>0?blue:orange,L.label>0?.16:.1,line)).join('')+circle(X,Y);
 h+=E.tr.map(q=>dot(fmt(X(q.x),2),fmt(Y(q.y),2),3.4,q.t>0?blue:orange,.85)).join('')+'</g>';
 legend=legendItem(T`$t=+1$（圆内）`,blue,'point')+legendItem(T`$t=-1$（圆外）`,orange,'point')+legendItem('真实边界',teal,'dashed')+'<span>'+rich('每个方框是一片叶子，底色是它判的类别')+'</span>';
 const T0=E.T,g0=ensGini(E.tr),nm=v=>v==='x'?'x_1':'x_2';
 r=readout('最大深度 / 叶子数',T`${d}\ /\ ${E.leaves.length}`)+readout('训练 / 测试正确率',T`${fmt(100*E.train,1)}\%\ /\ ${fmt(100*E.test,1)}\%`)+readout(T`第一刀（基尼指数 ${fmt(g0,3)} → ${fmt(T0.leaf?g0:g0-T0.gain,3)}）`,T0.leaf?T`\text{不切}`:T`${nm(T0.f)}\le ${fmt(T0.thr,2)}`);
 return{f,h,legend,r};
}
defaults.ens={M:20,m:10,depth:4,boot:1,flip:.05};
topics.ens={name:'组合模型',source:'PDF 第 947–968 页',steps:['委员会：多个模型取平均','误差能降多少','AdaBoost：盯住分错的点','指数误差与训练曲线','决策树：沿坐标轴切分'],};
state.params.ens=structuredClone(defaults.ens);
controlSpecs.ens=[['M','委员会人数 $M$',1,50,1,0,''],['m','提升的轮数 $m$',1,150,1,0,''],['depth','树的最大深度',1,8,1,0,''],['boot','训练集（0 为独立新数据，1 为自助采样）',0,1,1,0,''],['flip','标签被翻转的比例',0,.2,.01,2,'']];
presetBank.ens=[['独立新数据',{boot:0}],['提升 150 轮',{m:150}],['树深 8',{depth:8}]];
lessons.ens=[
 {title:'委员会：多个模型取平均',p:[T`“三个臭皮匠，顶一个诸葛亮”（笔记第 948 页）。最简单的组合叫委员会：训练 $M$ 个模型，预测时取平均 $y_\mathrm{COM}(x)=\frac1M\sum y_m(x)$。每个模型都有误差 $\epsilon_m(x)=y_m(x)-h(x)$，方向各不相同时，平均起来会互相抵消。图中灰线是 $M$ 个模型，橙线是它们的平均，绿线是真实曲线。`,T`理想情况是每个模型各用一份独立的新数据训练。实际只有一份数据，Bagging 就用自助采样（bootstrap）：从这 $20$ 个点中有放回地抽 $20$ 次，当作一份新数据，重复 $M$ 次（笔记第 948、950 页）。每份平均只含约 $64\%$ 的不同原始点，缺了两端的点时，单个模型在边上会甩得很厉害，但平均之后就稳了。`],example:{title:'例子：20 个模型',p:[T`自助采样：单个模型的平均误差 $E_\mathrm{AV}=0.071$，委员会 $E_\mathrm{COM}=0.014$，只有五分之一。不过用全部 $20$ 个点只拟合一次，误差是 $0.013$，与委员会差不多。`,T`独立新数据（更多参数里把训练集调到 $0$）：$E_\mathrm{AV}=0.028$，$E_\mathrm{COM}=0.0039$。新数据带来了新信息，所以降得更多。`]},eq:[T`y_\mathrm{COM}(x)=\frac1M\sum_{m=1}^My_m(x)`,T`\epsilon_m(x)=y_m(x)-h(x)`,T`E_\mathrm{AV}=\frac1M\sum_{m=1}^M\mathbb E_x\big[\epsilon_m(x)^2\big]`],terms:[T`PRML 14.7–14.10 式（笔记第 950–951 页，14-003、14-004）。基础模型是 $7$ 次多项式加很小的正则化（$\lambda=0.003$，与“线性回归”模块的拟合方法相同），误差在 $[0,1]$ 的 $201$ 个点上取平均。“约 $64\%$”是本页补充的数字：$1-(19/20)^{20}=0.64$，笔记未给出。`],try:T`把 $M$ 从 $1$ 拖到 $50$，看橙线怎样稳住；再用“独立新数据”预设，比较两种方式。`,deeper:T`平均消掉的是模型之间各不相同的那部分误差（方差）；所有模型共有的偏差平均不掉（笔记第 950 页从偏置–方差的角度解释）。所以委员会适合“偏差小、方差大”的模型，例如次数高的多项式或很深的决策树。`},
 {title:'误差能降多少：1/M 是理想情况',p:[T`如果各模型的误差均值为 $0$ 且互不相关，交叉项全为 $0$，就有 $E_\mathrm{COM}=E_\mathrm{AV}/M$：$10$ 个模型，误差降到十分之一（笔记第 951–952 页的推导）。图中虚线是这个理论值，纵轴取了以 $10$ 为底的对数。`,T`蓝线（独立新数据）起初贴着虚线下降，后来降得越来越慢：剩下的是所有模型共有的偏差，不随 $M$ 减小。橙线（自助采样）很快就停在 $0.012$ 左右，因为每份数据都抽自同一份原始数据，误差高度相关。笔记的结论是：实际改善比理论值小很多，但 $E_\mathrm{COM}$ 不会比 $E_\mathrm{AV}$ 更大（第 952 页）。`],example:{title:'例子：M = 5 与 M = 50',p:[T`独立新数据：$M=5$ 时 $E_\mathrm{COM}=0.0044$，理论 $0.0046$，几乎一样；$M=50$ 时 $0.0022$，理论 $0.0007$，已是理论值的 $3$ 倍。`,T`自助采样：$M=50$ 时 $E_\mathrm{COM}=0.0117$，理论 $0.0024$，差了约 $5$ 倍。`]},eq:[T`E_\mathrm{COM}=\mathbb E_x\Big[\Big(\frac1M\sum_{m=1}^M\epsilon_m(x)\Big)^2\Big]`,T`\mathbb E_x[\epsilon_m\epsilon_l]=0\quad(m\ne l)`,T`\Rightarrow\ E_\mathrm{COM}=\frac1ME_\mathrm{AV}`,T`E_\mathrm{COM}\le E_\mathrm{AV}`],terms:[T`PRML 14.11–14.14 式（笔记第 951–952 页，14-004）。“不会更大”的证明见推导第 2 条（柯西不等式，PRML 习题 14.3），笔记只给了结论。`],try:T`拖动 $M$，看灰色竖线处两条实线与各自虚线的距离；切换训练集方式，看读数怎样变。`,deeper:T`想多降误差，就要让成员“各不相同”。随机森林在自助采样之外，还在每次切分时随机挑选特征（笔记第 948–949 页）。Boosting 换了思路：不追求独立，而是让后面的模型专门补前面的错，这是下一步的内容。`},
 {title:'AdaBoost：盯住分错的点',p:[T`弱学习器只比瞎猜好一点。这里用决策桩：只看一个坐标、切一刀的分类器（笔记第 954 页）。数据是 $[-2,2]^2$ 中的 $120$ 个点，圆 $x_1^2+x_2^2<1.6$ 内为 $+1$（蓝），外为 $-1$（橙），有 $5\%$ 的标签被故意翻转。一个桩只能画一条横线或竖线，不可能画出圆。`,T`每一轮：按当前权重找加权错误最少的桩，算出错误率 $\epsilon_m$ 和发言权 $\alpha_m=\ln\frac{1-\epsilon_m}{\epsilon_m}$，再把它分错的点的权重乘以 $e^{\alpha_m}$（圆变大），下一个桩就会更照顾这些点。最后按 $\alpha_m$ 加权投票。底色是前 $m$ 个桩合起来的判断：从一条直线慢慢长成一块方方的“圆”。`],example:{title:'例子：前 10 轮',p:[T`第 $1$ 个桩几乎把所有点都判成 $-1$，错了全部 $38$ 个标为 $+1$ 的点：$\epsilon_1=0.317$，$\alpha_1=0.769$。这 $38$ 个点的权重乘以 $e^{0.769}=2.16$，第 $2$ 个桩就转去切 $x_2\le0.88$。`,T`$10$ 轮后，训练错误率 $13.3\%$，测试错误率 $22.1\%$。$150$ 轮后训练错误率降到 $2.5\%$，最大的圆（权重是平均值的 $6.3$ 倍）落在 $(0.02,\ 0.59)$：圆内却标成了 $-1$，正是一个被翻转的点。`]},eq:[T`\epsilon_m=\frac{\sum_nw_n^{(m)}I(y_m(\mathbf x_n)\ne t_n)}{\sum_nw_n^{(m)}}`,T`\alpha_m=\ln\frac{1-\epsilon_m}{\epsilon_m}`,T`w_n^{(m+1)}=w_n^{(m)}\exp\{\alpha_mI(y_m(\mathbf x_n)\ne t_n)\}`,T`Y_M(\mathbf x)=\mathrm{sign}\Big(\sum_{m=1}^M\alpha_my_m(\mathbf x)\Big)`],terms:[T`PRML 14.15–14.19 式（笔记第 952–954 页，14-005）；书上图 14.2 也用决策桩，最多 $150$ 个（笔记第 954 页，14-006）。本页的圆形数据是自拟的；每轮的桩在两个坐标、所有相邻样本的中点、两个方向中穷举选出。`],try:T`把轮数 $m$ 从 $1$ 一格一格拖到 $10$，看哪些圆变大、紫色虚线跳到哪里；再拖到 $150$，找最大的圆。`,deeper:T`$\epsilon_m=0.5$ 时 $\alpha_m=0$，权重不变，什么也学不到：弱学习器必须比瞎猜好（笔记第 954 页）。桩可以选正反两个方向，所以加权错误率总能做到不超过 $0.5$。本页补充：桩加起来的形状是 $g(x_1)+k(x_2)$，而 $x_1^2+x_2^2<1.6$ 恰好也是这种形状，所以能拼得不错；斜着的边界就难得多。`},
 {title:'指数误差：AdaBoost 在最小化什么',p:[T`AdaBoost 也可以看作逐个加桩，每次让指数误差 $E=\sum_n\exp\{-t_nf_m(\mathbf x_n)\}$ 尽量小，其中 $f_m=\frac12\sum_{l\le m}\alpha_ly_l$（笔记第 955–958 页）。对 $\alpha_m$ 求导令其为 $0$，得到的正是上一步的 $\alpha_m$ 和权重更新公式。分对时 $t_nf_m>0$，误差小于 $1$；分错时大于 $1$，所以紫线总在蓝线上方。`,T`本页推导：每加一个桩，指数误差恰好乘以 $2\sqrt{\epsilon_m(1-\epsilon_m)}$。只要 $\epsilon_m<0.5$，这个因子就小于 $1$，紫线一直下降，训练错误率也被压下去。测试错误率却在 $30$ 轮左右就不再下降：测试集也有 $5\%$ 的翻转标签，而指数误差对“错得很离谱”的点罚得特别重，翻转的点权重越来越大，桩被它们牵着走（笔记第 961–962 页：比交叉熵更容易受离群点影响）。`],example:{title:'例子：翻转比例 5%',p:[T`$m=10$：训练 $13.3\%$，测试 $22.1\%$，平均指数误差 $0.614$。$m=29$ 时测试最低，$15.8\%$。$m=150$：训练 $2.5\%$，测试 $19.6\%$，指数误差 $0.179$。`,T`没有翻转（更多参数中调到 $0$）时，$150$ 轮后训练 $0\%$，测试 $7.2\%$；翻转 $15\%$ 时测试升到 $31\%$。`]},eq:[T`E=\sum_{n=1}^N\exp\{-t_nf_m(\mathbf x_n)\}`,T`f_m=\frac12\sum_{l=1}^m\alpha_ly_l`,T`E_m=2\sqrt{\epsilon_m(1-\epsilon_m)}\;E_{m-1}`,T`y^\ast(\mathbf x)=\frac12\ln\frac{p(t=1\mid\mathbf x)}{p(t=-1\mid\mathbf x)}`],terms:[T`PRML 14.20–14.28 式（笔记第 955–959 页，14-008 至 14-011）；几种误差函数的比较见第 959–962 页（14-012）。第二行是本页把最优 $\alpha_m$ 代回笔记第 957 页的式子得到的，见推导第 4 条，未与笔记核对。`],try:T`在更多参数中把翻转比例调到 $0$，再调到 $0.15$，比较橙线；拖动轮数，看第三个读数总小于 $1$。`,deeper:T`指数误差的最优解是对数几率的一半（笔记第 959 页），所以 AdaBoost 是在用一堆桩拼出对数几率。换成交叉熵 $\ln(1+e^{-ty})$ 对离群点更宽容，也能推广到多类（第 962 页）。`},
 {title:'决策树：沿坐标轴切分',p:[T`决策树是一串“如果 $x_2\le0.88$ 就往左”的判断（笔记第 962–963 页）。分类用的 CART 每次在所有坐标、所有切点中，挑切完后基尼指数最小的一刀：$\mathrm{Gini}(D,A)=\frac{|D_1|}{|D|}\mathrm{Gini}(D_1)+\frac{|D_2|}{|D|}\mathrm{Gini}(D_2)$，二分类时 $\mathrm{Gini}(p)=2p(1-p)$（第 964 页）。基尼指数越小，框里的点越“纯”。`,T`树越深，框切得越碎：深度 $4$ 时测试正确率 $85.9\%$，深度 $8$ 时训练达到 $100\%$，测试反而降到 $84.1\%$，这就是过拟合，要靠剪枝 $C_\alpha(T)=C(T)+\alpha|T|$ 控制叶子数（第 966 页）。所有框都与坐标轴平行，圆形边界只能用台阶去逼近，这是书上指出的缺点（第 967 页）。`],example:{title:'例子：第一刀',p:[T`$120$ 个点中 $38$ 个是 $+1$：$\mathrm{Gini}=2\times\frac{38}{120}\times\frac{82}{120}=0.433$。第一刀切在 $x_2\le0.88$，切完后加权基尼指数 $0.371$。`,T`笔记的贷款例子（第 964–966 页）：在“是否有房”上切的 $\mathrm{Gini}(D,A_3=1)=0.27$ 最小，所以先按它切，有房的人全部放贷，直接成为叶子。`]},eq:[T`\mathrm{Gini}(p)=\sum_{k=1}^Kp_k(1-p_k)=1-\sum_{k=1}^Kp_k^2`,T`\mathrm{Gini}(D,A)=\frac{|D_1|}{|D|}\mathrm{Gini}(D_1)`,T`\qquad\qquad+\frac{|D_2|}{|D|}\mathrm{Gini}(D_2)`,T`C_\alpha(T)=C(T)+\alpha|T|`],terms:[T`PRML 14.29–14.33 式，CART、基尼指数与贷款例子（笔记第 962–966 页，14-014）；可解释性与缺点见第 966–967 页（14-015、14-018）。本页只按最大深度停止生长，没有实现剪枝；同样好的切法取最先找到的那一个。`],try:T`把深度从 $1$ 拖到 $8$，看框怎样变碎、测试正确率在哪一步最高；再把翻转比例调大。`,deeper:T`树的好处是看得懂，每个判断都能写成一句话（笔记第 966 页）。缺点是硬划分、只能沿坐标轴、做回归时不平滑（第 967 页）。把硬划分换成按概率分配，就是混合专家模型（第 968 页）；把很多棵树用 bagging 平均起来，就是随机森林（第 948 页）。`}
];
quizBank.ens=[
 question(T`自助采样从 $20$ 个点中有放回地抽 $20$ 次，得到的一份新数据通常是什么样？`,[[T`恰好包含全部 $20$ 个原始点`,T`有放回地抽，会重复抽到同一个点。`],[T`有的点出现好几次，有的点一次也没抽到`,T`平均只含约 $64\%$ 的不同原始点：$1-(19/20)^{20}=0.64$。`],[T`只含 $10$ 个点`,T`每份都抽满 $20$ 次。`],[T`与原始数据无关的新点`,T`自助采样只从原数据中抽（笔记第 948、950 页）。`]],1,T`“有放回”意味着什么？`,T`第 1 步课文第二段末尾的数字。`,{}),
 question(T`$5$ 个模型的误差互不相关、均值为 $0$，$E_\mathrm{AV}=0.03$，委员会的误差约为？`,[[T`$0.15$`,T`平均不会让误差变大。`],[T`$0.03$`,T`那是误差完全相同（完全相关）时。`],[T`$0.006$`,T`$E_\mathrm{COM}=E_\mathrm{AV}/M=0.03/5$（PRML 14.13 式）。`],[T`$0.0012$`,T`除以了 $M^2$；交叉项为 $0$ 后还剩 $M$ 项。`]],2,T`看推导第 1 条。`,T`用“独立新数据”预设，把 $M$ 调到 $5$，比较第一、二个读数。`,{}),
 question(T`AdaBoost 某一轮 $\epsilon_m=0.25$，被这个桩分错的点权重乘以多少？`,[[T`不变`,T`只有 $\epsilon_m=0.5$ 时才不变。`],[T`$0.25$`,T`那是错误率本身。`],[T`$\ln3\approx1.10$`,T`这是 $\alpha_m$，权重乘的是 $e^{\alpha_m}$。`],[T`$3$`,T`$e^{\alpha_m}=\frac{1-\epsilon_m}{\epsilon_m}=3$（笔记第 953 页）。`]],3,T`$e^{\alpha_m}$ 等于什么？`,T`第 3 步第 1 轮：$e^{0.769}=2.16=0.683/0.317$。`,{}),
 question(T`训练错误率已经降到 $0$，继续提升，平均指数误差会？`,[[T`继续下降`,T`每轮乘以 $2\sqrt{\epsilon_m(1-\epsilon_m)}<1$，而且分对的点 $t_nf_m$ 还在变大。`],[T`保持不变`,T`指数误差不只看分对分错，还看 $t_nf_m$ 有多大。`],[T`开始上升`,T`每轮都选使它下降的 $\alpha_m$。`],[T`变为 $0$`,T`$e^{-t_nf_m}$ 永远大于 $0$。`]],0,T`看推导第 4 条。`,T`第 4 步在更多参数中把翻转比例调到 $0$、轮数拖到 $150$，看蓝线到 $0$ 以后的紫线。`,{}),
 question(T`一个结点有 $10$ 个样本，其中 $4$ 个正类，基尼指数是？`,[[T`$0.4$`,T`那是正类比例 $p$。`],[T`$0.24$`,T`漏了系数 $2$。`],[T`$0.48$`,T`$2p(1-p)=2\times0.4\times0.6$（笔记第 964 页）。`],[T`$0.6$`,T`那是负类比例。`]],2,T`二分类时 $\mathrm{Gini}(p)=2p(1-p)$。`,T`第 5 步第三个读数：$2\times\frac{38}{120}\times\frac{82}{120}=0.433$。`,{})
];
derivations.ens=[['误差互不相关时降到 1/M',T`E_\mathrm{COM}=\frac1{M^2}\sum_{m=1}^M\sum_{l=1}^M\mathbb E_x[\epsilon_m\epsilon_l]=\frac1{M^2}\sum_{m=1}^M\mathbb E_x[\epsilon_m^2]=\frac1ME_\mathrm{AV}`,T`$m\ne l$ 时 $\mathbb E_x[\epsilon_m\epsilon_l]=0$，只剩 $M$ 个平方项（笔记第 951–952 页）。`],['委员会不会比平均更差',T`\Big(\frac1M\sum_{m=1}^M\epsilon_m\Big)^2\le\frac1M\sum_{m=1}^M\epsilon_m^2\ \Rightarrow\ E_\mathrm{COM}\le E_\mathrm{AV}`,T`柯西不等式，对每个 $x$ 成立后再取期望（PRML 习题 14.3）。笔记第 952 页给出结论，这里的证明是本页补充的。`],['发言权 α 的由来',T`E=\big(e^{\alpha_m/2}-e^{-\alpha_m/2}\big)\sum_nw_n^{(m)}I_n+e^{-\alpha_m/2}\sum_nw_n^{(m)}\ \Rightarrow\ e^{\alpha_m}=\frac{1-\epsilon_m}{\epsilon_m}`,T`$I_n=I(y_m(\mathbf x_n)\ne t_n)$；对 $\alpha_m$ 求导令其为 $0$ 即得（笔记第 957–958 页）。`],['每轮指数误差乘的因子',T`E_m=W\big(\epsilon_me^{\alpha_m/2}+(1-\epsilon_m)e^{-\alpha_m/2}\big)=2\sqrt{\epsilon_m(1-\epsilon_m)}\,W`,T`$W=\sum_nw_n^{(m)}=E_{m-1}$，代入 $e^{\alpha_m/2}=\sqrt{(1-\epsilon_m)/\epsilon_m}$。本页推导，未与笔记核对；冒烟测试逐轮检查了它。`],['最优输出是半个对数几率',T`\frac{\partial}{\partial y}\mathbb E_t[e^{-ty}]=e^{y}p(t=-1\mid\mathbf x)-e^{-y}p(t=1\mid\mathbf x)=0\ \Rightarrow\ y=\frac12\ln\frac{p(t=1\mid\mathbf x)}{p(t=-1\mid\mathbf x)}`,T`PRML 14.28 式（笔记第 958–959 页，14-011）。`]];
assemblyConnections.ens=[
 {title:'多个传感器取平均',body:[T`同一个位置用 $M$ 个独立的测头去测再取平均，随机误差的方差降到 $1/M$，正是第 2 步的理想情况。`,T`但所有测头共用的系统误差（例如夹具偏移）不会因为平均而减小，就像蓝线最后停住的那部分偏差。这是教学推演。`],more:[['先查共有误差',T`换测头、换夹具各测一次，比较平均值之间的差别。`],['相关的测头',T`若误差相关系数为 $\rho$，平均后的方差约为 $\sigma^2(\rho+(1-\rho)/M)$，$M$ 再大也低于不了 $\rho\sigma^2$（统计常识，非笔记内容）。`]]},
 {title:'用自助采样估计标定的不确定度',body:[T`只有一批标定数据时，可以自助采样出多份数据，各拟合一次标定模型，看这些模型之间差多少，作为不确定度的粗略估计。`,T`第 1 步显示：自助采样的平均不一定比全部数据拟合一次更准，它的主要价值在于看出“模型有多不稳”。这是教学推演。`],more:[['看哪里不稳',T`灰线在两端散得最开，说明那里的数据不够。`],['补数据',T`在灰线分歧大的位置补测，比增加委员会人数更有用。`]]},
 {title:'用简单阈值规则检测缺陷',body:[T`缺陷检测中，每条规则只看一个特征的阈值（例如力矩是否超过某值），就是一个决策桩。AdaBoost 把许多条这样的规则加权组合成一个更强的判别器。`,T`被反复分错的样本权重会越来越大，往往是标错的样本或罕见的缺陷，值得人工复查（第 3、4 步）。这是教学推演。`],more:[['复查高权重样本',T`第 3 步中最大的圆正是一个被翻转的标签。`],['何时停止',T`用留出的数据看测试错误率，在它不再下降时停止（第 4 步约 $30$ 轮）。`]]},
 {title:'用决策树做故障诊断',body:[T`装配失败的原因可以用决策树来归纳：“插入力 $>$ 某值且位置偏差 $>$ 某值时失败”。每条路径都能写成一句工程师看得懂的话，这是树最大的优点（笔记第 966–967 页）。`,T`树太深会记住偶然的样本，需要限制深度或剪枝（第 5 步）。这是教学推演。`],more:[['树的深度',T`第 5 步深度 $4$ 时测试最好，再深反而变差。`],['不确定性',T`叶子里的样本少时，判断并不可靠；随机森林可以缓解（笔记第 948 页）。`]]},
 {title:'斜着的边界怎么办',body:[T`如果失败取决于两个量的组合（例如 $x$、$y$ 两个方向偏差之和），轴对齐的树和桩都要切很多刀（笔记第 967 页的缺点）。`,T`常见的做法是先构造组合特征（例如 $x+y$ 或偏差的模长），再交给树或提升方法。这是教学推演。`],more:[['与圆形数据的关系',T`本页的圆边界能写成 $g(x_1)+k(x_2)$，所以桩拼得不错；换成斜线边界就难得多。`],['软划分',T`把硬划分换成按概率分配就是混合专家模型（笔记第 968 页）。`]]}
];
// ---- Learning theory (LearningTheory.pdf): empirical vs expected risk, choosing among many models, shattering and VC dimension,
// growth functions, and structural risk minimisation.
// A fixed classifier with true error rate LT_P: each test sample is an error with probability LT_P, so the empirical error is a
// binomial frequency. runs x l indicator draws.
const LT_P=.2;
function ltRuns(seed,runs,l,off=1201){const out=[];for(let k=0;k<runs;k++){const r=rng(seed+off+53*k),a=new Array(l);let s=0;for(let i=0;i<l;i++){if(r()<LT_P)s++;a[i]=s/(i+1)}out.push(a)}return out}
// Hoeffding: P(|E - E^| >= eps) <= 2 exp(-2 l eps^2), so with probability at least 1 - delta, |E - E^| < sqrt(ln(2/delta) / (2l)).
const ltHoeff=(l,delta,N=1)=>Math.sqrt(Math.log(2*N/delta)/(2*l));
// N guessing models on l samples whose labels are independent of the input: each model is right with probability 1/2 on every sample,
// so its training error is Binomial(l, 1/2)/l and its true error is exactly 1/2.
function ltGuessers(seed,N,l){const r=rng(seed+2203),out=new Array(N);for(let k=0;k<N;k++){let s=0;for(let i=0;i<l;i++)if(r()<.5)s++;out[k]=s/l}return out}
// Linear classifiers in the plane: a labelling of the points is realisable iff some direction w separates the projections strictly.
// Candidates: 720 grid directions plus the normals of every pair difference turned by +-1e-6; the widest gap is kept for drawing.
function ltSeparate(pts,lab){const pos=pts.filter((_,i)=>lab[i]),neg=pts.filter((_,i)=>!lab[i]);if(!pos.length||!neg.length)return{ok:true,w:null};
 const dirs=[];for(let i=0;i<720;i++)dirs.push(PI*i/360);for(let i=0;i<pts.length;i++)for(let j=i+1;j<pts.length;j++){const a=Math.atan2(pts[j][1]-pts[i][1],pts[j][0]-pts[i][0])+PI/2;for(const e of[-1e-6,1e-6])dirs.push(a+e,a+PI+e)}
 let best={gap:-Infinity};for(const a of dirs){const w=[Math.cos(a),Math.sin(a)],pr=q=>w[0]*q[0]+w[1]*q[1],lo=Math.min(...pos.map(pr)),hi=Math.max(...neg.map(pr));if(lo-hi>best.gap)best={gap:lo-hi,w,c:(lo+hi)/2}}
 return best.gap>1e-9?{ok:true,w:best.w,c:best.c}:{ok:false}}
// Point layouts: 0 = general (convex) position, 1 = a special layout (three on a line; a point inside the triangle; the centre of a square).
function ltPoints(n,layout){const G=[[[0,0]],[[-.5,-.3],[.5,.3]],[[-.6,-.45],[.6,-.45],[0,.6]],[[-.6,-.5],[.6,-.4],[.5,.6],[-.5,.5]],Array.from({length:5},(_,i)=>[.65*Math.cos(PI/2+2*PI*i/5),.65*Math.sin(PI/2+2*PI*i/5)])];
 const S=[G[0],G[1],[[-.6,-.6],[0,0],[.6,.6]],[[-.65,-.5],[.65,-.5],[0,.65],[0,-.08]],[[-.6,-.6],[.6,-.6],[.6,.6],[-.6,.6],[0,0]]];return(layout?S:G)[n-1].map(q=>q.map(nnRound))}
// All 2^n labellings with their separability.
function ltDichotomies(n,layout){const pts=ltPoints(n,layout),out=[];for(let m=0;m<1<<n;m++){const lab=pts.map((_,i)=>(m>>i&1)===1);out.push({lab,...ltSeparate(pts,lab)})}return{pts,all:out,count:out.filter(o=>o.ok).length}}
// Binomial coefficients as floating point numbers (exact for the sizes used here).
const ltChoose=(n,k)=>{if(k<0||k>n)return 0;let c=1;for(let i=1;i<=k;i++)c=c*(n-k+i)/i;return c};
// Growth function bounds for VC dimension h: Sauer's sum, the slide's bound h(ln(l/h) + 1) on ln m(l), and Cover's count of dichotomies of
// l points in general position by affine hyperplanes in R^(h-1) (VC dimension h): 2 sum_{i<h} C(l-1, i).
const ltSauer=(l,h)=>{let s=0;for(let i=0;i<=Math.min(h,l);i++)s+=ltChoose(l,i);return s};
const ltCover=(l,h)=>{let s=0;for(let i=0;i<h;i++)s+=ltChoose(l-1,i);return Math.min(2**l,2*s)};
const ltLogBound=(l,h)=>l<=h?l*Math.LN2:h*(Math.log(l/h)+1);
// Vapnik's bound for a bounded non-negative loss (B = 1) with VC dimension h: R <= Remp + (E/2)(1 + sqrt(1 + 4 Remp / E)),
// E = 4 (h (ln(2l/h) + 1) - ln(eta/4)) / l, holding with probability at least 1 - eta for all functions of the set.
function ltVapnik(remp,h,l,eta){const E=4*(h*(Math.log(2*l/h)+1)-Math.log(eta/4))/l;return{E,conf:E/2*(1+Math.sqrt(1+4*remp/E)),bound:remp+E/2*(1+Math.sqrt(1+4*remp/E))}}
// The PAC sample size of the slides for VC dimension d: smallest N with N >= (8/eps^2) ln(4((2N)^d + 1)/delta), by fixed-point iteration.
function ltPacN(d,eps,delta){const g=N=>8/(eps*eps)*Math.log(4*(Math.pow(2*N,d)+1)/delta);let N=1000;for(let i=0;i<200;i++){const M=g(N);if(Math.abs(M-N)<1e-9)break;N=M}return N}
// Structural risk minimisation on the line: S_k = labellings with at most k change points (VC dimension k + 1). Data: x uniform on [0, 1],
// t = sign(sin(4 pi x + 0.5)) with 10% of labels flipped. ERM in S_k is exact by dynamic programming over the sorted points.
const LT_FLIP=.1,ltTarget=x=>Math.sin(4*PI*x+.5)>0?1:-1;
function ltLineData(seed,n,off){const r=rng(seed+off),d=[];for(let i=0;i<n;i++){const x=nnRound(r());let t=ltTarget(x);if(r()<LT_FLIP)t=-t;d.push({x,t})}return d.sort((a,b)=>a.x-b.x)}
function ltErm(d,k){const n=d.length,INF=1e9;let dp=[[0,0]].concat(Array.from({length:k},()=>[INF,INF]));const back=[];
 // dp[j][s]: fewest mistakes on the points so far with j changes, current label s (0: -1, 1: +1).
 for(let i=0;i<n;i++){const nd=Array.from({length:k+1},()=>[INF,INF]),bk=Array.from({length:k+1},()=>[null,null]),c=s=>(s?1:-1)!==d[i].t?1:0;
  for(let j=0;j<=k;j++)for(let s=0;s<2;s++){if(i===0){if(j===0){nd[0][s]=c(s);bk[0][s]=[0,s]}continue}
   const stay=dp[j][s],sw=j>0?dp[j-1][1-s]:INF;if(stay<=sw){nd[j][s]=stay+c(s);bk[j][s]=[j,s]}else{nd[j][s]=sw+c(s);bk[j][s]=[j-1,1-s]}}
  dp=nd;back.push(bk)}
 let bj=0,bs=0;for(let j=0;j<=k;j++)for(let s=0;s<2;s++)if(dp[j][s]<dp[bj][bs])bj=j,bs=s;
 const lab=new Array(n);let j=bj,s=bs;for(let i=n-1;i>=0;i--){lab[i]=s?1:-1;[j,s]=back[i][j][s]}
 const cuts=[];for(let i=1;i<n;i++)if(lab[i]!==lab[i-1])cuts.push((d[i-1].x+d[i].x)/2);
 return{err:dp[bj][bs]/n,lab,cuts,first:lab[0]}}
const ltPredict=(M,x)=>{let s=M.first;for(const c of M.cuts)if(x>c)s=-s;return s};
function ltSrm(seed,l,eta,K=16){const d=ltLineData(seed,l,3301),te=ltLineData(seed,4000,3407);return Array.from({length:K+1},(_,k)=>{const M=ltErm(d,k),test=te.filter(q=>ltPredict(M,q.x)!==q.t).length/te.length;return{k,h:k+1,train:M.err,test,...ltVapnik(M.err,k+1,l,eta),M}})}
const ltCache=new Map();
function ltCached(key,fn){if(ltCache.has(key))return ltCache.get(key);const v=fn();if(ltCache.size>40)ltCache.delete(ltCache.keys().next().value);ltCache.set(key,v);return v}
function ltPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red'),line=color('line'),panel=color('panel');
 const seed=state.seed,l=Math.round(p.l),delta=p.delta;
 const fill=(pts,col,op)=>'<polygon points="'+pts.map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+col+'" fill-opacity="'+op+'"/>';
 let f,h,legend='',r;
 if(step===0){
  const R=ltCached(['runs',seed].join(),()=>ltRuns(seed,200,2000)),e=ltHoeff(l,delta),out=R.filter(a=>Math.abs(a[l-1]-LT_P)>=e).length,Ls=Array.from({length:240},(_,i)=>Math.max(1,l*(i+1)/240));
  f=frame(1,l,0,.6,T`\text{样本数 }l`,T`\text{经验错误率 }\hat E`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=fill([...Ls.map(L=>[X(L),Y(LT_P+ltHoeff(L,delta))]),...Ls.slice().reverse().map(L=>[X(L),Y(LT_P-ltHoeff(L,delta))])],blue,.1);
  const step1=Math.max(1,Math.floor(l/400));
  R.slice(1,30).forEach(a=>{const pts=[];for(let i=0;i<l;i+=step1)pts.push([X(i+1),Y(a[i])]);pts.push([X(l),Y(a[l-1])]);h+=polyline(pts,muted,1).replace('stroke-width="1"','stroke-width="1" stroke-opacity=".5"')});
  {const pts=[];for(let i=0;i<l;i+=step1)pts.push([X(i+1),Y(R[0][i])]);pts.push([X(l),Y(R[0][l-1])]);h+=polyline(pts,orange,2.4)}
  h+=polyline([[X(1),Y(LT_P)],[X(l),Y(LT_P)]],ink,1.6,'6 4')+'</g>';
  legend=legendItem(T`真实错误率 $E=0.2$`,ink,'dashed')+legendItem('第 1 次测试的累计错误率',orange)+legendItem('另外 29 次',muted)+'<span>'+rich(T`浅蓝带：$E\pm\sqrt{\ln(2/\delta)/(2l)}$`)+'</span>';
  r=readout(T`$l=${l}$ 时的带宽 $\epsilon$`,fmt(e,3))+readout(T`200 次测试中落在带外的次数（允许约 ${fmt(200*delta,0)} 次）`,String(out))+readout(T`要让 $\epsilon=0.05$，需要的样本数`,fmt(Math.ceil(Math.log(2/delta)/(2*.05*.05)),0));
  return{f,h,legend,r};
 }
 if(step===1){
  const N=Math.max(1,Math.round(10**p.logN)),G=ltCached(['guess',N,l,seed].join(),()=>ltGuessers(seed,N,l)),mn=Math.min(...G),e1=ltHoeff(l,delta),eN=ltHoeff(l,delta,N),bins=40,lo=clamp(Math.floor((Math.min(mn,.5-eN)-.04)*20)/20,0,.45),hi=1-lo,cnt=new Array(bins).fill(0);
  G.forEach(v=>cnt[clamp(Math.floor((v-lo)/(hi-lo)*bins),0,bins-1)]++);const top=Math.max(...cnt)*1.15;
  f=frame(lo,hi,0,top,T`\text{训练错误率}`,T`\text{模型个数}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=cnt.map((c,i)=>c?'<rect x="'+fmt(X(lo+(hi-lo)*i/bins),2)+'" y="'+fmt(Y(c),2)+'" width="'+fmt(X(lo+(hi-lo)/bins)-X(lo)-1,2)+'" height="'+fmt(Y(0)-Y(c),2)+'" fill="'+muted+'" fill-opacity=".55"/>':'').join('');
  const vl=(x,col,w,dash)=>polyline([[X(x),Y(0)],[X(x),Y(top)]],col,w,dash);
  h+=vl(.5,teal,2.2,'')+vl(.5-e1,purple,1.8,'6 4')+vl(.5-eN,red,1.8,'6 4')+vl(mn,orange,2.6,'')+'</g>';
  legend=legendItem(T`真实错误率 $0.5$`,teal)+legendItem('训练错误率最低的模型',orange)+legendItem(T`只有一个模型时的下限 $0.5-\epsilon_1$`,purple,'dashed')+legendItem(T`$N$ 个模型时的下限 $0.5-\epsilon_N$`,red,'dashed');
  r=readout(T`$N=${N}$ 个模型中最好的训练错误率`,fmt(mn,3))+readout(T`$\epsilon_1$ / $\epsilon_N$`,T`${fmt(e1,3)}\ /\ ${fmt(eN,3)}`)+readout('真实错误率比它高出',fmt(.5-mn,3));
  return{f,h,legend,r};
 }
 if(step===2){
  const n=Math.round(p.npts),D=ltDichotomies(n,p.layout?1:0),tot=1<<n;
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,small=W<520,cols=tot<=4?tot:small?4:Math.min(8,tot/2),rows=Math.ceil(tot/cols),gap=small?8:14;
  const s=Math.min((W-24-gap*(cols-1))/cols,(H-24-gap*(rows-1))/rows),x0=(W-(cols*s+gap*(cols-1)))/2,y0=(H-(rows*s+gap*(rows-1)))/2;
  h='';
  D.all.forEach((o,k)=>{const cx=x0+(k%cols)*(s+gap),cy=y0+Math.floor(k/cols)*(s+gap),P=q=>[cx+s/2+q[0]*s*.42,cy+s/2-q[1]*s*.42];
   h+='<rect x="'+fmt(cx,1)+'" y="'+fmt(cy,1)+'" width="'+fmt(s,1)+'" height="'+fmt(s,1)+'" rx="6" fill="'+(o.ok?panel:red)+'" fill-opacity="'+(o.ok?1:.1)+'" stroke="'+(o.ok?line:red)+'" stroke-width="'+(o.ok?1:2)+'"/>';
   if(o.ok&&o.w){// Clip the line w . x = c to the panel square [-1.15, 1.15]^2.
    const d=[-o.w[1],o.w[0]],b=[o.w[0]*o.c,o.w[1]*o.c];let t0=-9,t1=9;for(let i=0;i<2;i++){if(Math.abs(d[i])<1e-12)continue;const a=(-1.15-b[i])/d[i],c=(1.15-b[i])/d[i];t0=Math.max(t0,Math.min(a,c));t1=Math.min(t1,Math.max(a,c))}
    if(t1>t0)h+=polyline([P([b[0]+t0*d[0],b[1]+t0*d[1]]),P([b[0]+t1*d[0],b[1]+t1*d[1]])],ink,1.6,'5 3')}
   if(!o.ok){const m=s*.12;h+=polyline([[cx+s-m-8,cy+m],[cx+s-m,cy+m+8]],red,2)+polyline([[cx+s-m,cy+m],[cx+s-m-8,cy+m+8]],red,2)}
   h+=D.pts.map((q,i)=>{const [u,v]=P(q);return dot(fmt(u,1),fmt(v,1),Math.max(3,s*.07),o.lab[i]?blue:orange,.95)}).join('')});
  legend=legendItem('标为 +1',blue,'point')+legendItem('标为 −1',orange,'point')+legendItem('能分开它们的一条直线',ink,'dashed')+'<span>'+rich('红框：没有任何直线能分开')+'</span>';
  r=readout(T`直线能实现的分法 / 全部 $2^${n}$ 种`,T`${D.count}\ /\ ${tot}`)+readout('这组点被打散了吗',D.count===tot?T`\text{是}`:T`\text{否}`)+readout('平面上直线的 VC 维','3');
  return{f,h,legend,r};
 }
 if(step===3){
  const hh=Math.round(p.h),Lm=40,ls=Array.from({length:Lm},(_,i)=>i+1);
  f=frame(1,Lm,0,Lm*Math.LN2*1.02,T`\text{样本数 }l`,T`\ln m(l)`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=polyline([[X(hh),Y(0)],[X(hh),Y(Lm*Math.LN2)]],line,1.2)+polyline(ls.map(v=>[X(v),Y(v*Math.LN2)]),muted,2,'6 4')+polyline(ls.map(v=>[X(v),Y(ltLogBound(v,hh))]),orange,2.2,'7 4')+polyline(ls.map(v=>[X(v),Y(Math.log(ltSauer(v,hh)))]),purple,2.2)+polyline(ls.map(v=>[X(v),Y(Math.log(ltCover(v,hh)))]),blue,2.6)+'</g>';
  legend=legendItem(T`全部打散：$l\ln2$`,muted,'dashed')+legendItem(T`资料的界 $h(\ln\frac lh+1)$`,orange,'dashed')+legendItem(T`$\ln\sum_{i\le h}\binom li$`,purple)+legendItem(T`$\mathbb R^{${hh-1}}$ 中的线性分类器（一般位置）`,blue);
  const N=ltPacN(hh,.1,.1);
  const sci=v=>{if(v<1e6)return fmt(v,0);const e=Math.floor(Math.log10(v));return fmt(v/10**e,1)+'\\times10^{'+e+'}'};
  r=readout(T`$l=40$：线性分类器的分法 / $2^{40}$`,T`${sci(ltCover(40,hh))}\ /\ 1.1\times10^{12}`)+readout(T`$l=40$ 时 $\ln m$：实际 / 资料的界`,T`${fmt(Math.log(ltCover(40,hh)),1)}\ /\ ${fmt(ltLogBound(40,hh),1)}`)+readout(T`$\epsilon=\delta=0.1$ 时 VC 界要求的样本数`,fmt(N,0));
  return{f,h,legend,r};
 }
 const S=ltCached(['srm',l,delta,seed].join(),()=>ltSrm(seed,l,delta)),bk=S.reduce((a,b)=>b.bound<a.bound?b:a),tk=S.reduce((a,b)=>b.test<a.test?b:a);
 f=frame(0,16,0,1,T`\text{跳变次数 }k`,T`\text{错误率}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 h+=fill([...S.map(o=>[X(o.k),Y(o.bound)]),...S.slice().reverse().map(o=>[X(o.k),Y(o.train)])],purple,.08);
 h+=polyline(S.map(o=>[X(o.k),Y(o.bound)]),purple,2.4)+polyline(S.map(o=>[X(o.k),Y(o.test)]),orange,2.4)+polyline(S.map(o=>[X(o.k),Y(o.train)]),blue,2.4)+polyline([[X(0),Y(LT_FLIP)],[X(16),Y(LT_FLIP)]],teal,1.4,'6 4');
 h+=dot(fmt(X(bk.k),2),fmt(Y(Math.min(bk.bound,.995)),2),5.5,purple)+dot(fmt(X(tk.k),2),fmt(Y(tk.test),2),5.5,orange)+'</g>';
 legend=legendItem('训练错误率',blue)+legendItem('测试错误率（4000 个新点）',orange)+legendItem('保证风险（训练错误率 + 置信范围）',purple)+legendItem('最好也只能做到 10%',teal,'dashed');
 r=readout('SRM 选的 k / 它的保证风险',T`${bk.k}\ /\ ${fmt(bk.bound,3)}`)+readout('测试集选的 k / 测试错误率',T`${tk.k}\ /\ ${fmt(tk.test,3)}`)+readout(T`$k=16$：训练 / 测试错误率`,T`${fmt(S[16].train,3)}\ /\ ${fmt(S[16].test,3)}`);
 return{f,h,legend,r};
}
defaults.lt={l:200,npts:3,h:3,logN:2,delta:.05,layout:0};
topics.lt={name:'学习理论',source:'LearningTheory.pdf 第 24–128 页',steps:['训练误差与真实误差','模型挑多了会被运气骗','打散与 VC 维','生长函数与样本量','结构风险最小化'],};
state.params.lt=structuredClone(defaults.lt);
controlSpecs.lt=[['l','样本数 $l$',10,2000,10,0,''],['npts','点的个数',1,5,1,0,''],['h','VC 维 $h$',2,10,1,0,''],['logN','候选模型个数 $N$',0,3.3,.1,0,'pow10'],['delta','允许出错的概率 $\\delta$',.01,.5,.01,2,''],['layout','点的摆法（0 为一般位置，1 为特殊位置）',0,1,1,0,'']];
presetBank.lt=[['l = 2000',{l:2000}],['1000 个候选模型',{logN:3}],['4 个点',{npts:4}]];
lessons.lt=[
 {title:'训练误差与真实误差',p:[T`学习的目标是让真实风险 $R(\alpha)=\int Q(z,\alpha)\,dF(z)$ 最小，但分布 $F$ 未知，只能用 $l$ 个样本上的平均 $R_\mathrm{emp}(\alpha)$ 代替，这就是经验风险最小化（ERM）（资料第 26–28 页）。学习理论要回答：$R_\mathrm{emp}$ 小的时候，$R$ 是否也小？`,T`先看最简单的情况：一个事先定好、不再改动的分类器，真实错误率 $E=0.2$。在 $l$ 个新样本上数错误比例 $\hat E$，就像抛一枚不均匀的硬币。霍夫丁不等式说：$|\hat E-E|\ge\epsilon$ 的概率不超过 $2e^{-2l\epsilon^2}$（第 117 页）。图中 $30$ 条线都在向 $0.2$ 收拢，浅蓝带是 $1-\delta$ 把握下的范围。`],example:{title:'例子：δ = 0.05',p:[T`$l=200$ 时带宽 $\epsilon=\sqrt{\ln40/400}=0.096$，即 $0.2\pm0.096$。$200$ 次测试中没有一次落在带外，比允许的 $10$ 次少得多：霍夫丁给的是保守的上界。`,T`要把带宽缩到 $0.05$，需要 $l\ge\ln40/(2\times0.05^2)=738$ 个样本。精度提高 $10$ 倍，样本要多 $100$ 倍；把 $\delta$ 缩小 $10$ 倍，只需多 $\ln10/(2\epsilon^2)$ 个（第 120–121 页）。`]},eq:[T`R(\alpha)=\int Q(z,\alpha)\,dF(z)`,T`R_\mathrm{emp}(\alpha)=\frac1l\sum_{i=1}^lQ(z_i,\alpha)`,T`P\big(|\hat E-E|\ge\epsilon\big)\le2e^{-2l\epsilon^2}`,T`l\ge\frac1{2\epsilon^2}\ln\frac2\delta`],terms:[T`风险泛函与 ERM 见资料第 26–28 页；霍夫丁不等式及样本数、精度与置信度的关系见第 117–122 页。真实错误率 $0.2$ 是本页设定；这里的分类器在看到测试样本之前就已固定，所以单个模型的霍夫丁不等式可以直接用。`],try:T`把样本数从 $10$ 拖到 $2000$，看带子怎样变窄；在更多参数里把 $\delta$ 调到 $0.01$，带子只宽了一点。`,deeper:T`资料第 36 页强调：优化只能保证 $R_\mathrm{emp}$ 最小，不能保证 $R$ 最小。问题出在“先看数据、再挑模型”，这正是下一步的情形。`},
 {title:'模型挑多了，会被运气骗',p:[T`现在有 $N$ 个只会瞎猜的模型：标签与输入无关，每个模型的真实错误率都是 $0.5$。在同一份 $l$ 个样本上，各自的训练错误率围绕 $0.5$ 散开（灰色直方图）。挑出训练错误率最低的那个（橙线），它看起来明显好于瞎猜，换一批新数据就会回到 $0.5$。`,T`单个模型的霍夫丁界管不住“挑出来的那个”。要对 $N$ 个模型同时成立，把 $N$ 个坏事件的概率加起来，$\epsilon$ 就从 $\sqrt{\ln(2/\delta)/2l}$ 变成 $\sqrt{\ln(2N/\delta)/2l}$（第 123 页）。这就是学习理论的关键：ERM 是否可靠，取决于经验风险在整个函数集上是否一致收敛（第 44、50–52 页）。`],example:{title:'例子：l = 200',p:[T`$N=100$：最好的训练错误率 $0.405$，比真实值低 $0.095$；$\epsilon_1=0.096$，$\epsilon_{100}=0.144$。$N=1000$ 时最好的降到 $0.375$，$\epsilon_{1000}=0.163$，仍在界内。`,T`同样 $100$ 个模型，$l=50$ 时最好的只有 $0.32$；$l=2000$ 时是 $0.466$。样本越多，越不容易被运气骗。`]},eq:[T`P\Big(\max_{h\in H}|\hat E(h)-E(h)|\ge\epsilon\Big)`,T`\qquad\le2|H|e^{-2l\epsilon^2}`,T`\epsilon_N=\sqrt{\frac1{2l}\ln\frac{2N}\delta}`],terms:[T`有限假设空间的界见资料第 123 页；关键定理（ERM 一致等价于单边一致收敛）见第 44 页；单个、有限个、无限个函数时大数定律的区别见第 50–52 页。“瞎猜的模型”是本页的例子。`],try:T`在更多参数里把候选模型个数从 $1$ 拖到 $2000$，看橙线怎样左移；再改样本数。`,deeper:T`$\ln N$ 增长得很慢，所以有限个模型问题不大。真正的麻烦是线性分类器这类有无穷多个函数的集合，$\ln N$ 是无穷大。下一步说明：重要的不是函数有多少个，而是它们在 $l$ 个点上能分出多少种不同的结果。`},
 {title:'打散与 VC 维',p:[T`$l$ 个点有 $2^l$ 种标法。函数集能实现其中多少种，记为 $N^\Lambda(z_1,\dots,z_l)$（资料第 53–55 页）。如果全部 $2^l$ 种都能实现，就说这组点被打散了。VC 维 $h$ 是能被打散的最大点数：只要存在一组 $h$ 个点能被打散即可，不要求每一组都行（第 83 页）。`,T`平面上的直线：$3$ 个不共线的点，$8$ 种标法都能用一条直线分开；$3$ 个点在一条直线上时只有 $6$ 种（第 57–58 页）。$4$ 个点无论怎么摆，总有分不开的标法（例如对角两两同类），所以 VC 维是 $3$（第 84–86 页）。一般地，$n$ 维空间中线性分类器的 VC 维是 $n+1$（第 88 页）。`],example:{title:'例子：数一数',p:[T`$3$ 个点：一般位置 $8/8$，共线 $6/8$。$4$ 个点：凸四边形 $14/16$，三角形加中心一点 $14/16$。$5$ 个点：正五边形 $22/32$，正方形加中心 $18/32$。`,T`VC 维不等于参数个数：$\theta(\sin\alpha z)$ 只有一个参数 $\alpha$，却能打散任意多个点，VC 维是无穷大（第 89 页）。`]},eq:[T`N^\Lambda(z_1,\dots,z_l)\le2^l`,T`h=\max\{\,l:\ \exists\,z_1,\dots,z_l\ \text{被打散}\,\}`,T`h_{\text{线性}}=n+1\quad(\mathbf x\in\mathbb R^n)`],terms:[T`$N^\Lambda$ 与随机熵见资料第 53–58 页；VC 维的定义与平面直线、一维、三维的例子见第 83–88 页；$\sin$ 函数的例子见第 89 页。本页用 $720$ 个方向加上每对点连线的法向逐一检验能否分开，点的坐标是本页设定。`],try:T`把点数从 $1$ 拖到 $5$；在更多参数里把摆法改为 $1$，看哪些标法变成红框。`,deeper:T`VC 维只看“最好摆法”下能不能打散，所以与具体分布无关（第 92 页）。一个参数很多但 VC 维小的函数集，照样可以泛化得好（第 94 页），SVM 就是例子。`},
 {title:'生长函数：从指数增长到对数增长',p:[T`生长函数 $G^\Lambda(l)=\ln\sup N^\Lambda(z_1,\dots,z_l)$ 取所有摆法中最多的分法数（资料第 67 页）。它要么一直是 $l\ln2$（VC 维无穷），要么在 $l>h$ 之后被 $h(\ln\frac lh+1)$ 管住，只按对数增长（第 90–91 页）。图中灰虚线是 $l\ln2$，蓝线是 $\mathbb R^{h-1}$ 中线性分类器的实际分法数：$l\le h$ 时与灰线重合，之后迅速弯下来。`,T`$G^\Lambda(l)/l\to0$ 是 ERM 与分布无关地一致、并且收敛得快的充要条件（第 68、73 页）。代入界后得到可计算的保证：$E=4\,\frac{h(\ln\frac{2l}h+1)-\ln(\eta/4)}l$（第 93、96 页）。不过这些界很宽：$h=3$、$\epsilon=\delta=0.1$ 时，资料算出约需 $30000$ 个样本（第 127 页）。`],example:{title:'例子：h = 3（平面上的直线）',p:[T`$l=40$ 个点最多只能分出 $2\times(1+39+741)=1562$ 种，而 $2^{40}\approx1.1\times10^{12}$。$\ln1562=7.35$，资料的界给出 $3(\ln\frac{40}3+1)=10.77$。`,T`解 $N\ge\frac8{\epsilon^2}\ln\frac{4((2N)^3+1)}\delta$ 得 $N=29299$；$h=4$、$5$ 时为 $38997$、$48915$，大致随 $h$ 线性增长，与资料第 127 页一致。`]},eq:[T`G^\Lambda(l)=\ln\sup_{z_1,\dots,z_l}N^\Lambda(z_1,\dots,z_l)`,T`G^\Lambda(l)\le h\Big(\ln\frac lh+1\Big)\quad(l>h)`,T`E(h)\le\hat E(h)+\sqrt{\frac8N\ln\frac{4m_H(2N)}\delta}`],terms:[T`生长函数与三个里程碑见资料第 67–68 页；与分布无关的界见第 73 页；VC 维与生长函数的关系见第 90–92 页；构造性的界见第 93、96 页；VC 泛化界与样本数例子见第 124–128 页。资料笔误：第 93 页 $E$ 中的“$+\,l$”应为“$+1$”（第 96 页写法正确），第 96 页有限函数集中的“$\ln l$”应为“$\ln\eta$”（第 93 页写法正确）。蓝线用的是 Cover 的计数 $2\sum_{i<h}\binom{l-1}i$，是本页补充、资料未给出的公式。`],try:T`在更多参数里把 VC 维从 $2$ 拖到 $10$，看蓝线在 $l=h$ 处离开灰线；第三个读数随 $h$ 怎样变。`,deeper:T`资料第 128 页提醒：几万个样本的要求只是理论上很宽的界，实际中 $l/h<20$ 的小样本也常能学好。界的价值在于告诉我们“什么在起作用”：样本数 $l$ 与容量 $h$ 之比。`},
 {title:'结构风险最小化：在误差与容量之间折衷',p:[T`保证风险 = 训练错误率 + 置信范围。容量越大，训练错误率越低，置信范围却越宽（资料第 97、100 页）。SRM 把函数集排成一串嵌套的子集 $S_1\subset S_2\subset\cdots$，VC 维 $h_1\le h_2\le\cdots$，在每个子集里做 ERM，再挑保证风险最小的那个（第 98–100 页）。`,T`这里的例子：$x$ 在 $[0,1]$ 上，真实标签在 $4$ 处跳变，$10\%$ 的标签被翻转。$S_k$ 是“最多跳变 $k$ 次”的分类器，VC 维 $k+1$。蓝线一路下降，橙线（测试）先降后升，紫线（保证风险）也是先降后升，它的最低点就是 SRM 的选择。`],example:{title:'例子：l = 200 与 l = 2000',p:[T`$l=200$：SRM 选 $k=3$（保证风险 $0.713$），测试集最好的是 $k=4$（$11.6\%$）。$k=16$ 时训练只错 $3.5\%$，测试却错 $14.1\%$。$k\ge7$ 时保证风险超过 $1$，没有意义。`,T`$l=2000$：SRM 与测试集都选 $k=4$，保证风险降到 $0.236$。样本越多，界越紧，SRM 越可靠。`]},eq:[T`R(\alpha_l)\le R_\mathrm{emp}(\alpha_l)`,T`\qquad+\frac E2\Big(1+\sqrt{1+\frac{4R_\mathrm{emp}(\alpha_l)}E}\Big)`,T`E=4\,\frac{h(\ln\frac{2l}h+1)-\ln(\eta/4)}l`,T`S_1\subset S_2\subset\cdots\subset S_n\subset\cdots`],terms:[T`保证风险的界（$B=1$，以至少 $1-\eta$ 的概率成立）见资料第 96 页；小样本 $l/h<20$ 见第 97 页；SRM 与容许结构见第 98–100 页；L1、L2 正则化、BIC、AIC 都是 SRM 的实现方式（第 104 页）。本页取 $\eta=\delta$；“最多跳变 $k$ 次”的函数集、其 VC 维为 $k+1$、动态规划求精确 ERM，以及数据都是本页设定与补充，测试中用穷举核对了 VC 维。`],try:T`把样本数拖到 $2000$，看紫线怎样整体下移、最低点移到哪里；再拖回 $50$。`,deeper:T`回归模块中的岭正则化、高斯混合中的 BIC，本质上都在做同一件事：用一个惩罚项近似“置信范围”，在拟合与复杂度之间折衷（资料第 104 页）。`}
];
quizBank.lt=[
 question(T`一个固定的分类器在 $l$ 个新样本上测错误率，想把霍夫丁带宽缩小到原来的 $\frac1{10}$，样本数要变为多少倍？`,[[T`$10$ 倍`,T`带宽 $\propto1/\sqrt l$。`],[T`$\sqrt{10}$ 倍`,T`方向反了。`],[T`$100$ 倍`,T`$\epsilon=\sqrt{\ln(2/\delta)/2l}$，资料第 121 页：精度提高 $10$ 倍，样本要 $100$ 倍。`],[T`只需多 $\ln10$ 个`,T`那是把 $\delta$ 缩小 $10$ 倍时的情形（第 120 页）。`]],2,T`看带宽与 $l$ 的关系。`,T`比较 $l=20$ 与 $l=2000$ 时第一个读数。`,{}),
 question(T`$1000$ 个瞎猜的模型（真实错误率 $0.5$），在 $200$ 个样本上挑训练错误率最低的，得到 $0.375$。这说明什么？`,[[T`找到了比瞎猜好的模型`,T`它的真实错误率仍是 $0.5$。`],[T`挑得多，最好的那个只是运气好；需要对整个函数集一致收敛的界`,T`$\epsilon_{1000}=0.163$ 覆盖了这个差距（资料第 123 页）。`],[T`霍夫丁不等式错了`,T`单个模型的界只对事先固定的模型成立。`],[T`样本太多了`,T`样本越多，越不容易被骗。`]],1,T`单个模型的界能用在“挑出来的”模型上吗？`,T`第 2 步把候选模型个数调到 $1000$。`,{}),
 question(T`平面上 $3$ 个点恰好在一条直线上，直线能实现几种标法？`,[[T`$8$`,T`中间的点与两端异类时分不开。`],[T`$4$`,T`还有全同类和“一端与其余异类”的情形。`],[T`$3$`,T`太少了。`],[T`$6$`,T`$8$ 种中有 $2$ 种（中间与两端异类）分不开（资料第 58 页）。`]],3,T`中间那个点与两端标成不同类时会怎样？`,T`第 3 步把摆法改为 $1$。`,{}),
 question(T`某函数集的 VC 维有限，为 $h$。当 $l$ 很大时，它的生长函数 $G^\Lambda(l)$ 大约怎样增长？`,[[T`像 $l\ln2$ 一样线性增长`,T`那是 VC 维无穷时。`],[T`不超过 $h(\ln\frac lh+1)$，按对数增长`,T`资料第 90–91 页：要么线性，要么被对数界管住。`],[T`像 $\sqrt l$ 一样增长`,T`资料第 91 页指出不可能是 $c\sqrt l$。`],[T`保持不变`,T`点越多分法总会增加。`]],1,T`回忆生长函数只有两种可能。`,T`第 4 步看蓝线和橙色虚线在 $l>h$ 之后的走势。`,{}),
 question(T`SRM 中，随着子集 $S_k$ 的 VC 维增大，哪种说法正确？`,[[T`训练错误率和置信范围都变小`,T`置信范围随 $h$ 增大而变宽。`],[T`训练错误率不降反升`,T`子集嵌套，大的子集包含小的，ERM 的训练错误率不会更高。`],[T`保证风险一直下降`,T`置信范围最终占上风。`],[T`训练错误率下降，置信范围变宽，保证风险先降后升`,T`资料第 100 页的图。`]],3,T`保证风险由哪两项组成？`,T`第 5 步看三条曲线。`,{})
];
derivations.lt=[['单个模型的样本数',T`2e^{-2l\epsilon^2}\le\delta\ \Rightarrow\ l\ge\frac1{2\epsilon^2}\ln\frac2\delta`,T`由霍夫丁不等式取对数即得（资料第 118 页）。`],['N 个模型的并集界',T`P\Big(\bigcup_{h\in H}\{|\hat E(h)-E(h)|\ge\epsilon\}\Big)\le\sum_{h\in H}2e^{-2l\epsilon^2}=2|H|e^{-2l\epsilon^2}`,T`并集的概率不超过各事件概率之和（资料第 123 页）。`],['有限假设空间、可分时的样本数',T`P\big(\text{某个 }E(h)>\epsilon\text{ 的 }h\text{ 训练全对}\big)<|H|(1-\epsilon)^m\le|H|e^{-m\epsilon}\le\delta`,T`由此 $m\ge\frac1\epsilon(\ln|H|+\ln\frac1\delta)$（资料第 112–115 页）。`],['生长函数被多项式管住',T`m_H(N)\le\sum_{i=0}^{h}\binom Ni\le N^{h}+1`,T`资料第 125 页（第二个不等式用归纳法证明）。资料把第一步说成“要么等于 $2^N$ 要么等于 $2^{h}$”，不严谨；严格的结论是 Sauer 引理，即第一个不等式。`],['熵、退火熵与生长函数',T`H^\Lambda(l)=\mathbb E\ln N^\Lambda\le\ln\mathbb EN^\Lambda=H^\Lambda_\mathrm{ann}(l)\le G^\Lambda(l)`,T`左边是琴生不等式（$\ln$ 是凹函数），右边因为生长函数取上确界（资料第 67 页）。`]];
assemblyConnections.lt=[
 {title:'装配成功率要测多少次',body:[T`验收一套装配程序时，成功率是在有限次试验上估计的，正是第 1 步的情况：测 $200$ 次，误差带约 $\pm0.1$；要 $\pm0.05$，约需 $738$ 次（$\delta=0.05$）。`,T`前提是程序在测试前就已定型；边测边改参数，就成了第 2 步的“挑模型”。这是教学推演。`],more:[['保守的界',T`霍夫丁不依赖分布，偏保守；成功率接近 $0$ 或 $1$ 时，二项分布的精确区间更窄。`],['留出测试集',T`调参用的数据不能再用来报成功率。`]]},
 {title:'调参调多了会骗自己',body:[T`在同一批 $50$ 次试验上比较 $100$ 组参数，选成功率最高的那组，报出来的成功率往往偏高，第 2 步把这种偏差画了出来。`,T`解决办法：用另一批没参与挑选的试验重新测一次。这是教学推演。`],more:[['偏差多大',T`$100$ 个候选、$50$ 个样本时，最好的看起来比真实值好 $0.18$（瞎猜的例子）。`],['候选越多',T`需要的样本按 $\ln N$ 增加，增长很慢但不是零。`]]},
 {title:'模型容量与数据量',body:[T`用视觉判断零件是否到位，若只有几十张标注图片，就该选容量小的模型（少量特征加线性分类器），而不是大网络：$l/h$ 小时置信范围很宽（资料第 97 页）。`,T`这是基于理论的定性建议，实际效果需要验证。这是教学推演。`],more:[['VC 维不是参数个数',T`同样的参数个数，正则化、间隔约束都能降低有效容量（资料第 94 页）。`],['数据增强',T`相当于增加 $l$，但增强出来的样本并不独立。`]]},
 {title:'阈值规则的复杂度',body:[T`故障检测里“信号超过阈值就报警”是 VC 维为 $2$ 左右的简单规则；规则越多、分段越细，第 5 步的跳变次数 $k$ 就越大，训练数据上越准，新数据上未必。`,T`用保证风险或留出数据选 $k$，比只看训练集可靠。这是教学推演。`],more:[['真实结构',T`第 5 步的真实标签只跳变 $4$ 次，样本足够时 SRM 正好选到 $4$。`],['样本少时',T`$l=200$ 时 SRM 偏保守，选了 $3$。`]]},
 {title:'界的用处与局限',body:[T`这些界对实际样本数常常给出大于 $1$ 的“保证风险”，不能直接拿来报指标（资料第 128 页）。它们的价值在于指出影响泛化的因素：样本数、容量、置信度。`,T`实际工程中，留出测试集、交叉验证更常用。这是教学推演。`],more:[['交叉验证',T`资料第 98–100 页的 SRM 在实践中常用交叉验证替代。`],['与 PAC 的关系',T`PAC 问的是“至少要多少样本”，VC 界给出一种回答（资料第 107–128 页）。`]]}
];
// ---- Reinforcement learning (no source in the materials; textbook-standard definitions, marked unchecked on the page):
// a 6 x 4 grid MDP, discounted return, policy evaluation, value iteration, Q-learning, exploration.
// Cells are (x, y) with y upwards; state index s = y * 6 + x. Start (0, 0); goal (5, 0) pays +10; pits (2, 0) and (3, 0) pay -10;
// both end the episode. A wall fills (2, 2). Every other move pays -0.4. With probability slip the robot moves to one of the two
// perpendicular directions instead (slip/2 each); moving into the border or the wall leaves it in place.
const RL_W=6,RL_H=4,RL_S=RL_W*RL_H,RL_START=0,RL_GOAL=5,RL_PITS=[2,3],RL_WALL=[14],RL_STEP=-.4;
const RL_DIRS=[[0,1],[1,0],[0,-1],[-1,0]];// up, right, down, left
const rlTerminal=s=>s===RL_GOAL||RL_PITS.includes(s),rlWall=s=>RL_WALL.includes(s);
const rlReward=s2=>s2===RL_GOAL?10:RL_PITS.includes(s2)?-10:RL_STEP;
function rlMove(s,d){const x=s%RL_W,y=Math.floor(s/RL_W),nx=x+RL_DIRS[d][0],ny=y+RL_DIRS[d][1];if(nx<0||ny<0||nx>=RL_W||ny>=RL_H)return s;const t=ny*RL_W+nx;return rlWall(t)?s:t}
// Transition list [probability, next state] for action a in state s (merged when two outcomes land on the same cell).
function rlTrans(s,a,slip){const out=new Map(),add=(p,t)=>{if(p>0)out.set(t,(out.get(t)||0)+p)};add(1-slip,rlMove(s,a));add(slip/2,rlMove(s,(a+1)%4));add(slip/2,rlMove(s,(a+3)%4));return[...out].map(([t,p])=>[p,t])}
const rlStates=()=>Array.from({length:RL_S},(_,s)=>s).filter(s=>!rlWall(s));
// Q(s, a) = sum_s' p(s'|s, a) (r(s') + gamma V(s')), with V = 0 at terminal states.
const rlQ=(V,s,a,gamma,slip)=>rlTrans(s,a,slip).reduce((q,[p,t])=>q+p*(rlReward(t)+gamma*(rlTerminal(t)?0:V[t])),0);
// Iterative policy evaluation for the uniformly random policy (synchronous sweeps); records V after every sweep and the largest change.
function rlEvalRandom(gamma,slip,K){let V=new Array(RL_S).fill(0);const hist=[V.slice()],delta=[0];
 for(let k=0;k<K;k++){const N=V.slice();let dm=0;for(const s of rlStates())if(!rlTerminal(s)){N[s]=[0,1,2,3].reduce((a,b)=>a+rlQ(V,s,b,gamma,slip)/4,0);dm=Math.max(dm,Math.abs(N[s]-V[s]))}V=N;hist.push(V.slice());delta.push(dm)}
 return{hist,delta}}
// Value iteration: V_{k+1}(s) = max_a Q_k(s, a); greedy actions break ties by the lowest index.
const rlGreedy=(V,s,gamma,slip)=>{let b=0,bq=-Infinity;for(let a=0;a<4;a++){const q=rlQ(V,s,a,gamma,slip);if(q>bq+1e-12){bq=q;b=a}}return b};
function rlValueIter(gamma,slip,K){let V=new Array(RL_S).fill(0);const hist=[V.slice()],delta=[0];
 for(let k=0;k<K;k++){const N=V.slice();let dm=0;for(const s of rlStates())if(!rlTerminal(s)){N[s]=Math.max(...[0,1,2,3].map(a=>rlQ(V,s,a,gamma,slip)));dm=Math.max(dm,Math.abs(N[s]-V[s]))}V=N;hist.push(V.slice());delta.push(dm)}
 return{hist,delta}}
// Exact value of a deterministic policy pi (array of actions): solve (I - gamma P_pi) V = r_pi by Gaussian elimination with partial pivoting.
function rlEvalPolicy(pi,gamma,slip){const S=rlStates().filter(s=>!rlTerminal(s)),ix=new Map(S.map((s,i)=>[s,i])),n=S.length,A=S.map(()=>new Array(n+1).fill(0));
 S.forEach((s,i)=>{A[i][i]+=1;for(const[p,t]of rlTrans(s,pi[s],slip)){A[i][n]+=p*rlReward(t);if(!rlTerminal(t))A[i][ix.get(t)]-=gamma*p}});
 for(let c=0;c<n;c++){let m=c;for(let i=c+1;i<n;i++)if(Math.abs(A[i][c])>Math.abs(A[m][c]))m=i;[A[c],A[m]]=[A[m],A[c]];for(let i=c+1;i<n;i++){const f=A[i][c]/A[c][c];if(f)for(let j=c;j<=n;j++)A[i][j]-=f*A[c][j]}}
 const x=new Array(n).fill(0);for(let i=n-1;i>=0;i--){let v=A[i][n];for(let j=i+1;j<n;j++)v-=A[i][j]*x[j];x[i]=v/A[i][i]}
 const V=new Array(RL_S).fill(0);S.forEach((s,i)=>V[s]=x[i]);return V}
const rlPolicyOf=(V,gamma,slip)=>Array.from({length:RL_S},(_,s)=>rlWall(s)||rlTerminal(s)?0:rlGreedy(V,s,gamma,slip));
// One simulated step: the intended direction with probability 1 - slip, otherwise a perpendicular one.
function rlStep(s,a,slip,r){const u=r();const d=u<1-slip?a:u<1-slip/2?(a+1)%4:(a+3)%4;return rlMove(s,d)}
// An episode under the random policy from the start, at most 60 moves.
function rlEpisode(seed,slip){const r=rng(seed+4101),path=[RL_START],rew=[];let s=RL_START;for(let t=0;t<60&&!rlTerminal(s);t++){const a=Math.min(3,Math.floor(r()*4));s=rlStep(s,a,slip,r);path.push(s);rew.push(rlReward(s))}return{path,rew}}
const rlReturn=(rew,gamma)=>rew.reduce((g,v,t)=>g+v*gamma**t,0);
// Q-learning with an epsilon-greedy behaviour policy, step size alpha, at most 100 moves per episode. Snapshots of Q every `every`
// episodes; ties in the greedy choice go to the lowest index.
function rlQLearn(seed,gamma,slip,eps,alpha,E,every=10){const r=rng(seed+5203),Q=Array.from({length:RL_S},()=>[0,0,0,0]),snaps=[Q.map(q=>q.slice())],rets=[];
 const best=s=>{let b=0;for(let a=1;a<4;a++)if(Q[s][a]>Q[s][b]+1e-12)b=a;return b};
 for(let e=0;e<E;e++){let s=RL_START,G=0,disc=1;for(let t=0;t<100&&!rlTerminal(s);t++){const a=r()<eps?Math.min(3,Math.floor(r()*4)):best(s),s2=rlStep(s,a,slip,r),rw=rlReward(s2),target=rw+(rlTerminal(s2)?0:gamma*Math.max(...Q[s2]));Q[s][a]+=alpha*(target-Q[s][a]);G+=disc*rw;disc*=gamma;s=s2}
  rets.push(G);if((e+1)%every===0)snaps.push(Q.map(q=>q.slice()))}
 return{snaps,rets,every}}
const rlQPolicy=Q=>Q.map((q,s)=>{let b=0;for(let a=1;a<4;a++)if(q[a]>q[b]+1e-12)b=a;return b});
// Exact value at the start of the greedy policy of each snapshot.
function rlCurve(L,gamma,slip){return L.snaps.map(Q=>rlEvalPolicy(rlQPolicy(Q),gamma,slip)[RL_START])}
const rlCache=new Map();
function rlCached(key,fn){if(rlCache.has(key))return rlCache.get(key);const v=fn();if(rlCache.size>40)rlCache.delete(rlCache.keys().next().value);rlCache.set(key,v);return v}
function rlPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red'),line=color('line'),panel=color('panel');
 const seed=state.seed,g=p.gamma,slip=p.slip,K=Math.round(p.k),n=Math.round(p.n/10)*10;
 const txt=(x,y,s,size,col=ink,anchor='middle',weight='400')=>'<text x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;fill:'+col+';font-weight:'+weight+'">'+s+'</text>';
 // Draws the grid: cell colour from V (blue above 0, orange below), the value, optional greedy arrows, and the start, goal and pits.
 const grid=(f,V,pi,path)=>{const W=f.W,H=f.H,small=W<520,cs=Math.min((W-24)/RL_W,(H-24)/RL_H),x0=(W-cs*RL_W)/2,y0=(H-cs*RL_H)/2,C=s=>[x0+(s%RL_W+.5)*cs,y0+(RL_H-.5-Math.floor(s/RL_W))*cs],fs=small?10:Math.min(14,cs*.15);let h='';
  for(let s=0;s<RL_S;s++){const [cx,cy]=C(s),x=cx-cs/2,y=cy-cs/2;let fill=panel,op=1;
   if(rlWall(s)){fill=muted;op=.55}else if(s===RL_GOAL){fill=teal;op=.35}else if(RL_PITS.includes(s)){fill=red;op=.28}else if(V){const v=V[s];fill=v>=0?blue:orange;op=Math.min(.5,.06+Math.abs(v)/12)}
   h+='<rect x="'+fmt(x+1.5,1)+'" y="'+fmt(y+1.5,1)+'" width="'+fmt(cs-3,1)+'" height="'+fmt(cs-3,1)+'" rx="6" fill="'+fill+'" fill-opacity="'+op+'" stroke="'+line+'"/>';
   if(s===RL_GOAL)h+=txt(cx,cy+fs*.35,'+10',fs*1.15,ink,'middle','600');else if(RL_PITS.includes(s))h+=txt(cx,cy+fs*.35,'−10',fs*1.15,ink,'middle','600');
   else if(!rlWall(s)){if(V)h+=txt(cx,cy+(pi?cs*.3:fs*.35),fmt(V[s],2),fs);
    if(pi){const d=RL_DIRS[pi[s]],L=cs*.2,ax=cx+d[0]*L,ay=cy-cs*.06-d[1]*L,bx=cx-d[0]*L*.6,by=cy-cs*.06+d[1]*L*.6,hx=-d[1],hy=-d[0];
     h+='<line x1="'+fmt(bx,1)+'" y1="'+fmt(by,1)+'" x2="'+fmt(ax,1)+'" y2="'+fmt(ay,1)+'" stroke="'+ink+'" stroke-width="2.2"/><polygon points="'+[[ax+d[0]*6,ay-d[1]*6],[ax+hx*5,ay+hy*5],[ax-hx*5,ay-hy*5]].map(q=>q.map(v=>fmt(v,1)).join(',')).join(' ')+'" fill="'+ink+'"/>'}}
   if(s===RL_START)h+=txt(x+8,y+fs+4,'S',fs,ink,'start','700')}
  if(path){const edges=new Map(),visits=new Map();path.forEach((s,i)=>{visits.set(s,(visits.get(s)||0)+1);if(i&&path[i-1]!==s){const k=Math.min(path[i-1],s)+'-'+Math.max(path[i-1],s);edges.set(k,(edges.get(k)||0)+1)}});
   for(const [k,c] of edges){const [a,b]=k.split('-').map(Number),[x1,y1]=C(a),[x2,y2]=C(b);h+='<line x1="'+fmt(x1,1)+'" y1="'+fmt(y1,1)+'" x2="'+fmt(x2,1)+'" y2="'+fmt(y2,1)+'" stroke="'+purple+'" stroke-width="'+fmt(Math.min(cs*.2,1+1.6*c),1)+'" stroke-opacity=".6" stroke-linecap="round"/>'}
   for(const [s,c] of visits)if(!rlTerminal(s)){const [cx,cy]=C(s);h+=txt(cx+cs/2-7,cy+cs/2-8,'×'+c,fs*.9,purple,'end')}
   const [sx,sy]=C(path[0]),[ex,ey]=C(path[path.length-1]);h+=dot(fmt(sx,1),fmt(sy,1),5,purple)+dot(fmt(ex,1),fmt(ey,1),6,ink)}
  return h};
 let f,h,legend='',r;
 if(step===0){
  const E=rlEpisode(seed,slip),G=rlReturn(E.rew,g),last=E.path[E.path.length-1];f=frame(0,1,0,1,'','');h=grid(f,null,null,E.path);
  legend=legendItem('随机乱走的一次尝试（线越粗，这一段走的次数越多）',purple)+legendItem('这次尝试停下的位置',ink,'point')+'<span>'+rich('×3：到过这一格 3 次（原地没动也算）；S：起点；+10：工位；−10：掉落区；灰色：障碍')+'</span>';
  r=readout('走了几步 / 结局',T`${E.rew.length}\ /\ \text{${last===RL_GOAL?'到达工位':RL_PITS.includes(last)?'掉进坑里':'60 步没走完'}}`)+readout(T`折扣回报 $G=\sum\gamma^tr_{t+1}$（$\gamma=${fmt(g,2)}$）`,fmt(G,2))+readout('不打折的奖励总和',fmt(E.rew.reduce((a,b)=>a+b,0),2));
  return{f,h,legend,r};
 }
 if(step===1||step===2){
  const R=step===1?rlCached(['eval',g,slip].join(),()=>rlEvalRandom(g,slip,200)):rlCached(['vi',g,slip].join(),()=>rlValueIter(g,slip,200)),V=R.hist[K],pi=step===2?rlPolicyOf(V,g,slip):null,conv=R.delta.findIndex((d,i)=>i>0&&d<1e-3);
  f=frame(0,1,0,1,'','');h=grid(f,V,pi,null);
  legend=legendItem(T`$V(s)>0$`,blue,'point')+legendItem(T`$V(s)<0$`,orange,'point')+(step===2?'<span>'+rich('箭头：按当前 V 的贪心动作')+'</span>':'<span>'+rich('策略：四个方向各 1/4')+'</span>');
  r=readout(T`第 $${K}$ 轮后起点的 $V(S)$`,fmt(V[RL_START],3))+readout('这一轮的最大变化',K?fmt(R.delta[K],4):T`\text{—}`)+readout('变化小于 0.001 所需轮数',String(conv));
  return{f,h,legend,r};
 }
 const L=rlCached(['ql',g,slip,p.eps,seed].join(),()=>rlQLearn(seed,g,slip,p.eps,.1,2000)),Vs=rlCached(['vi',g,slip].join(),()=>rlValueIter(g,slip,200)).hist[200];
 if(step===3){
  const Q=L.snaps[n/10],pi=rlQPolicy(Q),V=Q.map(q=>Math.max(...q)),pis=rlPolicyOf(Vs,g,slip),same=rlStates().filter(s=>!rlTerminal(s)&&pi[s]===pis[s]).length,tot=rlStates().filter(s=>!rlTerminal(s)).length;
  f=frame(0,1,0,1,'','');h=grid(f,V,pi,null);
  legend=legendItem(T`$\max_aQ(s,a)>0$`,blue,'point')+legendItem(T`$\max_aQ(s,a)<0$`,orange,'point')+'<span>'+rich('箭头：Q 最大的动作')+'</span>';
  r=readout(T`$${n}$ 回合后：贪心策略的真实价值 / 最优 $V^\ast(S)$`,T`{${fmt(rlEvalPolicy(pi,g,slip)[RL_START],3)}}\ /\ {${fmt(Vs[RL_START],3)}}`)+readout('与最优策略动作相同的格子',T`${same}\ /\ ${tot}`)+readout(T`最近 100 回合的平均回报`,n?fmt(L.rets.slice(Math.max(0,n-100),n).reduce((a,b)=>a+b,0)/Math.min(100,n),2):T`\text{—}`);
  return{f,h,legend,r};
 }
 const E3=[.05,.2,.5],cols=[blue,orange,purple],runs=E3.map(e=>rlCached(['ql',g,slip,e,seed].join(),()=>rlQLearn(seed,g,slip,e,.1,2000))),curves=runs.map((R,i)=>rlCached(['curve',g,slip,E3[i],seed].join(),()=>rlCurve(R,g,slip)));
 const ma=R=>Array.from({length:201},(_,i)=>{const k=i*10;return k?R.rets.slice(Math.max(0,k-100),k).reduce((a,b)=>a+b,0)/Math.min(100,k):null});
 const mas=runs.map(ma),all=[...curves.flat(),...mas.flat().filter(v=>v!==null),Vs[RL_START]],lo=Math.floor(Math.min(...all)),hi=Math.ceil(Math.max(...all)+.2);
 f=frame(0,2000,lo,hi,T`\text{回合数}`,T`\text{回报}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 h+=polyline([[X(n),Y(lo)],[X(n),Y(hi)]],line,1.2)+polyline([[X(0),Y(Vs[RL_START])],[X(2000),Y(Vs[RL_START])]],teal,1.8,'6 4');
 curves.forEach((c,i)=>{h+=polyline(mas[i].map((v,k)=>v===null?null:[X(k*10),Y(v)]).filter(Boolean),cols[i],1.3,'4 3')+polyline(c.map((v,k)=>[X(k*10),Y(v)]),cols[i],2.4)});h+='</g>';
 legend=legendItem(T`$\epsilon=0.05$`,blue)+legendItem(T`$\epsilon=0.2$`,orange)+legendItem(T`$\epsilon=0.5$`,purple)+legendItem(T`最优 $V^\ast(S)$`,teal,'dashed')+'<span>'+rich('实线：贪心策略的真实价值；虚线：训练时最近 100 回合的平均回报')+'</span>';
 const at=n/10;
 r=readout(T`$${n}$ 回合：贪心策略价值（$\epsilon=0.05/0.2/0.5$）`,curves.map(c=>'{'+fmt(c[at],2)+'}').join('\\ /\\ '))+readout('训练时的平均回报',n?mas.map(m=>'{'+fmt(m[at],2)+'}').join('\\ /\\ '):T`\text{—}`)+readout(T`最优 $V^\ast(S)$`,fmt(Vs[RL_START],3));
 return{f,h,legend,r};
}
defaults.rl={gamma:.9,k:10,n:300,slip:.2,eps:.1};
topics.rl={name:'强化学习（未核对）',source:'资料中没有，未核对',steps:['回报与折扣','策略评估','价值迭代与最优策略','Q 学习：从试错中学','探索与利用'],};
state.params.rl=structuredClone(defaults.rl);
controlSpecs.rl=[['gamma','折扣因子 $\\gamma$',.5,.99,.01,2,''],['k','迭代轮数 $k$',0,60,1,0,''],['n','训练回合数',0,2000,10,0,''],['slip','打滑概率',0,.5,.01,2,''],['eps','探索概率 $\\epsilon$',.01,.5,.01,2,'']];
presetBank.rl=[['打滑 0.4',{slip:.4}],['γ = 0.99',{gamma:.99}],['2000 回合',{n:2000}]];
lessons.rl=[
 {title:'回报与折扣',p:[T`【未核对】资料中没有强化学习的内容，本模块按教材中的标准定义编写。场景：一台搬运机器人在 $6\times4$ 的格子里，从 S 出发把零件送到工位（$+10$），途中有两个掉落区（$-10$）和一个障碍；每走一步花费 $0.4$。机器人有打滑：以“打滑概率”偏到左右两侧之一。`,T`这就是马尔可夫决策过程：状态 $s$（所在格子）、动作 $a$（上下左右）、转移概率 $p(s'\mid s,a)$、奖励 $r$。目标是让折扣回报 $G=r_1+\gamma r_2+\gamma^2r_3+\cdots$ 的期望最大。$\gamma<1$ 让远处的奖励打折，也保证无限长的和有限。图中紫线是“四个方向随便走”的一次尝试。`],example:{title:'例子：随机乱走',p:[T`默认的这次尝试走满 $60$ 步也没到达工位，每步 $-0.4$，不打折的总和是 $-24$；$\gamma=0.9$ 时折扣回报 $G=-0.4\times\frac{1-0.9^{60}}{0.1}=-3.99$。`,T`换一组样本，可能 $12$ 步就掉进坑里：总和 $-14.4$，$G=-5.88$。随机乱走的期望回报是 $-5.72$（下一步算出）。`]},eq:[T`G_t=\sum_{k=0}^{\infty}\gamma^kr_{t+k+1}`,T`V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s]`,T`\text{原方向：}\ 1-p_\text{滑}`,T`\text{左右各：}\ p_\text{滑}/2`],terms:[T`未核对：资料（PRML 笔记与学习理论幻灯片）中都没有强化学习，这里的定义按 Sutton 与 Barto《Reinforcement Learning: An Introduction》第 3 章的标准写法，没有与任何资料逐页核对。格子、奖励、打滑规则都是本页设定。`],try:T`点“换一组样本”看不同的尝试；把 $\gamma$ 调到 $0.5$ 或 $0.99$，看折扣回报怎样变。`,deeper:T`奖励只告诉机器人“好不好”，不告诉它“该怎么走”，而且好坏可能很多步之后才出现。这是强化学习与监督学习的根本区别。`},
 {title:'策略评估：这样走，平均能得几分',p:[T`【未核对】策略 $\pi$ 规定在每个格子怎么走。它的价值 $V^\pi(s)$ 满足贝尔曼期望方程：一个格子的价值 = 走一步的平均奖励 + $\gamma$ 乘以下一格的平均价值。把这个式子反复代入（每轮用上一轮的 $V$ 更新所有格子），$V$ 会收敛到真正的 $V^\pi$。`,T`这里评估“四个方向各 $1/4$”的随机策略。第 $0$ 轮全是 $0$；第 $1$ 轮每格都是 $-0.4$（工位与坑旁边的格子除外）；随后工位附近变蓝、坑附近变橙，信息一圈一圈往外传。`],example:{title:'例子：γ = 0.9，打滑 0.2',p:[T`起点 $V(S)$：第 $1$ 轮 $-0.40$，第 $2$ 轮 $-1.30$，第 $10$ 轮 $-4.57$，第 $50$ 轮收敛到 $-5.72$。`,T`收敛后，工位正上方的格子 $V=1.72$；两个坑正上方的格子 $V=-6.99$ 和 $-5.81$，比起点还低，因为随机走很容易掉下去；右上角 $V=-2.77$。`]},eq:[T`V^\pi(s)=\sum_a\pi(a\mid s)\,Q^\pi(s,a)`,T`Q^\pi(s,a)=\sum_{s'}p(s'\mid s,a)\big[r+\gamma V^\pi(s')\big]`,T`V_{k+1}(s)=\sum_a\pi(a\mid s)\,Q_k(s,a)`,T`Q_k\text{：把上式 }Q^\pi\text{ 里的 }V^\pi\text{ 换成 }V_k`],terms:[T`未核对：贝尔曼期望方程与迭代策略评估按 Sutton 与 Barto 第 3–4 章的标准写法。每轮最大变化按 $\gamma$ 的倍数缩小（压缩映射），这是标准结论。`],try:T`把迭代轮数从 $0$ 拖到 $60$，看颜色怎样从工位和坑向外扩散。`,deeper:T`这其实是解一个线性方程组：$23$ 个格子、$23$ 个未知数。迭代法的好处是每次只用相邻格子，规模很大时也能算。`},
 {title:'价值迭代：每一步都挑最好的',p:[T`【未核对】把上一步的“按策略平均”换成“挑最好的动作”，就是贝尔曼最优方程：$V^\ast(s)=\max_a\sum_{s'}p(s'\mid s,a)[r+\gamma V^\ast(s')]$。反复迭代得到 $V^\ast$，每个格子选让右边最大的动作（箭头），就是最优策略。`,T`打滑改变了最优路线。打滑 $0.2$ 时，机器人贴着坑上方那一行走，偶尔滑进坑也值得；打滑调到 $0.4$ 时，箭头改走最上面一行，宁可绕远也要离坑远一点。`],example:{title:'例子：起点的最优价值',p:[T`不打滑时，最短的安全路线 $7$ 步：$V^\ast(S)=-0.4\times\frac{1-0.9^6}{0.1}+0.9^6\times10=3.44$，第 $7$ 轮就算准。打滑 $0.2$ 时 $V^\ast(S)=0.025$，打滑 $0.4$ 时 $-1.71$。`,T`打滑 $0.4$ 时如果仍走贴坑的路线，价值只有 $-2.29$；绕远的路线在打滑 $0.2$ 时价值 $-0.33$，不如贴坑。`]},eq:[T`V^\ast(s)=\max_aQ^\ast(s,a)`,T`Q^\ast(s,a)=\sum_{s'}p(s'\mid s,a)\big[r+\gamma V^\ast(s')\big]`,T`\pi^\ast(s)=\arg\max_aQ^\ast(s,a)`],terms:[T`未核对：贝尔曼最优方程与价值迭代按 Sutton 与 Barto 第 3–4 章。“打滑”的设定是本页的，用来模拟执行误差。动作得分相同时取上、右、下、左中靠前的一个。`],try:T`在更多参数中把打滑概率从 $0$ 拖到 $0.5$，看箭头何时改走上面；再改 $\gamma$。`,deeper:T`价值迭代需要知道转移概率和奖励（模型）。机器人往往不知道自己打滑的概率，只能在真实环境里试，这就是下一步的 Q 学习。`},
 {title:'Q 学习：不知道模型，也能从试错中学',p:[T`【未核对】Q 学习不需要转移概率。它为每个格子的每个动作记一个分数 $Q(s,a)$，每走一步就用看到的奖励 $r$ 和下一格最好的分数修正一下：$Q\leftarrow Q+\alpha\,[r+\gamma\max_{a'}Q(s',a')-Q]$，这里 $\alpha=0.1$。行动时大多选 $Q$ 最大的动作，以概率 $\epsilon$ 随便试一个（$\epsilon$-贪心）。`,T`拖动回合数：一开始箭头乱指；一两百个回合后，从起点出发的路线已与最优相同（贴着坑上方那一行走），但个别很少到达的格子（例如工位左边那一格）箭头还不对。训练到 $2000$ 回合，策略反而换成绕最上面一行的路线：两条路线的价值只差约 $0.35$，在有打滑的环境里，有限的试验很难分清。`],example:{title:'例子：ε = 0.1',p:[T`$100$ 到 $300$ 个回合时，贪心策略的真实价值 $-0.28$（最优 $0.025$），$23$ 个格子中 $16$ 个动作与最优相同；$2000$ 个回合后改走上面的路线，价值 $-0.35$，仍是 $16$ 个。`,T`训练时最近 $100$ 回合的平均回报：$100$ 回合时 $-2.50$，$1000$ 回合时 $-0.86$，比贪心策略低，因为训练时还在随机探索。`]},eq:[T`Q(s,a)\leftarrow Q(s,a)+\alpha\,\delta`,T`\delta=r+\gamma\max_{a'}Q(s',a')-Q(s,a)`,T`a=\begin{cases}\arg\max_aQ(s,a)&\text{概率 }1-\epsilon\\\text{随机动作}&\text{概率 }\epsilon\end{cases}`],terms:[T`未核对：Q 学习与 $\epsilon$-贪心按 Sutton 与 Barto 第 6 章。理论上，每个状态–动作被无限次访问且步长满足一定条件时 Q 学习收敛到最优；本页用固定步长 $0.1$、最多 $2000$ 回合，不满足这些条件，所以只是“接近”。“真实价值”是把学到的贪心策略代入转移概率精确求解得到的。`],try:T`拖动训练回合数，数一数与最优相同的箭头；在更多参数中改探索概率 $\epsilon$。`,deeper:T`Q 学习是“离策略”的：它评估的是贪心策略，而产生数据的是 $\epsilon$-贪心策略。这让它可以从任何经验（包括别人的、过去的）中学习。`},
 {title:'探索与利用',p:[T`【未核对】只挑当前最好的动作（利用），可能永远发现不了更好的路；经常随便试（探索），又会在训练时付出代价。图中三种 $\epsilon$ 各训练 $2000$ 回合：实线是学到的贪心策略的真实价值，虚线是训练时最近 $100$ 回合的平均回报。`,T`$\epsilon$ 越大，虚线越低：训练时乱走得多，掉坑也多。实线三者最后都接近最优，$\epsilon=0.5$ 有时甚至更好，可能是因为贴坑那一行被访问得更多。探索的好处体现在学到的策略上，代价体现在学习过程中。`],example:{title:'例子：2000 回合',p:[T`训练时最近 $100$ 回合的平均回报：$\epsilon=0.05$ 为 $-0.55$，$0.2$ 为 $-1.35$，$0.5$ 为 $-3.53$。`,T`贪心策略的真实价值：$\epsilon=0.05$ 为 $-0.41$，$0.2$ 为 $-0.36$，$0.5$ 为 $-0.32$；最优是 $0.025$。$\epsilon=0.5$ 在 $1000$ 回合时达到 $0.005$，几乎就是最优。`]},eq:[T`\text{训练回报}\approx(1-\epsilon)\times\text{利用}+\epsilon\times\text{探索}`,T`\epsilon\to0:\ \text{只利用},\qquad\epsilon\to1:\ \text{只探索}`],terms:[T`未核对：探索与利用的权衡按 Sutton 与 Barto 第 2、6 章的一般讨论。第一行只是示意，不是精确公式。曲线来自同一个随机种子，换样本后数值会变。`],try:T`拖动回合数看三组读数；在更多参数中把打滑概率调到 $0$，看三条实线是否都到达最优。`,deeper:T`常见做法是先多探索、再逐渐减小 $\epsilon$。真实机器人上探索有成本甚至危险，所以常先在仿真里学，再迁移到实物。`}
];
quizBank.rl=[
 question(T`$\gamma=0.9$，第 $1$ 步奖励 $-0.4$，第 $2$ 步奖励 $10$ 后结束，折扣回报是多少？`,[[T`$9.6$`,T`没有打折。`],[T`$8.6$`,T`$-0.4+0.9\times10=8.6$。`],[T`$9.0$`,T`漏了第一步的 $-0.4$。`],[T`$8.64$`,T`把 $-0.4$ 也乘了 $0.9$；第一步不打折。`]],1,T`$G=r_1+\gamma r_2$。`,T`用 $G=\sum\gamma^kr_{k+1}$ 自己算一遍。`,{}),
 question(T`迭代策略评估中，第 $1$ 轮后普通格子的价值都是 $-0.4$，为什么？`,[[T`初值是 $-0.4$`,T`初值是 $0$。`],[T`因为 $\gamma=0.9$`,T`与 $\gamma$ 无关。`],[T`$V_1=$ 一步奖励的平均 $+\gamma V_0$，而 $V_0=0$、普通一步奖励 $-0.4$`,T`只有挨着工位或坑的格子会不同。`],[T`策略是随机的`,T`换成别的策略，普通格子第 $1$ 轮也是 $-0.4$。`]],2,T`把 $V_0=0$ 代入迭代式。`,T`第 2 步把迭代轮数调到 $1$。`,{}),
 question(T`打滑概率从 $0.2$ 增加到 $0.4$，最优路线从贴坑走变成绕最上面一行，原因是？`,[[T`打滑后贴坑走滑进坑的风险太大，绕远多花的步数更划算`,T`打滑 $0.4$ 时仍贴坑走价值 $-2.29$，绕远是 $-1.71$。`],[T`工位的奖励变小了`,T`奖励没变。`],[T`$\gamma$ 变了`,T`$\gamma$ 没变。`],[T`价值迭代没有收敛`,T`$36$ 轮后变化已小于 $0.001$。`]],0,T`比较两条路线的风险与步数。`,T`第 3 步用“打滑 0.4”预设。`,{}),
 question(T`Q 学习的更新式中，$r+\gamma\max_{a'}Q(s',a')$ 代表什么？`,[[T`真实的 $Q^\ast(s,a)$`,T`它只是一次带噪声的估计。`],[T`用这一步的经历对 $Q(s,a)$ 的新估计（目标值）`,T`更新把 $Q$ 向它挪 $\alpha$ 那么多。`],[T`探索的概率`,T`那是 $\epsilon$。`],[T`策略的价值 $V^\pi$`,T`它取的是下一格最大的 $Q$。`]],1,T`更新式是“旧值 + 步长 × (目标 − 旧值)”。`,T`第 4 步看更新公式。`,{}),
 question(T`$\epsilon$ 从 $0.05$ 增加到 $0.5$，训练时的平均回报会？`,[[T`变高，因为探索更充分`,T`探索让训练时乱走得更多。`],[T`不变`,T`虚线明显下移。`],[T`变低，这是探索的代价`,T`$2000$ 回合时从 $-0.55$ 降到 $-3.53$。`],[T`变为 $0$`,T`每步都有 $-0.4$ 的花费。`]],2,T`训练时有 $\epsilon$ 的概率随便走。`,T`第 5 步比较三条虚线。`,{})
];
derivations.rl=[['折扣回报的递推',T`G_t=r_{t+1}+\gamma G_{t+1}`,T`把 $G_t=\sum_k\gamma^kr_{t+k+1}$ 的第一项拿出来即得。未核对（标准结论）。`],['贝尔曼期望方程',T`V^\pi(s)=\mathbb E_\pi[r_{t+1}+\gamma G_{t+1}\mid s_t=s]=\sum_a\pi(a\mid s)\sum_{s'}p(s'\mid s,a)\big[r+\gamma V^\pi(s')\big]`,T`对上一条取条件期望，并用马尔可夫性。未核对（标准结论）。`],['迭代为什么收敛',T`\max_s|V_{k+1}(s)-V^\pi(s)|\le\gamma\max_s|V_k(s)-V^\pi(s)|`,T`两边相减后，概率加权平均不超过最大值，再乘 $\gamma$（压缩映射）。未核对（标准结论）。`],['不打滑时起点的最优价值',T`V^\ast(S)=-0.4\,(1+\gamma+\cdots+\gamma^5)+10\gamma^6=-0.4\,\frac{1-\gamma^6}{1-\gamma}+10\gamma^6`,T`最短安全路线 $7$ 步：前 $6$ 步各 $-0.4$，第 $7$ 步进入工位得 $10$；$\gamma=0.9$ 时为 $3.44$。本页推导，冒烟测试核对。`],['Q 与 V 的关系',T`V^\ast(s)=\max_aQ^\ast(s,a),\qquad Q^\ast(s,a)=\sum_{s'}p(s'\mid s,a)\big[r+\gamma V^\ast(s')\big]`,T`Q 学习的目标值就是第二式中期望的一次抽样。未核对（标准结论）。`]];
assemblyConnections.rl=[
 {title:'搬运机器人的路径与风险',body:[T`本页的格子就是一个简化的搬运任务：执行误差（打滑）越大，最优路线越要远离危险区域，第 3 步直接画出了这种取舍。`,T`真实任务中的状态、动作和误差模型都要按实际系统建立。这是教学推演，未核对。`],more:[['奖励怎么定',T`每步花费、掉落惩罚的相对大小决定了路线；改奖励就是改需求。`],['安全约束',T`有些风险不能用“扣分”来换，需要硬约束。`]]},
 {title:'插孔装配中的试错学习',body:[T`插孔时接触力复杂、难以建模，强化学习可以在仿真或实物上通过试错学到动作策略，对应第 4 步“不知道模型也能学”。`,T`实物试错有损坏零件的风险，通常先在仿真中训练。这是教学推演，未核对。`],more:[['奖励设计',T`插入深度、接触力是否超限都可以写进奖励。`],['样本效率',T`第 5 步要上千回合，实物上往往太贵。`]]},
 {title:'仿真到实物',body:[T`仿真中的打滑概率、摩擦系数与实物不同，学到的策略到实物上可能变差。常见做法是在仿真中随机化这些参数，让策略对它们不敏感。`,T`这是常见做法的概述，没有本页的实验支持，未核对。`],more:[['在本页试试',T`打滑 $0.2$ 下的最优策略，拿到打滑 $0.4$ 的环境里价值只有 $-2.29$，而那里的最优是 $-1.71$（第 3 步数据）。`],['在线微调',T`到实物后继续少量学习。`]]},
 {title:'探索的代价',body:[T`第 5 步显示：探索越多，训练时得分越低。在真实产线上，这意味着更多的失败装配，所以探索要受控。`,T`这是教学推演，未核对。`],more:[['先保守',T`从已有的示教策略出发，只在附近探索。`],['离线数据',T`Q 学习是离策略的，可以利用历史数据。`]]},
 {title:'与前面模块的联系',body:[T`策略评估是在解线性方程组（第 2 步）；价值迭代和变分推断、吉布斯采样一样，是“轮流更新直到不动”的迭代；Q 学习的更新与梯度下降中的“小步修正”形式相同。`,T`这些是结构上的类比，不是等价关系。未核对。`],more:[['与卡尔曼滤波',T`两者都是“用新观测修正旧估计”，但卡尔曼滤波有明确的概率模型。`],['与 MCMC',T`都用随机试验估计期望；Q 学习估计的是回报的期望。`]]}
];
// ---- Diffusion model (DDPM, materials/pdf/DDPM原理推导及代码实现.pdf): forward noising, the one-shot formula, the posterior
// q(x_{t-1} | x_t, x_0), the noise-prediction loss and reverse sampling. Schedule as on slide 41: T = 1000, beta linear from 1e-4 to 0.02.
// Page setting: the data are a known 2-D Gaussian mixture along a spiral, so the ideal network eps*(x_t, t) = E[eps | x_t] can be computed
// exactly and stands in for the trained U-Net.
const DD_T=1000,DD_K=40,DD_S=.05,DD_N=400;
const DD_BETA=(()=>{const b=[0];for(let t=1;t<=DD_T;t++)b.push(1e-4+(.02-1e-4)*(t-1)/(DD_T-1));return b})();
const DD_ABAR=(()=>{const a=[1];for(let t=1;t<=DD_T;t++)a.push(a[t-1]*(1-DD_BETA[t]));return a})();
// Mixture means along a spiral from the inside (u = 0) to the outside (u = 1); every component has standard deviation DD_S.
const DD_MU=Array.from({length:DD_K},(_,k)=>{const u=k/(DD_K-1),r=.2+.8*u,a=PI/2+2.5*PI*u;return[r*Math.cos(a),r*Math.sin(a)]});
// Training data x0 (component index kept for colour) and one fixed noise draw per point.
function ddData(seed,n=DD_N){const r=rng(seed+6101);return Array.from({length:n},()=>{const k=Math.min(DD_K-1,Math.floor(r()*DD_K)),m=DD_MU[k];return{k,x:[m[0]+DD_S*normal(r),m[1]+DD_S*normal(r)]}})}
// Forward chain step by step: x_t = sqrt(1 - beta_t) x_{t-1} + sqrt(beta_t) eps_t (slide 16). Stores every step: (T+1) x n x 2.
function ddForward(seed){const D=ddData(seed),n=D.length,r=rng(seed+6203),X=new Float32Array((DD_T+1)*n*2);D.forEach((d,i)=>{X[2*i]=d.x[0];X[2*i+1]=d.x[1]});
 for(let t=1;t<=DD_T;t++){const a=Math.sqrt(1-DD_BETA[t]),b=Math.sqrt(DD_BETA[t]),o=t*n*2,p=o-n*2;for(let j=0;j<n*2;j++)X[o+j]=a*X[p+j]+b*normal(r)}
 return{D,X,n}}
// 1-D chain from a fixed x0: only the noise part depends on the random draws, so x_t = sqrt(abar_t) x0 + n_t.
function ddNoise1d(seed,t,m=4000){const r=rng(seed+6301),v=new Float64Array(m);for(let s=1;s<=t;s++){const a=Math.sqrt(1-DD_BETA[s]),b=Math.sqrt(DD_BETA[s]);for(let i=0;i<m;i++)v[i]=a*v[i]+b*normal(r)}return v}
// Wrong merge (slide 20) applied to the whole chain: adding standard deviations instead of variances.
function ddWrongStd(t){let s=0;for(let i=1;i<=t;i++)s+=Math.sqrt(DD_BETA[i]*DD_ABAR[t]/DD_ABAR[i]);return s}
// Posterior q(x_{t-1} | x_t, x_0) = N(mu~, beta~) (slides 21-24).
function ddPost(t,xt,x0){const ab=DD_ABAR[t],ab1=DD_ABAR[t-1],b=DD_BETA[t],a=1-b,ct=Math.sqrt(a)*(1-ab1)/(1-ab),c0=Math.sqrt(ab1)*b/(1-ab);return{mu:ct*xt+c0*x0,v:(1-ab1)/(1-ab)*b,ct,c0}}
// Ideal network: E[x0 | x_t] under the mixture, and eps* = (x_t - sqrt(abar) E[x0 | x_t]) / sqrt(1 - abar).
const DD_L=new Float64Array(DD_K);
function ddPostMean(x,t){const ab=DD_ABAR[t],sa=Math.sqrt(ab),v=ab*DD_S*DD_S+1-ab,g=sa*DD_S*DD_S/v,h=-1/(2*v);let mx=-Infinity;
 for(let k=0;k<DD_K;k++){const dx=x[0]-sa*DD_MU[k][0],dy=x[1]-sa*DD_MU[k][1],l=(dx*dx+dy*dy)*h;DD_L[k]=l;if(l>mx)mx=l}
 let Z=0,m0=0,m1=0;for(let k=0;k<DD_K;k++){const d=DD_L[k]-mx;if(d<-50)continue;const w=Math.exp(d);Z+=w;m0+=w*DD_MU[k][0];m1+=w*DD_MU[k][1]}
 m0/=Z;m1/=Z;return[m0+g*(x[0]-sa*m0),m1+g*(x[1]-sa*m1)]}
function ddEps(x,t){const m=ddPostMean(x,t),sa=Math.sqrt(DD_ABAR[t]),sb=Math.sqrt(1-DD_ABAR[t]);return[(x[0]-sa*m[0])/sb,(x[1]-sa*m[1])/sb]}
// Training view at step t: x_t from the one-shot formula with the fixed noise, the ideal prediction and the loss ||eps - eps*||^2.
function ddTrain(seed,t){const D=ddData(seed),r=rng(seed+6407),sa=Math.sqrt(DD_ABAR[t]),sb=Math.sqrt(1-DD_ABAR[t]);let loss=0,err=0;
 const P=D.map(d=>{const e=[normal(r),normal(r)],x=[sa*d.x[0]+sb*e[0],sa*d.x[1]+sb*e[1]],h=ddEps(x,t),m=[(x[0]-sb*h[0])/sa,(x[1]-sb*h[1])/sa];loss+=(e[0]-h[0])**2+(e[1]-h[1])**2;err+=Math.hypot(m[0]-d.x[0],m[1]-d.x[1]);return{k:d.k,x0:d.x,x,e,h,m}});
 return{P,loss:loss/D.length,err:err/D.length}}
// Reverse sampling (slides 32, 42): x_{t-1} = (x_t - beta_t / sqrt(1 - abar_t) eps*) / sqrt(alpha_t) + lam sigma_t z, sigma_t^2 = beta~_t.
function ddSample(seed,lam,n=DD_N){const r=rng(seed+6509),X=new Float32Array((DD_T+1)*n*2);let cur=Array.from({length:n},()=>[normal(r),normal(r)]);
 const put=t=>cur.forEach((x,i)=>{X[(t*n+i)*2]=x[0];X[(t*n+i)*2+1]=x[1]});put(DD_T);
 for(let t=DD_T;t>=1;t--){const b=DD_BETA[t],ia=1/Math.sqrt(1-b),c=b/Math.sqrt(1-DD_ABAR[t]),sg=lam*Math.sqrt((1-DD_ABAR[t-1])/(1-DD_ABAR[t])*b);
  cur=cur.map(x=>{const e=ddEps(x,t),z0=normal(r),z1=normal(r);return[ia*(x[0]-c*e[0])+sg*z0,ia*(x[1]-c*e[1])+sg*z1]});put(t-1)}
 return{X,n}}
// Nearest mixture mean; ddSpread is the root mean square distance of the points to their nearest mean.
function ddNearest(x){let b=0,bd=Infinity;for(let k=0;k<DD_K;k++){const d=Math.hypot(x[0]-DD_MU[k][0],x[1]-DD_MU[k][1]);if(d<bd){bd=d;b=k}}return{k:b,d:bd}}
function ddSpread(X,n,t){let s=0;for(let i=0;i<n;i++)s+=ddNearest([X[(t*n+i)*2],X[(t*n+i)*2+1]]).d**2;return Math.sqrt(s/n)}
const ddCache=new Map();
function ddCached(key,fn){if(ddCache.has(key))return ddCache.get(key);const v=fn();if(ddCache.size>16)ddCache.delete(ddCache.keys().next().value);ddCache.set(key,v);return v}
function ddPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),line=color('line');
 const seed=state.seed,t=Math.round(p.t),cols=[blue,teal,purple,orange],ck=k=>cols[Math.min(3,Math.floor(k/DD_K*4))];
 const npdf=(x,m,v)=>Math.exp(-(x-m)*(x-m)/(2*v))/Math.sqrt(2*PI*v);
 const spiral=(X,Y)=>polyline(DD_MU.map(m=>[X(m[0]),Y(m[1])]),muted,1.4,'3 4');
 const colorLegend='<span>'+rich('颜色：点属于螺旋的哪一段（内圈蓝 → 外圈橙）')+'</span>';
 let f,h,legend='',r;
 if(step===0||step===4){
  const F=step===0?ddCached('fwd'+seed,()=>ddForward(seed)):ddCached(['smp',seed,p.lam].join(),()=>ddSample(seed,p.lam)),n=F.n,X0=F.X,at=(s,i)=>[X0[(s*n+i)*2],X0[(s*n+i)*2+1]];
  const kOf=step===0?F.D.map(d=>d.k):ddCached(['smpk',seed,p.lam].join(),()=>Array.from({length:n},(_,i)=>ddNearest(at(0,i)).k));
  f=frame(-2.8,2.8,-2.8,2.8,T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+='<circle cx="'+fmt(X(0),2)+'" cy="'+fmt(Y(0),2)+'" r="'+fmt(X(2)-X(0),2)+'" fill="none" stroke="'+line+'" stroke-width="1.4" stroke-dasharray="6 4"/>'+spiral(X,Y);
  const tr=step===0?[3,111,222]:[111],a=step===0?0:DD_T,stp=Math.max(1,Math.round(Math.abs(t-a)/(step===0?120:40)));
  tr.forEach(i=>{const pts=[];for(let s=a;step===0?s<=t:s>=t;s+=step===0?stp:-stp)pts.push(at(s,i));pts.push(at(t,i));h+=polyline(pts.map(q=>[X(q[0]),Y(q[1])]),ink,1.1).replace('/>',' stroke-opacity=".45"/>')});
  for(let i=0;i<n;i++){const q=at(t,i);h+=dot(fmt(X(q[0]),1),fmt(Y(q[1]),1),2.6,ck(kOf[i]),.8)}
  h+='</g>';
  legend=colorLegend+legendItem(step===0?'三个点走过的路径':'一个点走过的路径',ink)+legendItem(T`标准正态的 $2\sigma$ 圆`,line,'dashed')+legendItem('数据所在的螺旋',muted,'dashed');
  if(step===0)r=readout(T`第 $${t}$ 步加的噪声方差 $\beta_t$`,t?fmt(DD_BETA[t],5):T`\text{—}`)+readout(T`$\bar\alpha_t=\prod_{i\le t}(1-\beta_i)$`,fmt(DD_ABAR[t],4))+readout(T`信号系数 $\sqrt{\bar\alpha_t}$ / 噪声系数 $\sqrt{1-\bar\alpha_t}$`,T`${fmt(Math.sqrt(DD_ABAR[t]),3)}\ /\ ${fmt(Math.sqrt(1-DD_ABAR[t]),3)}`);
  else{const cov=new Set(kOf).size;r=readout(T`当前 $x_t$：还剩 $${t}$ 步去噪`,t?T`\sigma_t=${fmt(p.lam*Math.sqrt((1-DD_ABAR[t-1])/(1-DD_ABAR[t])*DD_BETA[t]),4)}`:T`\text{完成}`)+readout(T`最终结果离螺旋的均方根距离（数据本身约 $0.062$）`,fmt(ddCached(['sp',seed,p.lam].join(),()=>ddSpread(X0,n,0)),3))+readout('最终结果覆盖的螺旋段数',T`${cov}\ /\ ${DD_K}`)}
  return{f,h,legend,r};
 }
 if(step===1){
  const tt=Math.max(1,t),x0=p.x0,ab=DD_ABAR[tt],m=Math.sqrt(ab)*x0,sd=Math.sqrt(1-ab),wr=ddWrongStd(tt),v=ddCached(['n1',seed,tt].join(),()=>ddNoise1d(seed,tt));
  let sm=0,sq=0;for(const e of v){sm+=e;sq+=e*e}const mm=sm/v.length,ss=Math.sqrt(sq/v.length-mm*mm);
  const half=Math.max(4*sd,.05),lo=m-half,hi=m+half,bins=48,cnt=new Array(bins).fill(0),bw=(hi-lo)/bins;for(const e of v){const b=Math.floor((m+e-lo)/bw);if(b>=0&&b<bins)cnt[b]++}
  const dens=cnt.map(c=>c/(v.length*bw)),top=Math.max(...dens,npdf(m,m,sd*sd))*1.15,xs=Array.from({length:241},(_,i)=>lo+(hi-lo)*i/240);
  f=frame(lo,hi,0,top,T`x_t`,T`\text{密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)"><g opacity=".45">';
  h+=dens.map((d,i)=>d?'<rect x="'+fmt(X(lo+i*bw),2)+'" y="'+fmt(Y(d),2)+'" width="'+fmt(X(lo+bw)-X(lo)-.6,2)+'" height="'+fmt(Y(0)-Y(d),2)+'" fill="'+muted+'"/>':'').join('')+'</g>';
  h+=polyline(xs.map(x=>[X(x),Y(npdf(x,m,wr*wr))]),orange,2.2,'7 4')+polyline(xs.map(x=>[X(x),Y(npdf(x,m,sd*sd))]),purple,2.6)+polyline([[X(x0),Y(0)],[X(x0),Y(top)]],ink,1.2,'4 4')+'</g>';
  legend=legendItem(T`逐步加噪 $${tt}$ 次的 $4000$ 条链`,muted,'point')+legendItem(T`一步到位：$\mathcal N(\sqrt{\bar\alpha_t}\,x_0,\ 1-\bar\alpha_t)$`,purple)+legendItem('错误做法：标准差直接相加',orange,'dashed')+legendItem(T`起点 $x_0$`,ink,'dashed');
  r=readout(T`模拟的均值 / 公式 $\sqrt{\bar\alpha_t}\,x_0$`,T`${fmt(m+mm,4)}\ /\ ${fmt(m,4)}`)+readout(T`模拟的标准差 / 公式 $\sqrt{1-\bar\alpha_t}$`,T`${fmt(ss,4)}\ /\ ${fmt(sd,4)}`)+readout('错误做法得到的标准差',fmt(wr,4));
  return{f,h,legend,r};
 }
 if(step===2){
  const tt=Math.max(1,t),x0=p.x0,ab=DD_ABAR[tt],ab1=DD_ABAR[tt-1],b=DD_BETA[tt],xt=Math.sqrt(ab)*x0+Math.sqrt(1-ab)*p.e,P=ddPost(tt,xt,x0);
  const pm=Math.sqrt(ab1)*x0,pv=1-ab1,lm=xt/Math.sqrt(1-b),lv=b/(1-b),w=4*Math.sqrt(Math.max(pv,lv)),lo=Math.min(pm,lm)-w,hi=Math.max(pm,lm)+w,xs=Array.from({length:301},(_,i)=>lo+(hi-lo)*i/300);
  const tp=Math.max(P.v?npdf(0,0,P.v):0,npdf(0,0,lv),pv?npdf(0,0,pv):0)*1.12;
  f=frame(lo,hi,0,tp,T`x_{t-1}`,T`\text{密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  if(pv)h+=polyline(xs.map(x=>[X(x),Y(npdf(x,pm,pv))]),blue,2.4);else h+=polyline([[X(pm),Y(0)],[X(pm),Y(tp)]],blue,2.4);
  h+=polyline(xs.map(x=>[X(x),Y(npdf(x,lm,lv))]),orange,2.2,'7 4');
  if(P.v)h+='<polygon points="'+[[X(lo),Y(0)],...xs.map(x=>[X(x),Y(npdf(x,P.mu,P.v))]),[X(hi),Y(0)]].map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+purple+'" fill-opacity=".18" stroke="'+purple+'" stroke-width="2.6"/>';
  h+='</g>';
  legend=legendItem(T`只看 $x_0$：$q(x_{t-1}\mid x_0)$`,blue)+legendItem(T`只看 $x_t$：$q(x_t\mid x_{t-1})$（按 $x_{t-1}$ 归一化）`,orange,'dashed')+legendItem(T`两者相乘：$q(x_{t-1}\mid x_t,x_0)$`,purple);
  r=readout(T`$x_t$ / 后验均值 $\tilde\mu_t$`,T`${fmt(xt,4)}\ /\ ${fmt(P.mu,4)}`)+readout(T`$\tilde\mu_t$ 中 $x_t$ 与 $x_0$ 的权重`,T`${fmt(P.ct,3)}\ /\ ${fmt(P.c0,3)}`)+readout(T`$\tilde\beta_t/\beta_t=(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$`,fmt(P.v/b,3));
  return{f,h,legend,r};
 }
 const R=ddCached(['tr',seed,t].join(),()=>ddTrain(seed,Math.max(1,t)));
 f=frame(-2.8,2.8,-2.8,2.8,T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">'+spiral(X,Y);
 R.P.forEach((q,i)=>{if(i%3===0)h+=polyline([[X(q.x[0]),Y(q.x[1])],[X(q.m[0]),Y(q.m[1])]],ck(q.k),1).replace('/>',' stroke-opacity=".5"/>')});
 R.P.forEach(q=>{h+=dot(fmt(X(q.x[0]),1),fmt(Y(q.x[1]),1),2.6,ck(q.k),.75)});
 R.P.forEach((q,i)=>{if(i%3===0)h+=dot(fmt(X(q.m[0]),1),fmt(Y(q.m[1]),1),2,ink,.85)});
 h+='</g>';
 const e0=R.P.reduce((s,q)=>s+q.e[0]**2+q.e[1]**2,0)/R.P.length;
 legend=legendItem(T`加噪后的 $x_t$`,blue,'point')+legendItem(T`由预测噪声反推的 $\hat x_0$`,ink,'point')+legendItem(T`连线：$x_t\to\hat x_0$（每 3 个点画一条）`,muted)+colorLegend;
 r=readout(T`理想网络的损失 $\overline{\|\epsilon-\epsilon^\ast\|^2}$`,fmt(R.loss,3))+readout(T`总猜 $0$ 的损失 $\overline{\|\epsilon\|^2}$`,fmt(e0,3))+readout(T`$\hat x_0$ 与真实 $x_0$ 的平均距离`,fmt(R.err,3));
 return{f,h,legend,r};
}
defaults.ddpm={t:200,x0:.5,lam:1,e:1};
topics.ddpm={name:'扩散模型（DDPM）',source:'DDPM 原理推导 第 5–42 页',steps:['前向过程：一点点加噪','一步到位：由 x₀ 直接得到 xₜ','反向一步该往哪走','训练：让网络猜噪声','生成：从纯噪声变回数据'],};
state.params.ddpm=structuredClone(defaults.ddpm);
controlSpecs.ddpm=[['t','扩散步 $t$',0,1000,1,0,''],['x0','一维例子的 $x_0$',-1,1,.05,2,''],['lam','随机项倍数 $\\lambda$',0,1.5,.05,2,''],['e','一维例子的噪声 $\\epsilon$',-3,3,.1,1,'']];
presetBank.ddpm=[['t = 1000（纯噪声）',{t:1000}],['t = 2',{t:2}],['不加随机项 λ = 0',{lam:0}]];
lessons.ddpm=[
 {title:'前向过程：一点点加噪',p:[T`资料第 6 页：DDPM 的前向过程把一幅正常的图像一步步加噪声，直到变成纯噪声；反向过程从纯噪声开始一步步去噪声，变回有意义的图像。第 16 页给出每一步的做法：先把上一步缩小一点，再加一点新噪声，$x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon_t$。第 41 页的设定：共 $T=1000$ 步，$\beta_t$ 从 $0.0001$ 线性增加到 $0.02$。`,T`本页把“图像”换成平面上的 $400$ 个点（本页设定），它们沿一条螺旋分布，可以把每个点想成一幅只有两个像素的图。拖动 $t$：螺旋先变模糊，再整体缩向中心、散开，最后变成一团标准正态噪声，各段的颜色完全混在一起。`],example:{title:'例子：t = 200 与 t = 1000',p:[T`$t=200$ 时 $\beta_{200}=0.0041$，$\bar\alpha_{200}=0.659$：原来的点只保留 $\sqrt{0.659}=0.81$ 倍，再叠加标准差 $0.58$ 的噪声，螺旋已经认不出来了。`,T`$t=1000$ 时信号系数只剩 $0.0064$，噪声系数 $1.000$，几乎就是纯噪声。这就是反向过程的起点 $x_T\sim\mathcal N(0,I)$（第 7 页）。`]},eq:[T`x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon_t`,T`\epsilon_t\sim\mathcal N(0,I),\qquad T=1000`,T`\beta_t:\ 0.0001\to0.02\ \text{（线性）}`],terms:[T`资料第 6、7、16、41 页。前向过程里没有要学的参数（第 6 页：“前向加噪声过程是确定的”）。螺旋数据和点数是本页设定。`],try:T`把 $t$ 从 $0$ 慢慢拖到 $1000$，看颜色什么时候混在一起；点“t = 1000”预设看终点。`,deeper:T`为什么要先缩小再加噪声？只加不缩，点会越来越散，方差一直变大。乘上 $\sqrt{1-\beta_t}$ 后，方差满足 $v_t=(1-\beta_t)v_{t-1}+\beta_t$，最终停在 $1$（本页推导）。`},
 {title:'一步到位：由 x₀ 直接得到 xₜ',p:[T`资料第 17–19 页：把相邻两步合起来，两份独立噪声 $\sqrt{\alpha_t(1-\alpha_{t-1})}\,\epsilon_{t-1}$ 与 $\sqrt{1-\alpha_t}\,\epsilon_t$ 相加，方差相加得 $1-\alpha_t\alpha_{t-1}$（$\alpha_t=1-\beta_t$）。一直合并下去，就得到一步到位的公式 $x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$，其中 $\bar\alpha_t=\prod_{i\le t}\alpha_i$。训练时要用到任意一步的 $x_t$，有了它就不必真的走 $t$ 步。`,T`图中用一维例子检验：从同一个 $x_0$ 出发，真的逐步加噪 $t$ 次，重复 $4000$ 次，直方图与紫色曲线重合。第 20 页提醒一个常见错误：把两份噪声都写成同一个 $\epsilon$，结果标准差直接相加。橙色虚线把这个错误用到整条链上（本页的推广），曲线宽得离谱。`],example:{title:'例子：x₀ = 0.5，t = 200',p:[T`公式：均值 $\sqrt{0.659}\times0.5=0.406$，标准差 $\sqrt{1-0.659}=0.584$。模拟 $4000$ 条链：均值 $0.398$，标准差 $0.577$。`,T`标准差直接相加会得到 $7.72$。只看两步（$t=2$）：正确的方差是 $2.20\times10^{-4}$，错误做法得 $4.39\times10^{-4}$，差了一倍。`]},eq:[T`x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`,T`q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big)`,T`\alpha_t(1-\alpha_{t-1})+(1-\alpha_t)=1-\alpha_t\alpha_{t-1}`],terms:[T`资料第 17–20 页；两个独立高斯相加的公式在第 18 页（脚注指向 PRML 笔记 2-030）。把“标准差相加”推广到整条链（每步噪声 $\sqrt{\beta_i}$ 乘以之后的缩放 $\sqrt{\bar\alpha_t/\bar\alpha_i}$ 再直接相加）是本页的演示。`],try:T`拖动 $t$ 和 $x_0$，看直方图是否一直贴着紫线；$t=1000$ 时均值几乎为 $0$，$x_0$ 被“忘掉”了。`,deeper:T`第 19 页问：为什么 $x_t$ 最终能变成纯噪声？因为 $\bar\alpha_t$ 是一千个小于 $1$ 的数连乘，$\bar\alpha_{1000}=0.00004$，$x_0$ 的系数趋于 $0$，噪声的系数趋于 $1$。`},
 {title:'反向一步该往哪走',p:[T`资料第 14–15 页：变分下界中最重要的一项，要求反向一步 $p_\theta(x_{t-1}\mid x_t)$ 尽量接近 $q(x_{t-1}\mid x_t,x_0)$。第 21–24 页算出后者：它正比于 $q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0)$，两个高斯相乘还是高斯，方差 $\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$，均值 $\tilde\mu_t$ 是 $x_t$ 与 $x_0$ 的加权和。`,T`图中蓝线只根据 $x_0$ 推测 $x_{t-1}$ 在哪；橙色虚线只根据 $x_t$（$x_{t-1}$ 应在 $x_t/\sqrt{\alpha_t}$ 附近）；紫色是两者相乘，比两者都窄，夹在中间并靠近更窄的那条。$t$ 小时两条线宽度相近，后验是真正的折中；$t$ 大时只看 $x_0$ 太模糊，后验几乎完全由 $x_t$ 决定，$\tilde\beta_t\approx\beta_t$。`],example:{title:'例子：x₀ = 0.5，噪声 ε = 1',p:[T`$t=5$：$x_5=0.526$，蓝线标准差 $0.023$，橙线 $0.013$；后验均值 $\tilde\mu_5=0.743\,x_5+0.257\,x_0=0.520$，标准差 $0.012$，$\tilde\beta_5/\beta_5=0.74$。`,T`$t=200$：$x_0$ 的权重只剩 $0.010$，$\tilde\beta_t/\beta_t=0.99$。$t=1$ 时 $\tilde\beta_1=0$，$\tilde\mu_1=x_0$。`]},eq:[T`\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t`,T`\tilde\mu_t=\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t`,T`\qquad+\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0`],terms:[T`资料第 14–15、21–24 页。第 21 页写“前面已经指定了 $q(x_{t-1}\mid x_t)$ 服从高斯分布”，按第 16 页应为 $q(x_t\mid x_{t-1})$。一维例子和“噪声 $\epsilon$”滑块是本页设定，用来生成 $x_t$。`],try:T`在“更多参数”中拖动噪声 $\epsilon$，看紫线怎样跟着 $x_t$ 移动；把 $t$ 从 $2$ 拖到 $50$，看蓝线变宽、紫线贴向橙线。`,deeper:T`这一步说明：只要知道 $x_0$，反向一步可以精确算出。可生成时恰恰不知道 $x_0$，所以要让网络去估计，这就是下一步。`},
 {title:'训练：让网络猜噪声',p:[T`资料第 25–30 页：令 $p_\theta(x_{t-1}\mid x_t)$ 也是高斯，方差取 $\tilde\beta_t$，两个方差相同的高斯之间的 KL 散度只剩均值差 $\frac1{2\sigma_t^2}\|\tilde\mu_t-\mu_\theta\|^2$。再把 $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ 代入，得 $\tilde\mu_t=\frac1{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\big)$。于是网络只需要猜出噪声：输入 $x_t$ 和 $t$，输出 $\epsilon_\theta(x_t,t)$。第 31 页的训练步骤：随机取样本 $x_0$、随机取 $t$、随机取噪声，算出 $x_t$，按 $\|\epsilon-\epsilon_\theta\|^2$ 的梯度更新参数。`,T`本页的数据分布是已知的，所以不必训练 U-Net，可以直接算出让损失最小的“理想网络” $\epsilon^\ast(x_t,t)=\mathbb E[\epsilon\mid x_t]$（本页设定；均方误差最小的预测就是条件期望）。图中彩色点是加噪后的 $x_t$，连线指向由预测噪声反推的 $\hat x_0$。$t$ 小时 $\hat x_0$ 几乎就是原来的点；$t$ 大时所有 $\hat x_0$ 都缩到螺旋中间：噪声很好猜，原图却只能猜个“平均的样子”。`],example:{title:'例子：理想网络的损失',p:[T`$t=200$：理想网络的损失 $0.58$，总猜 $0$ 的损失 $1.94$；$\hat x_0$ 与真实 $x_0$ 平均相差 $0.50$。`,T`$t=1$：噪声只有 $0.01$，比数据本身的抖动（$0.05$）还小，连理想网络也猜不出噪声，损失 $1.89$，但 $\hat x_0$ 只差 $0.012$。$t=1000$：$x_t$ 几乎就是噪声，损失 $0.000$，$\hat x_0$ 却差 $0.60$。`]},eq:[T`\mu_\theta(x_t,t)=\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t\,\epsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}}\Big)`,T`L=\|\epsilon-\epsilon_\theta(x_t,t)\|^2`,T`x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`],terms:[T`资料第 25–31 页。第 30 页的损失前面有系数 $\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}$，第 31 页的训练步骤直接用 $\|\epsilon-\epsilon_\theta\|^2$，没有这个系数。用理想网络代替 U-Net、螺旋数据都是本页设定。`],try:T`把 $t$ 从 $1$ 拖到 $1000$，比较两个损失读数和连线的长短。`,deeper:T`第 31 页留了一个问题：为什么每次随机取 $t$？一种解释（本页的解释）：同一个网络要负责全部 $1000$ 步，随机取 $t$ 让每一步都得到训练，相当于用随机抽样近似 $1000$ 项损失之和。`},
 {title:'生成：从纯噪声变回数据',p:[T`资料第 32、42 页的生成过程：从 $x_T\sim\mathcal N(0,I)$ 出发，对 $t=T,\dots,1$ 反复计算 $x_{t-1}=\frac1{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta\big)+\sigma_tz$，其中 $z\sim\mathcal N(0,I)$，$\sigma_t^2=\tilde\beta_t$；到 $t=0$ 得到结果。本页用上一步的理想网络 $\epsilon^\ast$ 代替训练好的网络。`,T`把 $t$ 从 $1000$ 拖到 $0$：一团随机点先慢慢收缩；$t$ 降到 $100$ 左右，颜色（按每个点最后落在螺旋的哪一段）开始分区；最后几十步才出现清晰的螺旋。随机项 $\sigma_tz$ 不能省（本页实验）：把 $\lambda$ 调到 $0$，$400$ 个点只挤进 $40$ 段中的 $2$ 段；$\lambda$ 太大，结果又比数据松散。`],example:{title:'例子：λ 的影响',p:[T`$\lambda=1$（资料的做法）：结果离螺旋的均方根距离 $0.059$，与数据本身的 $0.062$ 接近，覆盖全部 $40$ 段。`,T`$\lambda=0$：$0.035$，只覆盖 $2$ 段；$\lambda=0.5$：$0.040$，覆盖 $38$ 段；$\lambda=1.5$：$0.078$，偏松散。`]},eq:[T`x_{t-1}=\mu_\theta(x_t,t)+\sigma_t\,z,\qquad z\sim\mathcal N(0,I)`,T`\sigma_t^2=\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t`],terms:[T`资料第 25、32、42 页；第 25 页说 $\sigma_t^2$ 取 $\tilde\beta_t$ 或 $\beta_t$，实际效果差不太多，代码按前者实现。倍数 $\lambda$ 是本页加的实验旋钮，$\lambda=1$ 就是资料的做法。`],try:T`把 $t$ 从 $1000$ 拖到 $0$ 看螺旋怎样出现；再把 $\lambda$ 调到 $0$ 和 $1.5$ 对比；点“换一组样本”换一批起点。`,deeper:T`资料第 5 页用 $6$ 万张手写数字训练了约 $1000$ 万个参数的 U-Net。本页只有二维、分布已知，所以能写出理想网络；真实图像的分布未知，网络必须从数据中学出 $\epsilon_\theta$，学得不好时生成结果就会模糊或走样。`}
];
quizBank.ddpm=[
 question(T`前向过程每一步先乘 $\sqrt{1-\beta_t}$ 再加噪声，乘这个系数的作用是？`,[[T`让模型有参数可学`,T`前向过程没有要学的参数。`],[T`让步数变少`,T`步数由 $T$ 决定。`],[T`让方差最终稳定在 $1$，而不是越加越大`,T`$v_t=(1-\beta_t)v_{t-1}+\beta_t$ 的不动点是 $1$。`],[T`让点保持在螺旋上`,T`点最终会离开螺旋。`]],2,T`算一下加噪后的方差。`,T`第 1 步把 $t$ 拖到 $1000$，看点云的大小。`,{}),
 question(T`两份独立噪声 $a\,\epsilon_1+b\,\epsilon_2$（$\epsilon_1,\epsilon_2\sim\mathcal N(0,1)$）的标准差是？`,[[T`$a+b$`,T`这正是第 20 页说的错误：把两份噪声当成同一个。`],[T`$\sqrt{a^2+b^2}$`,T`独立高斯相加，方差相加。`],[T`$a^2+b^2$`,T`这是方差，不是标准差。`],[T`$ab$`,T`没有这样的规则。`]],1,T`独立时方差相加。`,T`第 2 步比较紫线与橙线。`,{}),
 question(T`$t$ 很大时，后验方差 $\tilde\beta_t$ 约等于？`,[[T`$\beta_t$`,T`$1-\bar\alpha_{t-1}\approx1-\bar\alpha_t$，比值接近 $1$；$t=200$ 时为 $0.99$。`],[T`$0$`,T`只有 $t=1$ 时为 $0$。`],[T`$1$`,T`$\beta_t$ 最大只有 $0.02$。`],[T`$1-\bar\alpha_t$`,T`那是 $q(x_t\mid x_0)$ 的方差。`]],0,T`看 $\tilde\beta_t/\beta_t=(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$。`,T`第 3 步把 $t$ 拖到 $200$，看第三个读数。`,{t:5}),
 question(T`DDPM 的网络 $\epsilon_\theta(x_t,t)$ 输出的是什么？`,[[T`去噪后的图像 $x_0$`,T`资料第 30 页的建模是预测噪声。`],[T`下一步的 $\beta_t$`,T`$\beta_t$ 是事先定好的。`],[T`$x_t$ 属于哪一类`,T`不是分类问题。`],[T`加进 $x_t$ 的噪声 $\epsilon$ 的估计`,T`有了它就能算出 $\mu_\theta$。`]],3,T`损失是 $\|\epsilon-\epsilon_\theta\|^2$。`,T`第 4 步看损失读数。`,{}),
 question(T`生成时把随机项 $\sigma_tz$ 去掉（$\lambda=0$），本页的结果是？`,[[T`和 $\lambda=1$ 一样`,T`覆盖的段数从 $40$ 降到 $2$。`],[T`点挤进少数几段，失去多样性`,T`本页实验：只覆盖 $40$ 段中的 $2$ 段。`],[T`点仍是一团噪声`,T`点已经落到螺旋上，只是挤在一起。`],[T`程序无法运行`,T`可以运行，只是结果不好。`]],1,T`看“覆盖的螺旋段数”。`,T`第 5 步用“不加随机项”预设。`,{t:0})
];
derivations.ddpm=[['变分下界',T`\ln p_\theta(x_0)=\mathbb E_{q}\Big[\ln\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\Big]+\mathrm{KL}\big(q(x_{1:T}\mid x_0)\,\|\,p_\theta(x_{1:T}\mid x_0)\big)`,T`资料第 8–9 页：KL 非负，所以第一项是 $\ln p_\theta(x_0)$ 的下界。`],['下界拆成三项',T`-\mathrm{KL}\big(q(x_T\mid x_0)\|p_\theta(x_T)\big)-\sum_{t>1}\mathbb E_{q(x_t\mid x_0)}\big[\mathrm{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\allowbreak\,p_\theta(x_{t-1}\mid x_t)\big)\big]+\mathbb E_{q(x_1\mid x_0)}\big[\ln p_\theta(x_0\mid x_1)\big]`,T`资料第 10–15 页，三项依次记为 $L_T$、$L_{t-1}$、$L_0$；$L_T$ 与参数无关，最重要的是中间一项。`],['一步到位的公式',T`x_t=\sqrt{\alpha_t\alpha_{t-1}}\,x_{t-2}+\sqrt{1-\alpha_t\alpha_{t-1}}\,\bar\epsilon=\cdots=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`,T`资料第 17–19 页：两份独立噪声的方差 $\alpha_t(1-\alpha_{t-1})+(1-\alpha_t)=1-\alpha_t\alpha_{t-1}$。冒烟测试用逐步模拟核对。`],['后验的方差与均值',T`\frac1{\tilde\beta_t}=\frac{\alpha_t}{\beta_t}+\frac1{1-\bar\alpha_{t-1}}\ \Rightarrow\ \tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t`,T`资料第 22–24 页：比较 $x_{t-1}$ 的二次项与一次项；均值 $\tilde\mu_t=\tilde\beta_t\big(\frac{\sqrt{\alpha_t}}{\beta_t}x_t+\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0\big)$。冒烟测试与直接相乘的结果核对。`],['用噪声表示均值与损失',T`\tilde\mu_t=\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\Big),\qquad\frac{\|\tilde\mu_t-\mu_\theta\|^2}{2\sigma_t^2}=\frac{\beta_t^2\,\|\epsilon-\epsilon_\theta\|^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}`,T`资料第 28–30 页：把 $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ 代入 $\tilde\mu_t$。`]];
assemblyConnections.ddpm=[
 {title:'缺陷样本太少时生成训练数据',body:[T`装配检测中，缺陷图片往往很少。扩散模型可以学习已有图片的分布并生成新的样本，用来扩充训练集，对应第 5 步的生成过程。`,T`生成的样本是否真实、是否会让检测模型学偏，需要另外验证。这是教学推演，未核对。`],more:[['按类别生成',T`可以把缺陷类别作为网络的额外输入，只生成需要的类别。`],['注意多样性',T`第 5 步中去掉随机项后点挤在一起：生成样本缺少多样性时，扩充的价值也有限。`]]},
 {title:'机器人动作轨迹的生成',body:[T`把一段抓取或插孔的动作轨迹看作“数据”，就可以像生成图像一样，从噪声出发逐步去噪得到一条轨迹；一条轨迹可能有多种合理走法，扩散模型能表示这种多峰分布，就像本页的螺旋分成很多段。`,T`这是对相关研究方向的概述，本页没有实验支持，未核对。`],more:[['条件输入',T`相机图像、目标位置可作为网络的条件输入。`],['速度问题',T`$1000$ 步去噪对实时控制太慢，需要减少步数。`]]},
 {title:'图像去噪与修复',body:[T`第 4 步的“理想网络”给出了由 $x_t$ 反推 $\hat x_0$ 的方法：噪声越小，反推越准。对相机拍到的带噪图像，这就是去噪的思路。`,T`真实相机噪声不一定是高斯噪声，直接套用可能效果不好。这是教学推演，未核对。`],more:[['在本页试试',T`第 4 步 $t=10$ 时 $\hat x_0$ 平均只差 $0.047$，$t=200$ 时差 $0.50$。`],['与卡尔曼滤波比较',T`两者都把“先验”和“观测”合起来，第 3 步的后验就是两个高斯相乘。`]]},
 {title:'计算代价',body:[T`资料第 43 页指出：较长的扩散步数会使训练时间很长；生成时也要把网络调用 $T$ 次。第 5 页的例子在 RTX 3050 上训练约 $3$ 小时。`,T`工业现场若要求快速响应，需要评估生成速度。这是工程提醒，未核对。`],more:[['步数与质量',T`步数少时每步要去掉更多噪声，网络更难学。`],['设备',T`第 43 页提醒：所有参与计算的变量要在同一设备（CPU 或 GPU）上。`]]},
 {title:'与前面模块的联系',body:[T`第 3 步的后验是两个高斯相乘（贝叶斯更新、卡尔曼滤波）；训练目标来自变分下界（变分推断模块）；生成时一步步随机地走（采样与 MCMC 模块）；网络用反向传播训练（神经网络模块）。`,T`这些是结构上的联系，不是等价关系。`],more:[['变分下界',T`资料第 9 页脚注指向 PRML 9.4；变分推断模块讲过同样的“下界 + KL”分解。`],['高斯相加',T`第 2 步的公式用的是两个独立高斯之和的分布（PRML 笔记 2-030）。`]]}
];
// ---- Bayesian linear regression and the evidence approximation (PRML notes 3-020 to 3-049, PDF pages 160-193).
// Posterior N(w | m_N, S_N) with S_N^{-1} = alpha I + beta Phi^T Phi and m_N = beta S_N Phi^T t (prior mean 0, 3.53-3.54);
// predictive variance 1/beta + phi^T S_N phi (3.59); equivalent kernel k(x, x') = beta phi(x)^T S_N phi(x') (3.62);
// log evidence (3.86) and the re-estimation alpha = gamma / m_N^T m_N with gamma = sum lambda_i / (alpha + lambda_i) (3.91-3.92).
const BLR_GC=Array.from({length:9},(_,j)=>j/8),BLR_GS=.1;
// Basis vectors: 'line' -> (1, x); 'gauss' -> nine Gaussian bumps without a constant term, so phi(x) -> 0 far from the centres;
// 'gaussb' -> (1, nine bumps), the form with the bias w0 that the summation proof of the equivalent kernel needs; a number M -> (1, x, ..., x^M).
function blrPhi(x,kind){if(kind==='line')return[1,x];if(kind==='gauss'||kind==='gaussb'){const g=BLR_GC.map(c=>Math.exp(-(x-c)*(x-c)/(2*BLR_GS*BLR_GS)));return kind==='gauss'?g:[1,...g]}const v=[1];for(let j=1;j<=kind;j++)v.push(v[j-1]*x);return v}
// Data. 'line': the two points of note 3-021, (0.9, 0.1) and (-0.7, -0.8), then x ~ U(-1, 1), t = -0.3 + 0.5 x + N(0, 0.2^2).
// 'sin': x ~ U(0, 1), t = sin(2 pi x) + N(0, sd^2). 'grid': x evenly spaced on [0, 1] (chapter 1 style), sd 0.3.
// 'test': a separate sample like 'sin' for measuring test error.
function blrData(seed,kind,n){const r=rng(seed+({line:7101,sin:7203,test:7503}[kind]||7331)),out=[];
 for(let i=0;i<n;i++){if(kind==='line'){if(i===0){out.push({x:.9,t:.1});continue}if(i===1){out.push({x:-.7,t:-.8});continue}const x=2*r()-1;out.push({x,t:-.3+.5*x+.2*normal(r)})}
  else if(kind==='sin'||kind==='test'){const x=r();out.push({x,t:Math.sin(2*PI*x)+.2*normal(r)})}
  else{const x=n>1?i/(n-1):.5;out.push({x,t:Math.sin(2*PI*x)+.3*normal(r)})}}
 return out}
// Symmetric matrix helpers (small sizes): inverse via Cholesky, log determinant, Jacobi eigenvalues.
function blrInv(A){const n=A.length,L=gpChol(A),I=[];for(let j=0;j<n;j++){const e=new Float64Array(n);e[j]=1;I.push(gpBack(L,gpForward(L,e)))}return{S:Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>I[j][i])),logdet:2*Array.from({length:n},(_,i)=>Math.log(L[i][i])).reduce((a,b)=>a+b,0)}}
function blrEig(A0){const n=A0.length,A=A0.map(r=>r.slice());for(let sweep=0;sweep<100;sweep++){let off=0;for(let p=0;p<n;p++)for(let q=p+1;q<n;q++)off+=A[p][q]*A[p][q];if(off<1e-22)break;
  for(let p=0;p<n;p++)for(let q=p+1;q<n;q++){if(Math.abs(A[p][q])<1e-300)continue;const th=(A[q][q]-A[p][p])/(2*A[p][q]),t=Math.sign(th||1)/(Math.abs(th)+Math.sqrt(th*th+1)),c=1/Math.sqrt(t*t+1),s=t*c;
   for(let k=0;k<n;k++){const akp=A[k][p],akq=A[k][q];A[k][p]=c*akp-s*akq;A[k][q]=s*akp+c*akq}for(let k=0;k<n;k++){const apk=A[p][k],aqk=A[q][k];A[p][k]=c*apk-s*aqk;A[q][k]=s*apk+c*aqk}}}
 return A.map((r,i)=>r[i]).sort((a,b)=>a-b)}
// Posterior for data D, basis kind, precisions alpha and beta. Also returns Phi^T Phi and Phi^T t for later use.
function blrPost(D,kind,alpha,beta){const M=blrPhi(0,kind).length,G=Array.from({length:M},()=>new Array(M).fill(0)),b=new Array(M).fill(0);
 for(const d of D){const f=blrPhi(d.x,kind);for(let i=0;i<M;i++){b[i]+=f[i]*d.t;for(let j=0;j<M;j++)G[i][j]+=f[i]*f[j]}}
 const A=G.map((r,i)=>r.map((v,j)=>beta*v+(i===j?alpha:0))),I=blrInv(A),m=I.S.map(r=>beta*r.reduce((s,v,j)=>s+v*b[j],0));
 return{M,G,b,A,S:I.S,m,logdetA:I.logdet,alpha,beta,kind}}
const blrDot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),blrQuad=(S,u,v)=>u.reduce((s,ui,i)=>s+ui*blrDot(S[i],v),0);
// Predictive mean and variance at x (3.58-3.59).
function blrPredict(P,x){const f=blrPhi(x,P.kind);return{mean:blrDot(P.m,f),v:1/P.beta+blrQuad(P.S,f,f)}}
// Equivalent kernel k(x, x') = beta phi(x)^T S_N phi(x') (3.62).
const blrKernel=(P,x,x2)=>P.beta*blrQuad(P.S,blrPhi(x,P.kind),blrPhi(x2,P.kind));
// Log evidence ln p(t | alpha, beta) (3.86), E(m_N) from (3.82), gamma (3.91) from the eigenvalues of beta Phi^T Phi.
// The eigenvalues of Phi^T Phi do not depend on alpha, so callers may pass them in (eigG) to avoid recomputing.
// fit = ln N(t | Phi m_N, I / beta) and pen = lnEv - fit (the Occam part: M/2 ln alpha - alpha E_W - 1/2 ln|A|).
function blrEvidence(D,kind,alpha,beta,eigG){const P=blrPost(D,kind,alpha,beta),N=D.length,M=P.M;let ed=0;for(const d of D){const e=d.t-blrDot(P.m,blrPhi(d.x,kind));ed+=e*e}
 const mm=blrDot(P.m,P.m),E=beta/2*ed+alpha/2*mm,lam=(eigG||blrEig(P.G)).map(v=>beta*v),gamma=lam.reduce((s,l)=>s+l/(alpha+l),0),lnEv=M/2*Math.log(alpha)+N/2*Math.log(beta)-E-P.logdetA/2-N/2*Math.log(2*PI),fit=N/2*Math.log(beta)-N/2*Math.log(2*PI)-beta/2*ed;
 return{lnEv,fit,pen:lnEv-fit,gamma,mm,ed,E,P}}
// Test error (root mean square against fresh targets) of the posterior mean.
const blrRms=(P,T)=>Math.sqrt(T.reduce((s,d)=>s+(d.t-blrDot(P.m,blrPhi(d.x,P.kind)))**2,0)/T.length);
// Curves over ln alpha for the evidence step: gamma, 2 alpha E_W = alpha m^T m, ln evidence and test error.
function blrAlphaCurve(seed,n,beta){const D=blrData(seed,'sin',n),T=blrData(seed,'test',1000),eig=blrEig(blrPost(D,'gauss',1,beta).G),rows=[];
 for(let i=0;i<=120;i++){const la=-6+i/10,R=blrEvidence(D,'gauss',Math.exp(la),beta,eig);rows.push({la,gamma:R.gamma,aw:Math.exp(la)*R.mm,lnEv:R.lnEv,rms:blrRms(R.P,T)})}
 const it=blrAlphaIter(D,'gauss',beta,1,200,eig);return{D,T,rows,eig,...it}}
// Re-estimate alpha with beta fixed: alpha <- gamma / m_N^T m_N (3.92), starting from alpha0; returns the path.
function blrAlphaIter(D,kind,beta,alpha0,steps=200,eig){let a=alpha0;const path=[a];for(let i=0;i<steps;i++){const R=blrEvidence(D,kind,a,beta,eig),na=R.gamma/R.mm;path.push(na);if(Math.abs(Math.log(na/a))<1e-10){a=na;break}a=na}return{alpha:a,path}}
const blrCache=new Map();
function blrCached(key,fn){if(blrCache.has(key))return blrCache.get(key);const v=fn();if(blrCache.size>40)blrCache.delete(blrCache.keys().next().value);blrCache.set(key,v);return v}
// Plot panel inside the chart, used when a step needs two side-by-side plots (frame() makes one plot with one clip id).
// The title sits above the plot; xticks optionally fixes the x tick positions. Returns the scales, the SVG and a clip reference.
function panelFrame(px,py,pw,ph,xmin,xmax,ymin,ymax,xlabel,title,id,xticks){const L=px+44,R=px+pw-10,U=py+26,B=py+ph-40,X=x=>L+(x-xmin)/(xmax-xmin)*(R-L),Y=y=>B-(y-ymin)/(ymax-ymin)*(B-U),grid=color('soft'),line=color('line'),muted=color('muted'),ink=color('ink');
 let h='<defs><clipPath id="'+id+'"><rect x="'+fmt(L,1)+'" y="'+fmt(U,1)+'" width="'+fmt(R-L,1)+'" height="'+fmt(B-U,1)+'"/></clipPath></defs>';
 const lab=v=>{const s=Math.abs(v)<1e-12?'0':String(+v.toPrecision(3));return s.replace('-','−')};
 (xticks||niceTicks(xmin,xmax,Math.max(3,Math.min(6,Math.floor((R-L)/55))))).forEach(v=>{h+='<line x1="'+fmt(X(v),1)+'" y1="'+fmt(U,1)+'" x2="'+fmt(X(v),1)+'" y2="'+fmt(B,1)+'" stroke="'+grid+'"/><text class="tick-label" x="'+fmt(X(v),1)+'" y="'+fmt(B+16,1)+'" text-anchor="middle">'+lab(v)+'</text>'});
 // The lowest y label is left out when it would sit on the x labels in the corner.
 niceTicks(ymin,ymax,Math.max(2,Math.min(5,Math.floor((B-U)/45)))).forEach(v=>{if(B-Y(v)<10)return;h+='<line x1="'+fmt(L,1)+'" y1="'+fmt(Y(v),1)+'" x2="'+fmt(R,1)+'" y2="'+fmt(Y(v),1)+'" stroke="'+grid+'"/><text class="tick-label" x="'+fmt(L-6,1)+'" y="'+fmt(Y(v)+4,1)+'" text-anchor="end">'+lab(v)+'</text>'});
 h+='<path d="M'+fmt(L,1)+','+fmt(U,1)+'V'+fmt(B,1)+'H'+fmt(R,1)+'" fill="none" stroke="'+line+'"/>';
 h+='<text x="'+fmt((L+R)/2,1)+'" y="'+fmt(B+34,1)+'" text-anchor="middle" style="font-size:12px;fill:'+muted+'">'+xlabel+'</text>';
 h+='<text x="'+fmt(L,1)+'" y="'+fmt(py+16,1)+'" text-anchor="start" style="font-size:12px;font-weight:600;fill:'+ink+'">'+title+'</text>';
 return{X,Y,h,clip:'url(#'+id+')',L,R,U,B}}
const BLR_A=2,BLR_B=25,BLR_PA=5e-3,BLR_PB=11.1;
// Evidence, data-fit and Occam terms for polynomial orders 0..9 on the ten evenly spaced points (alpha 5e-3, beta 11.1 as in figure 3.14).
const blrOrderRows=seed=>blrCached('ord'+seed,()=>{const D=blrData(seed,'grid',10);return{D,rows:Array.from({length:10},(_,M)=>{const R=blrEvidence(D,M,BLR_PA,BLR_PB);return{M,lnEv:R.lnEv,fit:R.fit,pen:R.pen,P:R.P}})}});
function blrPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const seed=state.seed,n=Math.round(p.n),fill=(pts,col,op)=>'<polygon points="'+pts.map(q=>q.map(v=>fmt(clamp(v,-1e5,1e5),2)).join(',')).join(' ')+'" fill="'+col+'" fill-opacity="'+op+'"/>';
 const sinPts=(X,Y,a,b)=>Array.from({length:161},(_,i)=>{const x=a+(b-a)*i/160;return[X(x),Y(Math.sin(2*PI*x))]});
 let f,h,legend='',r;
 if(step===0){
  const D=blrData(seed,'line',Math.max(n,1)).slice(0,n),P=blrPost(D,'line',BLR_A,BLR_B),L=gpChol(P.S);
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const A=panelFrame(0,0,pw,H,-1,1,-1,1,'w₀（截距）','w 的后验（纵轴 w₁ 斜率）','blr-clip-a'),B=panelFrame(pw+gap,0,pw,H,-1,1,-1.2,1.2,'x','数据空间','blr-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">';
  for(const k of[3,2,1]){const pts=Array.from({length:121},(_,i)=>{const a=2*PI*i/120,u=k*Math.cos(a),v=k*Math.sin(a);return[A.X(P.m[0]+L[0][0]*u),A.Y(P.m[1]+L[1][0]*u+L[1][1]*v)]});h+=fill(pts,purple,.12)+polyline(pts,purple,1.2)}
  if(n){const d=D[n-1];// The latest point says w0 + w1 x = t: the likelihood is largest along this line.
   const pts=[];for(let i=0;i<=40;i++){const w0=-1.2+2.4*i/40;if(Math.abs(d.x)>1e-9)pts.push([A.X(w0),A.Y((d.t-w0)/d.x)])}h+=polyline(pts,orange,1.8,'6 4')}
  h+=polyline([[A.X(-.3)-6,A.Y(.5)],[A.X(-.3)+6,A.Y(.5)]],ink,2.2)+polyline([[A.X(-.3),A.Y(.5)-6],[A.X(-.3),A.Y(.5)+6]],ink,2.2)+dot(fmt(A.X(P.m[0]),1),fmt(A.Y(P.m[1]),1),4,purple)+'</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">';
  const rr=rng(seed+7409);for(let s=0;s<6;s++){const z=[normal(rr),normal(rr)],w=[P.m[0]+L[0][0]*z[0],P.m[1]+L[1][0]*z[0]+L[1][1]*z[1]];h+=polyline([[B.X(-1),B.Y(w[0]-w[1])],[B.X(1),B.Y(w[0]+w[1])]],purple,1.3).replace('/>',' stroke-opacity=".7"/>')}
  h+=polyline([[B.X(-1),B.Y(-.8)],[B.X(1),B.Y(.2)]],ink,1.8,'7 4');
  D.forEach((d,i)=>{h+=dot(fmt(B.X(d.x),1),fmt(B.Y(d.t),1),4,i===n-1?orange:blue,.95)});h+='</g>';
  legend=legendItem(T`后验的 $1,2,3$ 倍标准差椭圆`,purple)+legendItem(T`最新一点的约束 $w_0+w_1x_n=t_n$`,orange,'dashed')+legendItem(T`真实参数 $(-0.3,\ 0.5)$ 与真实直线`,ink,'dashed')+legendItem('从后验抽的 6 条直线',purple);
  const sd0=Math.sqrt(P.S[0][0]),sd1=Math.sqrt(P.S[1][1]);
  r=readout(T`已用的数据点数 $N$`,String(n))+readout(T`后验均值 $m_N=(w_0,\ w_1)$`,T`(${fmt(P.m[0],3)},\ ${fmt(P.m[1],3)})`)+readout(T`$w_0$、$w_1$ 的标准差 / 相关系数`,T`${fmt(sd0,3)},\ ${fmt(sd1,3)}\ /\ {${fmt(P.S[0][1]/(sd0*sd1),2)}}`);
  return{f,h,legend,r};
 }
 if(step===1||step===2){
  const D=blrData(seed,'sin',Math.max(n,1)).slice(0,n),P=blrPost(D,step===1?'gauss':'gaussb',BLR_A,BLR_B),xs=Array.from({length:161},(_,i)=>-.3+1.6*i/160),pr=xs.map(x=>blrPredict(P,x)),floor=1/Math.sqrt(BLR_B);
  if(step===1){
   f=frame(-.3,1.3,-2,2,T`x`,T`t`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
   h+=fill([...xs.map((x,i)=>[X(x),Y(pr[i].mean+Math.sqrt(pr[i].v))]),...xs.map((x,i)=>[X(x),Y(pr[i].mean-Math.sqrt(pr[i].v))]).reverse()],purple,.18);
   h+=polyline(xs.map((x,i)=>[X(x),Y(pr[i].mean+floor)]),muted,1.1,'3 3')+polyline(xs.map((x,i)=>[X(x),Y(pr[i].mean-floor)]),muted,1.1,'3 3');
   h+=polyline(sinPts(X,Y,-.3,1.3),ink,1.6,'7 4')+polyline(xs.map((x,i)=>[X(x),Y(pr[i].mean)]),purple,2.4);
   BLR_GC.forEach(c=>{h+=polyline([[X(c),Y(-2)],[X(c),Y(-1.88)]],teal,2)});
   D.forEach(d=>{h+=dot(fmt(X(d.x),1),fmt(Y(d.t),1),4,blue,.95)});h+='</g>';
   legend=legendItem('预测均值',purple)+legendItem(T`均值 $\pm$ 预测标准差 $\sigma_N(x)$`,purple,'point')+legendItem(T`只有噪声时的宽度 $\pm1/\sqrt\beta$`,muted,'dashed')+legendItem(T`真实曲线 $\sin(2\pi x)$`,ink,'dashed')+legendItem('9 个高斯基的中心',teal);
   const at=x=>Math.sqrt(blrPredict(P,x).v);
   r=readout(T`数据点数 $N$`,String(n))+readout(T`$\sigma_N(0.5)$ / $\sigma_N(1.25)$（远离基中心）`,T`${fmt(at(.5),3)}\ /\ {${fmt(at(1.25),3)}}`)+readout(T`噪声下限 $1/\sqrt\beta$`,fmt(floor,3));
   return{f,h,legend,r};
  }
  const x0=p.x0,k=xs.map(x=>blrKernel(P,x0,x)),kd=D.map(d=>blrKernel(P,x0,d.x)),top=Math.max(.1,...k)*1.15,bot=Math.min(-.05,...k,...kd)*1.3;
  f=frame(-.3,1.3,bot,top,T`x'`,T`k(x_0,x')`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+=polyline([[X(-.3),Y(0)],[X(1.3),Y(0)]],muted,1)+polyline([[X(x0),Y(bot)],[X(x0),Y(top)]],ink,1.3,'4 4');
  h+=fill([[X(-.3),Y(0)],...xs.map((x,i)=>[X(x),Y(Math.min(0,k[i]))]),[X(1.3),Y(0)]],red,.18);
  h+=polyline(xs.map((x,i)=>[X(x),Y(k[i])]),purple,2.4);
  D.forEach((d,i)=>{h+=polyline([[X(d.x),Y(0)],[X(d.x),Y(kd[i])]],kd[i]<0?red:blue,1.6)+dot(fmt(X(d.x),1),fmt(Y(kd[i]),1),3.6,kd[i]<0?red:blue,.95)});h+='</g>';
  legend=legendItem(T`等价核 $k(x_0,x')=\beta\,\phi(x_0)^{\mathsf T}S_N\phi(x')$`,purple)+legendItem(T`每个数据点的权重 $k(x_0,x_n)$`,blue,'point')+legendItem('权重为负的点',red,'point')+legendItem(T`预测位置 $x_0$`,ink,'dashed');
  const sk=kd.reduce((s,v)=>s+v,0),y=kd.reduce((s,v,i)=>s+v*D[i].t,0);
  r=readout(T`权重之和 $\sum_n k(x_0,x_n)$`,n?fmt(sk,3):T`\text{—}`)+readout(T`$\sum_n k(x_0,x_n)\,t_n$ / 预测均值 $m_N^{\mathsf T}\phi(x_0)$`,T`${fmt(y,3)}\ /\ {${fmt(blrPredict(P,x0).mean,3)}}`)+readout('最负的权重',n?fmt(Math.min(0,...kd),3):T`\text{—}`);
  return{f,h,legend,r};
 }
 if(step===3){
  const M=Math.round(p.M),O=blrOrderRows(seed),rows=O.rows,best=rows.reduce((a,b)=>b.lnEv>a.lnEv?b:a),lo=Math.floor(Math.min(...rows.map(q=>Math.min(q.fit,q.pen,q.lnEv)))/5)*5-2,hi=Math.max(...rows.map(q=>Math.max(q.fit,q.pen,q.lnEv)))+4;
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const A=panelFrame(0,0,pw,H,-.4,9.4,lo,hi,'多项式阶数 M','对数证据及两部分','blr-clip-a'),B=panelFrame(pw+gap,0,pw,H,-.05,1.05,-1.6,1.6,'x','M = '+M+' 的后验均值','blr-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">'+polyline([[A.X(M),A.Y(lo)],[A.X(M),A.Y(hi)]],muted,1.2,'4 4');
  for(const [key,col,w,dash] of[['fit',teal,1.8,'6 4'],['pen',orange,1.8,'6 4'],['lnEv',blue,2.6,'']]){h+=polyline(rows.map(q=>[A.X(q.M),A.Y(q[key])]),col,w,dash);rows.forEach(q=>{h+=dot(fmt(A.X(q.M),1),fmt(A.Y(q[key]),1),q.M===M?4.6:2.8,col)})}
  h+='<circle cx="'+fmt(A.X(best.M),1)+'" cy="'+fmt(A.Y(best.lnEv),1)+'" r="8" fill="none" stroke="'+ink+'" stroke-width="1.6"/></g>';
  const P=rows[M].P,xs=Array.from({length:161},(_,i)=>-.05+1.1*i/160);
  h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(sinPts(B.X,B.Y,-.05,1.05),ink,1.6,'7 4')+polyline(xs.map(x=>[B.X(x),B.Y(blrPredict(P,x).mean)]),purple,2.4);
  O.D.forEach(d=>{h+=dot(fmt(B.X(d.x),1),fmt(B.Y(d.t),1),4,blue,.95)});h+='</g>';
  legend=legendItem(T`对数证据 $\ln p(\mathbf t\mid\alpha,\beta)$（圈出最大值）`,blue)+legendItem('拟合得分（越拟合越高）',teal,'dashed')+legendItem('奥卡姆惩罚（参数越多越低）',orange,'dashed')+legendItem(T`$M$ 阶多项式的后验均值`,purple)+legendItem(T`真实曲线 $\sin(2\pi x)$`,ink,'dashed');
  r=readout(T`$M=${M}$ 的对数证据 = 拟合得分 + 惩罚`,T`${fmt(rows[M].lnEv,2)}=${fmt(rows[M].fit,2)}+({${fmt(rows[M].pen,2)}})`)+readout('这组数据证据最大的阶数',T`M=${best.M}`)+readout(T`$M=${M}$ 比最佳阶数差（对数）`,fmt(best.lnEv-rows[M].lnEv,2));
  return{f,h,legend,r};
 }
 // Step 4: let the data choose alpha (beta fixed at the true noise precision 25).
 const C=blrCached('acurve'+seed,()=>blrAlphaCurve(seed,25,BLR_B)),la=p.lna,a=Math.exp(la),R=blrEvidence(C.D,'gauss',a,BLR_B,C.eig),lh=Math.log(C.alpha),bestT=C.rows.reduce((u,v)=>v.rms<u.rms?v:u),bestE=C.rows.reduce((u,v)=>v.lnEv>u.lnEv?v:u);
 f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
 const A=panelFrame(0,0,pw,H,-6,6,0,11,'ln α','γ 与 αmᵀm 的交点','blr-clip-a'),B=panelFrame(pw+gap,0,pw,H,-.05,1.05,-1.6,1.6,'x','当前 α 的后验均值','blr-clip-b');
 h+=A.h+'<g clip-path="'+A.clip+'">'+polyline([[A.X(lh),A.Y(0)],[A.X(lh),A.Y(11)]],teal,1.8,'6 4')+polyline([[A.X(la),A.Y(0)],[A.X(la),A.Y(11)]],muted,1.2,'4 4');
 h+=polyline(C.rows.map(q=>[A.X(q.la),A.Y(q.gamma)]),purple,2.4)+polyline(C.rows.map(q=>[A.X(q.la),A.Y(q.aw)]),orange,2.4);
 h+=dot(fmt(A.X(la),1),fmt(A.Y(R.gamma),1),4.5,purple)+dot(fmt(A.X(la),1),fmt(A.Y(a*R.mm),1),4.5,orange)+'</g>';
 const xs=Array.from({length:161},(_,i)=>-.05+1.1*i/160);
 h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(sinPts(B.X,B.Y,-.05,1.05),ink,1.6,'7 4')+polyline(xs.map(x=>[B.X(x),B.Y(blrPredict(R.P,x).mean)]),purple,2.4);
 C.D.forEach(d=>{h+=dot(fmt(B.X(d.x),1),fmt(B.Y(d.t),1),4,blue,.95)});h+='</g>';
 legend=legendItem(T`有效参数个数 $\gamma=\sum_i\frac{\lambda_i}{\alpha+\lambda_i}$`,purple)+legendItem(T`$2\alpha E_W=\alpha\,m_N^{\mathsf T}m_N$`,orange)+legendItem(T`迭代得到的 $\hat\alpha$`,teal,'dashed')+legendItem(T`当前 $\alpha$`,muted,'dashed')+legendItem('后验均值',purple)+legendItem(T`真实曲线 $\sin(2\pi x)$`,ink,'dashed');
 r=readout(T`当前 $\ln\alpha=${fmt(la,1)}$：$\gamma$ / 测试误差`,T`${fmt(R.gamma,2)}\ /\ {${fmt(blrRms(R.P,C.T),3)}}`)+readout(T`迭代 $\alpha\leftarrow\gamma/m_N^{\mathsf T}m_N$ 得到 $\ln\hat\alpha$ / $\hat\gamma$（共 ${C.path.length-1} 次）`,T`${fmt(lh,2)}\ /\ {${fmt(blrEvidence(C.D,'gauss',C.alpha,BLR_B,C.eig).gamma,2)}}`)+readout(T`测试误差最小处的 $\ln\alpha$ / 证据最大处`,T`${fmt(bestT.la,1)}\ /\ {${fmt(bestE.la,1)}}`);
 return{f,h,legend,r};
}
defaults.blr={n:2,x0:.5,M:3,lna:0};
topics.blr={name:'贝叶斯线性回归与证据近似',source:'PDF 第 160–193 页',steps:['逐点更新参数的后验','预测分布：哪里有把握','等价核：预测是标签的加权和','模型证据：自动选阶数','证据近似：让数据自己选 α'],};
state.params.blr=structuredClone(defaults.blr);
controlSpecs.blr=[['n','数据点数 $N$',0,25,1,0,''],['x0','预测位置 $x_0$',0,1,.05,2,''],['M','多项式阶数 $M$',0,9,1,0,''],['lna','先验精度 $\\ln\\alpha$',-6,6,.1,1,'']];
presetBank.blr=[['讲义的两个点（N = 2）',{n:2}],['N = 25',{n:25}],['M = 9（最复杂）',{M:9}]];
lessons.blr=[
 {title:'逐点更新参数的后验',p:[T`回归模块用最小二乘或正则化求出一组确定的 $\mathbf w$。贝叶斯做法把 $\mathbf w$ 当作随机变量：先给一个先验 $p(\mathbf w)=\mathcal N(\mathbf 0,\alpha^{-1}I)$，每来一个数据点就用似然把它更新成后验。笔记 3-020（第 160 页）给出结果：后验仍是高斯，$S_N^{-1}=\alpha I+\beta\Phi^{\mathsf T}\Phi$，$m_N=\beta S_N\Phi^{\mathsf T}\mathbf t$。`,T`图 3.7 的例子（笔记 3-021，第 161–164 页）：真实直线 $t=-0.3+0.5x$，噪声标准差 $0.2$（$\beta=25$），先验 $\alpha=2$。左图是参数平面，紫色椭圆是后验；每个新点只告诉我们 $w_0+w_1x_n\approx t_n$，也就是橙色虚线附近，后验就往这条线上收缩。右图是从后验抽出的直线：点越多，这些直线越挤在一起，越靠近真实直线。`],example:{title:'例子：讲义中的前两个点',p:[T`第 1 个点 $(0.9,\ 0.1)$：$S_1^{-1}=\begin{pmatrix}27&22.5\\22.5&22.25\end{pmatrix}$，$m_1=(0.053,\ 0.048)$。$w_0$ 与 $w_1$ 的相关系数是 $-0.92$：只有一个点时，截距大一点、斜率就得小一点，椭圆斜着拉长。`,T`再加 $(-0.7,\ -0.8)$：$S_2^{-1}=\begin{pmatrix}52&5\\5&34.5\end{pmatrix}$，$m_2=(-0.387,\ 0.527)$，两个参数的标准差缩到 $0.140$ 和 $0.171$。这些数与讲义一致（冒烟测试核对）。`]},eq:[T`p(\mathbf w\mid\mathbf t)=\mathcal N(\mathbf w\mid m_N,S_N)`,T`S_N^{-1}=\alpha I+\beta\,\Phi^{\mathsf T}\Phi`,T`m_N=\beta\,S_N\Phi^{\mathsf T}\mathbf t`],terms:[T`笔记 3-020、3-021（第 160–164 页），书中式 (3.53)、(3.54) 与图 3.7。前两个点取自讲义，之后的点是本页按同一直线和噪声随机生成的。`],try:T`把 $N$ 从 $0$ 一个个加到 $10$，看椭圆怎样变小、变圆，抽出的直线怎样收拢。`,deeper:T`后验也可以一次一次地算：把上一步的后验当作下一步的先验，结果与一次用全部数据完全相同。笔记 3-021 把图 3.7 称为“序列化学习”。`},
 {title:'预测分布：哪里有把握',p:[T`有了后验，预测新点时不再只用一组 $\mathbf w$，而是把所有可能的 $\mathbf w$ 按后验加权平均。笔记 3-023（第 164 页）的结果：预测分布是高斯，均值 $m_N^{\mathsf T}\phi(x)$，方差 $\sigma_N^2(x)=\frac1\beta+\phi(x)^{\mathsf T}S_N\phi(x)$。第一项是数据本身的噪声，第二项是“$\mathbf w$ 还没学准”带来的不确定。`,T`图中紫色带是均值 $\pm\sigma_N(x)$。笔记 3-024（第 164–166 页）证明 $\sigma_{N+1}^2(x)\le\sigma_N^2(x)$：点越多带子越窄，最窄只能到噪声的宽度（灰色虚线）。笔记 3-025（第 167 页）还指出一个反直觉的现象：远离高斯基中心的地方 $\phi(x)\to0$，方差反而只剩噪声，带子在两端变窄。这不是真有把握，而是模型在那里“什么都不会说”；第 6 章的高斯过程能解决这个问题。`],example:{title:'例子：x = 0.5 与 x = 1.25',p:[T`$x=0.5$ 处的预测标准差：$N=0$ 时 $0.867$，$N=4$ 时 $0.348$，$N=25$ 时 $0.229$，逐渐逼近噪声 $1/\sqrt{25}=0.2$。`,T`$x=1.25$ 离最近的基中心 $1$ 有 $0.25$，无论 $N$ 是多少，标准差都约为 $0.202$，几乎就是噪声下限。`]},eq:[T`p(t\mid x,\mathbf t)=\mathcal N\big(t\mid m_N^{\mathsf T}\phi(x),\ \sigma_N^2(x)\big)`,T`\sigma_N^2(x)=\frac1\beta+\phi(x)^{\mathsf T}S_N\,\phi(x)`,T`\sigma_{N+1}^2(x)\le\sigma_N^2(x)`],terms:[T`笔记 3-023–3-025（第 164–167 页），书中式 (3.58)、(3.59) 与图 3.8。9 个高斯基的中心 $0,\frac18,\dots,1$、宽度 $s=0.1$、$\alpha=2$、$\beta=25$ 都是本页设定。笔记中的模型带截距 $w_0$；本步去掉截距（本页设定），这样远处 $\phi(x)$ 全部趋于 $0$，正好对应笔记 3-025 的说法。若保留截距，远处的方差会停在 $\frac1\beta$ 加上 $w_0$ 的后验方差。`],try:T`把 $N$ 从 $0$ 加到 $25$，看中间的带子变窄；再看 $x<0$ 和 $x>1$ 两端的带子一直很窄。`,deeper:T`$N\to\infty$ 时第二项趋于 $0$，预测的方差只剩噪声 $1/\beta$（笔记 3-024）：参数学准了，剩下的随机性来自数据本身，再多数据也去不掉。`},
 {title:'等价核：预测是标签的加权和',p:[T`把 $m_N=\beta S_N\Phi^{\mathsf T}\mathbf t$ 代入预测均值，可以写成 $y(x)=\sum_n k(x,x_n)\,t_n$，其中 $k(x,x')=\beta\,\phi(x)^{\mathsf T}S_N\phi(x')$ 叫等价核（书中式 (3.61)–(3.62)）。也就是说，预测值就是训练标签的加权和，权重只取决于输入的位置。`,T`图中紫线是固定预测位置 $x_0$ 后的 $k(x_0,x')$，竖线是每个训练点得到的权重。离 $x_0$ 近的点权重大，远处的点权重很小，有些甚至是负的（红色）。笔记 3-030（第 171–174 页）说明权重之和等于 $1$；但因为权重可以为负，预测值不一定落在标签的取值范围内，不是“凸组合”。`],example:{title:'例子：N = 25，x₀ = 0.5',p:[T`$25$ 个权重之和为 $0.998$，最负的权重是 $-0.065$；按 $\sum_n k(x_0,x_n)\,t_n$ 算出的 $-0.246$ 与预测均值完全相同。`,T`$N=4$ 时权重之和是 $0.978$。和不严格等于 $1$，因为笔记的证明假设 $\alpha\to0$（无信息先验），本页 $\alpha=2$。`]},eq:[T`y(x,m_N)=\sum_{n=1}^N k(x,x_n)\,t_n`,T`k(x,x')=\beta\,\phi(x)^{\mathsf T}S_N\,\phi(x')`,T`\sum_{n=1}^N k(x,x_n)=1\quad(\alpha\to0)`],terms:[T`笔记 3-026–3-030（第 168–174 页），书中式 (3.61)–(3.65)。求和为 $1$ 的证明用到常数基 $\phi_0=1$（第 171–173 页），所以本步的模型带截距 $w_0$ 和 9 个高斯基（本页设定）。`],try:T`拖动 $x_0$，看权重的峰跟着移动；把 $N$ 调到 $4$，看权重之和离 $1$ 更远。`,deeper:T`笔记 3-027（第 169 页）：两个预测值的协方差 $\mathrm{cov}[y(x),y(x')]=\beta^{-1}k(x,x')$。核越大，两处的预测越“同进同退”。直接从核出发建模，就是第 6 章的核方法和高斯过程。`},
 {title:'模型证据：自动选阶数',p:[T`选多项式阶数，以前要留出测试集（第 1 章）。贝叶斯做法把 $\mathbf w$ 积掉，直接算数据出现的概率 $p(\mathbf t\mid\alpha,\beta)$，叫模型证据（笔记 3-031–3-035，第 174–178 页）。它天然惩罚复杂模型：简单模型能解释的数据集少，复杂模型要把概率分给太多可能的数据集，每一个都分得少（图 3.13）。`,T`左图把对数证据拆成两部分（本页的拆法）：拟合得分 $\ln\mathcal N(\mathbf t\mid\Phi m_N,\beta^{-1}I)$ 随 $M$ 上升，到 $M=3$ 后几乎不再提高；奥卡姆惩罚随 $M$ 一直下降。两者相加，最大值落在中间。笔记 3-043（第 186–187 页）用 $\alpha=5\times10^{-3}$ 的图 3.14 说明：证据在 $M=3$ 最大，之后明显下降。`],example:{title:'例子：本页的 10 个点',p:[T`对数证据：$M=0$ 为 $-21.88$，$M=1$ 为 $-18.82$，$M=3$ 为 $-17.35$（最大），$M=9$ 为 $-20.38$。拟合得分从 $-16.87$ 升到 $M=3$ 的 $-3.32$ 后基本不变，惩罚从 $-5.00$ 一路降到 $-17.26$。`,T`换数据再试（本页实验，$500$ 组数据）：证据最大的阶数是 $M=4$ 的有 $356$ 次，$M=3$ 有 $80$ 次，$M=5$ 有 $34$ 次，$M\le2$ 只有 $6$ 次，$M=9$ 有 $24$ 次。最佳阶数会随数据变，所以笔记 3-038（第 179 页）说：预留一部分数据做测试，永远是明智的。`]},eq:[T`\ln p(\mathbf t\mid\alpha,\beta)=\frac M2\ln\alpha+\frac N2\ln\beta`,T`\qquad-E(m_N)-\frac12\ln|A|-\frac N2\ln(2\pi)`,T`E(m_N)=\frac\beta2\|\mathbf t-\Phi m_N\|^2+\frac\alpha2m_N^{\mathsf T}m_N`],terms:[T`笔记 3-031–3-043（第 174–187 页），书中式 (3.86) 与图 3.13、3.14。$A=\alpha I+\beta\Phi^{\mathsf T}\Phi$，$M$ 是参数个数（阶数加 $1$）。$10$ 个等距点、噪声标准差 $0.3$、$\alpha=5\times10^{-3}$、$\beta=11.1$ 按第 1 章和图 3.14 的设定；具体数据是本页随机生成的。`],try:T`拖动 $M$，对照左图的三条线和右图的拟合曲线；点“M = 9”预设看最复杂的模型。`,deeper:T`证据不需要测试集，所有数据都能用来训练；冒烟测试用“直接按 $\mathbf t\sim\mathcal N(\mathbf 0,\beta^{-1}I+\alpha^{-1}\Phi\Phi^{\mathsf T})$ 计算”核对了上面的公式。`},
 {title:'证据近似：让数据自己选 α',p:[T`正则化强度 $\alpha$ 也能用证据来选（笔记 3-040–3-044）：令 $\partial\ln p(\mathbf t\mid\alpha,\beta)/\partial\alpha=0$，得到 $\alpha=\gamma/m_N^{\mathsf T}m_N$，其中 $\gamma=\sum_i\lambda_i/(\alpha+\lambda_i)$，$\lambda_i$ 是 $\beta\Phi^{\mathsf T}\Phi$ 的特征值。右边也含 $\alpha$，所以要迭代：算 $m_N$ 和 $\gamma$，更新 $\alpha$，再算，直到不变。特征值只需算一次。`,T`笔记 3-046（第 189–190 页）解释 $\gamma$：每个方向上 $\lambda_i/(\alpha+\lambda_i)$ 在 $0$ 到 $1$ 之间，数据信息多的方向接近 $1$，由数据决定；先验占上风的方向接近 $0$。所以 $\gamma$ 是“被数据确定的参数个数”。左图对应图 3.16：紫线 $\gamma$ 与橙线 $2\alpha E_W$ 的交点就是 $\hat\alpha$。右图看当前 $\alpha$ 的拟合：$\alpha$ 太大曲线被压平，太小则追着噪声走。`],example:{title:'例子：25 个点，9 个高斯基',p:[T`从 $\alpha=1$ 出发迭代 $17$ 次收敛到 $\ln\hat\alpha=1.06$，此时 $\hat\gamma=6.97$：$9$ 个参数中约 $7$ 个由数据决定。它就是证据最大的位置（网格上为 $1.1$）。`,T`用 $1000$ 个新点算测试误差（本页实验）：$\hat\alpha$ 处为 $0.247$，最小值 $0.232$ 出现在 $\ln\alpha=2.9$；$\ln\alpha=-6$ 时 $0.290$，$\ln\alpha=6$ 时 $0.475$。证据的最优点与测试误差的最优点不完全重合但接近，与笔记对图 3.16 的描述一致。`]},eq:[T`\gamma=\sum_i\frac{\lambda_i}{\alpha+\lambda_i},\qquad\alpha=\frac{\gamma}{m_N^{\mathsf T}m_N}`,T`\frac1\beta=\frac1{N-\gamma}\sum_{n=1}^N\big(t_n-m_N^{\mathsf T}\phi(x_n)\big)^2`],terms:[T`笔记 3-040–3-048（第 180–191 页），书中式 (3.91)–(3.95) 与图 3.16。本步固定 $\beta=25$（真实噪声），只迭代 $\alpha$；数据、基函数（无截距）和测试集是本页设定。`],try:T`拖动 $\ln\alpha$，看两个圆点何时重合，右图曲线何时最像真实曲线。`,deeper:T`$\beta$ 的更新式分母是 $N-\gamma$ 而不是 $N$：有 $\gamma$ 个参数已被数据定下，相当于用掉了 $\gamma$ 个自由度（笔记 3-047）。数据远多于参数时，$\gamma\approx M$，公式简化为 $\alpha=M/2E_W$、$\beta=N/2E_D$（笔记 3-049，第 192 页）。`}
];
quizBank.blr=[
 question(T`只有一个数据点 $(0.9,\ 0.1)$ 时，为什么后验椭圆是斜的？`,[[T`因为先验是斜的`,T`先验 $\mathcal N(\mathbf 0,0.5I)$ 是圆的。`],[T`一个点只约束 $w_0+0.9w_1\approx0.1$，截距和斜率可以此消彼长`,T`相关系数是 $-0.92$。`],[T`因为噪声太大`,T`噪声只影响椭圆的宽窄。`],[T`因为计算误差`,T`讲义的 $S_1$ 也是斜的。`]],1,T`看左图橙色虚线的方向。`,T`第 1 步把 $N$ 设为 $1$。`,{}),
 question(T`本页的高斯基模型中，$x=1.25$（远离所有基中心）处的预测带为什么很窄？`,[[T`那里的数据最多`,T`那里没有数据。`],[T`模型在那里最有把握`,T`这正是笔记 3-025 说的反直觉现象。`],[T`那里 $\phi(x)\to0$，方差只剩噪声 $1/\beta$`,T`第二项 $\phi^{\mathsf T}S_N\phi$ 消失了。`],[T`因为 $\alpha$ 太大`,T`与 $\alpha$ 无关，任何 $N$ 都如此。`]],2,T`看方差公式的第二项。`,T`第 2 步看 $\sigma_N(1.25)$ 读数。`,{n:4}),
 question(T`等价核的权重 $k(x_0,x_n)$ 有负值，说明什么？`,[[T`计算出错`,T`笔记 3-030 明确说核可正可负。`],[T`那个点是噪声`,T`权重只取决于位置，与标签无关。`],[T`权重之和不为 1`,T`和仍约为 $1$。`],[T`预测值不一定是标签的凸组合`,T`可以超出标签的取值范围。`]],3,T`凸组合要求所有权重非负。`,T`第 3 步看红色竖线。`,{n:25}),
 question(T`模型证据为什么会惩罚过于复杂的模型？`,[[T`复杂模型要把概率分给很多可能的数据集，分到这组数据上的就少`,T`图 3.13 的解释；左图橙线一路下降。`],[T`因为复杂模型拟合得更差`,T`拟合得分在 $M\ge3$ 后几乎不变。`],[T`因为证据用了测试集`,T`证据只用训练数据。`],[T`因为复杂模型计算更慢`,T`与计算量无关。`]],0,T`对比左图的两条虚线。`,T`第 4 步拖动 $M$。`,{}),
 question(T`$\gamma=\sum_i\lambda_i/(\alpha+\lambda_i)$ 的含义是？`,[[T`数据点的个数`,T`$\gamma$ 不超过参数个数。`],[T`被数据确定的有效参数个数`,T`本页 $9$ 个参数中约 $7$ 个。`],[T`噪声方差`,T`那是 $1/\beta$。`],[T`多项式阶数`,T`本步用的是高斯基。`]],1,T`每一项都在 $0$ 和 $1$ 之间。`,T`第 5 步看 $\hat\gamma$ 读数。`,{})
];
derivations.blr=[['后验的均值与协方差',T`\ln p(\mathbf w\mid\mathbf t)=-\frac\beta2\sum_n\big(t_n-\mathbf w^{\mathsf T}\phi(x_n)\big)^2-\frac\alpha2\mathbf w^{\mathsf T}\mathbf w+\text{常数}`,T`笔记 3-020：$\mathbf w$ 的二次项系数给出 $S_N^{-1}=\alpha I+\beta\Phi^{\mathsf T}\Phi$，一次项给出 $m_N=\beta S_N\Phi^{\mathsf T}\mathbf t$。冒烟测试核对讲义第 161–164 页的数值。`],['预测分布',T`p(t\mid x,\mathbf t)=\int\mathcal N\big(t\mid\mathbf w^{\mathsf T}\phi(x),\beta^{-1}\big)\,\allowbreak\mathcal N(\mathbf w\mid m_N,S_N)\,\mathrm d\mathbf w=\mathcal N\big(t\mid m_N^{\mathsf T}\phi(x),\allowbreak\ \beta^{-1}+\phi(x)^{\mathsf T}S_N\phi(x)\big)`,T`笔记 3-023：线性高斯模型的边缘分布（书中式 (2.115)）。`],['方差随数据单调下降',T`S_{N+1}=S_N-\frac{S_N\phi_{N+1}\phi_{N+1}^{\mathsf T}S_N}{1+\phi_{N+1}^{\mathsf T}S_N\phi_{N+1}}\ \Rightarrow\ \sigma_{N+1}^2(x)\le\sigma_N^2(x)`,T`笔记 3-024（第 164–166 页）：减去的一项是非负的平方除以大于 $1$ 的数。`],['对数证据',T`p(\mathbf t\mid\alpha,\beta)=\Big(\frac\beta{2\pi}\Big)^{N/2}\allowbreak\Big(\frac\alpha{2\pi}\Big)^{M/2}\allowbreak\int e^{-E(\mathbf w)}\,\mathrm d\mathbf w,\qquad\allowbreak\int e^{-E(\mathbf w)}\,\mathrm d\mathbf w=e^{-E(m_N)}\allowbreak(2\pi)^{M/2}|A|^{-1/2}`,T`笔记 3-043（第 182–186 页）：$E(\mathbf w)$ 对 $\mathbf w$ 配方，峰值在 $m_N$，海森矩阵为 $A$。取对数即得书中式 (3.86)。`],['α 的不动点',T`\frac{\partial}{\partial\alpha}\ln p=\frac M{2\alpha}-\frac12m_N^{\mathsf T}m_N-\frac12\sum_i\frac1{\lambda_i+\alpha}=0\ \Rightarrow\ \alpha\,m_N^{\mathsf T}m_N=M-\sum_i\frac\alpha{\lambda_i+\alpha}=\gamma`,T`笔记 3-044、3-045（第 187–189 页）。$m_N$ 也依赖 $\alpha$，但它是 $E$ 的极小点，求导时这部分贡献为 $0$。`]];
assemblyConnections.blr=[
 {title:'少量标定数据下给出误差带',body:[T`机器人手眼标定、力传感器标定常常只有十几组数据。贝叶斯线性回归除了给出拟合直线，还给出每个位置的预测标准差，可以据此判断哪些工位的标定最不可靠，对应第 1、2 步。`,T`前提是模型是线性的、噪声是高斯的，实际标定需要检查残差。这是教学推演，未核对。`],more:[['在线更新',T`每多测一组数据就把后验更新一次（第 1 步），不必重新从头计算。`],['下一步测哪里',T`预测方差最大的位置最值得补测；但第 2 步提醒：高斯基模型在没有基函数的地方会低估不确定性。`]]},
 {title:'外推时不要轻信窄误差带',body:[T`第 2 步中，$x$ 超出基函数覆盖的范围后，误差带反而变窄。若用这样的模型预测超出示教范围的位置，读数会显得很有把握，其实模型什么都不知道。`,T`工程上应限制在训练数据覆盖的范围内使用，或改用高斯过程。这是工程提醒，未核对。`],more:[['在本页试试',T`第 2 步看 $x>1$ 的部分，标准差约为 $0.202$。`],['高斯过程',T`核方法与高斯过程模块中，远离数据时误差带会变宽到先验水平。`]]},
 {title:'用证据选模型阶数',body:[T`拟合装配力—位移曲线时，多项式取几阶常凭经验。第 4 步的模型证据给出一个不需要测试集的打分，数据很少时尤其有用。`,T`第 4 步也显示：最佳阶数随数据变化，仍应留一部分数据检验。这是教学推演，未核对。`],more:[['奥卡姆剃刀',T`拟合得分相近时，证据偏向参数更少的模型。`],['计算量',T`每个候选模型只需一次矩阵分解。`]]},
 {title:'自动调正则化强度',body:[T`第 5 步的迭代 $\alpha\leftarrow\gamma/m_N^{\mathsf T}m_N$ 不需要交叉验证，几次迭代就能定下正则化强度，适合数据少、不便划分验证集的场合。`,T`它假设先验和噪声都是高斯的；证据最优与测试误差最优只是接近。这是教学推演，未核对。`],more:[['同时估计噪声',T`若不知道传感器噪声，可以同时迭代 $\beta$（书中式 (3.95)）。`],['有效参数个数',T`$\gamma$ 可以用来判断模型有多少参数真正被数据确定。`]]},
 {title:'与前面模块的联系',body:[T`第 1 步把贝叶斯更新从一维均值推广到参数向量；把 $\alpha/\beta$ 看成正则化系数，后验均值就是曲线拟合模块中的正则化解；第 3 步的等价核引出核方法与高斯过程模块。`,T`这些是结构上的联系，不是等价关系。`],more:[['与正则化',T`$m_N$ 等于正则化系数 $\lambda=\alpha/\beta$ 时的正则化最小二乘解（书中式 (3.55)）。`],['与卡尔曼滤波',T`逐点更新的公式与卡尔曼滤波在状态不变时的更新一致。`]]}
];
// ---- Information theory: entropy, differential entropy, KL divergence, mutual information (PRML notes 1-055 to 1-070, PDF pages 38-50).
// The 8-state example of section 1.6: probabilities 1/2, 1/4, 1/8, 1/16 and four times 1/64 (entropy 2 bits).
const INFO_Q=[1/2,1/4,1/8,1/16,1/64,1/64,1/64,1/64];
// "Flattening": p_i proportional to q_i^(1/tau); tau = 1 gives q, large tau tends to the uniform distribution (page setting).
function infoFlat(q,tau){const w=q.map(v=>Math.pow(v,1/tau)),s=w.reduce((a,b)=>a+b,0);return w.map(v=>v/s)}
// Entropy in nats (0 ln 0 = 0, note 1-056); divide by ln 2 for bits.
const infoH=p=>-p.reduce((s,v)=>s+(v>0?v*Math.log(v):0),0);
// Huffman code (note 1-057): returns the code word of each symbol. Ties are broken by the lower index, so the result is deterministic.
function infoHuffman(p){let nodes=p.map((v,i)=>({w:v,ids:[i],k:i}));const code=p.map(()=>'');let next=p.length;
 while(nodes.length>1){nodes.sort((a,b)=>a.w-b.w||a.k-b.k);const a=nodes.shift(),b=nodes.shift();a.ids.forEach(i=>code[i]='0'+code[i]);b.ids.forEach(i=>code[i]='1'+code[i]);nodes.push({w:a.w+b.w,ids:[...a.ids,...b.ids],k:next++})}
 if(p.length===1)code[0]='0';return code}
// Thirty bins (figure 1.30): a peaked base distribution (discretised Gaussian, centre 14.5, sd 2 bins; page setting), flattened by tau.
const INFO_B30=(()=>{const w=Array.from({length:30},(_,i)=>Math.exp(-((i-14.5)**2)/8)),s=w.reduce((a,b)=>a+b,0);return w.map(v=>v/s)})();
// Multiplicity (note 1-060): (1/N) ln W with W = N! / prod n_i!, n_i = N p_i rounded by largest remainders so that sum n_i = N.
const infoLnFact=n=>{let s=0;for(let k=2;k<=n;k++)s+=Math.log(k);return s};
function infoCounts(p,N){const raw=p.map(v=>v*N),n=raw.map(Math.floor);let left=N-n.reduce((a,b)=>a+b,0);raw.map((v,i)=>[v-n[i],i]).sort((a,b)=>b[0]-a[0]||a[1]-b[1]).slice(0,left).forEach(([,i])=>n[i]++);return n}
function infoMult(p,N){const n=infoCounts(p,N);return(infoLnFact(N)-n.reduce((s,v)=>s+infoLnFact(v),0))/N}
// Differential entropy of N(0, sigma^2) (1.110) and of a uniform and a Laplace density with the same variance (page comparison).
const infoGaussH=s=>.5*(1+Math.log(2*PI*s*s)),infoUnifH=s=>Math.log(Math.sqrt(12)*s),infoLapH=s=>1+Math.log(2*s/Math.SQRT2);
// Binned entropy H_Delta = -sum P_i ln P_i of N(0, sigma^2) with bins of width Delta centred on 0 (1.102). P_i = p(x_i) Delta is the exact
// bin probability, so x_i is the mean-value point of note 1-063.
function infoBinned(s,dl){const K=Math.ceil(10*s/dl+1);let H=0,tot=0;for(let i=-K;i<=K;i++){const pr=normCdf((i+.5)*dl/s)-normCdf((i-.5)*dl/s);tot+=pr;if(pr>0)H-=pr*Math.log(pr)}return{H,tot}}
// KL divergences between the bimodal p = (N(-2, 0.6^2) + N(2, 0.6^2)) / 2 and q = N(mu, s^2), by the midpoint rule on [-12, 12].
const INFO_M=2,INFO_S=.6,infoNpdf=(x,m,s)=>Math.exp(-(x-m)*(x-m)/(2*s*s))/(Math.sqrt(2*PI)*s),infoP=x=>.5*infoNpdf(x,-INFO_M,INFO_S)+.5*infoNpdf(x,INFO_M,INFO_S);
function infoKL(mu,s){const n=4800,a=-12,h=24/n;let pq=0,qp=0;for(let i=0;i<n;i++){const x=a+(i+.5)*h,p=infoP(x),q=infoNpdf(x,mu,s);if(p>1e-300&&q>1e-300){pq+=p*Math.log(p/q)*h;qp+=q*Math.log(q/p)*h}else if(p>1e-300)pq+=p*(Math.log(p)+745)*h;else if(q>1e-300)qp+=q*(Math.log(q)+745)*h}return{pq,qp}}
// Best q for each direction. KL(p||q) is minimised by matching the mean and variance of p (mu = 0, s^2 = 2^2 + 0.6^2);
// KL(q||p) by golden-section searches on mu in [0, 3] and s in [0.2, 3] in turn (the mirror image -mu is equally good).
function infoGolden(f,a,b){const g=(Math.sqrt(5)-1)/2;let c=b-g*(b-a),d=a+g*(b-a),fc=f(c),fd=f(d);for(let k=0;k<40;k++){if(fc<fd){b=d;d=c;fd=fc;c=b-g*(b-a);fc=f(c)}else{a=c;c=d;fc=fd;d=a+g*(b-a);fd=f(d)}}return(a+b)/2}
function infoBestQ(){let mu=1.5,s=1;for(let k=0;k<6;k++){mu=infoGolden(m=>infoKL(m,s).qp,0,3);s=infoGolden(v=>infoKL(mu,v).qp,.2,3)}
 const ms=Math.sqrt(INFO_M*INFO_M+INFO_S*INFO_S);return{pq:{mu:0,s:ms,v:infoKL(0,ms).pq},qp:{mu,s,v:infoKL(mu,s).qp}}}
// Binary channel: x = 1 with probability a; y equals x but is flipped with probability eps. Entropies in bits.
function infoChannel(a,eps){const J=[[(1-a)*(1-eps),(1-a)*eps],[a*eps,a*(1-eps)]],b=v=>v>0?-v*Math.log2(v):0,Hx=b(a)+b(1-a),py1=J[0][1]+J[1][1],Hy=b(py1)+b(1-py1),Hxy=J.flat().reduce((s,v)=>s+b(v),0);
 return{J,Hx,Hy,Hxy,HxGy:Hxy-Hy,HyGx:Hxy-Hx,I:Hx+Hy-Hxy}}
const infoCache=new Map();
function infoCached(key,fn){if(!infoCache.has(key))infoCache.set(key,fn());return infoCache.get(key)}
function infoPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),line=color('line'),panel=color('panel');
 const tau=Math.exp(p.lt),bar=(x,y,w,hh,col,op=.75)=>'<rect x="'+fmt(x,2)+'" y="'+fmt(y,2)+'" width="'+fmt(Math.max(0,w),2)+'" height="'+fmt(Math.max(0,hh),2)+'" fill="'+col+'" fill-opacity="'+op+'"/>';
 const txt=(x,y,s,anchor='middle',col=ink,size=12,weight=400)=>'<text x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;font-weight:'+weight+';fill:'+col+'">'+s+'</text>';
 let f,h,legend='',r;
 if(step===0){
  const q=infoFlat(INFO_Q,tau),code=infoHuffman(q),Hb=infoH(q)/Math.LN2,Lc=q.reduce((s,v,i)=>s+v*code[i].length,0);
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const A=panelFrame(0,0,pw,H,.4,8.6,0,1,'状态编号','每个状态的概率 p','info-clip-a',[1,2,3,4,5,6,7,8]),B=panelFrame(pw+gap,0,pw,H,.4,8.6,0,10,'状态编号','码长（位）','info-clip-b',[1,2,3,4,5,6,7,8]),bw=(A.X(1)-A.X(0))*.7;
  h+=A.h+'<g clip-path="'+A.clip+'">';q.forEach((v,i)=>{h+=bar(A.X(i+1)-bw/2,A.Y(v),bw,A.Y(0)-A.Y(v),blue)});h+='</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">';q.forEach((v,i)=>{const L=code[i].length;h+=bar(B.X(i+1)-bw/2,B.Y(L),bw,B.Y(0)-B.Y(L),teal,.6);const id=-Math.log2(v);h+=polyline([[B.X(i+1)-bw/2-2,B.Y(id)],[B.X(i+1)+bw/2+2,B.Y(id)]],orange,2.6)});h+='</g>';
  legend=legendItem(T`概率 $p_i$`,blue,'point')+legendItem('哈夫曼编码的码长',teal,'point')+legendItem(T`信息量 $-\log_2p_i$（理想码长）`,orange);
  r=readout(T`熵 $H=-\sum_ip_i\log_2p_i$（位）`,fmt(Hb,3))+readout('哈夫曼编码的平均码长（位）',fmt(Lc,3))+readout(T`编码：状态 $1\ldots8$`,T`\texttt{${code.join(',\\,')}}`);
  return{f,h,legend,r};
 }
 if(step===1){
  const q=infoFlat(INFO_B30,tau),Hn=infoH(q),top=Math.max(.12,...q)*1.12;
  f=frame(.5,30.5,0,top,T`\text{格子编号 }i`,T`p_i`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  const bw=(X(1)-X(0))*.8;q.forEach((v,i)=>{h+=bar(X(i+1)-bw/2,Y(v),bw,Y(0)-Y(v),blue)});
  h+=polyline([[X(.5),Y(1/30)],[X(30.5),Y(1/30)]],orange,2,'7 4')+'</g>';
  legend=legendItem(T`当前分布 $p_i$`,blue,'point')+legendItem(T`均匀分布 $1/30$`,orange,'dashed');
  r=readout(T`熵 $H$（奈特）/ 上限 $\ln30$`,T`${fmt(Hn,3)}\ /\ ${fmt(Math.log(30),3)}`)+readout(T`$1000$ 个物体按 $p_i$ 分格：$\frac1N\ln W$`,fmt(infoMult(q,1000),3))+readout(T`$10000$ 个物体：$\frac1N\ln W$`,fmt(infoMult(q,10000),3));
  return{f,h,legend,r};
 }
 if(step===2){
  const s=p.sig,dl=p.dl,half=Math.max(3,3.6*s),B=infoBinned(s,dl),hg=infoGaussH(s),top=.75/s,xs=Array.from({length:241},(_,i)=>-half+2*half*i/240);
  f=frame(-half,half,0,top,T`x`,T`\text{概率密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  const K=Math.ceil(half/dl+1);for(let i=-K;i<=K;i++){const a=(i-.5)*dl,b=(i+.5)*dl,pr=normCdf(b/s)-normCdf(a/s);h+=bar(X(a),Y(pr/dl),X(b)-X(a),Y(0)-Y(pr/dl),muted,.35)+polyline([[X(a),Y(0)],[X(a),Y(pr/dl)]],panel,1)}
  const bL=s/Math.SQRT2,uw=Math.sqrt(3)*s;
  h+=polyline(xs.map(x=>[X(x),Y(Math.exp(-Math.abs(x)/bL)/(2*bL))]),teal,1.8,'6 4')+polyline([[X(-half),Y(0)],[X(-uw),Y(0)],[X(-uw),Y(1/(2*uw))],[X(uw),Y(1/(2*uw))],[X(uw),Y(0)],[X(half),Y(0)]],orange,1.8,'6 4');
  h+=polyline(xs.map(x=>[X(x),Y(infoNpdf(x,0,s))]),purple,2.6)+'</g>';
  legend=legendItem(T`高斯 $\mathcal N(0,\sigma^2)$`,purple)+legendItem(T`宽 $\Delta$ 的小区间（高 $=$ 区间概率 $/\Delta$）`,muted,'point')+legendItem('方差相同的拉普拉斯分布',teal,'dashed')+legendItem('方差相同的均匀分布',orange,'dashed');
  r=readout(T`离散化的熵 $H_\Delta$ / $h-\ln\Delta$`,T`${fmt(B.H,3)}\ /\ {${fmt(hg-Math.log(dl),3)}}`)+readout(T`微分熵 $h=\frac12(1+\ln2\pi\sigma^2)$`,fmt(hg,3))+readout('同方差：拉普拉斯 / 均匀',T`{${fmt(infoLapH(s),3)}}\ /\ {${fmt(infoUnifH(s),3)}}`);
  return{f,h,legend,r};
 }
 if(step===3){
  const mu=p.mu,s=p.sig,K=infoKL(mu,s),Bq=infoCached('best',infoBestQ),xs=Array.from({length:401},(_,i)=>-6+12*i/400),top=Math.max(.72,infoNpdf(mu,mu,s)*1.08);
  f=frame(-6,6,0,top,T`x`,T`\text{概率密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  h+='<polygon points="'+[[X(-6),Y(0)],...xs.map(x=>[X(x),Y(infoP(x))]),[X(6),Y(0)]].map(q=>q.map(v=>fmt(v,2)).join(',')).join(' ')+'" fill="'+blue+'" fill-opacity=".18"/>'+polyline(xs.map(x=>[X(x),Y(infoP(x))]),blue,2.4);
  h+=polyline(xs.map(x=>[X(x),Y(infoNpdf(x,Bq.pq.mu,Bq.pq.s))]),purple,1.4,'6 4')+polyline(xs.map(x=>[X(x),Y(infoNpdf(x,Bq.qp.mu,Bq.qp.s))]),teal,1.4,'6 4');
  h+=polyline(xs.map(x=>[X(x),Y(infoNpdf(x,mu,s))]),orange,2.6)+'</g>';
  legend=legendItem(T`$p$：两个峰的混合`,blue)+legendItem(T`$q=\mathcal N(\mu,\sigma^2)$`,orange)+legendItem(T`使 $\mathrm{KL}(p\|q)$ 最小的 $q$`,purple,'dashed')+legendItem(T`使 $\mathrm{KL}(q\|p)$ 最小的 $q$`,teal,'dashed');
  r=readout(T`$\mathrm{KL}(p\|q)$ / $\mathrm{KL}(q\|p)$`,T`${fmt(K.pq,3)}\ /\ ${fmt(K.qp,3)}`)+readout(T`$\mathrm{KL}(p\|q)$ 最小：$\mu,\ \sigma$ / 最小值`,T`0,\ ${fmt(Bq.pq.s,2)}\ /\ ${fmt(Bq.pq.v,3)}`)+readout(T`$\mathrm{KL}(q\|p)$ 最小：$\mu,\ \sigma$ / 最小值`,T`\pm${fmt(Bq.qp.mu,2)},\ ${fmt(Bq.qp.s,2)}\ /\ ${fmt(Bq.qp.v,3)}`);
  return{f,h,legend,r};
 }
 // Step 4: binary channel, mosaic of the joint distribution and the entropy bars.
 const a=p.a,e=p.eps,C=infoChannel(a,e);
 f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=18,pw=(W-gap)/2;h='';
 {const L=10,R=pw-6,U=30,Bm=H-40,w=R-L,hh=Bm-U;h+=txt(L,18,'联合分布 p(x, y)','start',ink,12,600);
  [[0,1-a],[1,a]].forEach(([xv,px],ci)=>{const x0=L+(ci?(1-a)*w:0),cw=px*w;[[0,ci?e:1-e],[1,ci?1-e:e]].forEach(([yv,pyx],ri)=>{const y0=U+(ri?(ci?e:1-e)*hh:0),ch=pyx*hh,J=C.J[xv][yv];
    h+='<rect x="'+fmt(x0+1,1)+'" y="'+fmt(y0+1,1)+'" width="'+fmt(Math.max(0,cw-2),1)+'" height="'+fmt(Math.max(0,ch-2),1)+'" fill="'+(xv===yv?blue:orange)+'" fill-opacity="'+(xv===yv?.35:.45)+'" stroke="'+line+'"/>';
    if(cw>44&&ch>34)h+=txt(x0+cw/2,y0+ch/2-2,'y = '+yv,'middle',ink,11)+txt(x0+cw/2,y0+ch/2+13,fmt(J,3),'middle',ink,11)});
   if(cw>30)h+=txt(x0+cw/2,Bm+16,'x = '+xv,'middle',muted,12)})}
 {const L=pw+gap+8,R=W-10,U=30,max=2,X=v=>L+v/max*(R-L),rows=[['H[x, y]',0,C.Hxy,muted],['H[x]',0,C.Hx,blue],['H[y]',C.Hxy-C.Hy,C.Hxy,orange],['I[x, y]',C.Hxy-C.Hy,C.Hx,purple]],rh=Math.min(80,(H-U-40)/4);
  h+=txt(L,18,'熵（位）','start',ink,12,600);
  [0,.5,1,1.5,2].forEach(v=>{h+=polyline([[X(v),U],[X(v),U+4*rh]],color('soft'),1)+txt(X(v),U+4*rh+16,String(v),'middle',muted,11)});
  rows.forEach(([lab,a0,a1,col],i)=>{const y=U+i*rh;h+=txt(L,y+13,lab+' = '+fmt(Math.max(0,a1-a0),3),'start',ink,11)+bar(X(a0),y+18,X(a1)-X(a0),Math.min(32,rh-26),col,.55)})}
 legend=legendItem('x = y 的部分（没翻转）',blue,'point')+legendItem('翻转的部分',orange,'point')+legendItem(T`互信息 $I[x,y]=H[x]-H[x\mid y]$`,purple,'point');
 r=readout(T`$H[x]$ / $H[x\mid y]$（位）`,T`${fmt(C.Hx,3)}\ /\ ${fmt(C.HxGy,3)}`)+readout(T`互信息 $I[x,y]$`,fmt(C.I,3))+readout(T`验证 $H[x,y]=H[x]+H[y\mid x]$`,T`${fmt(C.Hxy,3)}=${fmt(C.Hx,3)}+${fmt(C.HyGx,3)}`);
 return{f,h,legend,r};
}
defaults.info={lt:0,sig:1,mu:0,dl:.5,a:.5,eps:.1};
topics.info={name:'信息论：熵与 KL 散度',source:'PDF 第 38–50 页',steps:['信息量、熵与最短编码','熵最大：均匀分布','连续变量：微分熵','KL 散度：两个分布差多少','条件熵与互信息'],};
state.params.info=structuredClone(defaults.info);
controlSpecs.info=[['lt','把分布拉平的程度 $\\ln\\tau$',-1.5,3,.1,1,''],['sig','高斯（或 $q$）的标准差 $\\sigma$',.1,3,.05,2,''],['mu','$q$ 的均值 $\\mu$',-4,4,.1,1,''],['dl','区间宽度 $\\Delta$',.05,1,.05,2,''],['a','$p(x=1)$',.05,.95,.05,2,''],['eps','翻转概率 $\\epsilon$',0,.5,.01,2,'']];
presetBank.info=[['书中的 8 状态例子',{lt:0}],['接近均匀',{lt:3}],['σ = 0.1（微分熵为负）',{sig:.1}]];
lessons.info=[
 {title:'信息量、熵与最短编码',p:[T`看到一个事件，我们得到多少信息？越意外，信息越多。书中定义信息量 $h(x)=-\log_2p(x)$：概率 $\frac12$ 的事件带 $1$ 位信息，概率 $\frac1{64}$ 的事件带 $6$ 位。负号让信息量非负（笔记 1-055，第 38 页）。熵是信息量的平均值 $H[x]=-\sum_xp(x)\log_2p(x)$，约定 $0\ln0=0$（笔记 1-056）。`,T`熵还有一个很实在的意思：给每个状态编码时，平均最少要用多少位。笔记 1-057 说，常见的事件用短码、少见的事件用长码，总长度就能变短，这就是哈夫曼编码的思路。左图是 $8$ 个状态的概率；右图绿色柱是哈夫曼码长，橙色横线是理想码长 $-\log_2p_i$。拖动“拉平程度”（本页设定：$p_i\propto q_i^{1/\tau}$），看熵和平均码长一起变化。`],example:{title:'例子：书中的 8 个状态',p:[T`$8$ 个状态等可能时，熵是 $\log_28=3$ 位，每个状态用 $3$ 位编码。若概率是 $\big(\frac12,\frac14,\frac18,\frac1{16},\frac1{64},\frac1{64},\frac1{64},\frac1{64}\big)$，熵是 $2$ 位；哈夫曼编码得到 $0,10,110,1110,111100,111101,111110,111111$，平均码长也正好是 $2$ 位。`,T`概率不是 $2$ 的整数次幂时，码长只能取整数，平均码长略大于熵：$\ln\tau=1$ 时熵 $2.818$ 位，平均码长 $2.834$ 位。以 $e$ 为底时单位是奈特，$1$ 奈特约等于 $1.44$ 位（笔记 1-058，第 39 页）。`]},eq:[T`h(x)=-\log_2p(x)`,T`H[x]=-\sum_xp(x)\log_2p(x)`,T`H\le\text{平均码长}<H+1`],terms:[T`笔记 1-055–1-058（第 38–39 页）；$8$ 个状态的例子是书中第 1.6 节的例子，笔记未展开。“拉平程度”和哈夫曼编码的实现是本页的演示；平均码长不小于熵是香农的无噪声编码定理（书中引用，笔记未展开）。`],try:T`把 $\ln\tau$ 拖到 $-1.5$：几乎总是状态 $1$，熵接近 $0$，但每个状态至少要 $1$ 位，平均码长停在 $1$ 附近。`,deeper:T`为什么用对数？两个独立事件同时发生，概率相乘，信息量应当相加，只有对数满足 $h(x,y)=h(x)+h(y)$。`},
 {title:'熵最大：均匀分布',p:[T`笔记 1-060（第 39–40 页）用另一种方法引出熵：把 $N$ 个相同的物体放进一排格子，第 $i$ 格放 $n_i$ 个，不同的放法共有 $W=N!/\prod_in_i!$ 种。用斯特林公式 $\ln N!\approx N\ln N-N$，可以推出 $\frac1N\ln W\to-\sum_i\frac{n_i}N\ln\frac{n_i}N$，正好是熵。熵大，说明这种“宏观分布”对应的“微观排法”多。`,T`图中是 $30$ 个格子上的分布（图 1.30 的设定）。分布集中在几个格子时，熵小；分布越平，熵越大；完全均匀时达到最大值 $\ln30=3.40$（笔记 1-061 用拉格朗日乘子法证明，1-062 用琴生不等式再证一次）。读数里用 $1000$ 和 $10000$ 个物体算 $\frac1N\ln W$，物体越多越接近熵。`],example:{title:'例子：图 1.30 与本页的分布',p:[T`笔记 1-061 指出：图 1.30 左边分布集中，熵 $1.77$；右边更平，熵 $3.09$；$30$ 格完全均匀时熵 $3.40$。`,T`本页的起始分布（$\ln\tau=0$）熵为 $2.112$；用 $1000$ 个物体算得 $\frac1N\ln W=2.080$，$10000$ 个物体得 $2.107$。拉平到 $\ln\tau=3$ 时熵 $3.332$，接近 $\ln30$。`]},eq:[T`W=\frac{N!}{\prod_in_i!}`,T`H=\lim_{N\to\infty}\frac1N\ln W=-\sum_ip_i\ln p_i`,T`H\le\ln M\ \ (M\text{ 个状态，均匀时取等号})`],terms:[T`笔记 1-060–1-062（第 39–42 页），书中式 (1.94)–(1.100) 与图 1.30。本页的起始分布（离散化的高斯）与物体数是本页设定，这里的熵以奈特为单位。`],try:T`把 $\ln\tau$ 从 $-1$ 拖到 $3$，看柱子变平、熵逼近 $\ln30$。`,deeper:T`笔记 1-060 提醒：斯特林公式只在数很大时才准，而每个 $n_i$ 不一定都很大，所以这个推导并不严格；读数中 $N$ 较小时 $\frac1N\ln W$ 明显低于熵，正是这个原因。`},
 {title:'连续变量：微分熵',p:[T`连续变量能不能直接把求和换成积分？笔记 1-063（第 42–44 页）先把 $x$ 切成宽 $\Delta$ 的小区间，每个区间的概率是 $p(x_i)\Delta$，按离散熵计算得 $H_\Delta=-\sum_ip(x_i)\Delta\ln p(x_i)-\ln\Delta$。$\Delta\to0$ 时第一项趋于 $-\int p\ln p\,\mathrm dx$，第二项 $-\ln\Delta$ 趋于无穷大：要精确描述一个实数需要无穷多位。去掉这一项，剩下的叫微分熵 $h[x]$。`,T`在均值和方差固定的分布中，高斯分布的微分熵最大（笔记 1-064，第 44–47 页），等于 $\frac12(1+\ln2\pi\sigma^2)$。图中把高斯与方差相同的拉普拉斯分布、均匀分布放在一起比较。还要注意：微分熵可以是负数，$\sigma<1/\sqrt{2\pi e}\approx0.242$ 时就小于 $0$，而离散熵永远不小于 $0$。`],example:{title:'例子：σ = 1',p:[T`高斯的微分熵 $1.419$；方差相同的拉普拉斯分布 $1.347$，均匀分布 $1.242$，都比高斯小。`,T`$\Delta=0.5$ 时 $H_\Delta=2.122$，$h-\ln\Delta=2.112$；$\Delta=0.1$ 时两者都是 $3.722$。$\sigma=0.1$ 时 $h=-0.884$，而离散化的熵 $H_\Delta$ 仍然非负。`]},eq:[T`H_\Delta=-\sum_ip(x_i)\Delta\ln p(x_i)-\ln\Delta`,T`h[x]=-\int p(x)\ln p(x)\,\mathrm dx`,T`h_{\text{高斯}}=\frac12\big(1+\ln2\pi\sigma^2\big)`],terms:[T`笔记 1-063、1-064（第 42–47 页），书中式 (1.102)–(1.110)。笔记指出书中式 (1.103) 左边漏了一个负号。$x_i$ 取积分中值定理给出的点，所以 $p(x_i)\Delta$ 就是区间的精确概率，本页按此计算。与拉普拉斯、均匀分布的比较是本页的演示。`],try:T`在“更多参数”中把 $\Delta$ 从 $1$ 拖到 $0.05$，看 $H_\Delta$ 与 $h-\ln\Delta$ 越来越接近；再把 $\sigma$ 调到 $0.1$。`,deeper:T`“高斯熵最大”说明：只知道均值和方差时，高斯是最不做额外假设的选择。笔记 1-069 也提到，最小平方误差、极大似然和最大熵最后都指向高斯分布。`},
 {title:'KL 散度：两个分布差多少',p:[T`用一个近似分布 $q$ 去编码真实分布 $p$ 产生的数据，平均要多用的信息量就是相对熵，也叫 KL 散度：$\mathrm{KL}(p\|q)=-\int p\ln\frac qp\,\mathrm dx$（笔记 1-066–1-068，第 48–49 页）。笔记 1-067 用琴生不等式证明它总是 $\ge0$，只有 $p=q$ 时等于 $0$。`,T`但它不对称：$\mathrm{KL}(p\|q)\ne\mathrm{KL}(q\|p)$。图中蓝色 $p$ 有两个峰，橙色 $q$ 是单个高斯。$\mathrm{KL}(p\|q)$ 在 $p$ 大而 $q$ 小的地方罚得很重，最好的 $q$ 要把两个峰都盖住（紫色虚线）；$\mathrm{KL}(q\|p)$ 在 $q$ 大而 $p$ 小的地方罚得重，最好的 $q$ 只贴住一个峰（绿色虚线）。拖动 $\mu$ 和 $\sigma$ 试试。`],example:{title:'例子：q = N(0, 1)',p:[T`$q=\mathcal N(0,1)$ 时 $\mathrm{KL}(p\|q)=1.499$，$\mathrm{KL}(q\|p)=2.136$，两者不同。`,T`使 $\mathrm{KL}(p\|q)$ 最小的 $q$ 与 $p$ 的均值、方差相同：$\mu=0$，$\sigma=\sqrt{2^2+0.6^2}=2.09$，最小值 $0.555$。使 $\mathrm{KL}(q\|p)$ 最小的 $q$ 是 $\mu=\pm2.00$，$\sigma=0.60$，最小值 $0.692$，约等于 $\ln2$：$q$ 正好是 $p$ 的一半。`]},eq:[T`\mathrm{KL}(p\|q)=-\int p(x)\ln\frac{q(x)}{p(x)}\,\mathrm dx\ \ge0`,T`\mathrm{KL}(p\|q)\ne\mathrm{KL}(q\|p)`],terms:[T`笔记 1-066–1-069（第 48–49 页），书中式 (1.113)–(1.119)。笔记第 48 页把 $\frac12\mathrm{KL}(p\|q)+\frac12\mathrm{KL}(q\|p)$ 称为 JS 散度；通常所说的 JS 散度是 $\frac12\mathrm{KL}(p\|m)+\frac12\mathrm{KL}(q\|m)$，$m=\frac12(p+q)$，前者一般叫对称化的 KL。两峰分布、两个方向的最优 $q$ 是本页的演示（书中第 10 章图 10.3 讨论同样的现象）。`],try:T`把 $\mu$ 拖到 $2$、$\sigma$ 调到 $0.6$：$\mathrm{KL}(q\|p)$ 很小，$\mathrm{KL}(p\|q)$ 却很大。`,deeper:T`笔记 1-069（第 49 页）：只有样本、不知道 $p$ 时，用样本平均代替积分，最小化 $\mathrm{KL}(p\|q_\theta)$ 就等于最大化 $\sum_n\ln q(x_n\mid\theta)$，也就是极大似然估计。`},
 {title:'条件熵与互信息',p:[T`条件熵 $H[y\mid x]$ 是知道 $x$ 之后 $y$ 还剩的不确定性，满足 $H[x,y]=H[y\mid x]+H[x]$（笔记 1-065，第 47 页）。互信息 $I[x,y]=H[x]-H[x\mid y]$ 衡量知道 $y$ 后 $x$ 的不确定性减少了多少（笔记 1-070，第 49–50 页）。它也等于联合分布与“假设独立”的分布之间的 KL 散度，所以总是 $\ge0$，独立时为 $0$。`,T`本页用一个会出错的传输线路演示（本页设定）：发送 $x\in\{0,1\}$，接收到的 $y$ 以概率 $\epsilon$ 被翻转。左图每块的面积就是联合概率；右图的条形：$H[x]$ 与 $H[y]$ 重叠的部分就是互信息。$\epsilon=0$ 时收到就知道发了什么，$I=H[x]$；$\epsilon=0.5$ 时收到的完全是随机的，$I=0$。`],example:{title:'例子：p(x = 1) = 0.5',p:[T`$\epsilon=0.1$：$H[x]=1$ 位，$H[x\mid y]=0.469$ 位，互信息 $0.531$ 位，$H[x,y]=1.469$ 位。`,T`$\epsilon=0$：$H[x\mid y]=0$，互信息 $=H[x]=1$ 位（笔记 1-070：知道了 $y$ 就知道了 $x$）。$\epsilon=0.5$：$H[x\mid y]=1$ 位，互信息为 $0$。`]},eq:[T`H[x,y]=H[y\mid x]+H[x]`,T`I[x,y]=H[x]-H[x\mid y]`,T`I[x,y]=H[y]-H[y\mid x]`,T`I[x,y]=\mathrm{KL}\big(p(x,y)\,\|\,p(x)p(y)\big)\ge0`],terms:[T`笔记 1-065、1-070（第 47–50 页），书中式 (1.111)–(1.121)。翻转线路的例子是本页设定，这里以位为单位。`],try:T`把 $\epsilon$ 从 $0$ 拖到 $0.5$，看紫色重叠部分怎样缩到 $0$；再改变 $p(x=1)$。`,deeper:T`笔记 1-070 强调区别：KL 散度比较两个分布，互信息衡量两个变量的相关程度，计算时借助了 KL 散度。`}
];
quizBank.info=[
 question(T`概率为 $\frac18$ 的事件发生，信息量是多少位？`,[[T`$\frac18$ 位`,T`信息量是概率的负对数。`],[T`$8$ 位`,T`$\log_28=3$，不是 $8$。`],[T`$3$ 位`,T`$-\log_2\frac18=3$。`],[T`$-3$ 位`,T`负号保证信息量非负。`]],2,T`算 $-\log_2p$。`,T`第 1 步看第 3 个状态的橙色横线。`,{}),
 question(T`$30$ 个格子上的分布，熵最大是多少？`,[[T`$30$`,T`熵不超过 $\ln30$。`],[T`$\ln30\approx3.40$，均匀时取到`,T`笔记 1-061 用拉格朗日乘子法证明。`],[T`$1$`,T`熵可以大于 $1$。`],[T`没有上限`,T`离散变量的熵有上限 $\ln M$。`]],1,T`哪种分布最“平”？`,T`第 2 步用“接近均匀”预设。`,{}),
 question(T`标准差 $\sigma=0.1$ 的高斯分布，微分熵是？`,[[T`$0$`,T`$\frac12(1+\ln2\pi\cdot0.01)=-0.884$。`],[T`一定是正数`,T`微分熵可以为负。`],[T`无穷大`,T`去掉 $-\ln\Delta$ 后是有限的。`],[T`负数 $-0.884$`,T`$\sigma<0.242$ 时微分熵为负。`]],3,T`代入 $\frac12(1+\ln2\pi\sigma^2)$。`,T`第 3 步用“σ = 0.1”预设。`,{}),
 question(T`$p$ 有两个分开的峰，用单个高斯 $q$ 最小化 $\mathrm{KL}(q\|p)$，结果是？`,[[T`$q$ 贴住其中一个峰`,T`在 $p$ 很小的地方放概率会被重罚。`],[T`$q$ 盖住两个峰`,T`那是最小化 $\mathrm{KL}(p\|q)$ 的结果。`],[T`$q$ 与 $p$ 完全相同`,T`单个高斯做不到。`],[T`两种方向结果一样`,T`KL 散度不对称。`]],0,T`看绿色虚线。`,T`第 4 步比较两条虚线。`,{}),
 question(T`接收端收到的 $y$ 与发送的 $x$ 完全无关时，互信息是？`,[[T`$H[x]$`,T`那是完全不出错时。`],[T`$0$`,T`独立时 $H[x\mid y]=H[x]$。`],[T`$1$`,T`不一定。`],[T`负数`,T`互信息总是 $\ge0$。`]],1,T`独立时联合分布等于边缘分布之积。`,T`第 5 步把 $\epsilon$ 调到 $0.5$。`,{})
];
derivations.info=[['熵最大是均匀分布',T`\tilde H=-\sum_ip_i\ln p_i+\lambda\Big(\sum_ip_i-1\Big),\quad\frac{\partial\tilde H}{\partial p_i}=-\ln p_i-1+\lambda=0\ \Rightarrow\ p_i=\frac1M,\ H=\ln M`,T`笔记 1-061（第 40–41 页）；二阶导 $-1/p_i<0$，所以是极大值（1-062）。`],['排列数与熵',T`\frac1N\ln W=\frac1N\ln N!-\frac1N\sum_i\ln n_i!\approx-\sum_i\frac{n_i}N\ln\frac{n_i}N`,T`笔记 1-060（第 39–40 页）：两次使用斯特林公式 $\ln N!\approx N\ln N-N$。`],['离散化与微分熵',T`H_\Delta=-\sum_ip(x_i)\Delta\ln\big(p(x_i)\Delta\big)=-\sum_ip(x_i)\Delta\ln p(x_i)-\ln\Delta`,T`笔记 1-063（第 42–43 页）：用到 $\sum_ip(x_i)\Delta=1$。`],['高斯的微分熵',T`h=-\int p\ln p\,\mathrm dx=\frac12\ln2\pi\sigma^2+\frac1{2\sigma^2}\int p\,(x-\mu)^2\,\mathrm dx=\frac12\big(1+\ln2\pi\sigma^2\big)`,T`笔记 1-064（第 47 页）。拉格朗日函数加上归一化、均值、方差三个约束，解出的就是高斯分布（第 44–46 页）。`],['KL 散度非负',T`-\mathrm{KL}(p\|q)=\int p\ln\frac qp\,\mathrm dx\le\ln\int p\,\frac qp\,\mathrm dx=\ln1=0`,T`笔记 1-067（第 48–49 页）：$\ln$ 是凹函数，用琴生不等式。`]];
assemblyConnections.info=[
 {title:'传感器数据的压缩与传输',body:[T`机器人现场的状态码、报警码出现频率很不均匀。按第 1 步的思路，常见状态用短码，罕见状态用长码，可以减少通信量；熵给出平均码长的下限。`,T`实际系统还要考虑实时性和容错，不一定值得压缩。这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步书中的例子：等长编码要 $3$ 位，变长编码平均只要 $2$ 位。`],['码长下限',T`平均码长不能小于熵。`]]},
 {title:'用熵衡量判断的把握',body:[T`分类器给出各类别的概率后，可以算这组概率的熵：熵小说明把握大，熵大说明拿不准，可以把这样的零件交给人工复检。对应第 2 步“越平越不确定”。`,T`熵只反映模型自己的把握，模型本身错了时熵也可能很小。这是教学推演，未核对。`],more:[['阈值',T`两类问题的熵最大是 $1$ 位（各 $0.5$）。`],['与主动学习',T`优先标注熵最大的样本，是常见的主动学习策略。`]]},
 {title:'选择最有用的传感器',body:[T`判断装配是否到位时，哪个传感器读数最有用？可以比较读数与“是否到位”之间的互信息：互信息越大，读数提供的信息越多，对应第 5 步。`,T`估计连续读数的互信息需要足够多的数据。这是教学推演，未核对。`],more:[['在本页试试',T`第 5 步中翻转概率 $\epsilon$ 越大，互信息越小，相当于传感器越不可靠。`],['冗余',T`两个高度相关的传感器，第二个带来的新信息很少。`]]},
 {title:'模型与真实数据差多远',body:[T`用仿真数据训练、在真实产线上使用时，可以用 KL 散度衡量仿真分布与真实分布差多少。第 4 步说明方向很重要：$\mathrm{KL}(p\|q)$ 要求模型覆盖所有真实情况。`,T`高维数据的 KL 散度很难准确估计。这是教学推演，未核对。`],more:[['极大似然',T`用真实样本做极大似然，等于最小化 $\mathrm{KL}(p\|q_\theta)$（笔记 1-069）。`],['不对称',T`换个方向，结果可能只覆盖一部分情况。`]]},
 {title:'与后面模块的联系',body:[T`第 4 步的 KL 散度是变分推断模块的核心（那里最小化 $\mathrm{KL}(q\|p)$）；第 3 步“高斯熵最大”解释了为什么高斯分布到处出现；扩散模型的训练目标也写成了 KL 散度。`,T`这些是结构上的联系，不是等价关系。`],more:[['变分推断',T`变分推断模块中，近似分布 $q$ 往往只贴住后验的一个峰，原因就是第 4 步看到的不对称。`],['高斯分布',T`二维高斯模块中的分布，就是“只知道均值和协方差”时熵最大的分布。`]]}
];
// ---- Beta, Dirichlet and the exponential family (PRML notes 2-002 to 2-013 and 2-051 to 2-057, PDF pages 51-61 and 110-121).
// ln Gamma by the Lanczos approximation (g = 7, nine coefficients); relative error below 1e-13 for x > 0.
const BETA_LZ=[.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];
function betaLnGamma(x){if(x<.5)return Math.log(PI/Math.sin(PI*x))-betaLnGamma(1-x);x-=1;let a=BETA_LZ[0];const t=x+7.5;for(let i=1;i<9;i++)a+=BETA_LZ[i]/(x+i);return .5*Math.log(2*PI)+(x+.5)*Math.log(t)-t+Math.log(a)}
const betaLnB=(a,b)=>betaLnGamma(a)+betaLnGamma(b)-betaLnGamma(a+b);
// Beta density (2.13); returns 0 outside (0, 1). Requires a, b > 0.
function betaPdf(m,a,b){if(m<=0||m>=1)return 0;return Math.exp((a-1)*Math.log(m)+(b-1)*Math.log(1-m)-betaLnB(a,b))}
// Coin tosses with true mu = 0.7 (page setting).
const BETA_MU=.7;
function betaTosses(seed,n){const r=rng(seed+8101);return Array.from({length:n},()=>r()<BETA_MU?1:0)}
// Posterior Beta(a + m, b + l) (2.18) and its mean (2.20) and variance (2.16).
function betaPost(a,b,x){const m=x.reduce((s,v)=>s+v,0),l=x.length-m,A=a+m,B=b+l;return{m,l,A,B,mean:A/(A+B),v:A*B/((A+B)**2*(A+B+1))}}
// Exact decomposition (2.24) for N tosses: sum over m of the beta-binomial probabilities P(m).
function betaDecomp(a,b,N){const rows=[];let Ev=0,Em=0,Em2=0;for(let m=0;m<=N;m++){const lc=betaLnGamma(N+1)-betaLnGamma(m+1)-betaLnGamma(N-m+1),P=Math.exp(lc+betaLnB(m+a,N-m+b)-betaLnB(a,b)),A=a+m,B=b+N-m,mean=A/(A+B),v=A*B/((A+B)**2*(A+B+1));rows.push({m,P,mean,v});Ev+=P*v;Em+=P*mean;Em2+=P*mean*mean}
 return{rows,prior:a*b/((a+b)**2*(a+b+1)),Ev,Vm:Em2-Em*Em,Em}}
// Dirichlet (2.38) on the 2-simplex. A three-sided die with probabilities (0.5, 0.3, 0.2) gives counts m_k (page setting).
const DIR_P=[.5,.3,.2];
function dirCounts(seed,n){const r=rng(seed+8203),c=[0,0,0];for(let i=0;i<n;i++){const u=r();c[u<DIR_P[0]?0:u<DIR_P[0]+DIR_P[1]?1:2]++}return c}
function dirLnPdf(mu,al){const a0=al.reduce((s,v)=>s+v,0);let s=betaLnGamma(a0);for(let k=0;k<3;k++){if(mu[k]<=0)return -Infinity;s+=(al[k]-1)*Math.log(mu[k])-betaLnGamma(al[k])}return s}
// Bernoulli in exponential-family form (2.197-2.203): eta = ln(mu / (1 - mu)), g(eta) = sigma(-eta), so -ln g(eta) = ln(1 + e^eta).
const betaSig=e=>1/(1+Math.exp(-e)),betaSoftplus=e=>e>30?e:Math.log1p(Math.exp(e));
// Induced density of the log-odds theta = ln(mu / (1 - mu)) when mu ~ Beta(a, b): p(theta) = Beta(sigma(theta)) sigma(theta)(1 - sigma(theta)) (1.27).
// For a = b = 0 (Haldane's prior, improper) the shape is constant in theta; it is returned unnormalised.
function betaLogitDens(th,a,b){const s=betaSig(th);if(a<=0||b<=0)return Math.pow(s,a)*Math.pow(1-s,b);return Math.exp(a*Math.log(s)+b*Math.log(1-s)-betaLnB(a,b))}
function betaModPlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const a=p.a,b=p.b,n=Math.round(p.n),seed=state.seed,ms=Array.from({length:401},(_,i)=>(i+.5)/401);
 const txt=(x,y,s,anchor='middle',col=ink,size=12)=>'<text x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;fill:'+col+'">'+s+'</text>';
 const vline=(X,Y,x,y0,y1,col,w,dash)=>polyline([[X(x),Y(y0)],[X(x),Y(y1)]],col,w,dash);
 let f,h,legend='',r;
 if(step===0){
  const x=betaTosses(seed,n),P=betaPost(a,b,x),okPost=P.A>0&&P.B>0,okPrior=a>0&&b>0;
  const prior=okPrior?ms.map(m=>betaPdf(m,a,b)):null,post=okPost?ms.map(m=>betaPdf(m,P.A,P.B)):null,lik=ms.map(m=>betaPdf(m,P.m+1,P.l+1));
  const top=Math.min(12,Math.max(2.5,...(post||[0]),...(prior||[0]).map(v=>Math.min(v,12)),...lik.map(v=>Math.min(v,12)))*1.1);
  f=frame(0,1,0,top,T`\mu`,T`\text{概率密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  if(prior)h+=polyline(ms.map((m,i)=>[X(m),Y(prior[i])]),muted,2,'6 4');
  if(n)h+=polyline(ms.map((m,i)=>[X(m),Y(lik[i])]),orange,1.8,'3 3');
  if(post)h+=polyline(ms.map((m,i)=>[X(m),Y(post[i])]),purple,2.8);
  h+=vline(X,Y,BETA_MU,0,top,ink,1.4,'7 4')+'</g>';
  if(!okPost)h+=txt((f.L+f.R)/2,f.U+24,'后验不能归一化（反常），见第 5 步','middle',red,13);
  legend=legendItem(T`先验 $\mathrm{Beta}(a,b)$`,muted,'dashed')+legendItem(T`似然 $\mu^m(1-\mu)^{l}$（已归一化）`,orange,'dashed')+legendItem(T`后验 $\mathrm{Beta}(a+m,\,b+l)$`,purple)+legendItem(T`真实 $\mu=0.7$（本页设定）`,ink,'dashed');
  r=readout(T`$N=${n}$ 次中正面 $m$ / 反面 $l$`,T`${P.m}\ /\ ${P.l}`)+readout(T`后验均值 $\frac{m+a}{N+a+b}$ / 极大似然 $\frac mN$`,T`${okPost?fmt(P.mean,3):T`\text{—}`}\ /\ ${n?fmt(P.m/n,3):T`\text{—}`}`)+readout('后验标准差',okPost?fmt(Math.sqrt(P.v),3):T`\text{—}`);
  return{f,h,legend,r};
 }
 if(step===1){
  if(!(a>0&&b>0)){f=frame(0,1,0,1,'','');h=txt(f.W/2,f.H/2,'这一步需要 a > 0 且 b > 0（先验要能归一化）','middle',red,14);return{f,h,legend:'',r:readout(T`先验方差`,T`\text{—}`)}}
  const N=Math.max(1,n),D=betaDecomp(a,b,N),pmax=Math.max(...D.rows.map(q=>q.P))*1.15,vmax=Math.max(D.prior,...D.rows.map(q=>q.v))*1.2,above=D.rows.filter(q=>q.v>D.prior+1e-15).reduce((s,q)=>s+q.P,0);
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const st=Math.max(1,Math.ceil(N/(pw<300?3:6))),xt=Array.from({length:Math.floor(N/st)+1},(_,i)=>i*st),A=panelFrame(0,0,pw,H,-.6,N+.6,0,pmax,'正面次数 m','每种结果的概率 P(m)','beta-clip-a',xt),B=panelFrame(pw+gap,0,pw,H,-.6,N+.6,0,vmax,'正面次数 m','看到 m 后的后验方差','beta-clip-b',xt),bw=Math.max(1,(A.X(1)-A.X(0))*.7);
  h+=A.h+'<g clip-path="'+A.clip+'">';D.rows.forEach(q=>{h+='<rect x="'+fmt(A.X(q.m)-bw/2,2)+'" y="'+fmt(A.Y(q.P),2)+'" width="'+fmt(bw,2)+'" height="'+fmt(A.Y(0)-A.Y(q.P),2)+'" fill="'+(q.v>D.prior+1e-15?red:blue)+'" fill-opacity=".7"/>'});h+='</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">'+polyline([[B.X(-.6),B.Y(D.prior)],[B.X(N+.6),B.Y(D.prior)]],muted,2,'6 4')+polyline([[B.X(-.6),B.Y(D.Ev)],[B.X(N+.6),B.Y(D.Ev)]],teal,2);
  D.rows.forEach(q=>{h+=dot(fmt(B.X(q.m),1),fmt(B.Y(q.v),1),Math.max(2.4,Math.min(5,90/N)),q.v>D.prior+1e-15?red:purple)});h+='</g>';
  legend=legendItem(T`先验方差 $\mathrm{var}[\mu]$`,muted,'dashed')+legendItem(T`后验方差的平均 $\mathbb E_D[\mathrm{var}[\mu\mid D]]$`,teal)+legendItem('后验方差比先验还大的结果',red,'point');
  r=readout(T`先验方差 = 后验方差的平均 + 后验均值的方差`,T`${fmt(D.prior,5)}=${fmt(D.Ev,5)}+${fmt(D.Vm,5)}`)+readout(T`$N=${N}$ 时后验方差比先验大的概率`,fmt(above,3))+readout('后验方差最大的情形',T`m=${D.rows.reduce((u,v)=>v.v>u.v?v:u).m}:\ ${fmt(Math.max(...D.rows.map(q=>q.v)),5)}`);
  return{f,h,legend,r};
 }
 if(step===2){
  const al=10**p.al,c=dirCounts(seed,n),A=c.map(v=>v+al),a0=A.reduce((s,v)=>s+v,0),mean=A.map(v=>v/a0);
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,side=Math.min(W-60,(H-60)*2/Math.sqrt(3)),hh=side*Math.sqrt(3)/2,x0=(W-side)/2,y0=(H-hh)/2+6;
  // Vertex k is where mu_k = 1: mu1 bottom left, mu2 top, mu3 bottom right.
  const V=[[x0,y0+hh],[x0+side/2,y0],[x0+side,y0+hh]],P=mu=>[mu[0]*V[0][0]+mu[1]*V[1][0]+mu[2]*V[2][0],mu[0]*V[0][1]+mu[1]*V[1][1]+mu[2]*V[2][1]],K=36,cells=[];
  for(let i=0;i<K;i++)for(let j=0;j<K-i;j++){const tri=[[[i,j],[i+1,j],[i,j+1]]];if(j<K-i-1)tri.push([[i+1,j],[i+1,j+1],[i,j+1]]);tri.forEach(t=>{const cen=[0,1].map(d=>(t[0][d]+t[1][d]+t[2][d])/3/K),mu=[cen[0],cen[1],1-cen[0]-cen[1]];cells.push({t,lp:dirLnPdf(mu,A)})})}
  // Opaque colours mixed between the panel and purple, so neighbouring cells do not leave seams.
  const hex=c=>{const m=/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(c.trim());if(!m)return null;const v=m[1].length===3?m[1].split('').map(d=>d+d).join(''):m[1];return[0,2,4].map(i=>parseInt(v.slice(i,i+2),16))};
  const c0=hex(color('panel'))||[255,255,255],c1=hex(purple)||[130,89,202],mix=t=>'rgb('+c0.map((v,i)=>Math.round(v+(c1[i]-v)*t)).join(',')+')';
  const lmax=Math.max(...cells.map(q=>q.lp));h='';
  cells.forEach(q=>{const op=clamp((q.lp-lmax+7)/7,0,1)**1.5;if(op<.02)return;const pts=q.t.map(([i,j])=>P([i/K,j/K,1-(i+j)/K]));h+='<polygon points="'+pts.map(v=>fmt(v[0],1)+','+fmt(v[1],1)).join(' ')+'" fill="'+mix(op*.85)+'" stroke="'+mix(op*.85)+'" stroke-width=".6" stroke-linejoin="round"/>'});
  h+='<polygon points="'+V.map(v=>fmt(v[0],1)+','+fmt(v[1],1)).join(' ')+'" fill="none" stroke="'+muted+'" stroke-width="1.4"/>';
  const T0=P(DIR_P),M0=P(mean);h+=polyline([[T0[0]-7,T0[1]-7],[T0[0]+7,T0[1]+7]],ink,2.4)+polyline([[T0[0]-7,T0[1]+7],[T0[0]+7,T0[1]-7]],ink,2.4)+'<circle cx="'+fmt(M0[0],1)+'" cy="'+fmt(M0[1],1)+'" r="6" fill="none" stroke="'+orange+'" stroke-width="2.4"/>';
  h+=txt(V[0][0],V[0][1]+18,'μ₁ = 1','middle',muted,12)+txt(V[2][0],V[2][1]+18,'μ₃ = 1','middle',muted,12)+txt(V[1][0],V[1][1]-6,'μ₂ = 1','middle',muted,12);
  legend=legendItem(T`后验 $\mathrm{Dir}(\boldsymbol\mu\mid\boldsymbol\alpha+\mathbf m)$（颜色越深密度越大）`,purple,'point')+legendItem(T`真实概率 $(0.5,0.3,0.2)$（本页设定）`,ink)+legendItem('后验均值',orange);
  r=readout(T`计数 $\mathbf m$（$N=${n}$）`,T`(${c.join(',')})`)+readout(T`后验参数 $\boldsymbol\alpha+\mathbf m$`,T`(${A.map(v=>fmt(v,2)).join(',\\,')})`)+readout('后验均值',T`(${mean.map(v=>fmt(v,3)).join(',\\,')})`);
  return{f,h,legend,r};
 }
 if(step===3){
  const mu=p.mu,eta=Math.log(mu/(1-mu)),es=Array.from({length:241},(_,i)=>-6+12*i/240);
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const A=panelFrame(0,0,pw,H,-6,6,0,1,'自然参数 η','μ = σ(η)','beta-clip-a'),B=panelFrame(pw+gap,0,pw,H,-6,6,0,6.5,'自然参数 η',pw<300?'−ln g(η)':'−ln g(η) = ln(1 + exp η)','beta-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">'+polyline(es.map(e=>[A.X(e),A.Y(betaSig(e))]),purple,2.6)+polyline([[A.X(-6),A.Y(mu)],[A.X(eta),A.Y(mu)],[A.X(eta),A.Y(0)]],muted,1.2,'4 4')+dot(fmt(A.X(eta),1),fmt(A.Y(mu),1),5,orange)+'</g>';
  const A0=betaSoftplus(eta);h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(es.map(e=>[B.X(e),B.Y(betaSoftplus(e))]),blue,2.6)+polyline([[B.X(eta-3),B.Y(A0-3*mu)],[B.X(eta+3),B.Y(A0+3*mu)]],orange,2,'6 4')+dot(fmt(B.X(eta),1),fmt(B.Y(A0),1),5,orange)+'</g>';
  legend=legendItem(T`logistic 函数 $\mu=\sigma(\eta)$`,purple)+legendItem(T`$-\ln g(\eta)=\ln(1+e^\eta)$`,blue)+legendItem(T`切线：斜率 $=\mathbb E[x]=\mu$`,orange,'dashed');
  const d=1e-4,d1=(betaSoftplus(eta+d)-betaSoftplus(eta-d))/(2*d),d2=(betaSoftplus(eta+d)-2*A0+betaSoftplus(eta-d))/(d*d);
  r=readout(T`自然参数 $\eta=\ln\frac\mu{1-\mu}$`,fmt(eta,3))+readout(T`切线斜率（数值求导）/ $\mathbb E[x]=\mu$`,T`${fmt(d1,4)}\ /\ ${fmt(mu,4)}`)+readout(T`二阶导（数值）/ $\mathrm{var}[x]=\mu(1-\mu)$`,T`${fmt(d2,4)}\ /\ ${fmt(mu*(1-mu),4)}`);
  return{f,h,legend,r};
 }
 // Step 4: a uniform prior on mu is not uniform on the log-odds; Haldane's Beta(0, 0) is uniform on the log-odds but improper.
 const proper=a>0&&b>0,shape=m=>Math.pow(m,a-1)*Math.pow(1-m,b-1),pm=proper?ms.map(m=>betaPdf(m,a,b)):ms.map(shape),ths=Array.from({length:321},(_,i)=>-8+16*i/320),pt=ths.map(t=>betaLogitDens(t,a,b));
 const scaleM=proper?1:2/Math.max(...ms.slice(40,361).map(shape)),scaleT=proper?1:.25/Math.max(...pt);
 const topM=proper?Math.min(6,Math.max(1.6,...pm.slice(4,397))*1.15):6,topT=Math.max(.3,...pt.map(v=>v*scaleT))*1.2;
 f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
 const A=panelFrame(0,0,pw,H,0,1,0,topM,'μ','先验 p(μ)'+(proper?'':'（未归一化）'),'beta-clip-a'),B=panelFrame(pw+gap,0,pw,H,-8,8,0,topT,'对数几率 θ',(pw<220?'p(θ)':'对应的 p(θ)')+(proper?'':'（未归一化）'),'beta-clip-b',pw<300?[-5,0,5]:[-8,-4,0,4,8]);
 h+=A.h+'<g clip-path="'+A.clip+'">'+polyline(ms.map((m,i)=>[A.X(m),A.Y(pm[i]*scaleM)]),purple,2.6)+'</g>';
 h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(ths.map((t,i)=>[B.X(t),B.Y(pt[i]*scaleT)]),blue,2.6)+'</g>';
 legend=legendItem(T`$\mu$ 的先验 $\mathrm{Beta}(a,b)$`,purple)+legendItem(T`换成 $\theta$ 后的密度 $p(\theta)=p(\mu)\left|\frac{\mathrm d\mu}{\mathrm d\theta}\right|$`,blue);
 const P2=proper?(()=>{let s=0;const k=4000;for(let i=0;i<k;i++){const t=-2+4*(i+.5)/k;s+=betaLogitDens(t,a,b)*4/k}return s})():null;
 r=readout(T`先验参数 $(a,b)$`,T`(${fmt(a,1)},\ ${fmt(b,1)})`+(proper?'':T`\ \text{反常}`))+readout(T`$\theta$ 落在 $[-2,2]$ 的概率`,proper?fmt(P2,3):T`\text{无法归一化}`)+readout(T`$p(\theta)$ 是否处处相等`,a===0&&b===0?T`\text{是}`:T`\text{否}`);
 return{f,h,legend,r};
}
defaults.beta={a:2,b:2,n:10,al:0,mu:.7};
topics.beta={name:'Beta、Dirichlet 与指数族',source:'PDF 第 51–61、110–121 页',steps:['抛硬币：Beta 先验与后验','数据平均会减小不确定性','三面骰子：Dirichlet 分布','指数族：自然参数与求导得矩','无信息先验与换参数'],};
state.params.beta=structuredClone(defaults.beta);
controlSpecs.beta=[['a','先验参数 $a$',0,10,.5,1,''],['b','先验参数 $b$',0,10,.5,1,''],['n','试验次数 $N$',0,100,1,0,''],['al','Dirichlet 参数 $\\alpha$（三个相同）',-1,1.3,.05,2,'pow10'],['mu','伯努利参数 $\\mu$',.02,.98,.01,2,'']];
presetBank.beta=[['N = 1（书中图 2.3）',{n:1,a:2,b:2}],['均匀先验 a = b = 1',{a:1,b:1}],['Haldane 先验 a = b = 0',{a:0,b:0}]];
lessons.beta=[
 {title:'抛硬币：Beta 先验与后验',p:[T`抛一枚硬币，正面概率 $\mu$ 未知。只用数据，极大似然给出 $\mu=m/N$（笔记 2-003，第 52 页）；但只抛几次时这很不可靠，例如抛 $3$ 次全是正面，就会断定以后永远是正面。贝叶斯做法给 $\mu$ 一个 Beta 先验 $\mathrm{Beta}(\mu\mid a,b)\propto\mu^{a-1}(1-\mu)^{b-1}$。`,T`笔记 2-006（第 55 页）：先验乘以似然 $\mu^m(1-\mu)^l$，后验是 $\mathrm{Beta}(a+m,\,b+l)$，形式和先验一样，这就是“共轭”（笔记 2-005）。所以 $a$、$b$ 可以看成事先已经“看到”的正面和反面次数。图中灰色虚线是先验，橙色是似然，紫色是后验；后验总是夹在两者之间，数据越多越靠近似然。`],example:{title:'例子：先验 Beta(2, 2)',p:[T`书中图 2.3：先验 $\mathrm{Beta}(2,2)$，看到一次正面，后验是 $\mathrm{Beta}(3,2)$，均值 $0.6$。按 2.20 式，预测下一次正面的概率就是后验均值 $\frac{m+a}{N+a+b}$。`,T`本页数据（真实 $\mu=0.7$）：$N=10$ 时 $5$ 正 $5$ 反，后验均值 $0.500$，标准差 $0.129$；$N=30$ 时 $19$ 正 $11$ 反，后验均值 $0.618$（极大似然 $0.633$），标准差 $0.082$。`]},eq:[T`\mathrm{Beta}(\mu\mid a,b)=\frac{\Gamma(a+b)}{\Gamma(a)\Gamma(b)}\mu^{a-1}(1-\mu)^{b-1}`,T`p(\mu\mid m,l)\propto\mu^{m+a-1}(1-\mu)^{l+b-1}`,T`p(x=1\mid D)=\frac{m+a}{N+a+b}`],terms:[T`笔记 2-002–2-007（第 51–56 页），书中式 (2.13)–(2.20) 与图 2.2、2.3。$a$、$b$ 不一定是整数（笔记 2-006）。真实 $\mu=0.7$ 和抛硬币的数据是本页设定。`],try:T`把 $N$ 从 $0$ 一点点加到 $100$，看紫色后验怎样从先验移向橙色似然、越来越窄；再把 $a$、$b$ 都调到 $10$，看先验“拉住”后验。`,deeper:T`笔记 2-007：$N\to\infty$ 时 $a$、$b$ 的影响可以忽略，后验均值趋于极大似然估计。试验次数越少，先验的影响越大。`},
 {title:'数据平均会减小不确定性',p:[T`看到数据后，后验一定比先验更确定吗？笔记 2-008（第 56–58 页）证明了书中式 (2.24)：先验方差 $=$ 后验方差的平均 $+$ 后验均值的方差。第二项不小于 $0$，所以“平均来说”后验方差不大于先验方差。这里的平均是对先验下所有可能出现的数据集求的。`,T`但对某一组具体的数据，后验方差可以比先验还大。左图是先验下抛 $N$ 次得到 $m$ 次正面的概率，右图是每种结果对应的后验方差；红色的结果让后验变得更不确定。读数验证上面的等式（精确求和，不是模拟）。`],example:{title:'例子：先验 Beta(1, 9)，抛 1 次',p:[T`先验认为正面很少（均值 $0.1$），方差 $0.00818$。若抛出正面（概率 $0.1$），后验 $\mathrm{Beta}(2,9)$ 的方差是 $0.0124$，反而变大：数据与先验“打架”了。`,T`但平均下来：$0.00818=0.00744+0.00074$，后验方差的平均仍小于先验方差。先验 $\mathrm{Beta}(2,2)$、$N=10$ 时：$0.05000=0.01429+0.03571$，所有结果的后验方差都比先验小。`]},eq:[T`\mathrm{var}_\theta[\theta]=\mathbb E_D\big[\mathrm{var}_\theta[\theta\mid D]\big]`,T`\qquad+\mathrm{var}_D\big[\mathbb E_\theta[\theta\mid D]\big]`,T`\mathbb E_D\big[\mathbb E_\theta[\theta\mid D]\big]=\mathbb E_\theta[\theta]`],terms:[T`笔记 2-008（第 56–58 页），书中式 (2.21)–(2.24)。$m$ 的分布 $P(m)=\binom Nm\frac{B(m+a,N-m+b)}{B(a,b)}$（贝塔-二项分布）用于精确求和，是本页的计算方法。`],try:T`用本步的初始设置（$a=1$、$b=9$、$N=1$），看右图红点；再把 $N$ 加大，看红色结果的概率怎样变化。`,deeper:T`笔记 2-008 指出：个别数据集让方差变大，通常是因为数据不是独立同分布的，或者没有代表整体。另一个结论 $\mathbb E_D[\mathbb E_\theta[\theta\mid D]]=\mathbb E_\theta[\theta]$ 说明：后验均值平均来看等于先验均值。`},
 {title:'三面骰子：Dirichlet 分布',p:[T`硬币只有两种结果。$K$ 种结果时，每次试验用一个只有一个 $1$ 的向量表示，参数 $\boldsymbol\mu$ 满足 $\sum_k\mu_k=1$（笔记 2-009、2-010，第 58–59 页），极大似然给出 $\mu_k=m_k/N$。它的共轭先验是 Dirichlet 分布 $\mathrm{Dir}(\boldsymbol\mu\mid\boldsymbol\alpha)\propto\prod_k\mu_k^{\alpha_k-1}$，是 Beta 分布的推广（笔记 2-012）。`,T`$K=3$ 时，所有满足约束的 $\boldsymbol\mu$ 构成一个三角形（二维单纯形，笔记 2-012、2-013）。图中三角形的三个角分别是 $\mu_1=1$、$\mu_2=1$、$\mu_3=1$，颜色越深密度越大。后验是 $\mathrm{Dir}(\boldsymbol\alpha+\mathbf m)$：掷骰子次数 $N$ 越多，深色区域越小，越靠近真实概率（黑叉）。`],example:{title:'例子：α = 1',p:[T`$\alpha_1=\alpha_2=\alpha_3=1$ 时密度处处等于 $\Gamma(3)=2$，三角形上完全均匀。笔记第 60 页写成 $\Gamma(3)=3!=6$，应为 $\Gamma(3)=2!=2$（$\Gamma(n)=(n-1)!$）。$\alpha<1$ 时概率集中到三个角，$\alpha>1$ 时集中到中间（图 2.5）。`,T`本页数据（真实概率 $(0.5,0.3,0.2)$）：$N=20$ 时计数 $(13,4,3)$，$\alpha=1$ 的后验均值 $(0.609,0.217,0.174)$；$N=100$ 时计数 $(44,35,21)$，后验均值 $(0.437,0.350,0.214)$。`]},eq:[T`\mathrm{Dir}(\boldsymbol\mu\mid\boldsymbol\alpha)=\frac{\Gamma(\alpha_0)}{\Gamma(\alpha_1)\cdots\Gamma(\alpha_K)}\prod_k\mu_k^{\alpha_k-1}`,T`p(\boldsymbol\mu\mid D)=\mathrm{Dir}(\boldsymbol\mu\mid\boldsymbol\alpha+\mathbf m)`],terms:[T`笔记 2-009–2-013（第 58–61 页），书中式 (2.26)–(2.41) 与图 2.4、2.5。笔记第 61 页把 $\Gamma(30)$、$\Gamma(10)$ 写成 $20!$、$10!$，应为 $29!$、$9!$。三面骰子的真实概率和数据是本页设定。`],try:T`在“更多参数”中把 $\alpha$ 从 $0.1$ 拖到 $20$（先把 $N$ 设为 $0$），对照图 2.5 的三种情形；再增加 $N$。`,deeper:T`$\alpha_k$ 和 Beta 分布的 $a$、$b$ 一样，可以看成事先“看到”的第 $k$ 种结果的次数；$\alpha_0=\sum_k\alpha_k$ 越大，先验越集中。`},
 {title:'指数族：自然参数与求导得矩',p:[T`伯努利、多项、高斯分布都可以写成同一种形式 $p(x\mid\boldsymbol\eta)=h(x)\,g(\boldsymbol\eta)\exp\{\boldsymbol\eta^{\mathsf T}\mathbf u(x)\}$，叫指数族（笔记 2-051，第 110 页）。伯努利分布变形后（笔记 2-052）：$\mathbf u(x)=x$，自然参数 $\eta=\ln\frac\mu{1-\mu}$，反过来 $\mu=\sigma(\eta)$ 就是 logistic 函数，$g(\eta)=\sigma(-\eta)$。`,T`指数族有一个重要性质（笔记 2-054，第 114 页）：$-\nabla\ln g(\boldsymbol\eta)=\mathbb E[\mathbf u(x)]$，二阶导给出方差。求矩本来要积分，现在只要求导。右图是伯努利的 $-\ln g(\eta)=\ln(1+e^\eta)$，橙色切线的斜率正好等于 $\mu$。笔记 2-055 还说明：极大似然只用到 $\sum_n\mathbf u(x_n)$，所以它是充分统计量。`],example:{title:'例子：μ = 0.7',p:[T`$\eta=\ln\frac{0.7}{0.3}=0.847$；切线斜率 $\sigma(0.847)=0.7=\mathbb E[x]$；二阶导 $0.7\times0.3=0.21$，正是伯努利分布的方差 $\mu(1-\mu)$（笔记 2-002）。`,T`高斯分布：$\mathbf u(x)=(x,x^2)^{\mathsf T}$，$\boldsymbol\eta=(\mu/\sigma^2,\,-1/2\sigma^2)^{\mathsf T}$（笔记 2-053+，第 113 页），充分统计量是 $\sum x_n$ 与 $\sum x_n^2$。`]},eq:[T`p(x\mid\boldsymbol\eta)=h(x)\,g(\boldsymbol\eta)\exp\{\boldsymbol\eta^{\mathsf T}\mathbf u(x)\}`,T`-\nabla\ln g(\boldsymbol\eta)=\mathbb E[\mathbf u(x)]`,T`\text{伯努利：}\ \eta=\ln\frac\mu{1-\mu},\quad\mu=\sigma(\eta)`],terms:[T`笔记 2-051–2-055（第 110–115 页），书中式 (2.194)–(2.228)。读数里的导数用数值差分计算，用来对照公式。`],try:T`在“更多参数”中拖动 $\mu$，看左图的点在 S 形曲线上移动，右图切线的斜率跟着变。`,deeper:T`笔记 2-056：指数族总有共轭先验，形式是 $f(\chi,\nu)\,g(\boldsymbol\eta)^\nu\exp\{\nu\boldsymbol\eta^{\mathsf T}\chi\}$；$\nu$ 可看作先验中的“有效数据个数”，就像第 1 步的 $a+b$。`},
 {title:'无信息先验与换参数',p:[T`什么都不知道时，让先验均匀分布似乎最公平。笔记 2-057（第 115–121 页）指出两个问题。第一，取值无界时均匀分布不能归一化，叫反常先验；只要后验能归一化，反常先验仍可使用。例如 Haldane 先验 $\mathrm{Beta}(0,0)\propto\frac1{\mu(1-\mu)}$，只看到一次反面时后验不能归一化（第 117–118 页），而高斯均值的均匀先验只要看到一个数据点后验就合法（第 118–120 页）。`,T`第二，换一种参数表示，“均匀”就不再均匀。笔记第 120 页的例子：$\mu$ 是生男孩的概率，人们也常研究对数几率 $\theta=\ln\frac\mu{1-\mu}$。左图是 $\mu$ 的先验，右图按变量变换公式 (1.27) 得到的 $\theta$ 的密度。$\mu$ 均匀时，$\theta$ 集中在 $0$ 附近；反过来，让 $\theta$ 处处相等的是 Haldane 先验。`],example:{title:'例子：a = b = 1 与 a = b = 0',p:[T`$a=b=1$（$\mu$ 均匀）：$\theta$ 落在 $[-2,2]$ 的概率是 $\sigma(2)-\sigma(-2)=0.762$，一点也不“无信息”。$a=b=2$ 时这个概率是 $0.922$。`,T`$a=b=0$：右图是一条水平线（未归一化）。笔记第 121 页另一个例子：若 $\lambda=\eta^2$ 且 $p(\lambda)$ 均匀，则 $p(\eta)\propto\eta$，也不均匀。`]},eq:[T`p_\theta(\theta)=p_\mu(\mu)\left|\frac{\mathrm d\mu}{\mathrm d\theta}\right|=p_\mu(\mu)\,\mu(1-\mu)`,T`\mathrm{Beta}(0,0)\propto\frac1{\mu(1-\mu)}\ \Rightarrow\ p(\theta)=\text{常数}`],terms:[T`笔记 2-057（第 115–121 页），书中式 (1.27) 与 2.4.3 节。“Haldane 先验在 $\theta$ 上是均匀的”是本页用变量变换公式推出的。`],try:T`点“均匀先验”，再点“Haldane 先验”，比较两边的曲线；也可以回到第 1 步，用 $a=b=0$ 看后验何时不能归一化。`,deeper:T`笔记 2-057 引用的观点：并不存在唯一、客观的“无知”表示，无信息先验是大家约定的选择，就像长度单位一样。笔记 2-058 接着讨论平移不变和缩放不变的分布各自应选什么先验。`}
];
quizBank.beta=[
 question(T`先验 $\mathrm{Beta}(2,2)$，抛 $10$ 次得 $7$ 次正面，后验是？`,[[T`$\mathrm{Beta}(7,3)$`,T`还要加上先验的 $a$、$b$。`],[T`$\mathrm{Beta}(9,5)$`,T`$a+m=9$，$b+l=5$。`],[T`$\mathrm{Beta}(2,2)$`,T`数据会改变后验。`],[T`$\mathrm{Beta}(12,12)$`,T`正反面要分开加。`]],1,T`后验是 $\mathrm{Beta}(a+m,b+l)$。`,T`第 1 步拖动 $N$，看图例。`,{}),
 question(T`关于后验方差，下面哪句话正确？`,[[T`看到任何数据后都会变小`,T`红点就是反例。`],[T`对所有可能的数据集平均，后验方差不大于先验方差`,T`式 (2.24) 的第二项非负。`],[T`总是等于先验方差`,T`只有数据不提供信息时。`],[T`与数据无关`,T`后验方差取决于看到的 $m$。`]],1,T`看读数中的等式。`,T`第 2 步的初始设置。`,{a:1,b:9,n:1}),
 question(T`$\mathrm{Dir}(\boldsymbol\mu\mid1,1,1)$ 在三角形上的密度是？`,[[T`$6$`,T`笔记第 60 页的这个写法有误：$\Gamma(3)=2$。`],[T`$1$`,T`三角形在 $(\mu_1,\mu_2)$ 平面上面积是 $\frac12$，密度要等于 $2$ 才能积分为 $1$。`],[T`$3$`,T`不是参数之和。`],[T`处处等于 $2$`,T`$\Gamma(3)/\Gamma(1)^3=2$。`]],3,T`$\Gamma(n)=(n-1)!$。`,T`第 3 步把 $\alpha$ 设为 $1$、$N$ 设为 $0$。`,{n:20}),
 question(T`伯努利分布写成指数族后，$-\frac{\mathrm d}{\mathrm d\eta}\ln g(\eta)$ 等于？`,[[T`$\mu$，即 $\mathbb E[x]$`,T`式 (2.226)，切线斜率就是 $\mu$。`],[T`$\eta$`,T`斜率不是 $\eta$。`],[T`$\mu(1-\mu)$`,T`那是二阶导，即方差。`],[T`$\ln\mu$`,T`没有这样的关系。`]],0,T`看右图切线的斜率。`,T`第 4 步拖动 $\mu$。`,{}),
 question(T`$\mu$ 取均匀先验时，对数几率 $\theta=\ln\frac\mu{1-\mu}$ 的分布是？`,[[T`也是均匀的`,T`变量变换要乘以 $|\mathrm d\mu/\mathrm d\theta|$。`],[T`无法计算`,T`可以用式 (1.27) 计算。`],[T`集中在 $0$ 附近，并不均匀`,T`落在 $[-2,2]$ 的概率是 $0.762$。`],[T`只取正值`,T`$\theta$ 可正可负。`]],2,T`看右图。`,T`第 5 步用“均匀先验”预设。`,{a:1,b:1})
];
derivations.beta=[['Beta 后验',T`p(\mu\mid m,N)\propto\binom Nm\mu^m(1-\mu)^{N-m}\cdot\frac{\Gamma(a+b)}{\Gamma(a)\Gamma(b)}\mu^{a-1}(1-\mu)^{b-1}\propto\mu^{m+a-1}(1-\mu)^{N-m+b-1}`,T`笔记 2-006（第 55 页）：与先验同形，是 $\mathrm{Beta}(a+m,b+l)$。`],['方差分解',T`\mathbb E_D[\mathrm{var}_\theta[\theta\mid D]]=\mathbb E_\theta[\theta^2]-\mathbb E_D[\mathbb E_\theta^2[\theta\mid D]],\qquad\mathrm{var}_D[\mathbb E_\theta[\theta\mid D]]=\mathbb E_D[\mathbb E_\theta^2[\theta\mid D]]-\mathbb E_\theta^2[\theta]`,T`笔记 2-008（第 56–57 页）：两式相加得 $\mathrm{var}_\theta[\theta]$。冒烟测试用精确求和核对。`],['多项分布的极大似然',T`\frac{\partial}{\partial\mu_k}\Big[\sum_km_k\ln\mu_k+\lambda\Big(\sum_k\mu_k-1\Big)\Big]=\frac{m_k}{\mu_k}+\lambda=0\ \Rightarrow\ \lambda=-N,\ \mu_k=\frac{m_k}N`,T`笔记 2-010（第 58–59 页），用拉格朗日乘子处理约束。`],['伯努利的指数族形式',T`\mu^x(1-\mu)^{1-x}=\exp\{x\ln\mu+(1-x)\ln(1-\mu)\}=(1-\mu)\exp\Big\{x\ln\frac\mu{1-\mu}\Big\}`,T`笔记 2-052（第 110–111 页）：$\eta=\ln\frac\mu{1-\mu}$，$g(\eta)=1-\mu=\sigma(-\eta)$。`],['求导得矩',T`\nabla g(\boldsymbol\eta)\int h\,e^{\boldsymbol\eta^{\mathsf T}\mathbf u}\,\mathrm d\mathbf x+g(\boldsymbol\eta)\int h\,e^{\boldsymbol\eta^{\mathsf T}\mathbf u}\,\mathbf u\,\mathrm d\mathbf x=0\ \Rightarrow\ -\nabla\ln g(\boldsymbol\eta)=\mathbb E[\mathbf u(\mathbf x)]`,T`笔记 2-054（第 114 页）：对归一化条件 $g(\boldsymbol\eta)\int h\,e^{\boldsymbol\eta^{\mathsf T}\mathbf u}\,\mathrm d\mathbf x=1$ 两边求梯度。`]];
assemblyConnections.beta=[
 {title:'小批量试装时估计合格率',body:[T`新工装只试装了十几次，合格率怎么估？只用 $m/N$ 容易过于乐观或悲观。用 Beta 先验（例如参考类似工装的历史合格率）再按第 1 步更新，可以同时给出估计值和不确定度。`,T`先验选得不合理会带偏结果，试装次数少时尤其要注意。这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步 $N=10$ 时后验标准差 $0.129$，说明还很不确定。`],['持续更新',T`每多一次试装，只要把 $a$ 或 $b$ 加 $1$。`]]},
 {title:'多种缺陷类型的比例',body:[T`装配缺陷分为错装、漏装、损伤等几类，各类比例可用第 3 步的 Dirichlet 先验与计数更新，得到比例的估计和不确定范围。`,T`前提是每个缺陷只归入一类且相互独立。这是教学推演，未核对。`],more:[['零计数',T`某类缺陷暂时没出现时，$\alpha_k>0$ 保证它的估计不为 $0$。`],['与第 1 步',T`只有两类时就是 Beta 分布。`]]},
 {title:'新数据与经验矛盾时',body:[T`第 2 步的红点说明：当新数据与先验经验相反时，后验反而更不确定。产线上出现这种情况，往往提示工况变了或经验已不适用，值得检查。`,T`这是对公式的工程解读，未核对。`],more:[['在本页试试',T`第 2 步先验 $\mathrm{Beta}(1,9)$ 时，看到一次正面就让方差从 $0.00818$ 变成 $0.0124$。`],['平均意义',T`平均来说数据仍会减小不确定性。`]]},
 {title:'分类器输出的概率',body:[T`第 4 步的 logistic 函数 $\mu=\sigma(\eta)$ 把任意实数变成 $0$ 到 $1$ 的概率，二分类模块的 logistic 回归就是令 $\eta$ 为输入的线性函数。`,T`这是结构上的联系。`],more:[['二分类模块',T`那里的 $\sigma(\mathbf w^{\mathsf T}\mathbf x)$ 就是本页的 $\sigma(\eta)$。`],['只需计数',T`伯努利的充分统计量是正面次数，记录总数和正面数就够了。`]]},
 {title:'参数化方式会影响结果',body:[T`第 5 步说明，同一个“均匀先验”在不同参数表示下含义不同。调参时用“概率”还是“对数几率”、用“方差”还是“标准差”作为搜索变量，会改变先验或搜索的疏密。`,T`这是一般性提醒，未核对。`],more:[['在本页试试',T`第 5 步比较 $a=b=1$ 与 $a=b=0$。`],['贝叶斯线性回归',T`那里的 $\alpha$ 用 $\ln\alpha$ 表示，同样涉及取哪种参数。`]]}
];
// ---- Nonparametric density estimation: histograms, kernel density estimation and K nearest neighbours (PRML notes 2-060 to 2-068, PDF pages 133-137).
// True density: a two-peak Gaussian mixture on [0, 1] in the spirit of figures 2.24-2.25 (weights, means and widths are page settings).
const KDE_W=[.4,.6],KDE_M=[.3,.7],KDE_S=[.07,.1];
const kdeTrue=x=>KDE_W.reduce((s,w,k)=>s+w*Math.exp(-((x-KDE_M[k])**2)/(2*KDE_S[k]**2))/(Math.sqrt(2*PI)*KDE_S[k]),0);
const kdeTrueCdf=x=>KDE_W.reduce((s,w,k)=>s+w*normCdf((x-KDE_M[k])/KDE_S[k]),0);
// Samples (offset 8301); the first n of a fixed stream of 1000, so adding points keeps the earlier ones.
function kdeData(seed,n){const r=rng(seed+8301),out=[];for(let i=0;i<1000;i++){const k=r()<KDE_W[0]?0:1;out.push(KDE_M[k]+KDE_S[k]*normal(r))}return out.slice(0,n)}
// Histogram density (2.241) with bin width dl and bin edges at off*dl + j*dl.
function kdeHist(D,dl,off){const c=new Map();for(const x of D){const j=Math.floor((x-off*dl)/dl);c.set(j,(c.get(j)||0)+1)}const bins=[];for(const [j,k] of c)bins.push({a:off*dl+j*dl,b:off*dl+(j+1)*dl,p:k/(D.length*dl)});return bins.sort((u,v)=>u.a-v.a)}
const kdeHistAt=(bins,x)=>{for(const b of bins)if(x>=b.a&&x<b.b)return b.p;return 0};
// Parzen window (box of width h centred on each point, 2.247) and Gaussian kernel estimate (2.250).
const kdeBox=(D,h,x)=>D.reduce((s,v)=>s+(Math.abs(x-v)<=h/2?1:0),0)/(D.length*h);
const kdeGauss=(D,h,x)=>D.reduce((s,v)=>s+Math.exp(-(x-v)*(x-v)/(2*h*h)),0)/(D.length*Math.sqrt(2*PI)*h);
// Integrated squared error against the true density on [-0.3, 1.3] (midpoint rule, 800 cells).
function kdeIse(fn){let s=0;const n=800,a=-.3,dx=1.6/n;for(let i=0;i<n;i++){const x=a+(i+.5)*dx,e=fn(x)-kdeTrue(x);s+=e*e*dx}return s}
// Leave-one-out log likelihood per point of the Gaussian kernel estimate (a data-driven choice of h; page method).
function kdeLoo(D,h){const N=D.length;let s=0;for(let i=0;i<N;i++){let t=0;for(let j=0;j<N;j++)if(j!==i)t+=Math.exp(-((D[i]-D[j])**2)/(2*h*h));s+=Math.log(Math.max(t/((N-1)*Math.sqrt(2*PI)*h),1e-300))}return s/N}
// Counting in a region R = [x0 - V/2, x0 + V/2] (2.242-2.246): K ~ Bin(N, P), estimate K / (N V).
function kdeRegion(x0,V,N){const P=kdeTrueCdf(x0+V/2)-kdeTrueCdf(x0-V/2),mean=P/V,sd=Math.sqrt(P*(1-P)/N)/V;const lp=[];let lc=0;for(let k=0;k<=N;k++){if(k>0)lc+=Math.log((N-k+1)/k);lp.push(lc+(k?k*Math.log(P):0)+(N-k?(N-k)*Math.log(1-P):0))}return{P,mean,sd,pk:lp.map(Math.exp)}}
// K-nearest-neighbour density (2.246 with V = 2 r_K(x) in one dimension).
function kdeKnn(D,K,x){const d=D.map(v=>Math.abs(x-v)).sort((a,b)=>a-b),r=d[Math.min(K,D.length)-1];return r>0?K/(D.length*2*r):Infinity}
// Two classes in the plane (page setting): means (-0.5, -0.2) and (0.5, 0.2), common covariance 0.6^2 I, equal priors.
const KNN_MU=[[-.5,-.2],[.5,.2]],KNN_SD=.6;
function knnData(seed,n,off=8401){const r=rng(seed+off),out=[];for(let i=0;i<n;i++){const c=i%2;out.push({x:[KNN_MU[c][0]+KNN_SD*normal(r),KNN_MU[c][1]+KNN_SD*normal(r)],c})}return out}
// Majority vote among the K nearest training points (ties broken towards the class of the nearest point).
function knnClass(T,K,q){const best=[];for(const t of T){const d=(t.x[0]-q[0])**2+(t.x[1]-q[1])**2;if(best.length<K||d<best[best.length-1].d){if(best.length===K)best.pop();let i=best.length;best.push(null);while(i>0&&best[i-1].d>d){best[i]=best[i-1];i--}best[i]={d,c:t.c}}}const v=best.reduce((s,b)=>s+b.c,0);return 2*v===best.length?best[0].c:2*v>best.length?1:0}
// Bayes error for the two classes: Phi(-d / 2), d the distance between the means in units of the standard deviation.
const knnBayes=()=>normCdf(-Math.hypot(KNN_MU[1][0]-KNN_MU[0][0],KNN_MU[1][1]-KNN_MU[0][1])/KNN_SD/2);
const kdeCache=new Map();
function kdeCached(key,fn){if(kdeCache.has(key))return kdeCache.get(key);const v=fn();if(kdeCache.size>30)kdeCache.delete(kdeCache.keys().next().value);kdeCache.set(key,v);return v}
// ISE and leave-one-out curves over log10 h in [-2.5, -0.3] for the Gaussian kernel estimate.
// The N data points are the first N of one fixed sample of 1000, so the kernel sums for N continue the sums for fewer points.
// Terms are added in the same order as in kdeIse / kdeLoo (terms that underflow to exactly 0 are skipped), so the curves equal
// the direct computation; snapshots every 50 points make dragging the sample-size slider in either direction cheap.
const KDE_NH=45,KDE_NX=800,kdeInc={seed:null,D:null,marks:new Map(),last:null};
function kdeExtend(A,m0,m1){const D=kdeInc.D,dx=1.6/KDE_NX;for(let i=0;i<KDE_NH;i++){const h=10**(-2.5+i*.05),c=2*h*h,G=A.G,T=A.T,go=i*KDE_NX,to=i*1000;
  for(let x=0;x<KDE_NX;x++){const xv=-.3+(x+.5)*dx;let g=G[go+x];for(let j=m0;j<m1;j++){const u=xv-D[j],q=u*u/c;if(q<746)g+=Math.exp(-q)}G[go+x]=g}
  for(let a=0;a<m1;a++){const da=D[a];let t=T[to+a];for(let j=a<m0?m0:0;j<m1;j++)if(j!==a){const u=da-D[j],q=u*u/c;if(q<746)t+=Math.exp(-q)}T[to+a]=t}}}
function kdeSums(seed,n){if(kdeInc.seed!==seed){kdeInc.seed=seed;kdeInc.D=Float64Array.from(kdeData(seed,1000));kdeInc.marks=new Map();kdeInc.last=null}
 let m=0,src=null;for(const [k,v] of kdeInc.marks)if(k<=n&&k>m){m=k;src=v}if(kdeInc.last&&kdeInc.last.n<=n&&kdeInc.last.n>=m){m=kdeInc.last.n;src=kdeInc.last}
 const A={n,G:src?Float64Array.from(src.G):new Float64Array(KDE_NH*KDE_NX),T:src?Float64Array.from(src.T):new Float64Array(KDE_NH*1000)};
 while(m<n){const stop=Math.min(n,(Math.floor(m/50)+1)*50);kdeExtend(A,m,stop);m=stop;if(m%50===0&&!kdeInc.marks.has(m))kdeInc.marks.set(m,{G:Float64Array.from(A.G),T:Float64Array.from(A.T)})}
 return kdeInc.last=A}
const kdeCurves=(seed,n)=>kdeCached(['cur',seed,n].join(),()=>{const A=kdeSums(seed,n),dx=1.6/KDE_NX;return Array.from({length:KDE_NH},(_,i)=>{const lh=-2.5+i*.05,h=10**lh;let ise=0,loo=0;for(let x=0;x<KDE_NX;x++){const e=A.G[i*KDE_NX+x]/(n*Math.sqrt(2*PI)*h)-kdeTrue(-.3+(x+.5)*dx);ise+=e*e*dx}for(let a=0;a<n;a++)loo+=Math.log(Math.max(A.T[i*1000+a]/((n-1)*Math.sqrt(2*PI)*h),1e-300));return{lh,ise,loo:loo/n}})});
const kdeCurvesDirect=(seed,n)=>{const D=kdeData(seed,n);return Array.from({length:45},(_,i)=>{const lh=-2.5+i*.05,h=10**lh;return{lh,ise:kdeIse(x=>kdeGauss(D,h,x)),loo:kdeLoo(D,h)}})};
function kdePlot(){
 const p=current(),step=state.step,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red'),panel=color('panel');
 const seed=state.seed,n=Math.round(p.n),w=10**p.lw,K=Math.round(p.K),D=kdeData(seed,n),xs=Array.from({length:481},(_,i)=>-.1+1.2*i/480),tr=xs.map(kdeTrue);
 const rug=(X,Y,y0)=>D.map(v=>polyline([[X(v),Y(y0)],[X(v),Y(y0)-7]],ink,1).replace('/>',' stroke-opacity=".55"/>')).join('');
 let f,h,legend='',r;
 if(step===0){
  const B=kdeHist(D,w,p.off),top=Math.max(4.5,...B.map(b=>b.p).filter(v=>v<40))*1.08;
  f=frame(-.1,1.1,0,top,T`x`,T`\text{概率密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  B.forEach(b=>{h+='<rect x="'+fmt(X(b.a),2)+'" y="'+fmt(Y(b.p),2)+'" width="'+fmt(Math.max(.5,X(b.b)-X(b.a)-.6),2)+'" height="'+fmt(Y(0)-Y(b.p),2)+'" fill="'+blue+'" fill-opacity=".55"/>'});
  h+=polyline(xs.map((x,i)=>[X(x),Y(tr[i])]),ink,2,'7 4')+rug(X,Y,0)+'</g>';
  legend=legendItem(T`直方图 $p_i=\frac{n_i}{N\Delta}$`,blue,'point')+legendItem('真实密度（两峰混合，本页设定）',ink,'dashed')+legendItem('样本位置',ink);
  r=readout(T`区间宽度 $\Delta$ / 有数据的区间数`,T`${fmt(w,3)}\ /\ ${B.length}`)+readout(T`与真实密度的积分平方误差 $\int(\hat p-p)^2$`,fmt(kdeIse(x=>kdeHistAt(B,x)),3))+readout(T`样本数 $N$`,String(n));
  return{f,h,legend,r};
 }
 if(step===1){
  const x0=p.x0,R=kdeRegion(x0,w,n),pt=kdeTrue(x0),lo=Math.max(0,Math.floor(n*R.P-5*Math.sqrt(n*R.P*(1-R.P))-1)),hi=Math.min(n,Math.ceil(n*R.P+5*Math.sqrt(n*R.P*(1-R.P))+2)),ks=Array.from({length:hi-lo+1},(_,i)=>lo+i);
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const A=panelFrame(0,0,pw,H,-.1,1.1,0,4.5,'x','区域 R 与真实密度','kde-clip-a'),emax=Math.max(pt*1.6,(hi)/(n*w))*1.02,pm=Math.max(...ks.map(k=>R.pk[k]))*1.15,B=panelFrame(pw+gap,0,pw,H,0,emax,0,pm,'估计值 K/(NV)','重复抽样时的估计值','kde-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'"><rect x="'+fmt(A.X(x0-w/2),2)+'" y="'+fmt(A.U,1)+'" width="'+fmt(Math.max(1,A.X(x0+w/2)-A.X(x0-w/2)),2)+'" height="'+fmt(A.B-A.U,1)+'" fill="'+orange+'" fill-opacity=".22"/>'+polyline(xs.map((x,i)=>[A.X(x),A.Y(tr[i])]),ink,2.2)+polyline([[A.X(x0-w/2),A.Y(0)],[A.X(x0+w/2),A.Y(0)],[A.X(x0+w/2),A.Y(R.mean)],[A.X(x0-w/2),A.Y(R.mean)],[A.X(x0-w/2),A.Y(0)]],orange,1.8)+'</g>';
  const bw=Math.max(1,(B.X(1/(n*w))-B.X(0))*.8);h+=B.h+'<g clip-path="'+B.clip+'">';ks.forEach(k=>{const e=k/(n*w);h+='<rect x="'+fmt(B.X(e)-bw/2,2)+'" y="'+fmt(B.Y(R.pk[k]),2)+'" width="'+fmt(bw,2)+'" height="'+fmt(B.Y(0)-B.Y(R.pk[k]),2)+'" fill="'+blue+'" fill-opacity=".6"/>'});
  h+=polyline([[B.X(pt),B.Y(0)],[B.X(pt),B.Y(pm)]],ink,2,'7 4')+polyline([[B.X(R.mean),B.Y(0)],[B.X(R.mean),B.Y(pm)]],orange,2)+'</g>';
  legend=legendItem(T`区域 $R$（宽 $V$）与平均高度 $P/V$`,orange,'point')+legendItem(T`真实密度 $p(x_0)$`,ink,'dashed')+legendItem(T`估计值 $K/(NV)$ 的分布，$K\sim\mathrm{Bin}(N,P)$`,blue,'point')+legendItem(T`估计值的平均 $P/V$`,orange);
  r=readout(T`落入 $R$ 的概率 $P$`,fmt(R.P,4))+readout(T`估计的平均 $P/V$ / 真实 $p(x_0)$`,T`${fmt(R.mean,3)}\ /\ ${fmt(pt,3)}`)+readout(T`估计的标准差 $\sqrt{P(1-P)/N}\,/V$`,fmt(R.sd,3));
  return{f,h,legend,r};
 }
 if(step===2){
  const g=xs.map(x=>kdeGauss(D,w,x)),bx=xs.map(x=>kdeBox(D,w,x)),top=Math.min(30,Math.max(4.5,...g,...bx)*1.08);
  f=frame(-.1,1.1,0,top,T`x`,T`\text{概率密度}`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  if(n<=100)D.forEach(v=>{const pts=[];for(let i=0;i<=40;i++){const x=v-4*w+8*w*i/40;pts.push([X(x),Y(Math.exp(-(x-v)*(x-v)/(2*w*w))/(n*Math.sqrt(2*PI)*w))])}h+=polyline(pts,teal,1).replace('/>',' stroke-opacity=".7"/>')});
  h+=polyline(xs.map((x,i)=>[X(x),Y(bx[i])]),orange,1.6)+polyline(xs.map((x,i)=>[X(x),Y(tr[i])]),ink,1.8,'7 4')+polyline(xs.map((x,i)=>[X(x),Y(g[i])]),purple,2.8)+rug(X,Y,0)+'</g>';
  legend=legendItem(T`高斯核估计（标准差 $h$）`,purple)+legendItem(T`每个点的小高斯（高度除以 $N$）`,teal)+legendItem(T`Parzen 窗（边长 $h$ 的方框）`,orange)+legendItem('真实密度',ink,'dashed');
  r=readout(T`$h$`,fmt(w,3))+readout('积分平方误差：高斯核 / Parzen 窗',T`${fmt(kdeIse(x=>kdeGauss(D,w,x)),3)}\ /\ ${fmt(kdeIse(x=>kdeBox(D,w,x)),3)}`)+readout(T`高斯核估计在 $x=0.3$ 处的值（真实 ${fmt(kdeTrue(.3),2)}）`,fmt(kdeGauss(D,w,.3),3));
  return{f,h,legend,r};
 }
 if(step===3){
  const C=kdeCurves(seed,n),bi=C.reduce((u,v)=>v.ise<u.ise?v:u),bl=C.reduce((u,v)=>v.loo>u.loo?v:u),g=xs.map(x=>kdeGauss(D,w,x)),top=Math.min(30,Math.max(4.5,...g)*1.08),emax=Math.min(2,Math.max(...C.map(q=>q.ise)))*1.1;
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const A=panelFrame(0,0,pw,H,-.1,1.1,0,top,'x','h = '+fmt(w,3)+' 的核密度估计','kde-clip-a'),B=panelFrame(pw+gap,0,pw,H,-2.5,-.3,0,emax,'log₁₀ h','积分平方误差','kde-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">'+polyline(xs.map((x,i)=>[A.X(x),A.Y(tr[i])]),ink,1.8,'7 4')+polyline(xs.map((x,i)=>[A.X(x),A.Y(g[i])]),purple,2.6)+'</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(C.map(q=>[B.X(q.lh),B.Y(q.ise)]),blue,2.4)+polyline([[B.X(bl.lh),B.Y(0)],[B.X(bl.lh),B.Y(emax)]],teal,1.8,'6 4')+polyline([[B.X(p.lw),B.Y(0)],[B.X(p.lw),B.Y(emax)]],muted,1.2,'4 4')+dot(fmt(B.X(p.lw),1),fmt(B.Y(Math.min(emax,kdeIse(x=>kdeGauss(D,w,x)))),1),4.5,purple)+'</g>';
  legend=legendItem('高斯核估计',purple)+legendItem('真实密度',ink,'dashed')+legendItem(T`积分平方误差随 $h$ 的变化`,blue)+legendItem(T`留一法似然最大的 $h$（不用真实密度）`,teal,'dashed');
  r=readout(T`当前 $h$ / 误差`,T`${fmt(w,3)}\ /\ ${fmt(kdeIse(x=>kdeGauss(D,w,x)),3)}`)+readout(T`误差最小的 $h$（要知道真实密度）`,fmt(10**bi.lh,3))+readout(T`留一法似然最大的 $h$`,fmt(10**bl.lh,3));
  return{f,h,legend,r};
 }
 // Step 4: K nearest neighbours, as a density estimate (left) and as a classifier (right).
 const kn=xs.map(x=>kdeKnn(D,K,x)),Tr=knnData(seed,200),Te=kdeCached('kte'+seed,()=>knnData(seed,2000,8503)),err=kdeCached(['ke',seed,K].join(),()=>Te.reduce((s,t)=>s+(knnClass(Tr,K,t.x)!==t.c?1:0),0)/Te.length);
 f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
 const A=panelFrame(0,0,pw,H,-.1,1.1,0,6,'x','K = '+K+' 的近邻密度估计','kde-clip-a'),B=panelFrame(pw+gap,0,pw,H,-2,2,-2,2,'x₁','K = '+K+' 的分类','kde-clip-b');
 h+=A.h+'<g clip-path="'+A.clip+'">'+polyline(xs.map((x,i)=>[A.X(x),A.Y(tr[i])]),ink,1.8,'7 4')+polyline(xs.map((x,i)=>[A.X(x),A.Y(Math.min(1e3,kn[i]))]),purple,2.4)+rug(A.X,A.Y,0)+'</g>';
 const G=kdeCached(['kg',seed,K].join(),()=>{const g=[],m=44;for(let i=0;i<m;i++)for(let j=0;j<m;j++){const q=[-2+4*(i+.5)/m,-2+4*(j+.5)/m];g.push({i,j,c:knnClass(Tr,K,q)})}return g}),m=44,cw=(B.X(2)-B.X(-2))/m,ch=(B.Y(-2)-B.Y(2))/m;
 h+=B.h+'<g clip-path="'+B.clip+'"><g opacity=".2">'+G.map(q=>'<rect x="'+fmt(B.X(-2)+q.i*cw,2)+'" y="'+fmt(B.Y(2)+(m-1-q.j)*ch,2)+'" width="'+fmt(cw+.4,2)+'" height="'+fmt(ch+.4,2)+'" fill="'+(q.c?orange:blue)+'"/>').join('')+'</g>';
 Tr.forEach(t=>{h+=dot(fmt(B.X(t.x[0]),1),fmt(B.Y(t.x[1]),1),2.6,t.c?orange:blue,.9)});h+='</g>';
 legend=legendItem(T`近邻密度 $\frac{K}{N\cdot2r_K(x)}$`,purple)+legendItem('真实密度',ink,'dashed')+legendItem('两类训练点与 K 近邻投票的区域',blue,'point');
 let integ=0;for(let i=0;i<480;i++)integ+=Math.min(1e6,(kn[i]+kn[i+1])/2)*1.2/480;
 r=readout(T`近邻密度在 $[-0.1,1.1]$ 上的积分`,fmt(integ,2))+readout(T`分类测试错误率（$2000$ 个新点）`,fmt(err,3))+readout('最优（贝叶斯）错误率',fmt(knnBayes(),3));
 return{f,h,legend,r};
}
defaults.kde={lw:-1.4,n:50,K:5,off:0,x0:.3};
topics.kde={name:'非参数方法：直方图、核密度与 K 近邻',source:'PDF 第 133–137 页',steps:['直方图：区间宽度 Δ','数点：K 与 V 的矛盾','Parzen 窗与高斯核','怎样选平滑参数 h','K 近邻：密度估计与分类'],};
state.params.kde=structuredClone(defaults.kde);
controlSpecs.kde=[['lw','平滑参数（$\\Delta$、$V$ 或 $h$）',-2.5,-.3,.05,3,'pow10'],['n','样本数 $N$',10,1000,10,0,''],['K','近邻数 $K$',1,50,1,0,''],['off','直方图起点偏移（占 $\\Delta$ 的比例）',0,1,.05,2,''],['x0','估计位置 $x_0$',0,1,.01,2,'']];
presetBank.kde=[['很小：≈ 0.005（图 2.25 上）',{lw:-2.3}],['适中：≈ 0.07（图 2.25 中）',{lw:-1.15}],['很大：≈ 0.2（图 2.25 下）',{lw:-.7}]];
lessons.kde=[
 {title:'直方图：区间宽度 Δ',p:[T`前面的分布都先假设一个形状（高斯、Beta 等）再估参数。非参数方法不假设形状，直接从数据“数”出密度。最简单的是直方图：把横轴切成宽 $\Delta$ 的区间，第 $i$ 个区间里有 $n_i$ 个点，就把这个区间里的密度定为 $p_i=\frac{n_i}{N\Delta}$（书中式 2.241）。笔记 2-060（第 133 页）强调：这是概率<b>密度</b>，所以要除以宽度，这样各柱面积之和才等于 $1$。`,T`笔记 2-061（第 134 页）对照图 2.24：$\Delta$ 太小，柱子高低乱跳，出现许多真实分布里没有的尖峰；$\Delta$ 太大，柱子太平，看不出两个峰；适中时才能看出两个峰。笔记 2-062 还指出两个缺点：区间的起点选得不同，图形就会变（用“起点偏移”滑块试试）；维数高了要切的格子太多，需要海量数据。`],example:{title:'例子：50 个点，真实密度有两个峰',p:[T`本页真实密度是两峰混合（峰在 $0.3$ 和 $0.7$，本页设定），黑色虚线。$\Delta\approx0.005$ 时 $40$ 个有点的区间，最高柱高 $12$，与真实密度的积分平方误差 $4.24$；$\Delta\approx0.08$ 时误差降到 $0.31$；$\Delta\approx0.25$ 时只剩 $5$ 个柱子，误差又升到 $0.52$。`,T`只改起点：$\Delta\approx0.04$ 时，起点偏移 $0$ 误差 $0.50$，偏移半个区间误差 $0.65$；$\Delta\approx0.25$ 时两者是 $0.52$ 和 $0.40$。同样的数据、同样的宽度，图形和误差都会变，这就是笔记 2-062 说的第一个缺点。`]},eq:[T`p_i=\frac{n_i}{N\Delta_i}`,T`\sum_i p_i\Delta_i=\sum_i\frac{n_i}N=1`],terms:[T`笔记 2-060–2-062（第 133–134 页），书中式 (2.241) 与图 2.24。真实密度、数据和“积分平方误差” $\int(\hat p-p)^2\,\mathrm dx$（在 $[-0.3,1.3]$ 上数值积分）是本页设定与计算方法。`],try:T`把平滑参数从最小拖到最大，看柱子从“乱跳”变成“太平”；再在“更多参数”里拖动起点偏移，看同一宽度下柱子怎样变形。`,deeper:T`笔记 2-062 的两点经验：估计某处的密度要看它“附近”的点；“附近”有多大由平滑参数控制，它就像第 1 章多项式的次数 $M$ 或正则化系数，不能太大也不能太小。后面几步的 $V$、$h$、$K$ 都是这个角色。`},
 {title:'数点：K 与 V 的矛盾',p:[T`更一般地：在 $x_0$ 周围取一个小区域 $R$（一维时是一段，长度 $V$），数一数 $N$ 个点里有 $K$ 个落进去。每个点落进去的概率是 $P=\int_Rp(x)\,\mathrm dx$，所以 $K$ 服从二项分布 $\mathrm{Bin}(N,P)$。笔记 2-063（第 134–135 页）算出 $\mathbb E[K/N]=P$，$\mathrm{var}[K/N]=P(1-P)/N$。若 $R$ 很小，$p$ 在里面近似不变，$P\approx p(x_0)V$，于是 $p(x_0)\approx\frac K{NV}$（式 2.246）。`,T`笔记 2-063 指出这里有两个互相矛盾的要求：$R$ 要小，密度才近似不变；$R$ 又要大，落进去的点 $K$ 才多、估计才稳定。右图把“重复抽很多次数据”时估计值 $K/(NV)$ 的分布画了出来：$V$ 小时平均值准但很分散，$V$ 大时很集中但偏离真实值。固定 $K$ 调 $V$ 是 K 近邻，固定 $V$ 数 $K$ 是核方法。`],example:{title:'例子：x₀ = 0.3（真实密度 2.28），N = 50',p:[T`$V=0.01$：$P=0.0228$，估计的平均值 $2.279$，几乎不偏，但标准差 $2.11$，和平均值差不多大，一次抽样可能估出 $0$ 也可能估出 $6$。$V\approx0.2$：标准差降到 $0.336$，但平均值只有 $1.700$，因为区域把峰顶两侧较低的密度也平均进来了。`,T`增加数据可以同时满足两边：$V\approx0.04$ 时，$N=50$ 的标准差是 $1.014$，$N=1000$ 时降到 $0.227$，平均值都是 $2.250$。笔记 2-063 的结论：$N\to\infty$ 时让 $V$ 慢慢变小、$K$ 慢慢变大，两种方法都收敛到真实密度。`]},eq:[T`\mathbb E\Big[\frac KN\Big]=P,\quad\mathrm{var}\Big[\frac KN\Big]=\frac{P(1-P)}N`,T`P\simeq p(x)V\ \Rightarrow\ p(x)\simeq\frac K{NV}`],terms:[T`笔记 2-063（第 134–135 页），书中式 (2.242)–(2.246)。右图的分布用二项分布精确算出（不是模拟），真实密度是本页设定。`],try:T`用本步的初始设置（$V=0.01$），看右图有多宽；把平滑参数拖大，看分布变窄、橙线离开黑色虚线；再把 $N$ 拖到 $1000$。`,deeper:T`把 $x_0$ 移到两峰之间的 $0.5$（真实密度 $0.362$）：$V\approx0.04$ 时平均值 $0.373$，偏高一点，因为谷底附近的密度比谷底本身高。峰顶处偏低、谷底处偏高，这正是平滑带来的偏差。`},
 {title:'Parzen 窗与高斯核',p:[T`核密度估计固定区域大小。笔记 2-064（第 135–136 页）：以 $x$ 为中心放一个边长 $h$ 的方框（Parzen 窗），数有几个样本落进去，再除以 $Nh^D$。换个角度看同一个式子：在每个样本 $x_n$ 上放一个宽 $h$、高 $\frac1{Nh}$ 的小方块，把 $N$ 个小方块叠起来。`,T`笔记 2-065（第 136 页）：方框是“要么 $1$ 要么 $0$”，叠出来的曲线到处是台阶（橙线）。把方框换成高斯，每个样本贡献一个均值 $x_n$、方差 $h^2$ 的小高斯（青色细线），叠加后（紫线）就是平滑的；它其实就是一个 $N$ 个分量、系数都是 $\frac1N$ 的混合高斯。`],example:{title:'例子：h ≈ 0.04，N = 50',p:[T`高斯核与真实密度的积分平方误差 $0.156$，同样 $h$ 的 Parzen 窗是 $0.524$。高斯核在 $x=0.3$ 处给出 $2.230$，真实值 $2.280$。`,T`注意两者的 $h$ 含义不同：方框的 $h$ 是边长，高斯的 $h$ 是标准差，高斯实际影响的范围大约是 $\pm2h$。所以 $h\approx0.2$ 时高斯核已经过平滑（误差 $0.521$），方框反而最好（$0.152$）。比较两种核时要看各自最好的 $h$。`]},eq:[T`p(\mathbf x)=\frac1N\sum_{n=1}^N\frac1{h^D}k\Big(\frac{\mathbf x-\mathbf x_n}h\Big)`,T`p(\mathbf x)=\frac1N\sum_{n=1}^N\mathcal N(\mathbf x\mid\mathbf x_n,h^2\mathbf I)`],terms:[T`笔记 2-064、2-065（第 135–136 页），书中式 (2.247)–(2.250)。一维时 $D=1$，方框 $k(u)=1$ 当 $|u|\le\frac12$。青色细线只在 $N\le100$ 时画出。`],try:T`把 $N$ 调到 $10$，看每个小高斯怎样叠成紫线；再把平滑参数拖小，看橙色台阶越来越碎。`,deeper:T`核密度估计不需要“训练”，但每算一个点的密度都要把 $N$ 个样本全部过一遍，计算量随数据量增长，还必须保存全部数据（笔记 2-068，第 137 页）。`},
 {title:'怎样选平滑参数 h',p:[T`笔记 2-065（第 136 页）对照图 2.25：$h=0.005$ 时曲线由许多细尖峰组成，锯齿很明显；$h=0.2$ 时太平，看不出两个峰；$h$ 适中（图中 $0.07$）效果最好。$h$ 控制模型的复杂程度，作用类似多项式的次数：太小过拟合，太大欠拟合。`,T`右图是本页算出的误差曲线：横轴是 $\log_{10}h$，纵轴是与真实密度的积分平方误差，呈“U”形。但实际中不知道真实密度，没法画这条线。一个常用办法是“留一法”：每次去掉一个点，用其余点的核密度估计去算这个点的概率，再取对数平均，选让它最大的 $h$（青色虚线）。它只用数据，结果和误差最小处很接近。`],example:{title:'例子：50 个点',p:[T`误差：$h\approx0.005$ 时 $1.071$，$h\approx0.04$ 时 $0.156$，$h\approx0.07$ 时 $0.168$，$h\approx0.2$ 时 $0.521$。扫描网格上误差最小的是 $h\approx0.050$（误差 $0.140$）；留一法选出 $h\approx0.063$，那里误差 $0.151$，只差一点。`,T`数据越多，最好的 $h$ 越小：$N=200$ 时误差最小在 $h\approx0.040$，$N=1000$ 时在 $h\approx0.022$（误差 $0.016$），留一法分别选出 $0.035$ 和 $0.025$。这对应第 2 步说的“$N$ 增大时 $V$ 变小”。`]},eq:[T`\mathrm{ISE}(h)=\int\big(\hat p_h(x)-p(x)\big)^2\,\mathrm dx`,T`\mathrm{LOO}(h)=\frac1N\sum_{n}\ln\hat p_{h,-n}(x_n)`],terms:[T`笔记 2-065（第 136 页），书中图 2.25。积分平方误差和留一法都是本页加入的方法，笔记没有讨论怎样选 $h$；扫描的网格是 $\log_{10}h$ 每隔 $0.05$ 取一个值。`],try:T`拖动平滑参数，看右图紫点沿蓝色 U 形曲线移动、左图紫线从锯齿变平；再把 $N$ 调大，看曲线最低点向左移。`,deeper:T`笔记 2-066（第 136–137 页）指出核方法的一个不足：所有位置用同一个 $h$。高密度处希望 $h$ 小以看清细节，低密度处希望 $h$ 大以免被个别点干扰。让窗口大小随位置变化，就引出下一步的 K 近邻。`},
 {title:'K 近邻：密度估计与分类',p:[T`K 近邻反过来：固定 $K$，在 $x$ 周围把窗口扩大到正好包住 $K$ 个样本，窗口大小 $V$ 由数据决定（笔记 2-066，第 136–137 页）。一维时 $V=2r_K(x)$，$r_K$ 是到第 $K$ 近样本的距离，密度估计为 $\frac K{N\cdot2r_K(x)}$。点密的地方窗口小，点稀的地方窗口大，正好弥补了核方法 $h$ 处处相同的不足。`,T`左图：$K=1$ 时每个样本处都是一个无穷高的尖峰；而且远处的估计约按 $\frac1{|x|}$ 下降，积分是发散的，所以它不是真正的概率密度（书中第 2.5.2 节）。右图是 K 近邻最常见的用途：分类。新点看离它最近的 $K$ 个训练点哪类多，就归哪类（笔记 2-066）。$K=1$ 就是最近邻，$K=N$ 时一律判为样本最多的那类。`],example:{title:'例子：两类各 100 个训练点',p:[T`左图 $N=50$：在 $[-0.1,1.1]$ 上积分，$K=5$ 时是 $1.43$，$K=20$ 时是 $1.30$，都大于 $1$；$K=1$ 时尖峰使积分达到 $28.6$。`,T`右图两类是方差相同的高斯（本页设定），最优分类器的错误率是 $0.185$。在 $2000$ 个新点上：$K=1$ 错误率 $0.289$，$K=5$ 是 $0.222$，$K=15$ 是 $0.203$，$K=50$ 是 $0.193$。笔记 2-067：$N\to\infty$ 时最近邻的错误率不超过最优的两倍（这里是 $0.37$）。`]},eq:[T`p(x)\simeq\frac K{NV},\quad V=2r_K(x)`,T`p(\mathcal C_k\mid\mathbf x)=\frac{K_k}K`],terms:[T`笔记 2-066–2-068（第 136–137 页），书中式 (2.246)、(2.253) 与图 2.27、2.28。两类数据、积分区间和测试集是本页设定；“积分发散”是书中第 2.5.2 节的说法，笔记没有提。`],try:T`把 $K$ 从 $1$ 拖到 $50$：左图从尖刺变平，右图分界从破碎变光滑，测试错误率逐渐接近 $0.185$。`,deeper:T`笔记 2-066 提醒不要把 K 近邻和 K 均值混淆：K 近邻做分类，需要带标签的数据；K 均值做聚类，不需要标签。两者都要选 $K$。存全部数据、每次预测都要找近邻的计算量，可以用 KD 树等结构减少（笔记 2-068）。`}
];
quizBank.kde=[
 question(T`直方图第 $i$ 个区间宽 $\Delta_i$、有 $n_i$ 个点，为什么密度要写成 $\frac{n_i}{N\Delta_i}$？`,[[T`除以 $\Delta_i$ 是为了让柱子更矮`,T`目的不是好看。`],[T`因为这是概率密度，柱子面积 $p_i\Delta_i=n_i/N$ 才是概率`,T`笔记 2-060：各柱面积之和为 $1$。`],[T`因为 $\Delta_i$ 越大点越多`,T`点数多少由数据决定。`],[T`只在区间等宽时才成立`,T`式 2.241 允许不同宽度。`]],1,T`看读数和图中柱子的面积。`,T`第 1 步拖动平滑参数。`,{lw:-1.4,off:0,n:50}),
 question(T`用 $K/(NV)$ 估计 $p(x_0)$ 时，把 $V$ 取得很小会怎样？`,[[T`估计更准也更稳定`,T`看右图的宽度。`],[T`平均值接近真实值，但每次估计很分散`,T`$V=0.01$ 时标准差 $2.11$，和平均值差不多大。`],[T`估计总是偏大`,T`平均值几乎不偏。`],[T`与 $V$ 无关`,T`$V$ 同时影响偏差和方差。`]],1,T`对比橙线、黑色虚线和右图的宽度。`,T`第 2 步的初始设置。`,{lw:-2,x0:.3,n:50}),
 question(T`高斯核密度估计可以看成什么？`,[[T`一个高斯分布`,T`那是参数方法。`],[T`$N$ 个均值为 $x_n$、方差 $h^2$、系数都为 $\frac1N$ 的高斯的混合`,T`笔记 2-065 的解释。`],[T`$N$ 个方框叠加`,T`那是 Parzen 窗。`],[T`一条拟合数据的多项式`,T`没有多项式。`]],1,T`看青色细线怎样叠成紫线。`,T`第 3 步把 $N$ 调到 $10$。`,{lw:-1.4,n:50}),
 question(T`$N=50$ 时，高斯核的 $h$ 从 $0.005$ 增大到 $0.2$，积分平方误差怎样变化？`,[[T`一直减小`,T`$h=0.2$ 时误差又变大。`],[T`一直增大`,T`$h=0.005$ 时误差最大。`],[T`先减小后增大，最小处在 $h\approx0.05$`,T`U 形曲线，太小锯齿、太大过平。`],[T`不变`,T`看右图的曲线。`]],2,T`看右图。`,T`第 4 步拖动平滑参数。`,{lw:-1.15,n:50}),
 question(T`本页两类数据最优错误率 $0.185$，最近邻（$K=1$）在大量数据下的错误率最多约是多少？`,[[T`$0.185$`,T`最近邻一般达不到最优。`],[T`$0.37$`,T`笔记 2-067：不超过最优的两倍。`],[T`$0.5$`,T`那是瞎猜。`],[T`$0$`,T`两类有重叠，不可能为 $0$。`]],1,T`笔记 2-067 的结论。`,T`第 5 步把 $K$ 设为 $1$，看测试错误率。`,{K:5,n:50})
];
derivations.kde=[['直方图密度',T`P(\text{第 }i\text{ 个区间})\approx\frac{n_i}N=p_i\Delta_i\ \Rightarrow\ p_i=\frac{n_i}{N\Delta_i}`,T`笔记 2-060（第 133 页）：假设区间内密度处处相等。`],['K/N 的均值与方差',T`K\sim\mathrm{Bin}(N,P):\ \mathbb E[K]=NP,\ \mathrm{var}[K]=NP(1-P)\ \Rightarrow\ \mathbb E\Big[\frac KN\Big]=P,\ \allowbreak\mathrm{var}\Big[\frac KN\Big]=\frac{P(1-P)}N`,T`笔记 2-063（第 134–135 页），用到式 (2.11)、(2.12)。`],['K/(NV) 估计',T`P\simeq\frac KN,\quad P=\int_Rp(\mathbf x)\,\mathrm d\mathbf x\simeq p(\mathbf x)V\ \Rightarrow\ \allowbreak p(\mathbf x)\simeq\frac K{NV}`,T`笔记 2-063（第 135 页）：第一个近似要 $N$ 大，第二个要 $R$ 小。`],['Parzen 窗',T`K=\sum_{n=1}^Nk\Big(\frac{\mathbf x-\mathbf x_n}h\Big),\quad V=h^D\ \Rightarrow\ \allowbreak p(\mathbf x)=\frac1N\sum_{n=1}^N\frac1{h^D}k\Big(\frac{\mathbf x-\mathbf x_n}h\Big)`,T`笔记 2-064（第 135–136 页）：$k(\mathbf u)=1$ 当每个 $|u_i|\le\frac12$，否则为 $0$。`],['K 近邻分类',T`p(\mathbf x\mid\mathcal C_k)=\frac{K_k}{N_kV},\ p(\mathbf x)=\frac K{NV},\ p(\mathcal C_k)=\frac{N_k}N\ \Rightarrow\ \allowbreak p(\mathcal C_k\mid\mathbf x)=\frac{K_k}K`,T`书中式 (2.253)–(2.256)，由贝叶斯公式得出；笔记 2-066 用文字说明了这一点。`]];
assemblyConnections.kde=[
 {title:'看测量数据的分布',body:[T`拧紧力矩、间隙等测量值，常先画直方图看是不是单峰。第 1 步提醒：区间太窄会出现假的“多峰”，太宽会把真的双峰（例如两台设备混在一起）抹平；换一下区间起点再看一次更稳妥。`,T`这是一般性建议，未核对。`],more:[['在本页试试',T`第 1 步 $\Delta\approx0.25$ 时只剩 $5$ 个柱子，看不出两个峰。`],['核密度',T`第 3 步的高斯核曲线不受区间起点影响。`]]},
 {title:'样本少时别过度解读局部',body:[T`第 2 步说明：只用一小段范围内的点估计密度，点很少时结果起伏很大。小批量数据里某个区间“特别多”或“特别少”，可能只是抽样波动。`,T`这是对公式的工程解读，未核对。`],more:[['在本页试试',T`第 2 步 $V=0.01$、$N=50$ 时标准差 $2.11$，与平均值差不多大。`],['更多数据',T`$N=1000$ 时标准差明显变小。`]]},
 {title:'用核密度估计做异常检测',body:[T`把正常工况下的测量值做核密度估计，新测量值落在密度很低的地方就提示可能异常。$h$ 太小，正常值也常被判为异常；$h$ 太大，异常值会被“抹”进正常范围。`,T`这是教学推演，未核对。`],more:[['选 h',T`第 4 步的留一法只用正常数据就能选 $h$。`],['计算量',T`每次判断都要用到全部历史数据（笔记 2-068）。`]]},
 {title:'按相似样本判断',body:[T`新零件的多个检测指标与历史合格、不合格零件比较，找最相似的 $K$ 个看多数结论，就是第 5 步的 K 近邻分类。不同指标的单位要先统一缩放，否则距离被数值大的指标主导。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 5 步 $K=1$ 时分界很碎，$K$ 大一些更稳。`],['与概率分类',T`“二分类与 logistic 回归”模块会先学一个模型，K 近邻则直接用数据。`]]},
 {title:'非参数方法的代价',body:[T`非参数方法不用假设分布形状，但要保存全部数据、每次预测都要计算到所有样本的距离（笔记 2-068）。数据量大或指标多时，常改用参数模型，或用 KD 树等结构加速。`,T`这是一般性提醒。`],more:[['高维',T`笔记 2-062：维数高时直方图需要的格子数急剧增加。`],['混合高斯',T`第 3 步的高斯核就是 $N$ 个分量的混合高斯；“高斯混合与 EM”模块用少量分量做同样的事。`]]}
];
// ---- Linear discriminants, the perceptron and the Laplace approximation (PRML notes 4-009 to 4-021 and 4-046 to 4-047, PDF pages 200-220 and 246-249).
// 3x3 (or 4x4) linear solve by Gaussian elimination with partial pivoting.
function lcSolve(A,b){const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let c=0;c<n;c++){let p=c;for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[p][c]))p=r;[M[c],M[p]]=[M[p],M[c]];for(let r=c+1;r<n;r++){const f=M[r][c]/M[c][c];for(let k=c;k<=n;k++)M[r][k]-=f*M[c][k]}}const x=Array(n).fill(0);for(let r=n-1;r>=0;r--){let s=M[r][n];for(let k=r+1;k<n;k++)s-=M[r][k]*x[k];x[r]=s/M[r][r]}return x}
const lcPhi=x=>[1,x[0],x[1]];
// Step 1 data (page setting): two elongated classes (sd 1 along (1, 1), 0.35 across) with means at distance 0.9 on either side of the line x2 = x1, 40 points each; up to 20 extra class-1 points near (7, -2).
function lcLsData(seed,out){const r=rng(seed+8601),D=[],h=Math.SQRT1_2;for(let i=0;i<80;i++){const c=i%2,s=c?1:-1,a=normal(r),b=.35*normal(r);D.push({x:[s*.9*h+a*h+b*h,-s*.9*h+a*h-b*h],c})}const r2=rng(seed+8611);for(let i=0;i<20;i++){const x=[7+.5*normal(r2),-2+.5*normal(r2)];if(i<out)D.push({x,c:1,out:true})}return D}
// Least squares with 1-of-K targets (4.16-4.17): for two classes the boundary y1 = y2 is d . phi = 0 with d = (X^T X)^-1 X^T (t1 - t0).
function lcLeastSq(D){const A=[[0,0,0],[0,0,0],[0,0,0]],b=[0,0,0];for(const p of D){const f=lcPhi(p.x),t=p.c?1:-1;for(let i=0;i<3;i++){b[i]+=f[i]*t;for(let j=0;j<3;j++)A[i][j]+=f[i]*f[j]}}return lcSolve(A,b)}
// Logistic regression by Newton / IRLS (4.99), with a small weight penalty 0.01 |w|^2 / 2 on the slopes so separable data keep a finite answer (page setting).
function lcLogistic(D,lam=.01){let w=[0,0,0];for(let it=0;it<50;it++){const g=[0,lam*w[1],lam*w[2]],H=[[1e-9,0,0],[0,lam,0],[0,0,lam]];for(const p of D){const f=lcPhi(p.x),y=1/(1+Math.exp(-(w[0]*f[0]+w[1]*f[1]+w[2]*f[2]))),s=y*(1-y);for(let i=0;i<3;i++){g[i]+=(y-p.c)*f[i];for(let j=0;j<3;j++)H[i][j]+=s*f[i]*f[j]}}const d=lcSolve(H,g);w=w.map((v,i)=>v-d[i]);if(Math.hypot(...d)<1e-12)break}return w}
const lcErrs=(D,w)=>D.reduce((s,p)=>s+((w[0]+w[1]*p.x[0]+w[2]*p.x[1]>0?1:0)!==p.c?1:0),0);
// Step 2 data (page setting): two classes with the same strongly elongated covariance (sd 2 along (1, 1), 0.2 across), means (-0.6, 0.3) and (0.6, -0.3), 50 points each.
function lcFiData(seed){const r=rng(seed+8631),D=[],u=[Math.SQRT1_2,Math.SQRT1_2],v=[-Math.SQRT1_2,Math.SQRT1_2];for(let i=0;i<100;i++){const c=i%2,m=c?[.6,-.3]:[-.6,.3],a=2*normal(r),b=.2*normal(r);D.push({x:[m[0]+a*u[0]+b*v[0],m[1]+a*u[1]+b*v[1]],c})}return D}
// Class means and within-class scatter S_W (4.28); Fisher direction w proportional to S_W^-1 (m2 - m1) (4.30).
function lcFisher(D){const m=[[0,0],[0,0]],n=[0,0];D.forEach(p=>{m[p.c][0]+=p.x[0];m[p.c][1]+=p.x[1];n[p.c]++});m.forEach((q,c)=>{q[0]/=n[c];q[1]/=n[c]});const S=[[0,0],[0,0]];D.forEach(p=>{const d=[p.x[0]-m[p.c][0],p.x[1]-m[p.c][1]];for(let i=0;i<2;i++)for(let j=0;j<2;j++)S[i][j]+=d[i]*d[j]});const dm=[m[1][0]-m[0][0],m[1][1]-m[0][1]],det=S[0][0]*S[1][1]-S[0][1]*S[1][0],w=[(S[1][1]*dm[0]-S[0][1]*dm[1])/det,(-S[1][0]*dm[0]+S[0][0]*dm[1])/det];return{m,S,dm,w}}
// Fisher criterion J(w) = (m2 - m1)^2 / (s1^2 + s2^2) (4.25-4.26) for the unit direction at angle th (degrees), and training errors with the threshold midway between the projected means.
function lcJ(D,F,th){const w=[Math.cos(th*PI/180),Math.sin(th*PI/180)],a=w[0]*F.dm[0]+w[1]*F.dm[1],sw=w[0]*(F.S[0][0]*w[0]+F.S[0][1]*w[1])+w[1]*(F.S[1][0]*w[0]+F.S[1][1]*w[1]);const p0=w[0]*F.m[0][0]+w[1]*F.m[0][1],p1=w[0]*F.m[1][0]+w[1]*F.m[1][1],y0=(p0+p1)/2,s=p1>p0?1:-1;const err=D.reduce((e,p)=>e+(((w[0]*p.x[0]+w[1]*p.x[1]-y0)*s>0?1:0)!==p.c?1:0),0);return{J:a*a/sw,err,w,y0,p0,p1}}
const lcAng=v=>{let a=Math.atan2(v[1],v[0])*180/PI;if(a>90)a-=180;if(a<=-90)a+=180;return a};
// Step 3 data (page setting): 30 points labelled by the side of the line x2 = 0.6 x1 + 0.3, keeping only points at least 0.25 from it, so the set is linearly separable.
function lcPcData(seed){const r=rng(seed+8701),D=[];while(D.length<30){const x=[1.1*normal(r),1.1*normal(r)],d=(x[1]-.6*x[0]-.3)/Math.hypot(.6,1);if(Math.abs(d)>=.25)D.push({x,c:d>0?1:0})}return D}
// Sequential perceptron (4.55) with eta = 1, t = +1 / -1, cycling through the points in order; records each update. phi is (1, x1, x2) or, with sq, (1, x1, x2, x1 x2).
function lcPerceptron(D,w0,maxU,sq=false){const phi=x=>sq?[1,x[0],x[1],x[0]*x[1]]:lcPhi(x),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),err=w=>D.reduce((s,p)=>s+(dot(w,phi(p.x))*(p.c?1:-1)>0?0:1),0);let w=w0.slice();const hist=[{w:w.slice(),n:-1,err:err(w)}];let i=0,clean=0;while(hist.length-1<maxU&&clean<D.length){const p=D[i%D.length],t=p.c?1:-1,f=phi(p.x);if(dot(w,f)*t<=0){w=w.map((v,k)=>v+t*f[k]);hist.push({w:w.slice(),n:i%D.length,err:err(w)});clean=0}else clean++;i++}return{hist,converged:clean>=D.length}}
// Novikoff bound (R / gamma)^2 with augmented phi = (1, x1, x2): R = max |phi|, gamma = max over unit w of min t w . phi (grid search plus local refinement; any separating w gives a valid bound).
function lcNovikoff(D){const F=D.map(p=>{const f=lcPhi(p.x),t=p.c?1:-1;return f.map(v=>v*t)}),R=Math.max(...D.map(p=>Math.hypot(1,p.x[0],p.x[1]))),marg=(a,b)=>{const w=[Math.cos(a)*Math.cos(b),Math.cos(a)*Math.sin(b),Math.sin(a)];return Math.min(...F.map(f=>f[0]*w[0]+f[1]*w[1]+f[2]*w[2]))};let best={g:-1e9,a:0,b:0};for(let i=0;i<=90;i++)for(let j=0;j<180;j++){const a=-PI/2+PI*i/90,b=2*PI*j/180,g=marg(a,b);if(g>best.g)best={g,a,b}}
 let st=PI/90;for(let k=0;k<40;k++){let imp=false;for(const [da,db] of[[st,0],[-st,0],[0,st],[0,-st]]){const g=marg(best.a+da,best.b+db);if(g>best.g){best={g,a:best.a+da,b:best.b+db};imp=true}}if(!imp)st/=2}return{R,gamma:best.g,bound:(R/best.g)**2}}
// Step 4 data (page setting): XOR, four clusters at (+-1, +-1) with sd 0.35, 10 points each; class 1 where x1 x2 > 0.
function lcXorData(seed){const r=rng(seed+8721),D=[];for(let i=0;i<40;i++){const s=[[1,1],[-1,-1],[1,-1],[-1,1]][i%4],x=[s[0]+.35*normal(r),s[1]+.35*normal(r)];D.push({x,c:s[0]*s[1]>0?1:0})}return D}
// Laplace approximation (4.125-4.135) of p(z) proportional to exp(-z^2 / 2) sigma(k z + 4) (figure 4.14 uses k = 20).
const lcLnF=(z,k)=>{const a=k*z+4;return -z*z/2-(a>0?Math.log1p(Math.exp(-a)):-a+Math.log1p(Math.exp(a)))};
function lcLaplace(k){const sg=a=>1/(1+Math.exp(-a));let z=0;for(let i=0;i<100;i++){const s=sg(k*z+4),g=-z+k*(1-s),h=-1-k*k*s*(1-s),d=g/h;z-=d;if(Math.abs(d)<1e-14)break}const s=sg(k*z+4),A=1+k*k*s*(1-s);let Z=0,m1=0,m2=0;const n=40000,a=-10,dz=20/n;for(let i=0;i<n;i++){const x=a+(i+.5)*dz,p=Math.exp(lcLnF(x,k))*dz;Z+=p;m1+=p*x;m2+=p*x*x}const mean=m1/Z;return{z0:z,A,Z,ZL:Math.exp(lcLnF(z,k))*Math.sqrt(2*PI/A),mean,sd:Math.sqrt(m2/Z-mean*mean)}}
const lcCache=new Map();
function lcCached(key,fn){if(lcCache.has(key))return lcCache.get(key);const v=fn();if(lcCache.size>30)lcCache.delete(lcCache.keys().next().value);lcCache.set(key,v);return v}
const LC_W0=[0,1,0],LC_U=60;
const lcPc=seed=>lcCached('pc'+seed,()=>{const D=lcPcData(seed);return{D,P:lcPerceptron(D,LC_W0,1000),N:lcNovikoff(D)}});
const lcXor=seed=>lcCached('xor'+seed,()=>{const D=lcXorData(seed);return{D,raw:lcPerceptron(D,[0,0,0],LC_U),sq:lcPerceptron(D,[0,0,0,0],LC_U,true)}});
// Segment of the line w0 + w1 x + w2 y = 0 across the box (clipped by the caller).
function lcLine(w,X,Y,x0,x1,y0,y1,col,width,dash){if(Math.hypot(w[1],w[2])<1e-12)return '';if(Math.abs(w[2])>=Math.abs(w[1])){const f=x=>-(w[0]+w[1]*x)/w[2];return polyline([[X(x0),Y(f(x0))],[X(x1),Y(f(x1))]],col,width,dash)}const g=y=>-(w[0]+w[2]*y)/w[1];return polyline([[X(g(y0)),Y(y0)],[X(g(y1)),Y(y1)]],col,width,dash)}
// Panel ranges with equal scale on both axes, centred on (cx, cy) and covering at least the half-widths hx, hy.
function lcEqual(px,py,pw,ph,cx,cy,hx,hy){const w=pw-54,h=ph-66,s=Math.min(w/(2*hx),h/(2*hy));return[cx-w/(2*s),cx+w/(2*s),cy-h/(2*s),cy+h/(2*s)]}
function lcPlot(){
 const p=current(),step=state.step,seed=state.seed,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const pts=(D,X,Y,r=3.2)=>D.map(q=>dot(fmt(X(q.x[0]),1),fmt(Y(q.x[1]),1),r,q.c?orange:blue,.9)).join('');
 const ring=(q,X,Y,r,col,w=1.6)=>'<circle cx="'+fmt(X(q.x[0]),1)+'" cy="'+fmt(Y(q.x[1]),1)+'" r="'+r+'" fill="none" stroke="'+col+'" stroke-width="'+w+'"/>';
 let f,h,legend='',r;
 if(step===0){
  const out=Math.round(p.out),D=lcLsData(seed,out),a=lcLeastSq(D),b=lcLogistic(D);
  f=frame(-4,9,-5,4.5,T`x_1`,T`x_2`,true);const {X,Y}=f;const bx=[-20,20,-20,20];
  h=f.h+'<g clip-path="url(#plot-clip)">'+pts(D,X,Y)+D.filter(q=>q.out).map(q=>ring(q,X,Y,5.5,orange,1.2)).join('')+lcLine(a,X,Y,...bx,purple,2.6)+lcLine(b,X,Y,...bx,teal,2.4,'8 5')+'</g>';
  legend=legendItem('第一类',blue,'point')+legendItem('第二类（圈出的是额外加入的远处点）',orange,'point')+legendItem('最小二乘的分界线',purple)+legendItem('logistic 回归的分界线',teal,'dashed');
  r=readout('额外加入的远处点',String(out))+readout('训练点被分错的个数：最小二乘 / logistic',T`${lcErrs(D,a)}\ /\ ${lcErrs(D,b)}`)+readout('分界线法向的角度：最小二乘 / logistic',T`${fmt(lcAng([a[1],a[2]]),1)}^\circ\ /\ ${fmt(lcAng([b[1],b[2]]),1)}^\circ`);
  return{f,h,legend,r};
 }
 if(step===1){
  const D=lcFiData(seed),F=lcFisher(D),th=p.ang,Jc=lcJ(D,F,th),af=lcAng(F.w),Jf=lcJ(D,F,af);
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const rg=lcEqual(0,0,pw,H,0,0,4.2,4.2),A=panelFrame(0,0,pw,H,rg[0],rg[1],rg[2],rg[3],'x₁','数据与投影方向 w','lc-clip-a');
  const w=Jc.w,c0=[w[0]*Jc.y0,w[1]*Jc.y0],L=9;
  h+=A.h+'<g clip-path="'+A.clip+'">'+polyline([[A.X(-L*Math.cos(af*PI/180)),A.Y(-L*Math.sin(af*PI/180))],[A.X(L*Math.cos(af*PI/180)),A.Y(L*Math.sin(af*PI/180))]],teal,1.4,'5 4')+polyline([[A.X(-L*w[0]),A.Y(-L*w[1])],[A.X(L*w[0]),A.Y(L*w[1])]],muted,1.4)+pts(D,A.X,A.Y,2.6)+polyline([[A.X(c0[0]-L*w[1]),A.Y(c0[1]+L*w[0])],[A.X(c0[0]+L*w[1]),A.Y(c0[1]-L*w[0])]],purple,2.4)+polyline([[A.X(0),A.Y(0)],[A.X(2.2*w[0]),A.Y(2.2*w[1])]],ink,2.6)+dot(fmt(A.X(2.2*w[0]),1),fmt(A.Y(2.2*w[1]),1),4,ink)+'</g>';
  const nb=40,lo=-5,hi=5,bw=(hi-lo)/nb,cnt=[Array(nb).fill(0),Array(nb).fill(0)];D.forEach(q=>{const y=w[0]*q.x[0]+w[1]*q.x[1],k=Math.floor((y-lo)/bw);if(k>=0&&k<nb)cnt[q.c][k]++});const top=Math.max(12,...cnt[0],...cnt[1])*1.1;
  const B=panelFrame(pw+gap,0,pw,H,lo,hi,0,top,'投影 y = wᵀx','投影后两类的直方图','lc-clip-b');h+=B.h+'<g clip-path="'+B.clip+'">';
  [0,1].forEach(c=>cnt[c].forEach((v,k)=>{if(v)h+='<rect x="'+fmt(B.X(lo+k*bw)+.5,2)+'" y="'+fmt(B.Y(v),2)+'" width="'+fmt(B.X(lo+bw)-B.X(lo)-1,2)+'" height="'+fmt(B.Y(0)-B.Y(v),2)+'" fill="'+(c?orange:blue)+'" fill-opacity=".5"/>'}));
  h+=polyline([[B.X(Jc.y0),B.Y(0)],[B.X(Jc.y0),B.Y(top)]],purple,2.2)+'</g>';
  legend=legendItem(T`投影方向 $\mathbf w$`,ink)+legendItem('按投影中点分类的分界线',purple)+legendItem('Fisher 方向',teal,'dashed')+legendItem('两类数据',blue,'point');
  r=readout(T`方向角 $\theta$ / Fisher 准则 $J(\mathbf w)$`,T`${fmt(th,0)}^\circ\ /\ ${fmt(Jc.J,3)}`)+readout('按中点阈值分错的点（共 100 个）',String(Jc.err))+readout(T`Fisher 方向 $\theta^*$ / $J$`,T`${fmt(af,1)}^\circ\ /\ ${fmt(Jf.J,3)}`);
  return{f,h,legend,r};
 }
 if(step===2){
  const {D,P,N}=lcPc(seed),k=Math.min(Math.round(p.t),P.hist.length-1),cur=P.hist[k],prev=k>0?P.hist[k-1]:null;
  f=frame(-3.2,3.2,-3.2,3.2,T`x_1`,T`x_2`,true);const {X,Y}=f;const bx=[-20,20,-20,20],w=cur.w,mis=D.filter(q=>(w[0]+w[1]*q.x[0]+w[2]*q.x[1])*(q.c?1:-1)<=0);
  h=f.h+'<g clip-path="url(#plot-clip)">'+(prev?lcLine(prev.w,X,Y,...bx,muted,1.6,'6 4'):'')+lcLine(w,X,Y,...bx,purple,2.6)+pts(D,X,Y,3.6)+mis.map(q=>ring(q,X,Y,7,red)).join('')+(k>0?ring(D[cur.n],X,Y,11,ink,2.2):'');
  const nx=Math.hypot(w[1],w[2]),cx=-w[0]*w[1]/(nx*nx),cy=-w[0]*w[2]/(nx*nx);h+=polyline([[X(cx),Y(cy)],[X(cx+.8*w[1]/nx),Y(cy+.8*w[2]/nx)]],purple,2)+dot(fmt(X(cx+.8*w[1]/nx),1),fmt(Y(cy+.8*w[2]/nx),1),3.5,purple)+'</g>';
  legend=legendItem(T`第 $${k}$ 次更新后的分界线（短线指向判为第二类的一侧）`,purple)+(prev?legendItem('上一次的分界线',muted,'dashed'):'')+legendItem('红圈：当前分错的点',red)+(k>0?legendItem('黑圈：这次用来更新的点',ink):'');
  r=readout(T`更新次数 / 当前分错的点（共 ${D.length} 个）`,T`${k}\ /\ ${mis.length}`)+readout('全部分对共需更新',String(P.hist.length-1))+readout(T`收敛定理的上界 $(R/\gamma)^2$`,fmt(N.bound,1));
  return{f,h,legend,r};
 }
 if(step===3){
  const {D,raw,sq}=lcXor(seed),k=Math.min(Math.round(p.t),raw.hist.length-1),w=raw.hist[k].w;
  f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
  const rg=lcEqual(0,0,pw,H,0,0,2.2,2.2),A=panelFrame(0,0,pw,H,rg[0],rg[1],rg[2],rg[3],'x₁','异或数据：第 '+k+' 次更新后','lc-clip-a');
  h+=A.h+'<g clip-path="'+A.clip+'">'+lcLine(w,A.X,A.Y,-20,20,-20,20,purple,2.4)+pts(D,A.X,A.Y,3)+D.filter(q=>(w[0]+w[1]*q.x[0]+w[2]*q.x[1])*(q.c?1:-1)<=0).map(q=>ring(q,A.X,A.Y,6,red,1.2)).join('')+'</g>';
  const B=panelFrame(pw+gap,0,pw,H,0,LC_U,0,40,'更新次数','分错的点数（共 40 个）','lc-clip-b');
  h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(raw.hist.map((q,i)=>[B.X(i),B.Y(q.err)]),blue,2)+polyline(sq.hist.map((q,i)=>[B.X(i),B.Y(q.err)]).concat(sq.converged?[[B.X(LC_U),B.Y(0)]]:[]),purple,2.4)+polyline([[B.X(k),B.Y(0)],[B.X(k),B.Y(40)]],muted,1.2,'4 4')+dot(fmt(B.X(k),1),fmt(B.Y(raw.hist[k].err),1),4.5,blue)+'</g>';
  legend=legendItem(T`特征 $(1,x_1,x_2)$：直线分界`,blue)+legendItem(T`加上特征 $x_1x_2$ 后`,purple)+legendItem('红圈：当前分错的点',red);
  r=readout('当前分错的点（直线分界）',String(raw.hist[k].err))+readout(T`前 ${LC_U} 次更新中最少分错`,String(Math.min(...raw.hist.map(q=>q.err))))+readout(T`加上 $x_1x_2$ 后全部分对所需更新`,sq.converged?String(sq.hist.length-1):'未收敛');
  return{f,h,legend,r};
 }
 // Step 4: Laplace approximation of p(z) proportional to exp(-z^2 / 2) sigma(k z + 4).
 const k=Math.round(p.k),L=lcCached('lap'+k,()=>lcLaplace(k)),zs=Array.from({length:401},(_,i)=>-2+6*i/400),pz=zs.map(z=>Math.exp(lcLnF(z,k))/L.Z),qz=zs.map(z=>Math.sqrt(L.A/(2*PI))*Math.exp(-L.A*(z-L.z0)**2/2));
 f=frame(0,1,0,1,'','');const W=f.W,H=f.H,gap=14,pw=(W-gap)/2;h='';
 const top=Math.max(...pz,...qz)*1.12,A=panelFrame(0,0,pw,H,-2,4,0,top,'z','密度','lc-clip-a'),nl=zs.map((z,i)=>-Math.log(pz[i])),nq=zs.map(z=>-Math.log(Math.sqrt(L.A/(2*PI)))+L.A*(z-L.z0)**2/2),B=panelFrame(pw+gap,0,pw,H,-2,4,0,8,'z','负对数密度 −ln p','lc-clip-b');
 h+=A.h+'<g clip-path="'+A.clip+'">'+polyline(zs.map((z,i)=>[A.X(z),A.Y(pz[i])]),orange,2.6)+polyline(zs.map((z,i)=>[A.X(z),A.Y(qz[i])]),purple,2.4,'8 5')+polyline([[A.X(L.z0),A.Y(0)],[A.X(L.z0),A.Y(top)]],purple,1.2,'3 4')+polyline([[A.X(L.mean),A.Y(0)],[A.X(L.mean),A.Y(top)]],orange,1.2,'3 4')+'</g>';
 h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(zs.map((z,i)=>[B.X(z),B.Y(Math.min(20,nl[i]))]),orange,2.6)+polyline(zs.map((z,i)=>[B.X(z),B.Y(Math.min(20,nq[i]))]),purple,2.4,'8 5')+'</g>';
 legend=legendItem(T`$p(z)\propto e^{-z^2/2}\sigma(${k}z+4)$`,orange)+legendItem('拉普拉斯近似的高斯 q(z)',purple,'dashed')+legendItem('细虚线：众数（紫）与均值（橙）',muted,'dashed');
 r=readout(T`众数 $z_0$ / 真实均值`,T`${fmt(L.z0,3)}\ /\ ${fmt(L.mean,3)}`)+readout(T`近似标准差 $A^{-1/2}$ / 真实标准差`,T`${fmt(1/Math.sqrt(L.A),3)}\ /\ ${fmt(L.sd,3)}`)+readout(T`归一化常数 $Z$：近似 / 真实`,T`${fmt(L.ZL,3)}\ /\ ${fmt(L.Z,3)}`);
 return{f,h,legend,r};
}
defaults.lincls={out:0,ang:-12,t:0,k:20};
topics.lincls={name:'线性判别、感知机与拉普拉斯近似',source:'PDF 第 200–220、246–249 页',steps:['最小二乘分类怕远处的点','Fisher：投影后分得最开','感知机：一次改一个错','直线分不开：异或','拉普拉斯近似：用高斯代替'],};
state.params.lincls=structuredClone(defaults.lincls);
controlSpecs.lincls=[['out','额外的远处点（第 1 步）',0,20,1,0,''],['ang','投影方向角 $\\theta$（第 2 步）',-90,90,1,0,'deg'],['t','感知机更新次数（第 3、4 步）',0,60,1,0,''],['k','$\\sigma(kz+4)$ 中的 $k$（第 5 步）',0,40,1,0,'']];
presetBank.lincls=[['第 1 步：加 10 个远处点',{out:10}],['第 2 步：Fisher 方向附近',{ang:-44}],['第 5 步：书中图 4.14（k = 20）',{k:20}]];
lessons.lincls=[
 {title:'最小二乘分类怕远处的点',p:[T`回归里最常用最小二乘，能不能直接拿来分类？笔记 4-009（第 200–203 页）：把类别写成 1-of-K 的目标向量，用最小二乘求线性函数 $\mathbf y(\mathbf x)=\widetilde{\mathbf W}^{\mathsf T}\tilde{\mathbf x}$，哪一维最大就判为哪类。两类时分界线就是两个输出相等的地方。`,T`笔记 4-011（第 205 页）指出它的一个严重问题：对远处的点很敏感（书中图 4.4）。图中右边加入的橙色点明明在正确的一侧、离分界线很远，本来不该影响分类，但平方误差会惩罚“分得太对”的点（输出远大于目标值 $1$），于是紫色分界线被拉着转，开始分错原来的点。青色虚线是 logistic 回归，几乎不动。`],example:{title:'例子：两类各 40 个点',p:[T`没有远处点时，两种方法各分错 $1$ 个点，分界线法向的角度分别是 $-49.8^\circ$ 和 $-52.2^\circ$。加入 $5$ 个远处点，最小二乘分错 $5$ 个、角度转到 $-72.2^\circ$；加入 $20$ 个，分错 $10$ 个、角度 $-81.0^\circ$。`,T`logistic 回归始终只分错 $1$ 个，角度一直是 $-52.2^\circ$：远处的点已经被判得很有把握，对它的梯度几乎为 $0$。笔记 4-010 还指出最小二乘的输出加起来等于 $1$，但不保证在 $0$ 到 $1$ 之间，所以不能当概率。`]},eq:[T`E_D(\widetilde{\mathbf W})=\frac12\sum_{n=1}^N\lVert\mathbf y(\mathbf x_n)-\mathbf t_n\rVert^2`,T`\widetilde{\mathbf W}=(\widetilde{\mathbf X}^{\mathsf T}\widetilde{\mathbf X})^{-1}\widetilde{\mathbf X}^{\mathsf T}\mathbf T`],terms:[T`笔记 4-009–4-011（第 200–205 页），书中式 (4.14)–(4.17) 与图 4.4。两类数据与远处点的位置是本页设定；logistic 回归加了很小的权重惩罚 $0.01\lVert\mathbf w\rVert^2/2$，避免完全可分时参数发散（见“二分类与 logistic 回归”模块）。`],try:T`把“额外的远处点”从 $0$ 拖到 $20$，看紫线怎样转动、分错的点怎样增加，而青色虚线不动。`,deeper:T`笔记 4-011 的解释：最小二乘相当于假设目标服从高斯分布，而二值目标显然不是高斯的，所以它在分类上表现差。笔记 4-015 证明：两类时如果把目标值改成 $N/N_1$ 和 $-N/N_2$，最小二乘的方向正好是下一步的 Fisher 方向；本页两类都是 $40$ 个点，$\pm1$ 与之成比例，没有远处点时紫线的方向就是 Fisher 方向。`},
 {title:'Fisher：投影后分得最开',p:[T`Fisher 判别先把二维的点投影到一个方向 $\mathbf w$ 上，变成一维的数 $y=\mathbf w^{\mathsf T}\mathbf x$，再在这条线上分类（笔记 4-014，第 209 页）。哪个方向最好？笔记 4-012（第 206–207 页）：只让两类中心的投影离得最远是不够的，当各类数据是“斜的长条”（协方差强烈非对角）时，这个方向上两类会大量重叠（书中图 4.6 左）。`,T`所以 Fisher 准则同时要求类间距离大、类内分散小：$J(\mathbf w)=\frac{(m_2-m_1)^2}{s_1^2+s_2^2}$。笔记 4-013（第 208–209 页）求导得到最优方向 $\mathbf w\propto\mathbf S_W^{-1}(\mathbf m_2-\mathbf m_1)$。右图是当前方向上两类投影的直方图，拖动角度，看两堆什么时候分得最开。`],example:{title:'例子：两个斜长条，各 50 个点',p:[T`两类中心连线的方向约是 $-12^\circ$（本步初始值）：$J=0.024$，按投影中点分类会分错 $20$ 个点。Fisher 方向是 $-44.1^\circ$：$J=0.471$，一个都不错，虽然这时两类中心的投影距离并不是最大。`,T`$\theta=0^\circ$（只看 $x_1$）时 $J=0.014$、分错 $25$ 个；$\theta=45^\circ$ 沿着长条方向投影，$J=0.002$、分错 $37$ 个，两类几乎完全重叠。`]},eq:[T`J(\mathbf w)=\frac{\mathbf w^{\mathsf T}\mathbf S_B\mathbf w}{\mathbf w^{\mathsf T}\mathbf S_W\mathbf w}`,T`\mathbf w\propto\mathbf S_W^{-1}(\mathbf m_2-\mathbf m_1)`],terms:[T`笔记 4-012–4-014（第 206–209 页），书中式 (4.21)–(4.30) 与图 4.6。$\mathbf S_W=\sum_k\sum_{n\in\mathcal C_k}(\mathbf x_n-\mathbf m_k)(\mathbf x_n-\mathbf m_k)^{\mathsf T}$。数据是本页设定；“按投影中点分类”是笔记 4-014 说的最简单的阈值做法之一。`],try:T`从 $-12^\circ$ 慢慢拖到 $-44^\circ$，看右图两堆直方图从重叠到分开；再拖到 $45^\circ$，看它们完全叠在一起。`,deeper:T`笔记 4-013：若 $\mathbf S_W$ 是各向同性的对角阵（每类都是圆形分布），Fisher 方向就等于中心连线方向。多类时（笔记 4-016–4-018）投影维数最多是 $K-1$，因为 $\mathbf S_B$ 的秩最多为 $K-1$。`},
 {title:'感知机：一次改一个错',p:[T`感知机用 $y=f(\mathbf w^{\mathsf T}\boldsymbol\phi(\mathbf x))$ 分类，$f$ 是阶跃函数，输出 $+1$ 或 $-1$。笔记 4-019（第 216–218 页）：直接最小化“分错的个数”不行，它对 $\mathbf w$ 是分段常数，梯度处处为 $0$ 或不存在。改为最小化 $E_P(\mathbf w)=-\sum_{n\in\mathcal M}\mathbf w^{\mathsf T}\boldsymbol\phi_nt_n$（只对分错的点求和），它是分段线性的，可以用梯度更新。`,T`笔记 4-020（第 218–219 页）对照书中图 4.7：逐个检查样本，分对了不动；分错了就把 $\mathbf w$ 加上（或减去）这个点的 $\boldsymbol\phi_n$。每次只保证这一个点“错得轻一些”，其他点可能反而被改错。图中黑圈是这次用来更新的点，红圈是更新后仍分错的点。`],example:{title:'例子：30 个可分的点',p:[T`从竖直分界线开始（$\mathbf w=(0,1,0)$），每次更新后分错的点数是 $26\to15\to3\to9\to5\to5\to0$：第 $3$ 次更新后反而从 $3$ 个变成 $9$ 个，正是笔记说的情况。共更新 $6$ 次全部分对。`,T`Novikoff 定理（笔记第 219 页）：数据线性可分时，更新次数不超过 $(R/\gamma)^2$。这里 $R=3.35$ 是最远点的长度（含常数项），$\gamma=0.370$ 是所有点到一条最好的分界线的最小距离（本页数值搜索），上界是 $81.9$，实际只用了 $6$ 次。`]},eq:[T`E_P(\mathbf w)=-\sum_{n\in\mathcal M}\mathbf w^{\mathsf T}\boldsymbol\phi_nt_n`,T`\mathbf w^{(\tau+1)}=\mathbf w^{(\tau)}+\eta\,\boldsymbol\phi_nt_n`],terms:[T`笔记 4-019、4-020（第 216–220 页），书中式 (4.52)–(4.55) 与图 4.7。$\eta=1$，$\boldsymbol\phi=(1,x_1,x_2)$。数据、初始 $\mathbf w$ 和检查顺序是本页设定。笔记第 220 页把 $y_i$ 说成“被感知机分类的结果”，在定理中它应是真实类别。`],try:T`把“感知机更新次数”从 $0$ 一格一格拖到 $6$，看每次是哪个点（黑圈）把分界线拉过去、红圈怎样变化。`,deeper:T`可分时通常有很多条分界线都能分对，感知机最后停在哪一条取决于初始值和检查顺序（笔记 4-020）；它不会去找“最好”的那条。支持向量机模块讲的就是怎样选间隔最大的那条。`},
 {title:'直线分不开：异或',p:[T`如果数据本身线性不可分，感知机永远不会收敛（笔记 4-020，第 220 页）。笔记 4-021（第 220 页）讲了历史上著名的批评：Minsky 指出感知机解决不了“异或”问题。四团点按“同号为一类、异号为另一类”分布，任何一条直线都分不开。`,T`左图是只用 $(1,x_1,x_2)$ 的感知机：分界线不停地跳，分错的点数在右图的蓝线上来回震荡，始终降不到 $0$。如果给它加一个特征 $x_1x_2$（紫线），在新的特征空间里两类就能用“平面”分开，几次更新就全部分对。这就是固定基函数的作用，也是多层网络能解决异或的原因。`],example:{title:'例子：四团各 10 个点',p:[T`只用直线时，前 $60$ 次更新里分错的点数在 $11$ 到 $30$ 之间震荡，最少也有 $11$ 个，永远不会停。`,T`加上 $x_1x_2$ 后，分错的点数是 $40\to7\to8\to2\to1\to1\to0$，共 $6$ 次更新就全部分对。`]},eq:[T`\boldsymbol\phi(\mathbf x)=(1,x_1,x_2)\ \to\ (1,x_1,x_2,x_1x_2)`],terms:[T`笔记 4-020、4-021（第 220 页）。异或数据与 $x_1x_2$ 特征是本页设定；笔记说“多层感知机能轻松解决”，这里用一个手工特征演示同样的道理。`],try:T`拖动“感知机更新次数”，看左图的分界线怎样来回跳；对比右图蓝线和紫线。`,deeper:T`实际中会遇到一个困惑（笔记 4-020）：感知机迟迟不收敛，是因为数据本来不可分，还是只是收敛太慢？只看训练过程无法区分。不可分时常改用 logistic 回归等有概率解释、总能收敛的方法。`},
 {title:'拉普拉斯近似：用高斯代替',p:[T`贝叶斯方法常要对后验积分，但很多后验没有解析形式（笔记 4-046，第 246 页）。拉普拉斯近似用一个高斯 $q(z)$ 去近似 $p(z)=f(z)/Z$：先找到 $p$ 的众数 $z_0$（$f'(z_0)=0$），在那里把 $\ln f$ 展开到二阶，$\ln f(z)\approx\ln f(z_0)-\frac A2(z-z_0)^2$，其中 $A=-\frac{\mathrm d^2}{\mathrm dz^2}\ln f\big|_{z_0}$。于是 $q(z)=\mathcal N(z\mid z_0,A^{-1})$。`,T`笔记 4-046、4-047（第 247–249 页）：只需求驻点和二阶导，不用积分；而且顺便给出 $Z\approx f(z_0)\sqrt{2\pi/A}$。$A$ 必须大于 $0$（$z_0$ 是极大值）。右图看得最清楚：拉普拉斯近似就是在峰顶用一条抛物线贴住 $-\ln p$。`],example:{title:'例子：书中图 4.14，k = 20',p:[T`$p(z)\propto e^{-z^2/2}\sigma(20z+4)$ 是偏斜的：众数 $z_0=0.077$，但真实均值是 $0.673$。近似的标准差 $0.627$，真实标准差 $0.643$；近似的归一化常数 $1.561$，真实值 $1.451$。`,T`$k=0$ 时 $\sigma(4)$ 是常数，$p$ 本身就是高斯，近似完全准确（$Z$ 都是 $2.462$）。$k=5$ 时偏斜较轻，均值 $0.365$、众数 $0.065$，$Z$ 为 $2.147$ 对 $1.941$。`]},eq:[T`A=-\frac{\mathrm d^2}{\mathrm dz^2}\ln f(z)\Big|_{z=z_0}`,T`q(z)=\Big(\frac A{2\pi}\Big)^{1/2}\exp\Big\{-\frac A2(z-z_0)^2\Big\}`,T`Z\simeq f(z_0)\sqrt{2\pi/A}`],terms:[T`笔记 4-046、4-047（第 246–249 页），书中式 (4.125)–(4.135) 与图 4.14。真实均值、标准差和 $Z$ 用数值积分算出，是本页的核对方法。`],try:T`在“更多参数”里把 $k$ 从 $0$ 拖到 $40$，看橙色曲线越来越偏斜，紫色高斯仍然对准峰顶，而均值（橙色细虚线）离峰顶越来越远。`,deeper:T`笔记 4-047 总结了适用条件：$p$ 最好单峰、在众数两侧对称；变量要取遍整个实数轴，否则先变换（例如用 $\ln\tau$ 代替 $\tau\ge0$）；数据越多，后验越接近高斯，近似越好。笔记 4-048 用同样的办法近似模型证据，进而得到 BIC。`}
];
quizBank.lincls=[
 question(T`为什么在正确一侧、离分界线很远的点会让最小二乘分类变差？`,[[T`因为这些点被分错了`,T`它们在正确的一侧。`],[T`平方误差也惩罚“分得太对”的点，分界线被拉着转`,T`输出远大于目标值 $1$ 也会产生很大的误差。`],[T`因为点数变多了`,T`logistic 回归也看到了同样多的点。`],[T`最小二乘不能用于两类`,T`可以用，只是效果差。`]],1,T`对比紫线和青色虚线。`,T`第 1 步拖动“额外的远处点”。`,{out:0}),
 question(T`两类都是斜长条时，Fisher 方向和两类中心连线方向相比？`,[[T`完全相同`,T`只在每类都是圆形分布时相同。`],[T`Fisher 方向投影后中心距离最大`,T`那是中心连线方向。`],[T`Fisher 方向同时考虑类内分散，投影后两类重叠更少`,T`本例 $J$ 从 $0.024$ 升到 $0.471$。`],[T`Fisher 方向总是水平的`,T`由 $\mathbf S_W^{-1}(\mathbf m_2-\mathbf m_1)$ 决定。`]],2,T`看右图直方图和读数中的 $J$。`,T`第 2 步从 $-12^\circ$ 拖到 $-44^\circ$。`,{ang:-12}),
 question(T`感知机用一个分错的点更新 $\mathbf w$ 后，下面哪句话正确？`,[[T`分错的点数一定减少`,T`本例第 3 次更新后从 $3$ 个变成 $9$ 个。`],[T`只保证这个点错得轻一些，其他点可能被改错`,T`笔记 4-020 的说法。`],[T`所有点都会分对`,T`通常要更新多次。`],[T`$\mathbf w$ 不变`,T`分错时一定会改。`]],1,T`一格一格拖动更新次数，看红圈。`,T`第 3 步的初始设置。`,{t:0}),
 question(T`异或数据上，只用 $(1,x_1,x_2)$ 的感知机会怎样？`,[[T`几次就收敛`,T`那是加上 $x_1x_2$ 之后。`],[T`永远不会收敛，分错的点数来回震荡`,T`线性不可分时感知机不会停。`],[T`分错的点数单调下降到 $0$`,T`看右图蓝线。`],[T`会自动加入新特征`,T`特征是固定的。`]],1,T`看右图蓝线。`,T`第 4 步拖动更新次数。`,{t:0}),
 question(T`拉普拉斯近似的高斯中心放在哪里？`,[[T`$p(z)$ 的均值`,T`本例均值 $0.673$，高斯中心在 $0.077$。`],[T`$p(z)$ 的众数（峰顶）`,T`在众数处做二阶展开。`],[T`$z=0$`,T`只是本例众数恰好接近 $0$。`],[T`$p(z)$ 的中位数`,T`不是。`]],1,T`看左图两条细虚线。`,T`第 5 步，$k=20$。`,{k:20})
];
derivations.lincls=[['最小二乘的解',T`\frac{\partial E_D}{\partial\widetilde{\mathbf W}}=\widetilde{\mathbf X}^{\mathsf T}(\widetilde{\mathbf X}\widetilde{\mathbf W}-\mathbf T)=0\ \Rightarrow\ \allowbreak\widetilde{\mathbf W}=(\widetilde{\mathbf X}^{\mathsf T}\widetilde{\mathbf X})^{-1}\widetilde{\mathbf X}^{\mathsf T}\mathbf T`,T`笔记 4-009（第 201–203 页），用迹的求导公式。`],['Fisher 方向',T`\frac{\partial J}{\partial\mathbf w}=0\ \Rightarrow\ (\mathbf w^{\mathsf T}\mathbf S_B\mathbf w)\mathbf S_W\mathbf w=(\mathbf w^{\mathsf T}\mathbf S_W\mathbf w)\mathbf S_B\mathbf w\ \Rightarrow\ \allowbreak\mathbf w\propto\mathbf S_W^{-1}(\mathbf m_2-\mathbf m_1)`,T`笔记 4-013（第 208–209 页）：两个二次型是标量，$\mathbf S_B\mathbf w$ 总在 $\mathbf m_2-\mathbf m_1$ 方向上。`],['感知机准则的梯度',T`E_P(\mathbf w)=-\sum_{n\in\mathcal M}\mathbf w^{\mathsf T}\boldsymbol\phi_nt_n,\quad\nabla E_P=-\sum_{n\in\mathcal M}\boldsymbol\phi_nt_n\ \Rightarrow\ \allowbreak\mathbf w\leftarrow\mathbf w+\eta\boldsymbol\phi_nt_n`,T`笔记 4-019（第 217–218 页）：逐个样本更新，每次都要重新判断哪些点分错。`],['二阶展开',T`\ln f(z)\simeq\ln f(z_0)+\underbrace{\frac{f'(z_0)}{f(z_0)}}_{=0}(z-z_0)-\frac A2(z-z_0)^2\ \Rightarrow\ \allowbreak f(z)\simeq f(z_0)\,e^{-\frac A2(z-z_0)^2}`,T`笔记 4-046（第 246–247 页），书中式 (4.127)–(4.129)。`],['近似归一化常数',T`Z=\int f(z)\,\mathrm dz\simeq f(z_0)\int e^{-\frac A2(z-z_0)^2}\mathrm dz=f(z_0)\sqrt{\frac{2\pi}A}`,T`书中式 (4.135)；笔记 4-048 用它近似模型证据。`]];
assemblyConnections.lincls=[
 {title:'少数极端读数带偏分类线',body:[T`用传感器读数区分合格与不合格时，若用最小二乘拟合分类线，少数“特别合格”的极端读数也会把线拉偏（第 1 步）。logistic 回归等以概率为目标的方法更稳。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步加 $20$ 个远处点，最小二乘分错 $10$ 个。`],['二分类模块',T`那里讲 logistic 回归怎样拟合。`]]},
 {title:'把多个指标压成一个综合分',body:[T`多个检测指标可以用 Fisher 方向加权，压成一个分数再设阈值（第 2 步）。指标之间相关很强时，简单地看“两类均值差在哪个方向最大”会选错方向。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 2 步中心连线方向分错 $20$ 个，Fisher 方向一个不错。`],['PCA 对比',T`主成分分析找方差最大的方向，不看类别；Fisher 找最能区分类别的方向。`]]},
 {title:'在线逐件调整判据',body:[T`感知机每遇到一个判错的工件就调整一次权重（第 3 步），适合数据逐件到来的场合。但单次调整可能让其他工件被判错，要观察一段时间的总体错误率。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 3 步第 3 次更新后分错的点从 $3$ 个变成 $9$ 个。`],['不收敛时',T`看第 4 步：可能是数据本身分不开。`]]},
 {title:'组合特征的作用',body:[T`有些缺陷只在两个因素同时偏高或同时偏低时出现，单看每个因素都分不开（第 4 步的异或）。加入两个因素的乘积等组合特征，线性方法就能处理。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 4 步加 $x_1x_2$ 后 $6$ 次更新就全部分对。`],['神经网络模块',T`隐层会自动学出这类组合特征。`]]},
 {title:'快速估计参数的不确定度',body:[T`标定参数时，先找到使误差最小（后验最大）的值，再用那里的二阶导估计不确定度，这就是拉普拉斯近似（第 5 步）。后验明显偏斜时，这样给出的区间会偏。`,T`这是一般性说明，未核对。`],more:[['在本页试试',T`第 5 步 $k=20$ 时众数 $0.077$，均值 $0.673$。`],['取对数',T`对只能取正值的参数（如刚度），先取对数再近似（笔记 4-047）。`]]}
];
// ---- Relevance vector machine (PRML notes 7-031 to 7-044, PDF pages 448-469).
// Data (page setting): N = 30 inputs on [0, 1], t = sin(2 pi x) + noise with sd 0.2.
const RVM_N=30,RVM_SD=.2,RVM_PRUNE=1e4;
function rvmData(seed){const r=rng(seed+8801),D=[];for(let i=0;i<RVM_N;i++){const x=r();D.push({x,t:Math.sin(2*PI*x)+RVM_SD*normal(r)})}return D.sort((a,b)=>a.x-b.x)}
// Basis: bias plus one Gaussian kernel k(x, x_n) = exp(-(x - x_n)^2 / (2 l^2)) per training point (7.78).
const rvmBasis=(D,ell,x)=>[1,...D.map(d=>Math.exp(-((x-d.x)**2)/(2*ell*ell)))];
function rvmInv(A){const n=A.length,L=gpChol(A),I=Array.from({length:n},()=>new Float64Array(n));for(let j=0;j<n;j++){const e=new Float64Array(n);e[j]=1;const c=gpBack(L,gpForward(L,e));for(let i=0;i<n;i++)I[i][j]=c[i]}let ld=0;for(let i=0;i<n;i++)ld+=2*Math.log(L[i][i]);return{I,ld}}
// Posterior (7.82)-(7.83) over the active basis functions, and the log evidence (7.85).
function rvmPost(Phi,t,alpha,beta){const act=alpha.map((a,i)=>a<RVM_PRUNE?i:-1).filter(i=>i>=0),M=act.length,N=t.length,A=Array.from({length:M},(_,i)=>{const r=new Float64Array(M);for(let j=0;j<M;j++){let s=0;for(let n=0;n<N;n++)s+=Phi[n][act[i]]*Phi[n][act[j]];r[j]=beta*s}r[i]+=alpha[act[i]];return r}),inv=rvmInv(A),S=inv.I,b=act.map(i=>{let s=0;for(let n=0;n<N;n++)s+=Phi[n][i]*t[n];return beta*s}),m=act.map((_,i)=>S[i].reduce((s,v,j)=>s+v*b[j],0));
 let E=0;for(let n=0;n<N;n++){let y=0;act.forEach((k,i)=>{y+=Phi[n][k]*m[i]});E+=(t[n]-y)**2}const mAm=act.reduce((s,k,i)=>s+alpha[k]*m[i]*m[i],0),lnEv=.5*(N*Math.log(beta)+act.reduce((s,k)=>s+Math.log(alpha[k]),0)-inv.ld-beta*E-mAm-N*Math.log(2*PI));return{act,m,S,E,lnEv}}
// Re-estimation (7.87)-(7.88): alpha_i = gamma_i / m_i^2, gamma_i = 1 - alpha_i Sigma_ii, 1 / beta = |t - Phi m|^2 / (N - sum gamma); alpha above 1e4 counts as infinite and the basis function is pruned (page setting).
function rvmFit(D,ell,iters=1500){const Phi=D.map(d=>rvmBasis(D,ell,d.x)),t=D.map(d=>d.t),N=t.length,mt=t.reduce((s,v)=>s+v,0)/N,vt=t.reduce((s,v)=>s+(v-mt)**2,0)/N;let alpha=Array(N+1).fill(1),beta=1/(.1*vt);const hist=[];
 for(let it=0;it<=iters;it++){const P=rvmPost(Phi,t,alpha,beta);hist.push({alpha:alpha.slice(),beta,act:P.act.length,lnEv:P.lnEv,m:P.m,actIdx:P.act,S:P.S});if(it===iters)break;const na=alpha.slice();let g=0;P.act.forEach((k,i)=>{const gi=1-alpha[k]*P.S[i][i];g+=gi;na[k]=gi/Math.max(P.m[i]*P.m[i],1e-300)});const nb=(N-g)/P.E;const done=P.act.every(k=>Math.abs(Math.log(Math.min(na[k],1e12)/alpha[k]))<1e-6)&&Math.abs(Math.log(nb/beta))<1e-6;if(done)break;alpha=na.map(a=>a>RVM_PRUNE?Infinity:a);beta=nb}
 return{Phi,t,hist,last:hist[hist.length-1]}}
// Predictive mean and variance (7.90)-(7.91): m^T phi(x) and 1 / beta + phi(x)^T Sigma phi(x).
function rvmPredict(D,ell,H,x){const ph=rvmBasis(D,ell,x),f=H.actIdx.map(k=>ph[k]);let mu=0,v=1/H.beta;f.forEach((a,i)=>{mu+=a*H.m[i];f.forEach((b,j)=>{v+=a*H.S[i][j]*b})});return{mu,v}}
// Gaussian process with kernel exp(-(x - x')^2 / (2 l^2)) (signal variance 1) and the same noise 1 / beta (6.66)-(6.67), for comparison.
function rvmGp(D,ell,beta,xs){const N=D.length,K=D.map(a=>D.map(b=>Math.exp(-((a.x-b.x)**2)/(2*ell*ell))));for(let i=0;i<N;i++)K[i][i]+=1/beta;const L=gpChol(K),al=gpBack(L,gpForward(L,D.map(d=>d.t)));return xs.map(x=>{const k=D.map(d=>Math.exp(-((x-d.x)**2)/(2*ell*ell))),v=gpForward(L,k);return{mu:k.reduce((s,a,i)=>s+a*al[i],0),v:1+1/beta-v.reduce((s,a)=>s+a*a,0)}})}
// Figure 7.10 (page setting): two targets t = (1.2, 0.5), noise 1 / beta = 0.5, one basis vector phi of length 1 at angle th.
const RVM_T=[1.2,.5],RVM_B=2;
function rvmTwo(thDeg,la){const th=thDeg*PI/180,ph=[Math.cos(th),Math.sin(th)],a=Math.exp(la),C=[[1/RVM_B+ph[0]*ph[0]/a,ph[0]*ph[1]/a],[ph[0]*ph[1]/a,1/RVM_B+ph[1]*ph[1]/a]],lnN=(C)=>{const d=C[0][0]*C[1][1]-C[0][1]*C[1][0],x=RVM_T,q=(C[1][1]*x[0]*x[0]-2*C[0][1]*x[0]*x[1]+C[0][0]*x[1]*x[1])/d;return -Math.log(2*PI)-.5*Math.log(d)-.5*q};const s=RVM_B*(ph[0]*ph[0]+ph[1]*ph[1]),q=RVM_B*(ph[0]*RVM_T[0]+ph[1]*RVM_T[1]);return{ph,C,lnC:lnN(C),lnC0:lnN([[1/RVM_B,0],[0,1/RVM_B]]),s,q,aOpt:q*q>s?s*s/(q*q-s):Infinity}}
// lambda(alpha_i) of (7.97) and its maximiser (7.101).
const rvmLambda=(a,q2,s)=>.5*(Math.log(a)-Math.log(a+s)+q2/(a+s));
const rvmAlphaOpt=(q2,s)=>q2>s?s*s/(q2-s):Infinity;
const rvmCache=new Map();
function rvmCached(key,fn){if(rvmCache.has(key))return rvmCache.get(key);const v=fn();if(rvmCache.size>30)rvmCache.delete(rvmCache.keys().next().value);rvmCache.set(key,v);return v}
const rvmRun=(seed,ell)=>rvmCached([seed,ell.toFixed(3)].join(),()=>{const D=rvmData(seed);return{D,F:rvmFit(D,ell)}});
// Ellipse { x : x^T C^-1 x = r^2 } as a polyline.
function rvmEllipse(C,r,X,Y,col,w,dash){const a=C[0][0],b=C[0][1],d=C[1][1],tr=(a+d)/2,dt=Math.sqrt(Math.max(0,(a-d)*(a-d)/4+b*b)),l1=tr+dt,l2=tr-dt,th=Math.abs(b)<1e-14?(a>=d?0:PI/2):Math.atan2(l1-a,b),pts=[];for(let i=0;i<=96;i++){const u=2*PI*i/96,p=r*Math.sqrt(l1)*Math.cos(u),q=r*Math.sqrt(l2)*Math.sin(u);pts.push([X(p*Math.cos(th)-q*Math.sin(th)),Y(p*Math.sin(th)+q*Math.cos(th))])}return polyline(pts,col,w,dash)}
function rvmPlot(){
 const p=current(),step=state.step,seed=state.seed,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const ell=p.ell,xs=Array.from({length:241},(_,i)=>-.05+1.1*i/240);
 const band=(pts,X,Y,col,op)=>'<path d="M'+pts.map(q=>fmt(X(q[0]),1)+','+fmt(Y(q[1]+2*Math.sqrt(q[2])),1)).join('L')+'L'+pts.slice().reverse().map(q=>fmt(X(q[0]),1)+','+fmt(Y(q[1]-2*Math.sqrt(q[2])),1)).join('L')+'Z" fill="'+col+'" fill-opacity="'+op+'" stroke="none"/>';
 let f,h,legend='',r;
 if(step===0||step===1){
  const {D,F}=rvmRun(seed,ell),k=step===0?F.hist.length-1:Math.min(Math.round(p.it),F.hist.length-1),H=F.hist[k],pr=xs.map(x=>{const q=rvmPredict(D,ell,H,x);return[x,q.mu,q.v]}),rv=H.actIdx.filter(i=>i>0).map(i=>D[i-1]);
  const draw=(X,Y)=>band(pr,X,Y,purple,.14)+polyline(xs.map(x=>[X(x),Y(Math.sin(2*PI*x))]),ink,1.6,'7 4')+polyline(pr.map(q=>[X(q[0]),Y(q[1])]),purple,2.6)+D.map(d=>dot(fmt(X(d.x),1),fmt(Y(d.t),1),3.4,blue,.85)).join('')+rv.map(d=>'<circle cx="'+fmt(X(d.x),1)+'" cy="'+fmt(Y(d.t),1)+'" r="8" fill="none" stroke="'+red+'" stroke-width="2"/>').join('');
  if(step===0){
   f=frame(-.05,1.05,-1.8,1.8,T`x`,T`t`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
   H.actIdx.forEach((i,j)=>{if(i===0)return;const c=D[i-1].x,w=H.m[j];h+=polyline(xs.map(x=>[X(x),Y(w*Math.exp(-((x-c)**2)/(2*ell*ell)))]),teal,1.2,'4 3').replace('/>',' stroke-opacity=".8"/>')});
   h+=draw(X,Y)+'</g>';
   legend=legendItem('RVM 预测均值',purple)+legendItem(T`$\pm2$ 倍预测标准差`,purple,'point')+legendItem('红圈：相关向量',red)+legendItem('每个相关向量的核函数 × 权重',teal,'dashed')+legendItem(T`真实曲线 $\sin 2\pi x$`,ink,'dashed');
   r=readout(T`相关向量个数 / 样本数`,T`${rv.length}\ /\ ${D.length}${H.actIdx[0]===0?'\\ (+\\text{偏置})':''}`)+readout(T`估计的噪声精度 $\beta$（真实 $25$）`,fmt(H.beta,2))+readout('对数证据',fmt(H.lnEv,3));
   return{f,h,legend,r};
  }
  f=frame(0,1,0,1,'','');const W=f.W,Hh=f.H,gap=14,pw=(W-gap)/2;h='';
  const A=panelFrame(0,0,pw,Hh,-.05,1.05,-1.8,1.8,'x','第 '+k+' 次迭代后的拟合','rvm-clip-a'),B=panelFrame(pw+gap,0,pw,Hh,-.05,1.05,-4,11,'基函数中心 xᵢ','每个基函数的 ln αᵢ','rvm-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">'+draw(A.X,A.Y)+'</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">'+polyline([[B.X(-.05),B.Y(Math.log(RVM_PRUNE))],[B.X(1.05),B.Y(Math.log(RVM_PRUNE))]],red,1.4,'6 4');
  H.alpha.forEach((a,i)=>{if(i===0)return;const x=D[i-1].x;if(Number.isFinite(a))h+=polyline([[B.X(x),B.Y(-4)],[B.X(x),B.Y(Math.log(a))]],purple,1.4).replace('/>',' stroke-opacity=".5"/>')+dot(fmt(B.X(x),1),fmt(B.Y(Math.log(a)),1),3.6,purple);else{const cx=B.X(x),cy=B.Y(10.2)-4;h+='<path d="M'+fmt(cx-3.5,1)+' '+fmt(cy-3.5,1)+'L'+fmt(cx+3.5,1)+' '+fmt(cy+3.5,1)+'M'+fmt(cx-3.5,1)+' '+fmt(cy+3.5,1)+'L'+fmt(cx+3.5,1)+' '+fmt(cy-3.5,1)+'" stroke="'+muted+'" stroke-width="1.4" fill="none"/>'}});
  h+='</g>';
  legend=legendItem('当前预测均值与红圈中仍保留的基函数',purple)+legendItem(T`$\ln\alpha_i$（× 表示已趋于无穷、被剪掉）`,purple,'point')+legendItem(T`剪掉的门槛 $\alpha=10^4$`,red,'dashed');
  r=readout('迭代次数 / 保留的基函数（共 31 个，含偏置）',T`${k}\ /\ ${H.act}`)+readout(T`$\beta$`,fmt(H.beta,2))+readout(T`对数证据（收敛时 ${fmt(F.last.lnEv,3)}）`,fmt(H.lnEv,3));
  return{f,h,legend,r};
 }
 if(step===2){
  const Q=rvmTwo(p.th,p.la),C0=[[1/RVM_B,0],[0,1/RVM_B]],QO=Number.isFinite(Q.aOpt)?rvmTwo(p.th,Math.log(Q.aOpt)):null;
  f=frame(-2.2,2.2,-2.2,2.2,T`t_1`,T`t_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  const rt=Math.sqrt(RVM_B*(RVM_T[0]**2+RVM_T[1]**2));
  h+=rvmEllipse(C0,rt,X,Y,teal,2,'7 4')+rvmEllipse(Q.C,1,X,Y,red,2.4)+rvmEllipse(Q.C,2,X,Y,red,1.2).replace('/>',' stroke-opacity=".5"/>');
  h+=polyline([[X(-3*Q.ph[0]),Y(-3*Q.ph[1])],[X(3*Q.ph[0]),Y(3*Q.ph[1])]],muted,1,'3 4')+polyline([[X(0),Y(0)],[X(1.4*Q.ph[0]),Y(1.4*Q.ph[1])]],purple,2.6)+dot(fmt(X(1.4*Q.ph[0]),1),fmt(Y(1.4*Q.ph[1]),1),4,purple)+polyline([[X(0),Y(0)],[X(RVM_T[0]),Y(RVM_T[1])]],ink,1.4,'4 3')+dot(fmt(X(RVM_T[0]),1),fmt(Y(RVM_T[1]),1),5.5,ink)+'</g>';
  legend=legendItem(T`目标向量 $\mathbf t$`,ink,'point')+legendItem(T`基向量 $\boldsymbol\varphi$`,purple)+legendItem(T`$\alpha=\infty$ 时的 $\mathbf C=\beta^{-1}\mathbf I$（过 $\mathbf t$ 的等高线）`,teal,'dashed')+legendItem(T`当前 $\alpha$ 的 $\mathbf C=\beta^{-1}\mathbf I+\alpha^{-1}\boldsymbol\varphi\boldsymbol\varphi^{\mathsf T}$（1、2 倍标准差）`,red);
  r=readout(T`$\ln p(\mathbf t)$：当前 $\alpha$ / $\alpha=\infty$`,T`${fmt(Q.lnC,3)}\ /\ ${fmt(Q.lnC0,3)}`)+readout(T`$q^2$ / $s$`,T`${fmt(Q.q*Q.q,2)}\ /\ ${fmt(Q.s,2)}`)+readout(T`最优 $\ln\alpha$（证据最大）`,QO?T`${fmt(Math.log(Q.aOpt),2)}\ (\ln p=${fmt(QO.lnC,3)})`:T`+\infty\ (\text{剪掉})`);
  return{f,h,legend,r};
 }
 if(step===3){
  const q2=p.q2,s=p.s,ao=rvmAlphaOpt(q2,s),las=Array.from({length:261},(_,i)=>-5+13*i/260),ls=las.map(l=>rvmLambda(Math.exp(l),q2,s)),lo=Math.min(-1,...ls),hi=Math.max(.5,...ls);
  f=frame(-5,8,lo-.08*(hi-lo),hi+.12*(hi-lo),T`\ln\alpha_i`,T`\lambda(\alpha_i)`);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">'+polyline([[X(-5),Y(0)],[X(8),Y(0)]],muted,1,'4 4')+polyline(las.map((l,i)=>[X(l),Y(ls[i])]),purple,2.8);
  if(Number.isFinite(ao)&&Math.log(ao)>=-5&&Math.log(ao)<=8)h+=dot(fmt(X(Math.log(ao)),1),fmt(Y(rvmLambda(ao,q2,s)),1),6,red);
  const lc=rvmLambda(Math.exp(p.la),q2,s);h+=polyline([[X(p.la),Y(lo-1)],[X(p.la),Y(hi+1)]],teal,1.4,'6 4')+dot(fmt(X(p.la),1),fmt(Y(lc),1),4.5,teal)+'</g>';
  legend=legendItem(T`$\lambda(\alpha_i)=\frac12\big[\ln\alpha_i-\ln(\alpha_i+s_i)+\frac{q_i^2}{\alpha_i+s_i}\big]$`,purple)+(Number.isFinite(ao)?legendItem('最大值点',red,'point'):'')+legendItem(T`当前 $\ln\alpha_i$`,teal,'dashed');
  r=readout(T`$q_i^2$ 与 $s_i$`,T`${fmt(q2,1)}\ \text{与}\ ${fmt(s,1)}`)+readout(T`最优 $\ln\alpha_i$ / $\lambda$`,Number.isFinite(ao)?T`${fmt(Math.log(ao),4)}\ /\ ${fmt(rvmLambda(ao,q2,s),4)}`:T`+\infty\ /\ 0`)+readout(T`当前 $\ln\alpha_i$ 处的 $\lambda$`,fmt(lc,4));
  return{f,h,legend,r};
 }
 // Step 4: predictive variance away from the data, RVM against a Gaussian process with the same kernel and noise.
 const {D,F}=rvmRun(seed,ell),H=F.last,xe=Array.from({length:281},(_,i)=>-.6+2.2*i/280),pr=xe.map(x=>{const q=rvmPredict(D,ell,H,x);return[x,q.mu,q.v]}),G=rvmCached(['gp',seed,ell.toFixed(3)].join(),()=>rvmGp(D,ell,H.beta,xe)),gp=xe.map((x,i)=>[x,G[i].mu,G[i].v]);
 f=frame(0,1,0,1,'','');const W=f.W,Hh=f.H,gap=14,pw=(W-gap)/2;h='';
 const A=panelFrame(0,0,pw,Hh,-.6,1.6,-2.6,2.6,'x','均值 ± 2 倍标准差','rvm-clip-a'),vm=Math.max(...gp.map(q=>q[2]),...pr.map(q=>q[2]))*1.1,B=panelFrame(pw+gap,0,pw,Hh,-.6,1.6,0,vm,'x','预测方差','rvm-clip-b');
 h+=A.h+'<g clip-path="'+A.clip+'"><rect x="'+fmt(A.X(0),1)+'" y="'+fmt(A.U,1)+'" width="'+fmt(A.X(1)-A.X(0),1)+'" height="'+fmt(A.B-A.U,1)+'" fill="'+muted+'" fill-opacity=".07"/>'+band(gp,A.X,A.Y,teal,.14)+band(pr,A.X,A.Y,purple,.22)+polyline(gp.map(q=>[A.X(q[0]),A.Y(q[1])]),teal,2,'7 4')+polyline(pr.map(q=>[A.X(q[0]),A.Y(q[1])]),purple,2.4)+D.map(d=>dot(fmt(A.X(d.x),1),fmt(A.Y(d.t),1),3,blue,.85)).join('')+'</g>';
 h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(gp.map(q=>[B.X(q[0]),B.Y(q[2])]),teal,2.4,'7 4')+polyline(pr.map(q=>[B.X(q[0]),B.Y(q[2])]),purple,2.6)+polyline([[B.X(-.6),B.Y(1/H.beta)],[B.X(1.6),B.Y(1/H.beta)]],muted,1,'3 4')+'</g>';
 const at=x=>{const q=rvmPredict(D,ell,H,x),g=rvmGp(D,ell,H.beta,[x])[0];return[q.v,g.v]},a5=at(.5),a15=at(1.5);
 legend=legendItem('RVM',purple)+legendItem('高斯过程（同一个核与噪声）',teal,'dashed')+legendItem(T`灰色：有数据的区间 $[0,1]$；细虚线：噪声方差 $1/\beta$`,muted,'point');
 r=readout(T`$x=0.5$ 处方差：RVM / 高斯过程`,T`${fmt(a5[0],4)}\ /\ ${fmt(a5[1],4)}`)+readout(T`$x=1.5$（远离数据）处方差：RVM / 高斯过程`,T`${fmt(a15[0],4)}\ /\ ${fmt(a15[1],4)}`)+readout(T`噪声方差 $1/\beta$`,fmt(1/H.beta,4));
 return{f,h,legend,r};
}
defaults.rvm={ell:.15,it:0,la:0,th:120,q2:4,s:1};
topics.rvm={name:'相关向量机（RVM）',source:'PDF 第 448–469 页',steps:['RVM 回归：只留下少数点','迭代：大多数 α 趋于无穷','为什么会稀疏：两个数据点','λ(α) 曲线：留下还是剪掉','离开数据后的方差'],};
state.params.rvm=structuredClone(defaults.rvm);
controlSpecs.rvm=[['ell','高斯核宽度 $\\ell$',.05,.4,.01,2,''],['it','迭代次数（第 2 步）',0,300,1,0,''],['la','$\\ln\\alpha$（第 3、4 步）',-4,8,.1,1,''],['th','基向量 $\\boldsymbol\\varphi$ 的方向（第 3 步）',0,180,1,0,'deg'],['q2','$q_i^2$（第 4 步）',0,6,.1,1,''],['s','$s_i$（第 4 步）',.1,4,.1,1,'']];
presetBank.rvm=[['图 7.11 左：q² = 4，s = 1',{q2:4,s:1}],['图 7.11 右：q² = 1，s = 2',{q2:1,s:2}],['φ 与 t 方向一致',{th:23}]];
lessons.rvm=[
 {title:'RVM 回归：只留下少数点',p:[T`支持向量机给不出概率、要用交叉验证选 $C$、核函数必须正定（笔记 7-031，第 448 页）。相关向量机（RVM）是一种贝叶斯的稀疏核方法：模型和第 3 章的线性回归一样，$y(\mathbf x)=\sum_n w_nk(\mathbf x,\mathbf x_n)+b$，每个训练点放一个核函数；不同之处是给每个权重单独一个先验精度 $\alpha_i$：$p(\mathbf w\mid\boldsymbol\alpha)=\prod_i\mathcal N(w_i\mid0,\alpha_i^{-1})$（笔记 7-034，第 449 页）。`,T`用最大化证据的办法求出 $\boldsymbol\alpha$ 和噪声精度 $\beta$ 后，大多数 $\alpha_i$ 会趋于无穷，对应的权重被“钉”在 $0$，这个核函数就被去掉了（笔记 7-037，第 457–458 页）。剩下的训练点叫相关向量（红圈），作用相当于支持向量。图中青色虚线是每个相关向量的核函数乘以它的权重，紫线就是它们加起来再加偏置。`],example:{title:'例子：30 个点，ℓ = 0.15',p:[T`$31$ 个基函数（$30$ 个核加偏置）最后只留下 $4$ 个：$x=0.003$、$0.248$、$0.733$、$0.999$ 处的点，大致在正弦的峰、谷和两端，偏置也被剪掉了。估计的噪声精度 $\beta=20.48$（真实 $1/0.2^2=25$），对数证据 $-3.063$。`,T`核宽度也会影响结果：$\ell=0.05$ 时留下 $8$ 个点，对数证据 $-7.863$；$\ell=0.3$ 时 $4$ 个点，证据 $-8.257$。在这几个值里 $\ell=0.15$ 的证据最大。`]},eq:[T`p(\mathbf w\mid\boldsymbol\alpha)=\prod_{i}\mathcal N(w_i\mid0,\alpha_i^{-1})`,T`\boldsymbol\Sigma=(\mathbf A+\beta\boldsymbol\Phi^{\mathsf T}\boldsymbol\Phi)^{-1},\quad\mathbf m=\beta\boldsymbol\Sigma\boldsymbol\Phi^{\mathsf T}\mathbf t`],terms:[T`笔记 7-031–7-037（第 448–458 页），书中式 (7.76)–(7.83)。$\mathbf A=\mathrm{diag}(\alpha_i)$。数据（$\sin2\pi x$ 加标准差 $0.2$ 的噪声）、高斯核和“$\alpha>10^4$ 就当作无穷大剪掉”是本页设定。笔记第 457 页“为什么会有大部分的 $\alpha_i$ 趋于 $0$”应为“趋于无穷大”。`],try:T`拖动核宽度 $\ell$，看红圈的个数和位置怎样变化；对比读数里的对数证据。`,deeper:T`笔记 7-039（第 460–461 页）总结了 RVM 相对 SVM 的优缺点：相关向量通常比支持向量少得多，超参数直接由证据求出，核函数不必正定，还有概率输出；但训练更慢，而且优化问题不是凸的。`},
 {title:'迭代：大多数 α 趋于无穷',p:[T`怎样求 $\boldsymbol\alpha$ 和 $\beta$？笔记 7-035（第 450–457 页）对证据求导，得到书中式 (7.87)、(7.88) 的迭代公式：$\alpha_i^{\text{新}}=\gamma_i/m_i^2$，$(\beta^{\text{新}})^{-1}=\lVert\mathbf t-\boldsymbol\Phi\mathbf m\rVert^2/(N-\sum_i\gamma_i)$，其中 $\gamma_i=1-\alpha_i\Sigma_{ii}$ 表示第 $i$ 个参数被数据“确定”的程度。先用当前 $\boldsymbol\alpha,\beta$ 算出 $\mathbf m,\boldsymbol\Sigma$，再更新 $\boldsymbol\alpha,\beta$，反复进行。`,T`右图是每个基函数的 $\ln\alpha_i$（横轴是它的中心）。一开始所有 $\alpha_i=1$；随着迭代，大部分 $\alpha_i$ 越来越大，越过 $10^4$ 的红线就当作无穷大剪掉（显示为 ×）。左图同时显示当前的拟合：剪掉的点越来越多，曲线却几乎不变。`],example:{title:'例子：ℓ = 0.15',p:[T`保留的基函数个数：第 $0$ 次 $31$ 个，第 $5$ 次 $23$ 个，第 $10$ 次 $15$ 个，第 $30$ 次 $8$ 个，第 $100$ 次 $6$ 个，第 $300$ 次 $5$ 个，第 $937$ 次收敛时 $4$ 个。`,T`对数证据从 $-12.11$ 升到第 $10$ 次的 $-4.16$、第 $30$ 次的 $-3.07$，之后几乎不变：后面的迭代主要是把已经没用的 $\alpha_i$ 继续推向无穷。`]},eq:[T`\alpha_i^{\text{新}}=\frac{\gamma_i}{m_i^2},\quad\gamma_i=1-\alpha_i\Sigma_{ii}`,T`(\beta^{\text{新}})^{-1}=\frac{\lVert\mathbf t-\boldsymbol\Phi\mathbf m\rVert^2}{N-\sum_i\gamma_i}`],terms:[T`笔记 7-035、7-036（第 450–457 页），书中式 (7.84)–(7.88)。笔记 7-036：也可以用 EM 求 $\boldsymbol\alpha$，两者结果相同，但这里的迭代更快。初始 $\alpha_i=1$、$\beta=1/(0.1\,\mathrm{var}[t])$ 是本页设定。`],try:T`把“迭代次数”从 $0$ 慢慢拖到 $300$，看右图的点一个个越过红线变成 ×，左图的红圈越来越少。`,deeper:T`笔记 7-044（第 468–469 页）介绍了更快的“序列稀疏贝叶斯学习”：从空模型开始，每次只考虑一个基函数，按下一步的 $q_i^2$ 与 $s_i$ 决定加入、更新还是删除。`},
 {title:'为什么会稀疏：两个数据点',p:[T`笔记 7-041（第 461–463 页）用书中图 7.10 直观解释稀疏性。只有两个数据点时，目标 $\mathbf t=(t_1,t_2)$ 是平面上的一个点。只有一个基函数时，它在两个点上的取值组成向量 $\boldsymbol\varphi$。边缘分布 $p(\mathbf t)=\mathcal N(\mathbf t\mid\mathbf 0,\mathbf C)$，$\mathbf C=\beta^{-1}\mathbf I+\alpha^{-1}\boldsymbol\varphi\boldsymbol\varphi^{\mathsf T}$：$\alpha=\infty$ 时是圆（青色），$\alpha$ 有限时沿 $\boldsymbol\varphi$ 方向拉长成椭圆（红色）。`,T`拉长后，沿 $\boldsymbol\varphi$ 方向的点密度变大，垂直方向的点密度变小（总概率不变）。如果 $\mathbf t$ 和 $\boldsymbol\varphi$ 方向差得远，任何有限的 $\alpha$ 都会让 $p(\mathbf t)$ 变小，证据最大时只能让 $\alpha\to\infty$，这个基函数就被剪掉；方向接近时，有限的 $\alpha$ 让 $p(\mathbf t)$ 变大，基函数被保留。`],example:{title:'例子：t = (1.2, 0.5)，β⁻¹ = 0.5，|φ| = 1',p:[T`$\boldsymbol\varphi$ 指向 $120^\circ$（与 $\mathbf t$ 差 $97^\circ$）：$\ln\alpha=0$ 时 $\ln p(\mathbf t)=-3.365$，比 $\alpha=\infty$ 的 $-2.835$ 还小；$\ln\alpha=3$ 时 $-2.880$，越接近无穷越好，所以剪掉。`,T`$\boldsymbol\varphi$ 指向 $23^\circ$（与 $\mathbf t$ 同向）：$\ln\alpha=0$ 时 $\ln p(\mathbf t)=-2.257$，比 $-2.835$ 大，最优 $\ln\alpha=-0.174$。指向 $60^\circ$ 时最优 $\ln\alpha=0.567$，仍然保留。`]},eq:[T`\mathbf C=\beta^{-1}\mathbf I+\alpha^{-1}\boldsymbol\varphi\boldsymbol\varphi^{\mathsf T}`,T`p(\mathbf t\mid\alpha,\beta)=\mathcal N(\mathbf t\mid\mathbf 0,\mathbf C)`],terms:[T`笔记 7-041（第 461–463 页），书中式 (7.92) 与图 7.10。$\mathbf t$、$\beta$ 和 $\boldsymbol\varphi$ 的长度是本页设定。`],try:T`在“更多参数”里转动 $\boldsymbol\varphi$ 的方向，看读数中的最优 $\ln\alpha$ 什么时候变成“剪掉”；再拖动 $\ln\alpha$，看红色椭圆怎样拉长或变圆。`,deeper:T`笔记 7-041 最后总结：基函数有 $M$ 个、数据有 $N$ 个时也一样，与目标向量对齐不好的基函数会被剪掉。这正是“自动相关性确定”（ARD）这个名字的由来（笔记 7-040）。`},
 {title:'λ(α) 曲线：留下还是剪掉',p:[T`笔记 7-042（第 464–468 页）把上面的直观说法写成公式。把对数证据中只和 $\alpha_i$ 有关的部分分离出来，得到 $\lambda(\alpha_i)=\frac12\big[\ln\alpha_i-\ln(\alpha_i+s_i)+\frac{q_i^2}{\alpha_i+s_i}\big]$。$s_i$ 叫稀疏性，表示第 $i$ 个基函数和模型里其他基函数的重叠程度；$q_i$ 叫质量，表示它和“去掉它之后的预测误差”的对齐程度。`,T`求导得：若 $q_i^2>s_i$，最大值在 $\alpha_i=\frac{s_i^2}{q_i^2-s_i}$，基函数保留；若 $q_i^2\le s_i$，$\lambda$ 随 $\alpha_i$ 一直增大，最优是 $\alpha_i=\infty$，基函数剪掉。图中横轴是 $\ln\alpha_i$（书中图 7.11）。`],example:{title:'例子：书中图 7.11',p:[T`左图 $q_i^2=4$、$s_i=1$：最优 $\alpha_i=\frac13$，$\ln\alpha_i=-1.0986$，$\lambda=0.8069$。笔记第 467 页写成 $\ln\alpha_i\approx-1.0968$，应为 $-1.0986$。`,T`右图 $q_i^2=1$、$s_i=2$：最优是 $\alpha_i=\infty$。$\alpha_i=1$ 时 $\lambda=\frac12[\ln1-\ln3+\frac13]=-0.383$（笔记第 467 页算成 $-0.088$）；$\ln\alpha_i=5$ 时 $\lambda=-0.0034$，在 $0$ 的下方逐渐逼近 $0$（笔记写成正的 $\frac1{300}$）。`]},eq:[T`\lambda(\alpha_i)=\frac12\Big[\ln\alpha_i-\ln(\alpha_i+s_i)`,T`\qquad+\frac{q_i^2}{\alpha_i+s_i}\Big]`,T`\alpha_i=\begin{cases}\dfrac{s_i^2}{q_i^2-s_i},&q_i^2>s_i\\[4pt]\infty,&q_i^2\le s_i\end{cases}`],terms:[T`笔记 7-042、7-043（第 464–468 页），书中式 (7.94)–(7.101) 与图 7.11。$s_i=\boldsymbol\varphi_i^{\mathsf T}\mathbf C_{-i}^{-1}\boldsymbol\varphi_i$，$q_i=\boldsymbol\varphi_i^{\mathsf T}\mathbf C_{-i}^{-1}\mathbf t$。笔记第 465 页还指出书中式 (7.94) 后面应是括号而不是行列式。`],try:T`用两个预设对照书中图 7.11；再在“更多参数”里把 $q_i^2$ 从大拖到小，看红色最大值点怎样向右跑、在 $q_i^2=s_i$ 时跑到无穷远。`,deeper:T`笔记 7-043：$\lambda$ 的二阶导在驻点处小于 $0$，所以这个驻点就是唯一的最大值。上一步两个数据点的例子里 $s=2$，$q^2$ 随 $\boldsymbol\varphi$ 的方向在 $0$ 到 $6.76$ 之间变化，正好对应这里的两种情况。`},
 {title:'离开数据后的方差',p:[T`RVM 的预测分布是高斯，方差 $\sigma^2(\mathbf x)=\beta^{-1}+\boldsymbol\varphi(\mathbf x)^{\mathsf T}\boldsymbol\Sigma\boldsymbol\varphi(\mathbf x)$（笔记 7-038，第 458 页）。笔记指出一个反直觉的问题：用局部的核函数时，$\mathbf x$ 离所有相关向量越远，$\boldsymbol\varphi(\mathbf x)$ 越接近 $\mathbf 0$，方差反而缩小到噪声方差 $\beta^{-1}$。也就是说，在没有数据的地方外推时，模型反而“更有把握”。`,T`高斯过程没有这个问题：它的方差 $c-\mathbf k^{\mathsf T}\mathbf C_N^{-1}\mathbf k$ 在远离数据时回到先验方差 $c$（笔记 7-038 引用书中式 6.67）。图中灰色区域是有数据的范围，右图直接比较两者的预测方差。`],example:{title:'例子：ℓ = 0.15',p:[T`在数据中间 $x=0.5$：RVM 方差 $0.0502$，高斯过程 $0.0588$。远离数据的 $x=1.5$：RVM 方差 $0.0488$，就是噪声方差 $1/\beta$，比数据中间还小；高斯过程是 $1.0488$，回到先验方差加噪声。`,T`笔记 7-038 解释：RVM 相当于一个协方差矩阵不满秩的退化高斯过程，秩等于相关向量的个数。笔记还介绍了一种改进（RVM*），让方差在远离数据处变大。`]},eq:[T`\sigma^2(\mathbf x)=\beta^{-1}+\boldsymbol\varphi(\mathbf x)^{\mathsf T}\boldsymbol\Sigma\boldsymbol\varphi(\mathbf x)`],terms:[T`笔记 7-038（第 458–460 页），书中式 (7.90)–(7.91)。用于比较的高斯过程用同一个核（信号方差 $1$）和 RVM 估计的噪声，是本页设定。`],try:T`看右图紫线在数据范围外降到细虚线（$1/\beta$），而青色虚线升高；拖动 $\ell$，看变化的快慢。`,deeper:T`笔记 7-038 还说明了“内插”和“外推”：机器学习方法一般在训练数据范围内表现较好，范围外很难。一个好的模型至少应在外推时表现出更大的不确定性。`}
];
quizBank.rvm=[
 question(T`RVM 为什么会变得稀疏？`,[[T`人为删掉误差大的点`,T`不是人为删点。`],[T`最大化证据时，大多数 $\alpha_i$ 趋于无穷，对应权重被固定为 $0$`,T`这些核函数就被去掉了。`],[T`只保留离分界线最近的点`,T`那是支持向量机。`],[T`核函数本身是稀疏的`,T`稀疏来自先验和证据最大化。`]],1,T`看红圈和右图的 ×。`,T`第 1 步拖动 $\ell$。`,{ell:.15}),
 question(T`迭代公式中 $\gamma_i=1-\alpha_i\Sigma_{ii}$ 表示什么？`,[[T`第 $i$ 个参数被数据确定的程度`,T`接近 $1$ 表示主要由数据决定。`],[T`第 $i$ 个点的误差`,T`不是误差。`],[T`噪声精度`,T`那是 $\beta$。`],[T`核函数宽度`,T`那是 $\ell$。`]],0,T`$\alpha_i\Sigma_{ii}$ 是后验方差与先验方差之比。`,T`第 2 步拖动迭代次数。`,{it:0}),
 question(T`两个数据点的例子中，$\boldsymbol\varphi$ 与 $\mathbf t$ 方向差得很远时，最优 $\alpha$ 是？`,[[T`很小，基函数权重很大`,T`那会让 $p(\mathbf t)$ 变小。`],[T`无穷大，基函数被剪掉`,T`任何有限的 $\alpha$ 都降低 $p(\mathbf t)$。`],[T`等于 $\beta$`,T`没有这个关系。`],[T`等于 $1$`,T`看读数中的最优 $\ln\alpha$。`]],1,T`看红色椭圆是否经过 $\mathbf t$ 附近。`,T`第 3 步的初始设置（$120^\circ$）。`,{th:120,la:0}),
 question(T`$q_i^2=1$、$s_i=2$ 时，最优 $\alpha_i$ 是？`,[[T`$\frac{s_i^2}{q_i^2-s_i}=-4$`,T`$\alpha_i$ 不能为负。`],[T`$\infty$`,T`$q_i^2\le s_i$，基函数被剪掉。`],[T`$1$`,T`$\lambda(1)=-0.383$，不是最大。`],[T`$\frac13$`,T`那是 $q_i^2=4$、$s_i=1$ 的情况。`]],1,T`比较 $q_i^2$ 与 $s_i$。`,T`第 4 步用“图 7.11 右”预设。`,{q2:4,s:1}),
 question(T`远离所有数据点的地方，RVM 的预测方差会怎样？`,[[T`变得很大`,T`那是高斯过程的行为。`],[T`缩小到噪声方差 $1/\beta$，比数据附近还小`,T`笔记 7-038 说的反直觉问题。`],[T`等于 $0$`,T`至少还有噪声方差。`],[T`和高斯过程一样`,T`看右图两条线。`]],1,T`看右图紫线。`,T`第 5 步。`,{ell:.15})
];
derivations.rvm=[['后验',T`p(\mathbf w\mid\mathbf t)\propto\exp\Big\{-\frac\beta2\lVert\mathbf t-\boldsymbol\Phi\mathbf w\rVert^2-\frac12\mathbf w^{\mathsf T}\mathbf A\mathbf w\Big\}\ \Rightarrow\ \allowbreak\boldsymbol\Sigma=(\mathbf A+\beta\boldsymbol\Phi^{\mathsf T}\boldsymbol\Phi)^{-1},\ \mathbf m=\beta\boldsymbol\Sigma\boldsymbol\Phi^{\mathsf T}\mathbf t`,T`笔记 7-035（第 450 页）：第 3 章式 (3.50)、(3.51) 取 $\mathbf S_0=\mathbf A^{-1}$。`],['证据',T`\ln p(\mathbf t\mid\boldsymbol\alpha,\beta)=-\frac12\big\{N\ln2\pi+\ln|\mathbf C|+\mathbf t^{\mathsf T}\mathbf C^{-1}\mathbf t\big\},\ \allowbreak\mathbf C=\beta^{-1}\mathbf I+\boldsymbol\Phi\mathbf A^{-1}\boldsymbol\Phi^{\mathsf T}`,T`笔记 7-035（第 451–452 页），书中式 (7.85)–(7.86)。`],['α 的更新',T`\frac{\partial\ln p}{\partial\alpha_i}=\frac1{2\alpha_i}-\frac12\Sigma_{ii}-\frac12m_i^2=0\ \Rightarrow\ \allowbreak\alpha_i=\frac{1-\alpha_i\Sigma_{ii}}{m_i^2}=\frac{\gamma_i}{m_i^2}`,T`笔记 7-035（第 452–454 页），书中式 (7.87)。`],['分离出 αᵢ',T`\mathbf C=\mathbf C_{-i}+\alpha_i^{-1}\boldsymbol\varphi_i\boldsymbol\varphi_i^{\mathsf T}\ \Rightarrow\ L(\boldsymbol\alpha)=L(\boldsymbol\alpha_{-i})+\lambda(\alpha_i)`,T`笔记 7-042（第 464–466 页）：用行列式引理和矩阵求逆引理 (C.7)、(C.15)。`],['最优 αᵢ',T`\frac{\mathrm d\lambda}{\mathrm d\alpha_i}=\frac{\alpha_i^{-1}s_i^2-(q_i^2-s_i)}{2(\alpha_i+s_i)^2}=0\ \Rightarrow\ \allowbreak\alpha_i=\frac{s_i^2}{q_i^2-s_i}`,T`笔记 7-042（第 466 页），书中式 (7.100)–(7.101)；$q_i^2\le s_i$ 时导数恒为正，$\alpha_i\to\infty$。`]];
assemblyConnections.rvm=[
 {title:'用少数标定点描述误差曲线',body:[T`机器人关节误差随角度变化，可以在每个测量点放一个核函数做 RVM 回归。结果只用少数“相关”测量点就能描述整条误差曲线，存储和计算都很省（第 1 步）。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步 $30$ 个点只留下 $4$ 个。`],['不确定度',T`RVM 同时给出预测的不确定度。`]]},
 {title:'自动挑选有用的传感器',body:[T`把每个传感器读数当作一个基函数，用 ARD 先验，证据最大化会把与目标无关的传感器的 $\alpha$ 推向无穷，相当于自动做特征选择（第 2、3 步）。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 3 步转动 $\boldsymbol\varphi$，方向差得远时被剪掉。`],['冗余',T`第 4 步的 $s_i$ 大表示与已有特征重叠多。`]]},
 {title:'别信任外推的置信区间',body:[T`在标定范围以外用 RVM 预测时，给出的不确定度会偏小（第 5 步），可能让人过分相信外推结果。需要外推时，高斯过程的不确定度更可靠。`,T`这是一般性提醒，未核对。`],more:[['在本页试试',T`第 5 步 $x=1.5$ 处 RVM 方差 $0.0488$，高斯过程 $1.0488$。`],['高斯过程模块',T`那里讲同一个核的高斯过程。`]]},
 {title:'模型越简单越好',body:[T`RVM 的稀疏来自证据最大化，它自动在“拟合好”和“模型简单”之间权衡，不需要像 SVM 那样交叉验证选参数。数据少时这很有用。`,T`这是一般性说明，未核对。`],more:[['贝叶斯线性回归模块',T`那里用同样的证据方法选 $\alpha$ 和多项式阶数。`],['在本页试试',T`第 1 步读数中的对数证据可用来比较核宽度。`]]},
 {title:'训练慢，预测快',body:[T`RVM 训练时要反复求逆矩阵，样本多时很慢；但训练完只保留少数相关向量，在线预测很快（笔记 7-039）。适合离线标定、在线补偿的场合。`,T`这是教学推演，未核对。`],more:[['迭代次数',T`第 2 步需要几百次迭代才收敛。`],['序列方法',T`笔记 7-044 的序列算法能加快训练。`]]}
];
// ---- Sum-product and max-sum on chains and trees (PRML notes 8-050 to 8-072, PDF pages 523-545).
// Chain (page setting): N = 8 nodes with K = 3 states; each node has a noisy reading y_n of its state (sd 0.6), giving a node factor phi_n(k) = exp(-(y_n - k)^2 / 0.72);
// neighbours share psi(a, b) = exp(J [a = b]). The joint is proportional to prod phi_n(x_n) prod psi(x_{n-1}, x_n).
const SP_N=8,SP_K=3,SP_TRUE=[1,1,2,2,2,3,3,1];
function spData(seed){const r=rng(seed+8901);return SP_TRUE.map(s=>s+.6*normal(r))}
const spPhi=(y,k)=>Math.exp(-((y-k)**2)/(2*.36)),spPsi=(J,a,b)=>a===b?Math.exp(J):1;
// Node factors with an optional clamp: clamp = [node index, state] keeps only that state (8-054, 8-067).
const spNode=(y,clamp)=>y.map((v,n)=>Array.from({length:SP_K},(_,k)=>clamp&&clamp[0]===n&&clamp[1]!==k+1?0:spPhi(v,k+1)));
// Forward and backward messages (8.55)-(8.57): mu_a(x_n) = sum psi(x_{n-1}, x_n) phi_{n-1}(x_{n-1}) mu_a(x_{n-1}), mu_a(x_1) = 1; likewise mu_b; p(x_n) = phi_n mu_a mu_b / Z.
function spChain(y,J,clamp){const P=spNode(y,clamp),N=y.length,a=[Array(SP_K).fill(1)],b=Array(N);b[N-1]=Array(SP_K).fill(1);for(let n=1;n<N;n++)a.push(Array.from({length:SP_K},(_,k)=>{let s=0;for(let j=0;j<SP_K;j++)s+=spPsi(J,j,k)*P[n-1][j]*a[n-1][j];return s}));
 for(let n=N-2;n>=0;n--)b[n]=Array.from({length:SP_K},(_,k)=>{let s=0;for(let j=0;j<SP_K;j++)s+=spPsi(J,k,j)*P[n+1][j]*b[n+1][j];return s});const Z=a[0].reduce((s,_,k)=>s+P[0][k]*a[0][k]*b[0][k],0),marg=P.map((q,n)=>q.map((v,k)=>v*a[n][k]*b[n][k]/Z));return{P,a,b,Z,marg}}
// Brute force over all K^N configurations: Z, marginals, the most probable configuration.
function spBrute(y,J,clamp){const P=spNode(y,clamp),N=y.length,marg=P.map(()=>Array(SP_K).fill(0));let Z=0,best=-1,arg=null;const x=Array(N).fill(0);for(let c=0;c<SP_K**N;c++){let t=c;for(let n=0;n<N;n++){x[n]=t%SP_K;t=Math.floor(t/SP_K)}let p=1;for(let n=0;n<N;n++){p*=P[n][x[n]];if(n)p*=spPsi(J,x[n-1],x[n])}Z+=p;for(let n=0;n<N;n++)marg[n][x[n]]+=p;if(p>best){best=p;arg=x.map(v=>v+1)}}return{Z,marg:marg.map(m=>m.map(v=>v/Z)),arg,pmax:best/Z}}
// Unnormalised log probability of a configuration (states 1..K).
const spLogP=(y,J,x)=>x.reduce((s,k,n)=>s+Math.log(spPhi(y[n],k))+(n&&x[n-1]===k?J:0),0);
// Max-sum (8.93)-(8.97) along the chain with back-pointers phi(x_n) (8.101) and back-tracking (8.102).
function spViterbi(y,J){const N=y.length,L=y.map(v=>Array.from({length:SP_K},(_,k)=>Math.log(spPhi(v,k+1)))),m=[L[0].slice()],bp=[null];for(let n=1;n<N;n++){const row=[],ptr=[];for(let k=0;k<SP_K;k++){let bj=0,bv=-Infinity;for(let j=0;j<SP_K;j++){const v=m[n-1][j]+(j===k?J:0);if(v>bv){bv=v;bj=j}}row.push(bv+L[n][k]);ptr.push(bj)}m.push(row);bp.push(ptr)}
 let k=m[N-1].indexOf(Math.max(...m[N-1]));const path=[k];for(let n=N-1;n>0;n--){k=bp[n][k];path.unshift(k)}return{m,bp,path:path.map(v=>v+1),lmax:Math.max(...m[N-1])}}
// Figure 8.51 tree (page setting tables): x1 - fa - x2 - fb - x3 and x4 - fc - x2, all binary.
const SP_FA=[[3,1],[1,2]],SP_FB=[[1,2],[3,1]],SP_FC=[[2,1],[1,4]];
// All messages of the two-pass schedule (8.74)-(8.85) and the four marginals; messages are kept unnormalised.
function spTree(){const one=[1,1],mf=(F,u,tr)=>[0,1].map(i=>[0,1].reduce((s,j)=>s+(tr?F[j][i]:F[i][j])*u[j],0)),pr=(...v)=>[0,1].map(i=>v.reduce((s,u)=>s*u[i],1));
 const M={};M.x1fa=one;M.x4fc=one;M.fax2=mf(SP_FA,M.x1fa,true);M.fcx2=mf(SP_FC,M.x4fc,false);M.x2fb=pr(M.fax2,M.fcx2);M.fbx3=mf(SP_FB,M.x2fb,true);
 M.x3fb=one;M.fbx2=mf(SP_FB,M.x3fb,false);M.x2fa=pr(M.fbx2,M.fcx2);M.x2fc=pr(M.fax2,M.fbx2);M.fax1=mf(SP_FA,M.x2fa,false);M.fcx4=mf(SP_FC,M.x2fc,true);
 const un=[M.fax1,pr(M.fax2,M.fbx2,M.fcx2),M.fbx3,M.fcx4],Z=un[1][0]+un[1][1];return{M,Z,marg:un.map(u=>[u[0]/(u[0]+u[1]),u[1]/(u[0]+u[1])]),un}}
function spTreeBrute(){const m=[[0,0],[0,0],[0,0],[0,0]];let Z=0;for(let c=0;c<16;c++){const x=[c&1,c>>1&1,c>>2&1,c>>3&1],p=SP_FA[x[0]][x[1]]*SP_FB[x[1]][x[2]]*SP_FC[x[1]][x[3]];Z+=p;x.forEach((v,i)=>{m[i][v]+=p})}return{Z,marg:m.map(q=>q.map(v=>v/Z))}}
// Table 8.1 with mass q moved from (x = 1, y = 0) to (x = 1, y = 1): p(0,0) = 0.3, p(1,0) = 0.4 - q, p(0,1) = 0.3, p(1,1) = q.
function spTable(q){const p=[[.3,.3],[.4-q,q]],px=[.6,.4],py=[.7-q,.3+q];let bi=0,bj=0;for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(p[i][j]>p[bi][bj]+1e-12)bi=i,bj=j;return{p,px,py,xs:px[0]>=px[1]?0:1,ys:py[0]>=py[1]?0:1,bi,bj}}
function spPlot(){
 const p=current(),step=state.step,seed=state.seed,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red'),panel=color('panel'),line=color('line');
 const f=frame(0,1,0,1,'',''),W=f.W,H=f.H,small=W<560,txt=(x,y,s,anchor='middle',col=ink,size=12,weight=400)=>'<text x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;font-weight:'+weight+';fill:'+col+'">'+s+'</text>';
 const circ=(x,y,r,fill,stroke,w=1.6)=>'<circle cx="'+fmt(x,1)+'" cy="'+fmt(y,1)+'" r="'+fmt(r,1)+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+w+'"/>';
 const rect=(x,y,w,h,fill,op=1,stroke='none')=>'<rect x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" width="'+fmt(Math.max(0,w),1)+'" height="'+fmt(Math.max(0,h),1)+'" fill="'+fill+'" fill-opacity="'+op+'" stroke="'+stroke+'"/>';
 // Small bar glyph of a message (normalised so the largest entry has full height), bottom-left at (x, y).
 const glyph=(v,x,y,bw,bh,col)=>{const mx=Math.max(...v);return v.map((u,k)=>rect(x+k*(bw+1),y-bh*u/mx,bw,bh*u/mx,col,.85)).join('')+polyline([[x-1,y],[x+v.length*(bw+1),y]],line,1)};
 let h='',legend='',r;
 if(step===0||step===1){
  const y=spData(seed),J=p.J,n=Math.round(p.node)-1,cv=step===1?Math.round(p.cv):0,clamp=cv?[n,cv]:null,C=spChain(y,J,clamp),N=SP_N,L=small?10:30,R=W-(small?6:16),dx=(R-L)/N,X=i=>L+(i+.5)*dx,cy=small?42:52,rr=small?11:15,bw=small?3:6,bh=small?16:24;
  for(let i=0;i<N;i++){if(i===n)h+=rect(X(i)-dx/2+2,8,dx-4,H-14,purple,.07);h+=circ(X(i),cy,rr,clamp&&clamp[0]===i?purple:panel,i===n?purple:ink,i===n?2.4:1.4)+txt(X(i),cy+4,'x'+(i+1),'middle',clamp&&clamp[0]===i?panel:ink,small?9:12,600)+txt(X(i),cy+rr+16,'y='+fmt(y[i],2),'middle',muted,small?8:11)}
  for(let i=0;i<N-1;i++){const x0=X(i)+rr+3,x1=X(i+1)-rr-3,gx=(x0+x1)/2-1.5*(bw+1);h+=polyline([[x0,cy-6],[x1,cy-6]],blue,1.2)+polyline([[x1-5,cy-9],[x1,cy-6],[x1-5,cy-3]],blue,1.2)+polyline([[x0,cy+6],[x1,cy+6]],orange,1.2)+polyline([[x0+5,cy+3],[x0,cy+6],[x0+5,cy+9]],orange,1.2);
   if(!small||dx>40){h+=glyph(C.a[i+1],gx,cy-10,bw,bh,blue)+glyph(C.b[i],gx,cy+10+bh,bw,bh,orange)}}
  const top=cy+rr+(small?44:34)+(small?0:bh),bot=H-30,bh2=bot-top;h+=polyline([[L,bot],[R,bot]],line,1);
  for(let i=0;i<N;i++){const w=Math.min(14,(dx-10)/3);C.marg[i].forEach((v,k)=>{const x=X(i)-1.5*w-2+k*(w+2);h+=rect(x,bot-bh2*v,w,bh2*v,k===SP_TRUE[i]-1?purple:blue,k===SP_TRUE[i]-1?.85:.45);if(!small)h+=txt(x+w/2,bot+13,String(k+1),'middle',muted,10)})}
  h+=txt(L,top-6,'每个结点的边缘概率 p(xₙ)（状态 1、2、3）','start',ink,12,600);
  const B=step===0?spBrute(y,J,null):null,mk=C.marg[n];
  legend=legendItem(T`向右的消息 $\mu_\alpha(x_n)$`,blue)+legendItem(T`向左的消息 $\mu_\beta(x_n)$`,orange)+legendItem('边缘概率（深色是生成数据时的真实状态）',purple,'point')+(step===1?legendItem('实心紫色结点：被观测、固定取值',purple,'point'):'');
  if(step===0)r=readout(T`结点 $x_{${n+1}}$ 的 $p(x=1,2,3)$`,mk.map(v=>fmt(v,3)).join(',\\ '))+readout(T`配分函数 $Z$：消息 / 直接求和`,T`${fmt(C.Z,2)}\ /\ ${fmt(B.Z,2)}`)+readout(T`计算量：直接求和 $K^N$ / 消息 $(N-1)K^2$`,T`${SP_K**N}\ /\ ${(N-1)*SP_K*SP_K}`);
  else{const C0=spChain(y,J,null),nb=n<N-1?n+1:n-1;r=readout(T`固定 $x_{${n+1}}$`,cv?T`x_{${n+1}}=${cv}`:T`\text{不固定（把滑块调到 1–3）}`)+readout(T`邻居 $x_{${nb+1}}$ 的 $p(x=1,2,3)$：固定前`,C0.marg[nb].map(v=>fmt(v,2)).join(',\\ '))+readout('固定后',C.marg[nb].map(v=>fmt(v,2)).join(',\\ '))}
  return{f,h,legend,r};
 }
 if(step===2){
  const T8=spTree(),M=T8.M,sel=Math.min(4,Math.round(p.node))-1,cx=W/2,y1=H*(small?.28:.3),y2=H*(small?.7:.74),gap=Math.min(W/4.4,180),xs=[cx-2*gap,cx,cx+2*gap,cx],ys=[y1,y1,y1,y2],fx=[cx-gap,cx+gap,cx],fy=[y1,y1,(y1+y2)/2],rr=small?14:18,fs=small?11:14,bw=small?5:8,bh=small?18:26;
  const edge=(ax,ay,bx,by)=>polyline([[ax,ay],[bx,by]],muted,1.4);
  h+=edge(xs[0],y1,xs[2],y1)+edge(cx,y1,cx,y2);
  // Message glyphs: variable-to-factor in teal, factor-to-variable in purple; each glyph sits beside its edge.
  const hm=(v,x,y,col)=>glyph(v,x-bw-1,y,bw,bh,col);
  h+=hm(M.x1fa,(xs[0]+fx[0])/2,y1-8,teal)+hm(M.fax1,(xs[0]+fx[0])/2,y1+8+bh,purple)+hm(M.fax2,(fx[0]+cx)/2,y1-8,purple)+hm(M.x2fa,(fx[0]+cx)/2,y1+8+bh,teal)+hm(M.x2fb,(cx+fx[1])/2,y1-8,teal)+hm(M.fbx2,(cx+fx[1])/2,y1+8+bh,purple)+hm(M.fbx3,(fx[1]+xs[2])/2,y1-8,purple)+hm(M.x3fb,(fx[1]+xs[2])/2,y1+8+bh,teal);
  h+=hm(M.fcx2,cx-bw*3-6,(y1+fy[2])/2+bh/2,purple)+hm(M.x2fc,cx+bw*2+8,(y1+fy[2])/2+bh/2,teal)+hm(M.x4fc,cx-bw*3-6,(fy[2]+y2)/2+bh/2,teal)+hm(M.fcx4,cx+bw*2+8,(fy[2]+y2)/2+bh/2,purple);
  ['a','b','c'].forEach((s,i)=>{h+=rect(fx[i]-fs/2,fy[i]-fs/2,fs,fs,ink)+txt(fx[i]+(i===2?fs:0),fy[i]-fs/2-5+(i===2?fs+2:0),'f'+s,i===2?'start':'middle',ink,small?10:12,600)});
  xs.forEach((x,i)=>{h+=circ(x,ys[i],rr,i===sel?purple:panel,i===sel?purple:ink,i===sel?2.4:1.4)+txt(x,ys[i]+4,'x'+(i+1),'middle',i===sel?panel:ink,small?10:13,600)});
  const mg=T8.marg[sel],bx=small?8:W-150,by=small?H-28:H-24,bwm=small?14:22,bhm=small?40:70;h+=txt(bx,by-bhm-10,'p(x'+(sel+1)+')','start',ink,12,600);mg.forEach((v,k)=>{h+=rect(bx+k*(bwm+8),by-bhm*v,bwm,bhm*v,purple,.8)+txt(bx+k*(bwm+8)+bwm/2,by+12,String(k),'middle',muted,10)});
  const inc=[[M.fax1],[M.fax2,M.fbx2,M.fcx2],[M.fbx3],[M.fcx4]][sel],un=T8.un[sel],Bf=spTreeBrute();
  legend=legendItem('变量 → 因子的消息',teal)+legendItem('因子 → 变量的消息',purple)+legendItem('黑色方块：因子结点；圆圈：变量结点',ink,'point');
  r=readout(T`传给 $x_{${sel+1}}$ 的消息（$x=0$、$1$）`,inc.map(v=>T`(${v[0]},${v[1]})`).join('\\ '))+readout(T`相乘得 $\tilde p(x_{${sel+1}})$ / $Z$`,T`(${fmt(un[0],0)},${fmt(un[1],0)})\ /\ ${fmt(T8.Z,0)}`)+readout(T`$p(x_{${sel+1}}=1)$：消息 / 直接求和`,T`${fmt(mg[1],4)}\ /\ ${fmt(Bf.marg[sel][1],4)}`);
  return{f,h,legend,r};
 }
 if(step===3){
  const t=spTable(p.q),cs=Math.min(small?78:120,(W-120)/3,(H-110)/3),x0=W/2-cs,y0=Math.max(30,H/2-cs-20);
  for(let i=0;i<2;i++)for(let j=0;j<2;j++){const v=t.p[i][j],x=x0+i*cs,yy=y0+(1-j)*cs;h+=rect(x,yy,cs-4,cs-4,blue,.12+1.6*v,line)+txt(x+cs/2-2,yy+cs/2+5,fmt(v,2),'middle',ink,small?14:18,600)}
  h+=txt(x0+cs/2,y0+2*cs+16,'x = 0','middle',muted,12)+txt(x0+1.5*cs,y0+2*cs+16,'x = 1','middle',muted,12)+txt(x0-10,y0+cs/2+4,'y = 1','end',muted,12)+txt(x0-10,y0+1.5*cs+4,'y = 0','end',muted,12);
  h+=txt(x0+cs/2,y0+2*cs+34,'p(x=0) = '+fmt(t.px[0],2),'middle',purple,12)+txt(x0+1.5*cs,y0+2*cs+(small||cs<100?52:34),'p(x=1) = '+fmt(t.px[1],2),'middle',purple,12)+txt(x0+2*cs+8,y0+cs/2+4,'p(y=1) = '+fmt(t.py[1],2),'start',purple,12)+txt(x0+2*cs+8,y0+1.5*cs+4,'p(y=0) = '+fmt(t.py[0],2),'start',purple,12);
  const ring=(i,j,col,pad)=>'<rect x="'+fmt(x0+i*cs-pad,1)+'" y="'+fmt(y0+(1-j)*cs-pad,1)+'" width="'+fmt(cs-4+2*pad,1)+'" height="'+fmt(cs-4+2*pad,1)+'" fill="none" stroke="'+col+'" stroke-width="3"'+(col===purple?' stroke-dasharray="7 4"':'')+'/>';
  const mx=t.p[t.bi][t.bj],tops=[];for(let i=0;i<2;i++)for(let j=0;j<2;j++)if(t.p[i][j]>mx-1e-9)tops.push([i,j]);tops.forEach(([i,j])=>{h+=ring(i,j,red,2)});h+=ring(t.xs,t.ys,purple,7);
  legend=legendItem('红框：联合概率最大的格子（并列时都框出）',red)+legendItem('紫色虚线框：各自边缘概率最大的组合',purple,'dashed');
  r=readout(T`各自最大：$x^*$、$y^*$ / 联合概率`,T`(${t.xs},${t.ys})\ /\ ${fmt(t.p[t.xs][t.ys],2)}`)+readout('联合最大的格子 / 概率',T`${tops.map(c=>'('+c[0]+','+c[1]+')').join('\\ ')}\ /\ ${fmt(mx,2)}`)+readout(T`$p(x=1,y=1)$`,fmt(p.q,2));
  return{f,h,legend,r};
 }
 // Step 4: max-sum lattice with back-pointers (figure 8.53) against the per-node marginal maxima.
 const y=spData(seed),J=p.J,V=spViterbi(y,J),C=spChain(y,J,null),mm=C.marg.map(q=>q.indexOf(Math.max(...q))+1),N=SP_N,L=small?40:60,R=W-(small?18:30),dx=(R-L)/(N-1),X=i=>L+i*dx,T0=small?40:50,B0=H-40,dy=(B0-T0)/(SP_K-1),Y=k=>B0-(k-1)*dy,rr=small?8:12;
 for(let n=1;n<N;n++)for(let k=1;k<=SP_K;k++){const j=V.bp[n][k-1]+1;h+=polyline([[X(n-1),Y(j)],[X(n),Y(k)]],muted,1.2,'4 3')}
 for(let n=1;n<N;n++)h+=polyline([[X(n-1),Y(V.path[n-1])],[X(n),Y(V.path[n])]],red,3.4);
 for(let n=0;n<N;n++){for(let k=1;k<=SP_K;k++){const best=Math.max(...V.m[n]);h+=circ(X(n),Y(k),rr,panel,V.path[n]===k?red:ink,V.path[n]===k?2.6:1.2)+(small?'':txt(X(n),Y(k)+rr+13,fmt(V.m[n][k-1]-best,1),'middle',muted,10))}h+='<circle cx="'+fmt(X(n),1)+'" cy="'+fmt(Y(mm[n]),1)+'" r="'+fmt(rr+5,1)+'" fill="none" stroke="'+purple+'" stroke-width="2" stroke-dasharray="4 3"/>'+txt(X(n),T0-22,'x'+(n+1),'middle',ink,small?10:12,600)}
 for(let k=1;k<=SP_K;k++)h+=txt(L-rr-(small?14:8),Y(k)+4,small?String(k):'状态 '+k,'end',muted,small?10:11);
 legend=legendItem('红线：最大和 + 回溯得到的最可能配置',red)+legendItem('灰色虚线：每个格点指回前一结点的最佳状态',muted,'dashed')+legendItem('紫色虚线圈：各结点边缘概率最大的状态',purple,'dashed');
 const lv=spLogP(y,J,V.path),lm=spLogP(y,J,mm);
 r=readout('最可能的配置 / 各自最大拼起来',T`${V.path.join('')}\ /\ ${mm.join('')}`)+readout(T`两者的 $\ln\tilde p$`,T`${fmt(lv,3)}\ /\ ${fmt(lm,3)}`)+readout('概率之比',fmt(Math.exp(lv-lm),2));
 return{f,h,legend,r};
}
defaults.sumprod={J:1.5,node:4,cv:0,q:0};
topics.sumprod={name:'和积算法与最大和算法',source:'PDF 第 523–545 页',steps:['链上的消息传递','观测到一个结点','因子图上的和积算法','各自最大 ≠ 一起最大','最大和与回溯'],};
state.params.sumprod=structuredClone(defaults.sumprod);
controlSpecs.sumprod=[['J','相邻结点的耦合强度 $J$',0,3,.1,1,''],['node','查看的结点 $n$',1,8,1,0,''],['cv','把结点 $n$ 固定为（0 表示不固定，第 2 步）',0,3,1,0,''],['q','表 8.1 中移到 $(x=1,y=1)$ 的概率（第 4 步）',0,.3,.01,2,'']];
presetBank.sumprod=[['J = 0：各结点互不影响',{J:0}],['J = 1.5：相邻结点倾向相同',{J:1.5}],['J = 3：强耦合',{J:3}]];
lessons.sumprod=[
 {title:'链上的消息传递',p:[T`已知联合分布，怎样求某个变量的边缘概率？笔记 8-051（第 523–525 页）：链上有 $N$ 个结点、每个 $K$ 种状态时，直接把其余变量全部求和要算 $K^N$ 项，随链长指数增长。但联合分布是相邻因子的乘积，可以利用乘法分配律 $ab+ac=a(b+c)$，从一端开始每次求和消掉一个变量（变量消去），计算量只有 $O(NK^2)$。`,T`笔记 8-053（第 525–527 页）把这写成消息：$\mu_\alpha(x_n)$ 从左往右传（蓝色），$\mu_\beta(x_n)$ 从右往左传（橙色），每个结点把收到的两条消息相乘就得到边缘概率 $p(x_n)=\frac1Z\mu_\alpha(x_n)\mu_\beta(x_n)$。笔记 8-054：把两个方向的消息各算一遍并存起来，所有结点的边缘概率就都有了，计算量只是求一个结点的两倍。`],example:{title:'例子：8 个结点、3 种状态',p:[T`本页每个结点有一个带噪声的读数 $y_n$，相邻结点用 $\psi(a,b)=e^{J[a=b]}$ 鼓励取相同状态。直接求和要 $3^8=6561$ 项，消息传递只要约 $(N-1)K^2=63$ 次乘法；$J=1.5$ 时两者给出同一个 $Z=440.35$。`,T`$J=0$ 时各结点互不相关，$x_1$ 只看自己的读数 $1.37$，状态 $1$ 的概率 $0.58$；$J=1.5$ 时邻居都偏向状态 $2$，$x_1$ 被“拉”过去，状态 $2$ 的概率升到 $0.68$。$x_4$ 的边缘概率是 $(0.031,0.744,0.226)$。`]},eq:[T`p(x_n)=\frac1Z\mu_\alpha(x_n)\mu_\beta(x_n)`,T`\mu_\alpha(x_n)=\sum_{x_{n-1}}\psi_{n-1,n}(x_{n-1},x_n)\,\mu_\alpha(x_{n-1})`],terms:[T`笔记 8-051–8-054（第 523–528 页），书中式 (8.49)–(8.57) 与图 8.38。本页把每个结点的读数因子 $\phi_n(x_n)=e^{-(y_n-x_n)^2/0.72}$ 并入相邻因子；读数、真实状态和 $\psi$ 的形式是本页设定。笔记 8-054 指出书中 $O(N^2M^2)$ 应为 $O(N^2K^2)$。`],try:T`把 $J$ 从 $0$ 拖到 $3$，看下方各结点的边缘概率怎样被邻居“拉平”；拖动“查看的结点”，对照读数中的边缘概率。`,deeper:T`笔记 8-053 指出这里隐含了 Chapman–Kolmogorov 方程：从 $A$ 的状态 $i$ 经过 $B$ 到达 $C$ 的状态 $j$ 的概率，等于对 $B$ 的所有状态求和。消息 $\mu_\alpha$ 就是一步步这样累积的。`},
 {title:'观测到一个结点',p:[T`如果某个结点被观测到了，取值固定为 $\hat x_i$，怎么办？笔记 8-054（第 528 页）和 8-067（第 539 页）：只需把这个变量“钉住”，求和时不再对它求和，只取 $x_i=\hat x_i$ 这一项。相当于把它的因子乘上指示函数 $I(x_i,\hat x_i)$，从它发出的消息也只剩一个值。`,T`观测的影响会沿着链传开：越近的邻居变化越大，越远影响越小，变化的大小取决于耦合强度 $J$。图中实心紫色的结点是被固定的结点。`],example:{title:'例子：J = 1.5，把 x₄ 固定为状态 3',p:[T`固定前 $x_5$ 的边缘概率是 $(0.00,0.39,0.60)$，固定后变成 $(0.00,0.05,0.95)$；另一侧的 $x_3$ 从 $(0.10,0.87,0.04)$ 变成 $(0.18,0.69,0.13)$。`,T`$x_3$ 的读数 $1.68$ 本身更像状态 $2$，所以变化没有 $x_5$（读数 $2.59$）那么大。离 $x_4$ 很远的 $x_8$ 几乎不变（状态 $1$ 的概率 $0.96\to0.97$）。`]},eq:[T`\tilde p(\mathbf x)\prod_iI(x_i,\hat x_i)`],terms:[T`笔记 8-054、8-067（第 528、539 页）。本页用滑块固定所选结点，固定的值是本页设定。`],try:T`用本步的初始设置，把“固定为”从 $3$ 改成 $1$、$2$，看两侧的边缘概率怎样变化；再把 $J$ 调到 $0$，看固定一个结点还会不会影响别人。`,deeper:T`有观测时，消息传递求出的是条件分布 $p(x_n\mid\hat x_i)$，归一化常数变成 $p(\hat x_i)$ 的倍数。隐马尔可夫模型里，所有观测结点都是这样“钉住”的。`},
 {title:'因子图上的和积算法',p:[T`链以外的结构怎么办？笔记 8-056–8-058（第 528–530 页）：对树形的无向图、有向图和多树，都可以先画成因子图：变量用圆圈，每个因子用一个方块，方块只连接它所含的变量，联合分布就是所有因子的乘积。因子图是二分图，树形图转成的因子图仍然是树。`,T`和积算法有两种消息（笔记 8-063，第 531–536 页）：因子传给变量的消息，是把因子乘上其他变量传来的消息，再对这些变量求和；变量传给因子的消息，是其他因子传给它的消息的乘积。叶子变量发出 $1$。某个变量的边缘概率就是传给它的所有消息之积。图中每条边上画了两个方向的消息（各两根柱子，对应 $x=0,1$）。`],example:{title:'例子：书中图 8.51 的结构',p:[T`$x_2$ 收到三条消息：$f_a$ 传来 $(4,3)$，$f_b$ 传来 $(3,4)$，$f_c$ 传来 $(3,5)$。相乘得 $\tilde p(x_2)=(36,60)$，$Z=96$，所以 $p(x_2=1)=0.625$，和直接对 $16$ 种组合求和的结果一样。`,T`$x_3$ 收到 $f_b$ 的消息 $(57,39)$，它已经包含了 $x_1,x_2,x_4$ 一侧的全部信息：$p(x_3=1)=39/96=0.4063$。`]},eq:[T`\mu_{f_s\to x}(x)=\sum_{x_1,\dots,x_M}f_s(x,x_1,\dots,x_M)`,T`\qquad\times\prod_m\mu_{x_m\to f_s}(x_m)`,T`\mu_{x_m\to f_s}(x_m)=\prod_{l\in\mathrm{ne}(x_m)\setminus f_s}\mu_{f_l\to x_m}(x_m)`,T`p(x)\propto\prod_{s\in\mathrm{ne}(x)}\mu_{f_s\to x}(x)`],terms:[T`笔记 8-056–8-066（第 528–539 页），书中式 (8.59)–(8.86) 与图 8.51。三个因子的数值表是本页设定：$f_a(x_1,x_2)=\begin{pmatrix}3&1\\1&2\end{pmatrix}$、$f_b(x_2,x_3)=\begin{pmatrix}1&2\\3&1\end{pmatrix}$、$f_c(x_2,x_4)=\begin{pmatrix}2&1\\1&4\end{pmatrix}$（行是第一个变量）。`],try:T`拖动“查看的结点”（$1$ 到 $4$），看紫色高亮的变量换了以后，读数中参与相乘的消息怎样变化。`,deeper:T`笔记 8-064：先从叶子向某个根传一遍，再从根向叶子传回来，每条边两个方向的消息就都有了，所有变量的边缘概率随取随用。同一因子内几个变量的联合边缘概率，是该因子乘以这些变量传来的消息（笔记 8-065）。`},
 {title:'各自最大 ≠ 一起最大',p:[T`另一类问题是找概率最大的配置 $\mathbf x^{\max}$。笔记 8-068（第 539 页）提醒一个常见错误：用和积算法求出每个变量各自的边缘概率，分别取最大，再拼起来。这样拼出的组合不一定是联合概率最大的，甚至可能概率为 $0$。`,T`书中表 8.1 就是反例：$x$ 的边缘概率 $p(x=0)=0.6$ 最大，$y$ 的边缘概率 $p(y=0)=0.7$ 最大，但组合 $(0,0)$ 的联合概率只有 $0.3$，联合概率最大的是 $(1,0)$，为 $0.4$。`],example:{title:'例子：表 8.1',p:[T`$p(0,0)=0.3$、$p(1,0)=0.4$、$p(0,1)=0.3$、$p(1,1)=0$。紫色虚线框（各自最大）在 $(0,0)$，红框（一起最大）在 $(1,0)$。`,T`把概率从 $(1,0)$ 移到 $(1,1)$：移 $0.1$ 以上时 $(1,0)$ 不再最大；移到 $0.2$ 以上时 $p(y=1)$ 超过 $p(y=0)$，紫色虚线框跳到 $(0,1)$，它和 $(0,0)$ 并列最大（都是 $0.3$）。滑动时两个框何时重合、何时分开，完全取决于整个表，而不是各自的边缘。`]},eq:[T`\mathbf x^{\max}=\arg\max_{\mathbf x}p(\mathbf x)`,T`\qquad\ne\big(\arg\max_{x_n}p(x_n)\big)_{n=1}^{N}`],terms:[T`笔记 8-068（第 539 页），书中表 8.1。把概率从 $(1,0)$ 移到 $(1,1)$ 的滑块是本页设定。`],try:T`在“更多参数”里把移动的概率从 $0$ 拖到 $0.3$，看红框和紫色虚线框什么时候重合。`,deeper:T`边缘概率回答“单看这个变量最可能是什么”，最大配置回答“整体最可能是什么样”。两者是不同的问题，要用不同的算法：前者用和积，后者用下一步的最大和。`},
 {title:'最大和与回溯',p:[T`求最大配置时，把和积算法里的“求和”换成“取最大”、把“乘积”换成“对数相加”，就得到最大和算法（笔记 8-069、8-070，第 539–543 页）。取对数是为了避免很多小概率连乘后下溢；$\max$ 和 $\ln$ 可以交换，因为对数是单调的。`,T`但只传消息还不够：最大的配置可能不止一个，各结点单独取最大会拼错（笔记 8-070）。所以在向前传消息时，每个状态都记下“前一个结点取哪个状态时最好”（图中灰色虚线，书中式 8.101 的 $\phi(x_n)$）；最后从末尾最大的状态出发，沿这些指针往回走（回溯，书中图 8.53），得到红色的最可能配置。`],example:{title:'例子：J = 3',p:[T`最大和 + 回溯得到 $x=22222221$，$\ln\tilde p=11.911$，概率 $0.213$。各结点边缘概率最大的状态拼起来是 $22222311$（$x_6$ 取 $3$ 的概率 $0.55$、$x_7$ 取 $1$ 的概率 $0.47$），$\ln\tilde p=11.227$，概率只有 $0.108$，前者是它的 $1.98$ 倍。`,T`$J=1.5$ 时两者都是 $22223311$。耦合越强，相邻状态的搭配越重要，各自取最大就越容易出错。格点下方的数字是该格点的最大和消息减去本列最大值。`]},eq:[T`\mu_{f\to x}(x)=\max_{x_1,\dots,x_M}\Big[\ln f(x,x_1,\dots,x_M)`,T`\qquad+\sum_m\mu_{x_m\to f}(x_m)\Big]`,T`x_{n-1}^{\max}=\phi(x_n^{\max})`],terms:[T`笔记 8-069–8-071（第 539–545 页），书中式 (8.87)–(8.102) 与图 8.53。笔记第 543–544 页指出书中 $\mu_{f_{n-1,n}\to x_n}$ 与式 (8.101) 的最后一项应为 $x_{n-1}$。`],try:T`用本步的初始设置（$J=3$），对比红线和紫色虚线圈；再把 $J$ 调到 $1.5$，看两者重合。`,deeper:T`笔记 8-074：隐马尔可夫模型中求最可能的隐状态序列的维特比算法，就是最大和算法在链上的特例（第 13 章）。`}
];
quizBank.sumprod=[
 question(T`链上有 $N$ 个结点、每个 $K$ 种状态，用消息传递求一个边缘概率的计算量大约是？`,[[T`$K^N$`,T`那是直接求和。`],[T`$O(NK^2)$`,T`每消去一个变量要 $K^2$ 次运算。`],[T`$O(N^2)$`,T`还与 $K$ 有关。`],[T`$O(K)$`,T`链越长计算越多。`]],1,T`看读数中的计算量。`,T`第 1 步。`,{J:1.5,node:4,cv:0}),
 question(T`把一个结点固定为观测值后，求和时它怎样处理？`,[[T`照常对它求和`,T`观测到的变量不再求和。`],[T`只取观测值那一项，相当于乘上指示函数`,T`笔记 8-067 的做法。`],[T`把它从图中删掉，邻居互不相连`,T`它仍然连接两侧，只是取值固定。`],[T`令它的消息全为 $0$`,T`那样所有概率都变成 $0$。`]],1,T`看实心紫色结点。`,T`第 2 步的初始设置。`,{J:1.5,node:4,cv:3}),
 question(T`和积算法中，变量 $x$ 的边缘概率怎样得到？`,[[T`把传给 $x$ 的所有因子消息相乘（再归一化）`,T`书中式 (8.63)。`],[T`把 $x$ 发出的消息相加`,T`要用传入的消息。`],[T`只看最近的一个因子`,T`要用所有相邻因子。`],[T`对所有变量的所有取值穷举`,T`那是直接求和。`]],0,T`看读数中参与相乘的消息。`,T`第 3 步拖动查看的结点。`,{node:2}),
 question(T`表 8.1 中，各自边缘概率最大的组合 $(0,0)$ 联合概率是多少？`,[[T`$0.4$，是最大的`,T`$0.4$ 是 $(1,0)$。`],[T`$0.3$，不是最大的`,T`联合最大的是 $(1,0)$ 的 $0.4$。`],[T`$0$`,T`$(1,1)$ 才是 $0$。`],[T`$0.42$`,T`不是边缘概率之积。`]],1,T`看红框和紫色虚线框。`,T`第 4 步。`,{q:0}),
 question(T`最大和算法为什么需要回溯？`,[[T`为了让计算更快`,T`回溯是为了得到一致的配置。`],[T`各结点单独取最大可能拼出不是最大的组合，要沿记录的指针往回找`,T`笔记 8-070、8-071。`],[T`为了算边缘概率`,T`那是和积算法。`],[T`为了避免下溢`,T`那是取对数的原因。`]],1,T`对比红线和紫色虚线圈。`,T`第 5 步，$J=3$。`,{J:3})
];
derivations.sumprod=[['变量消去',T`p(x_n)=\frac1Z\Big[\sum_{x_{n-1}}\psi_{n-1,n}\cdots\Big[\sum_{x_1}\psi_{1,2}\Big]\cdots\Big]\,\allowbreak\Big[\sum_{x_{n+1}}\psi_{n,n+1}\cdots\Big[\sum_{x_N}\psi_{N-1,N}\Big]\cdots\Big]`,T`笔记 8-051、8-053（第 524–525 页），书中式 (8.52)：方括号里依次就是 $\mu_\alpha$ 和 $\mu_\beta$。`],['配分函数',T`\sum_{x_n}p(x_n)=1\ \Rightarrow\ Z=\sum_{x_n}\mu_\alpha(x_n)\mu_\beta(x_n)`,T`笔记 8-053（第 526 页）：在任意一个结点上算 $K$ 次就得到 $Z$。`],['边缘概率 = 消息之积',T`p(x)=\sum_{\mathbf x\setminus x}\prod_{s\in\mathrm{ne}(x)}F_s(x,X_s)=\prod_{s\in\mathrm{ne}(x)}\Big[\sum_{X_s}F_s(x,X_s)\Big]=\prod_s\mu_{f_s\to x}(x)`,T`笔记 8-063（第 532–533 页），书中式 (8.61)–(8.64)：各子树的变量互不重叠，求和与乘积可以交换。`],['因子到变量',T`\mu_{f_s\to x}(x)=\sum_{x_1,\dots,x_M}f_s(x,x_1,\dots,x_M)\,\allowbreak\prod_{m}\Big[\sum_{X_{sm}}G_m(x_m,X_{sm})\Big]`,T`笔记 8-063（第 533–534 页），书中式 (8.65)–(8.66)：方括号就是变量传给因子的消息 $\mu_{x_m\to f_s}(x_m)$。`],['最大与乘积交换',T`\max(ab,ac)=a\max(b,c)\ (a\ge0),\qquad\ln\max_{\mathbf x}p(\mathbf x)=\max_{\mathbf x}\ln p(\mathbf x)`,T`笔记 8-069、8-070（第 539–541 页），书中式 (8.90)–(8.91)。`]];
assemblyConnections.sumprod=[
 {title:'工位状态的平滑估计',body:[T`一条装配线上相邻工位的状态往往相关（例如同一批来料）。把每个工位的检测读数当作结点因子、相邻关系当作耦合，用第 1 步的消息传递就能得到每个工位状态的概率，比只看自己的读数更稳。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步 $J=1.5$ 时 $x_1$ 被邻居拉到状态 $2$。`],['计算量',T`链长 $N$ 增加时只线性增长。`]]},
 {title:'确认一个工位后更新其他工位',body:[T`人工确认了某个工位的真实状态后，把它固定（第 2 步），其他工位的概率随之更新，离它越近变化越大。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 2 步固定 $x_4$ 后 $x_5$ 的状态 $3$ 概率从 $0.60$ 升到 $0.95$。`],['耦合',T`$J=0$ 时固定一个结点不影响其他结点。`]]},
 {title:'故障诊断的因子图',body:[T`把部件状态、传感器读数和它们之间的关系画成因子图，只要图是树形的，和积算法就能精确算出每个部件的故障概率（第 3 步）。有环时可以用循环信念传播近似。`,T`这是教学推演，未核对。`],more:[['图模型模块',T`那里讲有向图和无向图，本页讲怎样在上面计算。`],['在本页试试',T`第 3 步每个变量的概率都只需一次两遍的消息传递。`]]},
 {title:'别把各自最可能的状态拼起来',body:[T`判断整条线最可能的状态组合时，不能把每个工位各自最可能的状态拼起来（第 4、5 步），可能得到一个整体上不太可能、甚至不可能的组合。要用最大和算法。`,T`这是一般性提醒。`],more:[['在本页试试',T`第 5 步 $J=3$ 时拼起来的组合概率只有最优组合的一半。`],['隐马尔可夫模型',T`维特比算法就是这里的最大和。`]]},
 {title:'动作序列的最优安排',body:[T`机器人一连串动作各有几种选法、相邻动作之间有切换代价时，找总代价最小的动作序列就是在链上做最大和（取负代价为对数概率），用回溯得到整条序列（第 5 步）。`,T`这是教学推演，未核对。`],more:[['计算量',T`和第 1 步一样只需 $O(NK^2)$。`],['回溯',T`每个格点只要记住一个指针。`]]}
];
// ---- Slice sampling, Hamiltonian Monte Carlo and partition-function ratios (PRML notes 11-043 to 11-061, PDF pages 772-802).
// One-dimensional target used in steps 1-2 (page setting): two bumps, p~(z) = exp(-(z+1)^2/(2 0.55^2)) + 0.7 exp(-(z-1.5)^2/(2 0.45^2)); E(z) = -ln p~(z).
const HMC_A=[1,-1,.55],HMC_B=[.7,1.5,.45];
const hmcPt=z=>HMC_A[0]*Math.exp(-((z-HMC_A[1])**2)/(2*HMC_A[2]**2))+HMC_B[0]*Math.exp(-((z-HMC_B[1])**2)/(2*HMC_B[2]**2));
const hmcE=z=>-Math.log(hmcPt(z));
const hmcdE=z=>{const a=HMC_A[0]*Math.exp(-((z-HMC_A[1])**2)/(2*HMC_A[2]**2)),b=HMC_B[0]*Math.exp(-((z-HMC_B[1])**2)/(2*HMC_B[2]**2));return(a*(z-HMC_A[1])/HMC_A[2]**2+b*(z-HMC_B[1])/HMC_B[2]**2)/(a+b)};
// Normaliser and the mass to the right of the barrier, by the trapezoid rule on [-6, 6].
const HMC_NORM=(()=>{let Z=0,R=0,zb=0;const h=.001;let best=Infinity;for(let z=-.5;z<=1;z+=h){const v=hmcPt(z);if(v<best){best=v;zb=z}}for(let i=0;i<=12000;i++){const z=-6+i*h,w=(i===0||i===12000?.5:1)*h*hmcPt(z);Z+=w;if(z>zb)R+=w}return{Z,right:R/Z,zb}})();
// One slice-sampling update (notes 11-043, figure 11.13): u ~ U(0, p~(z)), place a window of width w at random around z, step out by w while the ends are inside the slice, then shrink towards z until a point inside the slice is drawn.
function hmcSliceStep(z,w,r){const u=r()*hmcPt(z);let lo=z-w*r(),hi=lo+w;const w0=[lo,hi];let evals=2;while(hmcPt(lo)>u){lo-=w;evals++}while(hmcPt(hi)>u){hi+=w;evals++}const out=[lo,hi],props=[];
 for(;;){const zs=lo+r()*(hi-lo);evals++;const ok=hmcPt(zs)>=u;props.push([zs,ok]);if(ok)return{z0:z,u,w0,out,props,z:zs,evals};if(zs<z)lo=zs;else hi=zs}}
function hmcSliceChain(seed,w,n){const r=rng(seed+9101);let z=0;const rec=[],zs=[];for(let i=0;i<n;i++){const s=hmcSliceStep(z,w,r);rec.push(s);z=s.z;zs.push(z)}return{rec,zs}}
// The exact slice {z : p~(z) >= u} as a list of intervals (scan on a fine grid, then bisect each crossing).
function hmcSliceSet(u){const f=z=>hmcPt(z)-u,out=[];let a=-6,fa=f(a),start=fa>=0?a:null;const bis=(x0,x1)=>{let f0=f(x0);for(let k=0;k<50;k++){const m=(x0+x1)/2,fm=f(m);if((fm>=0)===(f0>=0)){x0=m;f0=fm}else x1=m}return(x0+x1)/2};
 for(let i=1;i<=1200;i++){const b=-6+i*.01,fb=f(b);if((fa>=0)!==(fb>=0)){const c=bis(a,b);if(fb>=0)start=c;else{out.push([start,c]);start=null}}a=b;fa=fb}if(start!==null)out.push([start,6]);return out}
// Leapfrog (11.64)-(11.66) with unit mass: half step in r, full step in z, half step in r. Works on arrays.
function hmcLeap(z,r,eps,L,grad){z=z.slice();r=r.slice();const path=[[z.slice(),r.slice()]];let g=grad(z);for(let l=0;l<L;l++){for(let i=0;i<z.length;i++)r[i]-=eps/2*g[i];for(let i=0;i<z.length;i++)z[i]+=eps*r[i];g=grad(z);for(let i=0;i<z.length;i++)r[i]-=eps/2*g[i];path.push([z.slice(),r.slice()])}return{z,r,path}}
// HMC on the 1-D target: resample r ~ N(0, 1) (11-050), run L leapfrog steps, accept with min(1, exp(H - H*)) (11.67).
function hmc1d(seed,eps,L,n){const r=rng(seed+9201);let z=-1;const its=[];let acc=0;const H=(z,p)=>hmcE(z)+p*p/2;
 for(let i=0;i<n;i++){const p0=normal(r),T=hmcLeap([z],[p0],eps,L,q=>[hmcdE(q[0])]),H0=H(z,p0),H1=H(T.z[0],T.r[0]),a=Number.isFinite(H1)?Math.min(1,Math.exp(H0-H1)):0,ok=r()<a;if(ok)acc++;its.push({z0:z,p0,path:T.path,H0,H1,ok});if(ok)z=T.z[0]}
 return{its,acc:acc/n,zs:its.map((t,i)=>t.ok?t.path[L][0][0]:t.z0)}}
// Three integrators on H = z^2 / 2 + r^2 / 2 (sigma = 1) from (z, r) = (0, 1): Euler, modified Euler (r first, then z with the new r), leapfrog (notes 11-051).
function hmcIntegrators(eps,L){const eu=[[0,1]],me=[[0,1]],lf=[[0,1]];let [z,r]=[0,1];for(let l=0;l<L;l++){[z,r]=[z+eps*r,r-eps*z];eu.push([z,r])}[z,r]=[0,1];for(let l=0;l<L;l++){r=r-eps*z;z=z+eps*r;me.push([z,r])}
 const T=hmcLeap([0],[1],eps,L,q=>[q[0]]);T.path.forEach(s=>lf.push([s[0][0],s[1][0]]));lf.shift();const H=q=>(q[0]**2+q[1]**2)/2;return{eu,me,lf,H}}
// Two-dimensional Gaussian with standard deviations 1 and smin along axes rotated by 45 degrees (11-056).
function hmcG2(smin){const c=Math.SQRT1_2,P=[1,1/smin**2];const toU=z=>[c*z[0]+c*z[1],-c*z[0]+c*z[1]],fromU=u=>[c*u[0]-c*u[1],c*u[0]+c*u[1]];const E=z=>{const u=toU(z);return(P[0]*u[0]**2+P[1]*u[1]**2)/2},grad=z=>{const u=toU(z),gu=[P[0]*u[0],P[1]*u[1]];return[c*gu[0]-c*gu[1],c*gu[0]+c*gu[1]]};return{E,grad,toU,fromU,s:[1,smin]}}
// HMC and random-walk Metropolis (proposal sd smin) on the 2-D Gaussian; Metropolis gets L proposals per HMC iteration (the same number of gradient / density evaluations).
function hmc2d(seed,eps,L,smin,n){const G=hmcG2(smin),r=rng(seed+9301);let z=G.fromU([-1.5,0]);const hz=[z.slice()];let acc=0;
 for(let i=0;i<n;i++){const p=[normal(r),normal(r)],T=hmcLeap(z,p,eps,L,G.grad),H0=G.E(z)+(p[0]**2+p[1]**2)/2,H1=G.E(T.z)+(T.r[0]**2+T.r[1]**2)/2,a=Number.isFinite(H1)?Math.min(1,Math.exp(H0-H1)):0;if(r()<a){z=T.z;acc++}hz.push(z.slice())}
 const r2=rng(seed+9302);let m=G.fromU([-1.5,0]);const mz=[m.slice()];let macc=0;for(let i=0;i<n*L;i++){const q=[m[0]+smin*normal(r2),m[1]+smin*normal(r2)];if(r2()<Math.exp(G.E(m)-G.E(q))){m=q;macc++}mz.push(m.slice())}
 const jump=(zs,k)=>{let s=0,c=0;for(let i=k;i<zs.length;i+=k){s+=Math.abs(G.toU(zs[i])[0]-G.toU(zs[i-k])[0]);c++}return s/c};
 return{hz,mz,acc:acc/n,macc:macc/(n*L),hj:jump(hz,1),mj:jump(mz,L)}}
// Expected HMC acceptance at stationarity: z drawn exactly from the target, r ~ N(0, I), averaged over m draws.
function hmcAccCurve(seed,L,smin,epsList,m){const G=hmcG2(smin);return epsList.map((eps,k)=>{const r=rng(seed+9401+k);let s=0;for(let j=0;j<m;j++){const z=G.fromU([normal(r),smin*normal(r)]),p=[normal(r),normal(r)],T=hmcLeap(z,p,eps,L,G.grad),dH=G.E(T.z)+(T.r[0]**2+T.r[1]**2)/2-G.E(z)-(p[0]**2+p[1]**2)/2;s+=Number.isFinite(dH)?Math.min(1,Math.exp(-dH)):0}return s/m})}
// Partition-function ratio (notes 11-058 to 11-061): E0 = z^2 / 2, E1 = (z - mu)^2 / (2 s^2) with s = 0.4, so ln(Z1 / Z0) = ln 0.4 exactly.
// E_alpha = (1 - alpha) E0 + alpha E1 (11.75) is again quadratic, so each intermediate distribution is a Gaussian we can sample exactly.
const HMC_S1=.4;
function hmcAlpha(a,mu){const lam=(1-a)+a/HMC_S1**2,m=a*mu/HMC_S1**2/lam;return{lam,m,sd:1/Math.sqrt(lam)}}
// One chained estimate with n stages and budget samples split evenly; n = 1 is the direct estimate (11.72) with samples from p0.
function hmcChain(r,mu,n,budget){const per=Math.max(1,Math.floor(budget/n));let ln=0;for(let i=1;i<=n;i++){const a0=(i-1)/n,a1=i/n,P=hmcAlpha(a0,mu);let s=0;for(let j=0;j<per;j++){const z=P.m+P.sd*normal(r),d=(z-mu)**2/(2*HMC_S1**2)-z*z/2;s+=Math.exp(-(a1-a0)*d)}ln+=Math.log(s/per)}return ln}
function hmcChainRuns(seed,mu,n,budget,reps){const r=rng(seed+9501+n*101);return Array.from({length:reps},()=>hmcChain(r,mu,n,budget))}
const hmcCache=new Map();
function hmcCached(key,fn){if(hmcCache.has(key))return hmcCache.get(key);const v=fn();if(hmcCache.size>30)hmcCache.delete(hmcCache.keys().next().value);hmcCache.set(key,v);return v}
const hmcHist=(zs,lo,hi,nb)=>{const c=Array(nb).fill(0),bw=(hi-lo)/nb;zs.forEach(z=>{const k=Math.floor((z-lo)/bw);if(k>=0&&k<nb)c[k]++});return c.map((v,k)=>[lo+k*bw,v/(zs.length*bw)])};
function hmcPlot(){
 const p=current(),step=state.step,seed=state.seed,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 const f=frame(0,1,0,1,'',''),W=f.W,Hh=f.H,gap=14,pw=(W-gap)/2,small=W<560;let h='',legend='',r;
 const txt=(x,y,s,anchor,col,size)=>'<text x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;fill:'+col+'">'+s+'</text>';
 const histDraw=(P,hs,col)=>hs.map(([x0,v],k)=>{const x1=k+1<hs.length?hs[k+1][0]:x0+(hs[1][0]-hs[0][0]);return'<rect x="'+fmt(P.X(x0),1)+'" y="'+fmt(P.Y(v),1)+'" width="'+fmt(Math.max(0,P.X(x1)-P.X(x0)-1),1)+'" height="'+fmt(Math.max(0,P.B-P.Y(v)),1)+'" fill="'+col+'" fill-opacity=".35"/>'}).join('');
 const dens=(P,lo,hi)=>polyline(Array.from({length:241},(_,i)=>{const z=lo+(hi-lo)*i/240;return[P.X(z),P.Y(hmcPt(z)/HMC_NORM.Z)]}),ink,2);
 if(step===0){
  // Slice sampling: one update in detail, and the histogram of a long run.
  const w=p.w,k=Math.round(p.it),S=hmcCached('s'+seed+'/'+w.toFixed(2),()=>hmcSliceChain(seed,w,4000)),q=S.rec[k-1];
  const A=panelFrame(0,0,pw,Hh,-4,4,0,1.35,'z',small?'第 '+k+' 次更新':'第 '+k+' 次切片更新','hmc-clip-a'),B=panelFrame(pw+gap,0,pw,Hh,-3.5,3.5,0,.65,'z',small?'4000 个样本':'4000 次迭代的样本直方图','hmc-clip-b');
  const zs=Array.from({length:321},(_,i)=>-4+i/40);
  h+=A.h+'<g clip-path="'+A.clip+'">'+'<path d="M'+fmt(A.X(-4),1)+','+fmt(A.Y(0),1)+zs.map(z=>'L'+fmt(A.X(z),1)+','+fmt(A.Y(hmcPt(z)),1)).join('')+'L'+fmt(A.X(4),1)+','+fmt(A.Y(0),1)+'Z" fill="'+blue+'" fill-opacity=".1" stroke="none"/>'+polyline(zs.map(z=>[A.X(z),A.Y(hmcPt(z))]),blue,2);
  h+=polyline([[A.X(q.z0),A.Y(0)],[A.X(q.z0),A.Y(hmcPt(q.z0))]],muted,1.4,'4 3')+polyline([[A.X(-4),A.Y(q.u)],[A.X(4),A.Y(q.u)]],muted,1.2,'6 4');
  hmcSliceSet(q.u).forEach(s=>{h+=polyline([[A.X(s[0]),A.Y(q.u)],[A.X(s[1]),A.Y(q.u)]],teal,6).replace('/>',' stroke-opacity=".75"/>')});
  const bar=(iv,y,col)=>polyline([[A.X(iv[0]),A.Y(y)],[A.X(iv[1]),A.Y(y)]],col,2.4)+polyline([[A.X(iv[0]),A.Y(y)-5],[A.X(iv[0]),A.Y(y)+5]],col,2.4)+polyline([[A.X(iv[1]),A.Y(y)-5],[A.X(iv[1]),A.Y(y)+5]],col,2.4);
  h+=bar(q.w0,q.u+.08,muted)+bar(q.out,q.u+.16,orange);
  q.props.forEach(([z,ok],i)=>{const x=A.X(z),y=A.Y(q.u);h+=ok?dot(fmt(x,1),fmt(y,1),6,purple):polyline([[x-5,y-5],[x+5,y+5]],red,2.4)+polyline([[x-5,y+5],[x+5,y-5]],red,2.4);h+=txt(x,y+18,String(i+1),'middle',ok?purple:red,11)});
  h+=dot(fmt(A.X(q.z0),1),fmt(A.Y(0),1),5,ink)+'</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">'+histDraw(B,hmcHist(S.zs,-3.5,3.5,35),teal)+dens(B,-3.5,3.5)+'</g>';
  legend=legendItem(T`$\tilde p(z)$ 与当前点 $z^{(\tau)}$`,blue)+legendItem(T`切片 $\{z:\tilde p(z)\ge u\}$`,teal)+legendItem(T`初始窗口（宽 $w$）`,muted)+legendItem('向外扩展后的区间',orange)+legendItem('× 落在切片外、用来收缩；圆点：接受的新样本',purple,'point')+legendItem(T`右图：样本直方图与 $p(z)$`,teal,'point');
  const ev=S.rec.reduce((s,t)=>s+t.evals,0)/S.rec.length,right=S.zs.filter(z=>z>HMC_NORM.zb).length/S.zs.length;
  r=readout(T`$u$ / 切片段数`,T`${fmt(q.u,3)}\ /\ ${hmcSliceSet(q.u).length}`)+readout(T`扩展后区间 / 新样本 $z^{(\tau+1)}$`,T`[${fmt(q.out[0],2)},\ ${fmt(q.out[1],2)}]\ /\ ${fmt(q.z,2)}`)+readout(T`每次更新平均算 $\tilde p$ 的次数`,fmt(ev,2))+readout(T`右峰样本比例（真实 ${fmt(HMC_NORM.right,3)}）`,fmt(right,3));
  return{f,h,legend,r};
 }
 if(step===1){
  // HMC on the same target: phase-space contours, momentum resampling and leapfrog trajectories.
  const eps=p.eps,L=Math.round(p.L),R=hmcCached('h'+seed+'/'+eps.toFixed(3)+'/'+L,()=>hmc1d(seed,eps,L,5000));
  const A=panelFrame(0,0,pw,Hh,-3,3.5,-3.5,3.5,'位置 z',small?'相空间 (z, r)':'相空间 (z, r)：前 12 次迭代','hmc-clip-a'),B=panelFrame(pw+gap,0,pw,Hh,-3.5,3.5,0,.65,'z',small?'5000 个样本':'5000 次迭代的样本直方图','hmc-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">';
  const Em=hmcE(HMC_A[1]);[.5,1.5,2.5,3.5,5].forEach(dl=>{const lev=Em+dl;let up=[],dn=[];const flush=()=>{if(up.length>1){h+=polyline(up,muted,1,'3 3')+polyline(dn,muted,1,'3 3')}up=[];dn=[]};for(let i=0;i<=400;i++){const z=-3+6.5*i/400,k=lev-hmcE(z);if(k>=0){const v=Math.sqrt(2*k);up.push([A.X(z),A.Y(v)]);dn.push([A.X(z),A.Y(-v)])}else flush()}flush()});
  R.its.slice(0,12).forEach(t=>{const pts=t.path.map(s=>[A.X(s[0][0]),A.Y(s[1][0])]);h+=polyline([[A.X(t.z0),A.Y(0)],[A.X(t.z0),A.Y(t.p0)]],ink,1,'2 3')+polyline(pts,t.ok?red:muted,t.ok?2:1.4,t.ok?'':'5 3')+dot(fmt(pts[0][0],1),fmt(pts[0][1],1),3,ink)+dot(fmt(pts[pts.length-1][0],1),fmt(pts[pts.length-1][1],1),3.6,t.ok?red:muted)});
  h+='</g>'+B.h+'<g clip-path="'+B.clip+'">'+histDraw(B,hmcHist(R.zs,-3.5,3.5,35),red)+dens(B,-3.5,3.5)+'</g>';
  legend=legendItem(T`$H(z,r)=E(z)+\tfrac12 r^2$ 的等高线`,muted,'dashed')+legendItem(T`竖虚线：重新抽动量 $r\sim\mathcal N(0,1)$`,ink,'dashed')+legendItem('红线：被接受的蛙跳轨迹；灰虚线：被拒绝',red)+legendItem(T`右图：样本直方图与 $p(z)$`,red,'point');
  const t0=R.its[0],right=R.zs.filter(z=>z>HMC_NORM.zb).length/R.zs.length;
  r=readout(T`第 1 次迭代 $H$：起点 / 终点`,T`${fmt(t0.H0,3)}\ /\ ${fmt(t0.H1,3)}`)+readout('接受率（5000 次）',fmt(R.acc,3))+readout(T`右峰样本比例（真实 ${fmt(HMC_NORM.right,3)}）`,fmt(right,3));
  return{f,h,legend,r};
 }
 if(step===2){
  // Euler, modified Euler and leapfrog on H = (z^2 + r^2) / 2.
  const eps=p.eps,L=Math.round(p.L),I=hmcIntegrators(eps,L);
  const A=panelFrame(0,0,pw,Hh,-2.4,2.4,-2.4,2.4,'位置 z','相空间 (z, r)','hmc-clip-a'),B=panelFrame(pw+gap,0,pw,Hh,0,L,0,1.5,'蛙跳步数',small?'H 随步数':'每一步的 H（真实值 0.5）','hmc-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">'+polyline(Array.from({length:97},(_,i)=>[A.X(Math.sin(2*PI*i/96)),A.Y(Math.cos(2*PI*i/96))]),ink,1.4,'6 4');
  [[I.eu,orange],[I.me,teal],[I.lf,purple]].forEach(([P,c])=>{const pts=P.filter(q=>Math.abs(q[0])<50&&Math.abs(q[1])<50).map(q=>[A.X(q[0]),A.Y(q[1])]);h+=polyline(pts,c,1.8)+pts.map(q=>dot(fmt(q[0],1),fmt(q[1],1),2.6,c)).join('')});
  h+='</g>'+B.h+'<g clip-path="'+B.clip+'">'+polyline([[B.X(0),B.Y(.5)],[B.X(L),B.Y(.5)]],ink,1.4,'6 4');
  [[I.eu,orange],[I.me,teal],[I.lf,purple]].forEach(([P,c])=>{h+=polyline(P.map((q,l)=>[B.X(l),B.Y(Math.min(5,I.H(q)))]),c,2)});
  h+='</g>';
  legend=legendItem('精确轨迹（圆）',ink,'dashed')+legendItem('欧拉法',orange)+legendItem('改进的欧拉法',teal)+legendItem('蛙跳法',purple);
  const last=P=>P[P.length-1],v=P=>{const x=I.H(last(P));return x>1e4?T`>10^4`:fmt(x,3)};
  r=readout(T`${L} 步后的 $H$：欧拉 / 改进欧拉 / 蛙跳`,T`${v(I.eu)}\ /\ ${v(I.me)}\ /\ ${v(I.lf)}`)+readout(T`真实 $H$ / 步长 $\epsilon$`,T`0.5\ /\ ${fmt(eps,2)}`);
  return{f,h,legend,r};
 }
 if(step===3){
  // HMC against random-walk Metropolis on an elongated Gaussian, and the acceptance-versus-step-size curve.
  const eps=p.eps,L=Math.round(p.L),sm=p.smin,R=hmcCached('g'+seed+'/'+[eps,sm].map(v=>v.toFixed(3)).join()+'/'+L,()=>hmc2d(seed,eps,L,sm,200)),G=hmcG2(sm);
  const xmax=Math.min(2.2,Math.max(4*sm,eps*1.15)),eg=Array.from({length:25},(_,i)=>xmax*(i+1)/25),C=hmcCached('c'+seed+'/'+sm.toFixed(3)+'/'+L+'/'+xmax.toFixed(3),()=>hmcAccCurve(seed,L,sm,eg,160));
  const A=panelFrame(0,0,pw,Hh,-2.8,2.8,-2.8,2.8,'z₁',small?'前 30 次迭代':'前 30 次迭代（同样的计算量）','hmc-clip-a'),B=panelFrame(pw+gap,0,pw,Hh,0,xmax,0,1.05,'步长 ε',small?'接受率':'平均接受率随步长','hmc-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">';
  [1,2].forEach(k=>{h+=polyline(Array.from({length:97},(_,i)=>{const z=G.fromU([k*Math.cos(2*PI*i/96),k*sm*Math.sin(2*PI*i/96)]);return[A.X(z[0]),A.Y(z[1])]}),ink,1.2,'5 4')});
  h+=polyline(R.mz.slice(0,30*L+1).map(z=>[A.X(z[0]),A.Y(z[1])]),muted,1.2).replace('/>',' stroke-opacity=".8"/>');
  const hz=R.hz.slice(0,31);h+=polyline(hz.map(z=>[A.X(z[0]),A.Y(z[1])]),red,1.6)+hz.map(z=>dot(fmt(A.X(z[0]),1),fmt(A.Y(z[1]),1),3.4,red)).join('')+dot(fmt(A.X(hz[0][0]),1),fmt(A.Y(hz[0][1]),1),6,ink)+'</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">'+polyline(eg.map((e,i)=>[B.X(e),B.Y(C[i])]),purple,2.2)+eg.map((e,i)=>dot(fmt(B.X(e),1),fmt(B.Y(C[i]),1),2.6,purple)).join('');
  if(2*sm<=xmax)h+=polyline([[B.X(2*sm),B.U],[B.X(2*sm),B.B]],red,1.4,'6 4');
  h+=polyline([[B.X(Math.min(eps,xmax)),B.U],[B.X(Math.min(eps,xmax)),B.B]],ink,1.6)+'</g>';
  legend=legendItem(T`红点：HMC（每次 $L$ 步蛙跳）`,red,'point')+legendItem(T`灰线：随机游走 Metropolis（每次迭代 $L$ 次提议，提议标准差 $\sigma_{\min}$）`,muted)+legendItem(T`目标分布的 1、2 倍标准差椭圆（$\sigma_{\max}=1$）`,ink,'dashed')+legendItem(T`右图红虚线：$\epsilon=2\sigma_{\min}$；黑线：当前 $\epsilon$`,red,'dashed');
  r=readout('接受率：HMC / Metropolis',T`${fmt(R.acc,2)}\ /\ ${fmt(R.macc,2)}`)+readout('每次迭代沿长轴平均移动：HMC / Metropolis',T`${fmt(R.hj,2)}\ /\ ${fmt(R.mj,2)}`)+readout(T`轨迹长度 $\epsilon L$ / 长轴周期 $2\pi$`,T`${fmt(eps*L,2)}\ /\ 6.28`);
  return{f,h,legend,r};
 }
 // Step 4: ratio of partition functions, direct (11.72) against chaining (11.73)-(11.75).
 const mu=p.mu,n=Math.round(p.nc),D=hmcCached('d'+seed+'/'+mu.toFixed(2),()=>hmcChainRuns(seed,mu,1,1000,40)),Cn=hmcCached('n'+seed+'/'+mu.toFixed(2)+'/'+n,()=>hmcChainRuns(seed,mu,n,1000,40)),tr=Math.log(HMC_S1);
 const st=a=>{const m=a.reduce((s,v)=>s+v,0)/a.length;return[m,Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/(a.length-1))]},sd=st(D),sc=st(Cn),lo=Math.min(-3,...D,...Cn)-.2,hi=Math.max(1,...D,...Cn)+.2;
 const A=panelFrame(0,0,pw,Hh,-3,5,0,1.05,'z',small?'中间分布':'从 p₀ 到 p₁ 的中间分布','hmc-clip-a'),B=panelFrame(pw+gap,0,pw,Hh,-.7,1.7,lo,hi,'',small?'40 次估计':'ln(Z₁/Z₀) 的 40 次估计','hmc-clip-b',[]);
 h+=A.h+'<g clip-path="'+A.clip+'">';
 for(let i=0;i<=n;i++){const a=i/n,P=hmcAlpha(a,mu),c=i===0?blue:i===n?orange:muted;h+=polyline(Array.from({length:161},(_,j)=>{const z=-3+8*j/160;return[A.X(z),A.Y(Math.sqrt(P.lam/(2*PI))*Math.exp(-((z-P.m)**2)*P.lam/2))]}),c,i===0||i===n?2.4:1.2)}
 h+='</g>'+B.h+'<g clip-path="'+B.clip+'">'+polyline([[B.X(-.7),B.Y(tr)],[B.X(1.7),B.Y(tr)]],red,1.6,'6 4');
 const r2=rng(seed+9601);[[D,0,blue],[Cn,1,orange]].forEach(([a,x,c])=>{a.forEach(v=>{h+=dot(fmt(B.X(x+(r2()-.5)*.5),1),fmt(B.Y(v),1),3.4,c,.75)})});
 h+='</g>'+txt(B.X(0),B.B+18,small?'直接':'直接 (n = 1)','middle',muted,small?10:12)+txt(B.X(1),B.B+18,small?'链式':'链式 (n = '+n+')','middle',muted,small?10:12);
 legend=legendItem(T`$p_0$：$E_0=z^2/2$`,blue)+legendItem(T`$p_1$：$E_1=(z-\mu)^2/(2\cdot0.4^2)$`,orange)+legendItem(T`中间分布 $E_\alpha=(1-\alpha)E_0+\alpha E_1$的概率密度`,muted)+legendItem(T`真实值 $\ln(Z_1/Z_0)=\ln 0.4$`,red,'dashed');
 r=readout(T`真实 $\ln(Z_1/Z_0)$`,fmt(tr,3))+readout('直接估计：平均 ± 标准差',T`${fmt(sd[0],3)}\pm${fmt(sd[1],3)}`)+readout(T`链式（$n=${n}$）：平均 ± 标准差`,T`${fmt(sc[0],3)}\pm${fmt(sc[1],3)}`)+readout('每次估计的样本总数','1000');
 return{f,h,legend,r};
}
defaults.hmc={w:1,eps:.2,L:20,it:4,smin:.15,mu:3,nc:10};
topics.hmc={name:'切片采样与哈密顿蒙特卡洛',source:'PDF 第 772–802 页',steps:['切片采样','相空间与重新抽动量','欧拉法与蛙跳法','步长、接受率与随机游走','估计配分函数之比'],};
state.params.hmc=structuredClone(defaults.hmc);
controlSpecs.hmc=[['eps','蛙跳步长 $\\epsilon$（第 2–4 步）',.05,2.2,.05,2,''],['L','每次的蛙跳步数 $L$',1,60,1,0,''],['w','切片的初始宽度 $w$（第 1 步）',.2,4,.1,1,''],['it','查看第几次切片更新（第 1 步）',1,20,1,0,''],['smin','窄方向的标准差 $\\sigma_{\\min}$（第 4 步）',.05,.5,.01,2,''],['mu','$p_1$ 的中心 $\\mu$（第 5 步）',0,4,.1,1,''],['nc','中间分布的个数 $n$（第 5 步）',1,20,1,0,'']];
presetBank.hmc=[['ε = 0.2，L = 20',{eps:.2,L:20}],['ε = 0.3，L = 20（书中常见的演示）',{eps:.3,L:20}],['ε = 1.2，L = 5：步长过大',{eps:1.2,L:5}]];
lessons.hmc=[
 {title:'切片采样',p:[T`有没有不需要提议分布、也不会拒绝样本的采样方法？笔记 11-043（第 772–775 页）介绍的切片采样：在 $z$ 之外再加一个变量 $u$，让 $(z,u)$ 在曲线 $\tilde p(z)$ 下方的区域里均匀分布（书中式 11.51）。对 $u$ 积分就回到 $p(z)$（式 11.52），所以只要在这块区域里均匀地走，丢掉 $u$ 就得到 $p(z)$ 的样本。`,T`每次更新分两步：先在 $0$ 到 $\tilde p(z^{(\tau)})$ 之间均匀抽一个高度 $u$（灰色虚横线）；再在“切片” $\{z:\tilde p(z)\ge u\}$（青色粗线）上均匀抽新的 $z$。切片往往不知道具体在哪，所以先放一个宽 $w$ 的窗口，两端还在切片里就各自向外扩展 $w$（橙色），然后在区间里抽点：落在切片外（红 ×）就把区间从那一侧收缩到这个点，直到抽中（紫色圆点）。`],example:{title:'例子：w = 1，第 4 次更新',p:[T`当前 $z=-1.40$，抽到 $u=0.650$，这时切片有两段：$[-1.51,-0.49]$ 和 $[1.33,1.67]$。初始窗口 $[-1.83,-0.83]$ 的右端还在切片里，向右扩展一次到 $0.17$。第一次抽到 $-0.02$，落在两段之间的空隙，于是把右端收缩到 $-0.02$；第二次抽到 $-0.94$，接受。`,T`这次扩展没有够到右边那一段，没关系：别的更新里 $u$ 较低时切片连成一整段（例如第 1 次 $u=0.057$，切片是 $[-2.31,2.51]$），样本就能跨到另一个峰。4000 次更新后右峰的样本比例是 $0.356$，真实值 $0.365$。`]},eq:[T`\hat p(z,u)=\begin{cases}1/Z_p,&0\le u\le\tilde p(z)\\0,&\text{其他}\end{cases}`,T`\int_0^{\tilde p(z)}\frac1{Z_p}\,du=\frac{\tilde p(z)}{Z_p}=p(z)`],terms:[T`笔记 11-043（第 772–775 页），书中式 (11.51)、(11.52) 与图 11.13。目标分布（两个高斯形的峰）和随机数是本页设定。`],try:T`把 $w$ 调到 $0.2$，看每次更新要算 $\tilde p$ 的次数从约 $5.8$ 次增加到约 $13.5$ 次。`,deeper:T`笔记第 775 页指出 $w$ 并不太关键：太小时要多扩展几次，太大时要多收缩几次，区间长度会自动调整。切片采样也可以用来做吉布斯采样里每个条件分布的采样。`},
 {title:'相空间与重新抽动量',p:[T`随机游走为什么慢？笔记 11-045（第 779–780 页）：样本应集中在“典型集”，它既不在峰顶（体积太小）也不在远处（密度太小）。沿梯度走会掉到峰顶，随机走又没有方向。笔记用卫星打比方：引力把卫星往地球拉，只要再给它一个合适的切向速度，它就能一直绕着轨道转。`,T`哈密顿蒙特卡洛（HMC）把 $z$ 看作位置，势能 $E(z)=-\ln\tilde p(z)$；再加一个动量 $r$，动能 $K(r)=\tfrac12 r^2$。总能量 $H=E+K$（书中式 11.57）沿哈密顿方程（式 11.58、11.59）运动时保持不变（式 11.60，笔记 11-048，第 790 页），所以轨迹沿着 $H$ 的等高线走（左图虚线）。只沿一条等高线走到不了别处，所以每次迭代先从 $\mathcal N(0,1)$ 重新抽一个 $r$（竖虚线），跳到另一条等高线（笔记 11-050，第 792–793 页）。`],example:{title:'例子：ε = 0.2，L = 20',p:[T`第 1 次迭代从 $z=-1$ 出发，抽到 $r=1.12$，$H$ 从 $0.631$ 走到 $0.647$，几乎不变，被接受。5000 次迭代的接受率是 $0.990$。`,T`要从左峰到右峰，必须翻过中间 $E\approx2.6$ 的“山”，也就是要抽到足够大的 $|r|$，所以跨峰不频繁：5000 次后右峰比例是 $0.314$（真实 $0.365$），本页另算了 20000 次是 $0.347$。`]},eq:[T`H(z,r)=E(z)+\tfrac12\|r\|^2`,T`\frac{dz_i}{d\tau}=\frac{\partial H}{\partial r_i},\qquad\frac{dr_i}{d\tau}=-\frac{\partial H}{\partial z_i}`],terms:[T`笔记 11-045–11-050（第 775–793 页），书中式 (11.57)–(11.60)。质量取 1，所以动量就是速度（笔记 11-046，第 790 页）。目标分布与起点是本页设定。`],try:T`把 $\epsilon$ 调到 $0.5$，右峰比例变成 $0.386$：同样的步数，轨迹更长，更容易翻过山。`,deeper:T`$\partial H/\partial z=\partial E/\partial z=-\partial\ln p/\partial z$，所以运动用到了目标分布的梯度（笔记第 789 页）。笔记 11-052（第 795 页）补充：$D$ 维梯度的计算量只是函数值的常数倍，带来的信息却是 $D$ 倍。`},
 {title:'欧拉法与蛙跳法',p:[T`哈密顿方程一般解不出来，要用数值方法一步一步走（笔记 11-051，第 793–795 页）。欧拉法用当前的导数同时更新 $z$ 和 $r$；改进的欧拉法先更新 $r$，再用新的 $r$ 更新 $z$；蛙跳法（书中式 11.64–11.66）把 $r$ 的更新拆成前后两个半步，中间更新一整步 $z$。`,T`这里用最简单的 $H=\tfrac12 z^2+\tfrac12 r^2$，精确轨迹是单位圆（黑虚线），$H$ 恒为 $0.5$。欧拉法（橙色）一圈圈向外转，$H$ 不断变大；改进的欧拉法（青色）和蛙跳法（紫色）基本留在圆上，蛙跳法更准。`],example:{title:'例子：ε = 0.3，走 20 步',p:[T`20 步后的 $H$：欧拉法 $2.802$、改进的欧拉法 $0.464$、蛙跳法 $0.501$（真实 $0.5$）。默认的 $\epsilon=0.2$ 时分别是 $1.096$、$0.555$、$0.503$。`,T`把步长加大到 $1.2$、走 5 步：欧拉法 $43.2$，蛙跳法 $0.506$，但中途最大到过 $0.759$。本页另行推得：对这个 $H$，蛙跳法只在 $\epsilon<2$ 时稳定，$\epsilon=2.05$ 时 20 步后 $H$ 超过 $10^8$。`]},eq:[T`r_i(\tau+\tfrac\epsilon2)=r_i(\tau)-\tfrac\epsilon2\frac{\partial E}{\partial z_i}(z(\tau))`,T`z_i(\tau+\epsilon)=z_i(\tau)+\epsilon\,r_i(\tau+\tfrac\epsilon2)`,T`r_i(\tau+\epsilon)=r_i(\tau+\tfrac\epsilon2)-\tfrac\epsilon2\frac{\partial E}{\partial z_i}(z(\tau+\epsilon))`],terms:[T`笔记 11-051（第 793–795 页），书中式 (11.64)–(11.66)。三种方法对比的设置（起点 $(0,1)$、步长）与稳定条件 $\epsilon<2$ 是本页设定或推导。`],try:T`把 $\epsilon$ 从 $0.2$ 慢慢加到 $2.2$，看紫色轨迹在接近 $2$ 时变形，超过 $2$ 后飞出去。`,deeper:T`笔记第 795 页：连续走 $L$ 步时，相邻两次的半步可以合并成一整步，只有第一步和最后一步需要半步。蛙跳法还保持相空间体积不变，这是后面接受率公式成立的前提。`},
 {title:'步长、接受率与随机游走',p:[T`蛙跳法有误差，$H$ 不会完全不变。所以每走完 $L$ 步，按 Metropolis 的方式以 $\min(1,e^{H-H^*})$ 接受新状态（书中式 11.67，笔记 11-053、11-054，第 795–797 页）。$\epsilon$ 的正负号随机选，轨迹可逆；加上相空间体积不变，就满足细致平衡，样本服从正确的分布。`,T`步长怎么选（笔记 11-056，第 797 页）：目标分布是一个方向标准差 $\sigma_{\max}=1$、另一个方向 $\sigma_{\min}$ 的高斯时，$\epsilon$ 要小于 $\sigma_{\min}$，否则窄方向误差太大、整体被拒绝；要得到独立样本，轨迹长度约需 $L\approx\sigma_{\max}/\sigma_{\min}$。随机游走 Metropolis 的提议也只能和 $\sigma_{\min}$ 同量级，却要约 $(\sigma_{\max}/\sigma_{\min})^2$ 步才能走过长轴。`],example:{title:'例子：σmin = 0.15，ε = 0.2，L = 20',p:[T`HMC 接受率 $0.87$，每次迭代沿长轴平均移动 $1.08$；Metropolis 每次迭代做 20 次提议，接受率 $0.70$，但只移动 $0.44$（红点和灰线各走 30 次迭代）。`,T`把 $\epsilon$ 调到 $0.32$（超过本页推得的稳定界 $2\sigma_{\min}=0.3$）：200 次迭代一次也没有接受。另一个陷阱（笔记 11-055，第 797 页）：$\sigma_{\min}=0.25$、$\epsilon=0.3$、$L=20$ 时 $\epsilon L=6$ 接近长轴的周期 $2\pi$，轨迹几乎绕回起点，接受率 $0.93$ 却只移动 $0.19$。`]},eq:[T`\alpha=\min\big(1,\exp\{H(z,r)-H(z^*,r^*)\}\big)`,T`\epsilon\lesssim\sigma_{\min},\qquad L\approx\sigma_{\max}/\sigma_{\min}`],terms:[T`笔记 11-053–11-057（第 795–799 页），书中式 (11.67)。二维高斯（旋转 45°）、Metropolis 的提议标准差取 $\sigma_{\min}$、同样计算量的比较方式和稳定界 $2\sigma_{\min}$ 是本页设定或推导。`],try:T`在“更多参数”里把 $\sigma_{\min}$ 调到 $0.25$，再把 $\epsilon$ 设为 $0.3$，看红点为什么几乎不动。`,deeper:T`常见的补救办法是每次迭代随机抖动 $\epsilon$ 或 $L$，避免轨迹长度恰好是周期的整数倍。笔记 11-057（第 797–799 页）给出了完整的伪代码：抽 $r$、走 $L$ 步蛙跳、按 $\alpha$ 接受或保留原样本。`},
 {title:'估计配分函数之比',p:[T`采样不需要知道配分函数 $Z$，但模型比较需要：证据 $p(\mathcal D\mid M)$ 里就含有 $Z$（笔记 11-058，第 800 页）。笔记 11-059（第 800–801 页）：两个分布 $p_E\propto e^{-E}$、$p_G\propto e^{-G}$ 的配分函数之比可以写成对 $p_G$ 的期望，从 $p_G$ 抽 $L$ 个样本求平均即可（书中式 11.72；笔记指出书中漏了系数 $1/L$）。这其实就是重要性采样。`,T`两个分布差得远时，大多数样本落在 $p_1$ 几乎为零的地方，少数样本权重极大，估计很不稳。链式法（笔记 11-061，第 801–802 页）在中间插入 $E_\alpha=(1-\alpha)E_0+\alpha E_1$（式 11.75），相邻两个分布很接近，每段用 11.72 估计，再把比值连乘（式 11.74）。`],example:{title:'例子：μ = 3，共 1000 个样本',p:[T`本页取 $E_0=z^2/2$、$E_1=(z-\mu)^2/(2\cdot0.4^2)$，真实值 $\ln(Z_1/Z_0)=\ln0.4=-0.916$。重复 40 次：直接估计 $-1.016\pm0.535$，分成 10 段的链式估计 $-0.853\pm0.164$。`,T`$\mu=4$ 时差距更大：直接估计 $-3.160\pm2.108$，分 20 段 $-0.962\pm0.232$。$\mu=0$ 时两者都很准（$\pm0.03$ 到 $\pm0.05$）。`]},eq:[T`\frac{Z_E}{Z_G}=\mathbb E_{p_G}\big[e^{-E(z)+G(z)}\big]`,T`\qquad\approx\frac1L\sum_{l=1}^{L}e^{-E(z^{(l)})+G(z^{(l)})}`,T`\frac{Z_1}{Z_0}=\frac{Z_1}{Z_{\alpha_{n-1}}}\cdots\frac{Z_{\alpha_1}}{Z_0}`],terms:[T`笔记 11-058–11-061（第 800–802 页），书中式 (11.72)、(11.74)、(11.75)；笔记第 802 页指出书中 11.74 用整数下标、11.75 用 $\alpha$，两处应统一。两个能量函数、等间距的 $\alpha$、总样本数 1000，以及直接从每个中间高斯精确抽样（实际中常要用 MCMC）都是本页设定。`],try:T`把中间分布个数 $n$ 从 $1$ 拖到 $20$，看橙色点怎样向红虚线收拢；再把 $\mu$ 调到 $4$。`,deeper:T`每段估计的是 $\ln$ 平均值，样本少时会偏低（詹森不等式），所以段数不是越多越好：总样本数固定时，每段的样本也在减少。`}
];
quizBank.hmc=[
 question(T`切片采样中，抽到的点落在切片外时怎么办？`,[[T`直接拒绝，保留原样本`,T`切片采样不会拒绝，而是继续抽。`],[T`把区间从那一侧收缩到这个点，再抽`,T`笔记 11-043 的收缩步骤。`],[T`把 $w$ 加倍`,T`扩展发生在抽点之前。`],[T`重新抽一个 $u$`,T`$u$ 在这次更新中保持不变。`]],1,T`看红 × 之后区间的变化。`,T`第 1 步，第 4 次更新。`,{w:1,it:4}),
 question(T`HMC 每次迭代开始时为什么要重新抽动量 $r$？`,[[T`为了让 $H$ 保持不变`,T`重新抽 $r$ 恰恰会改变 $H$。`],[T`只沿一条 $H$ 等高线走不能遍历整个空间，重新抽 $r$ 跳到别的等高线`,T`笔记 11-050。`],[T`为了算梯度`,T`梯度只与 $z$ 有关。`],[T`为了减小蛙跳误差`,T`误差由步长决定。`]],1,T`看竖虚线连接的两条等高线。`,T`第 2 步。`,{eps:.2,L:20}),
 question(T`对 $H=\tfrac12z^2+\tfrac12r^2$，$\epsilon=0.3$ 走 20 步后哪种方法的 $H$ 最接近 $0.5$？`,[[T`欧拉法`,T`欧拉法变成 $2.802$。`],[T`改进的欧拉法`,T`$0.464$，不如蛙跳法。`],[T`蛙跳法`,T`$0.501$。`],[T`三者一样`,T`看读数。`]],2,T`看读数中三个 $H$。`,T`第 3 步。`,{eps:.3,L:20}),
 question(T`$\sigma_{\min}=0.15$、$\epsilon=0.2$、$L=20$ 时，每次迭代沿长轴平均移动的距离，HMC 和 Metropolis（每次迭代 20 次提议）大约是？`,[[T`$0.44$ 和 $1.08$`,T`把两者弄反了。`],[T`$1.08$ 和 $0.44$`,T`HMC 借助梯度走得更远。`],[T`都约 $1$`,T`看读数。`],[T`都约 $0.1$`,T`看读数。`]],1,T`看读数中的“沿长轴平均移动”。`,T`第 4 步的初始设置。`,{eps:.2,L:20,smin:.15}),
 question(T`$\mu=3$ 时，直接用式 (11.72) 估计 $\ln(Z_1/Z_0)$ 的主要问题是？`,[[T`公式本身有偏差`,T`期望是对的，问题在方差。`],[T`$p_0$ 和 $p_1$ 差得远，少数样本权重极大，估计很不稳`,T`40 次估计的标准差是 $0.535$。`],[T`需要知道 $Z_1$`,T`只需要知道 $E_1$。`],[T`样本太多`,T`总样本数和链式法一样。`]],1,T`对比两列点的分散程度。`,T`第 5 步。`,{mu:3,nc:10})
];
derivations.hmc=[['切片的边缘分布',T`\int\hat p(z,u)\,du=\int_0^{\tilde p(z)}\frac{1}{Z_p}\,du=\frac{\tilde p(z)}{Z_p}=p(z)`,T`笔记 11-043（第 773 页），书中式 (11.52)：$(z,u)$ 在曲线下均匀分布，丢掉 $u$ 就是 $p(z)$ 的样本。`],['能量守恒',T`\frac{dH}{d\tau}=\sum_i\Big(\frac{\partial H}{\partial z_i}\frac{\partial H}{\partial r_i}-\frac{\partial H}{\partial r_i}\frac{\partial H}{\partial z_i}\Big)=0`,T`笔记 11-048（第 790 页），书中式 (11.60)：把哈密顿方程代入 $H$ 对时间的导数。`],['体积不变',T`\operatorname{div}V=\sum_i\Big(\frac{\partial}{\partial z_i}\frac{\partial H}{\partial r_i}-\frac{\partial}{\partial r_i}\frac{\partial H}{\partial z_i}\Big)=0`,T`笔记 11-048（第 791–792 页）：相空间中流动的散度为零（刘维尔定理）。`],['细致平衡',T`\tfrac1{Z_H}e^{-H(R)}\delta V\,\tfrac12\min\{1,e^{H(R)-H(R')}\}=\tfrac1{Z_H}e^{-H(R')}\delta V\,\tfrac12\min\{1,e^{H(R')-H(R)}\}`,T`笔记 11-054（第 796–797 页）：两边都等于 $\tfrac{\delta V}{2Z_H}\min\{e^{-H(R)},e^{-H(R')}\}$；$\tfrac12$ 来自 $\epsilon$ 正负号的随机选择，两边体积相同来自刘维尔定理。`],['配分函数之比',T`\frac{Z_E}{Z_G}=\frac{\sum_z e^{-E(z)+G(z)}e^{-G(z)}}{\sum_z e^{-G(z)}}=\mathbb E_{G}\big[e^{-E(z)+G(z)}\big]`,T`笔记 11-059（第 800 页），书中式 (11.72)；用 $L$ 个样本平均时要除以 $L$（笔记第 801 页指出书中漏了 $1/L$）。`]];
assemblyConnections.hmc=[
 {title:'不规则的误差分布',body:[T`装配误差的分布可能有两个峰（例如两批来料），没有现成的抽样公式。只要能算出未归一化的密度，就能用切片采样抽样（第 1 步），不用设计提议分布。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步的直方图和真实密度吻合。`],['宽度',T`$w$ 选得不准只影响速度，不影响正确性。`]]},
 {title:'很多参数一起标定',body:[T`同时标定几十个相互关联的参数时，随机游走会在相关方向上走得很慢。如果误差函数可以求导，HMC 借助梯度沿着长方向一次走很远（第 2、4 步）。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 4 步 HMC 每次迭代沿长轴的移动是 Metropolis 的约 2.4 倍。`],['梯度',T`$D$ 维梯度的代价只是函数值的常数倍。`]]},
 {title:'数值积分的误差',body:[T`仿真机械臂运动时同样要做数值积分：欧拉法会让能量不断增加，蛙跳法（又叫 Verlet 法）能长期保持能量（第 3 步）。`,T`这是一般性提醒。`],more:[['在本页试试',T`第 3 步 $\epsilon=0.3$ 时欧拉法 20 步后能量变成原来的 5.6 倍。`],['步长',T`步长超过稳定界后任何方法都会发散。`]]},
 {title:'参数的尺度不一样',body:[T`有的参数允许几毫米误差，有的只允许几微米。步长必须照顾最紧的那个方向（第 4 步）；更好的办法是先把参数缩放到相近的尺度。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 4 步 $\epsilon$ 超过 $2\sigma_{\min}$ 后一个样本也接受不了。`],['轨迹长度',T`$L$ 约取 $\sigma_{\max}/\sigma_{\min}$。`]]},
 {title:'比较两个误差模型',body:[T`判断“单峰误差模型”还是“双峰误差模型”更符合数据，需要两个模型的证据之比，也就是配分函数之比。两个模型差得远时，用一串中间模型连接起来估计更稳（第 5 步）。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 5 步 $\mu=4$ 时链式估计的标准差约是直接估计的九分之一。`],['贝叶斯模型比较',T`见贝叶斯线性回归模块的证据部分。`]]}
];
// ---- Probabilistic PCA and kernel PCA (PRML notes 12-018 to 12-053, PDF pages 822-870).
// PPCA data (page setting): D = 2, M = 1, x = W z + mu + eps with W = (1.2, 0.7), mu = (0, 0), z ~ N(0, 1), eps ~ N(0, sigma^2 I), N = 60.
const PP_W=[1.2,.7],PP_N=60;
function ppData(seed,sig){const r=rng(seed+9701);return Array.from({length:PP_N},()=>{const z=normal(r),e1=normal(r),e2=normal(r);return{z,x:[PP_W[0]*z+sig*e1,PP_W[1]*z+sig*e2]}})}
// Sample mean, covariance S (divided by N, as in 12.3) and its eigen-decomposition.
function ppStats(X){const N=X.length,m=[0,0];X.forEach(x=>{m[0]+=x[0]/N;m[1]+=x[1]/N});let a=0,b=0,c=0;X.forEach(x=>{const u=x[0]-m[0],v=x[1]-m[1];a+=u*u/N;b+=u*v/N;c+=v*v/N});const E=eigen2(a,b,c);return{m,S:[[a,b],[b,c]],l1:E.l1,l2:E.l2,u1:[Math.cos(E.angle),Math.sin(E.angle)],u2:[-Math.sin(E.angle),Math.cos(E.angle)]}}
// Maximum-likelihood PPCA (12.45)-(12.46) with R = 1: sigma^2 = mean of the discarded eigenvalues (here l2), W = u1 sqrt(l1 - sigma^2).
function ppML(X){const s=ppStats(X),s2=s.l2,k=Math.sqrt(Math.max(0,s.l1-s2));return{...s,s2,W:[s.u1[0]*k,s.u1[1]*k]}}
// Log likelihood (12.44): -N/2 { D ln 2 pi + ln |C| + tr(C^-1 S) } with C = W W^T + s2 I.
function ppLogLik(X,W,s2){const s=ppStats(X),C=[[W[0]*W[0]+s2,W[0]*W[1]],[W[0]*W[1],W[1]*W[1]+s2]],det=C[0][0]*C[1][1]-C[0][1]**2,Ci=[[C[1][1]/det,-C[0][1]/det],[-C[0][1]/det,C[0][0]/det]],tr=Ci[0][0]*s.S[0][0]+2*Ci[0][1]*s.S[0][1]+Ci[1][1]*s.S[1][1];return-X.length/2*(2*Math.log(2*PI)+Math.log(det)+tr)}
// Posterior of z (12.42 corrected in the notes): mean M^-1 W^T (x - mu), variance s2 / M with M = W^T W + s2.
function ppPost(W,s2,mu,x){const M=W[0]*W[0]+W[1]*W[1]+s2;return{m:(W[0]*(x[0]-mu[0])+W[1]*(x[1]-mu[1]))/M,v:s2/M,M}}
// EM in the sigma^2 -> 0 limit (12.58)-(12.59) for M = 1: omega_n = W^T x~_n / W^T W, then W = sum omega_n x~_n / sum omega_n^2.
function ppEM(X,W0,iters){const s=ppStats(X),Xc=X.map(x=>[x[0]-s.m[0],x[1]-s.m[1]]),hist=[];let W=W0.slice();for(let t=0;t<=iters;t++){const ww=W[0]*W[0]+W[1]*W[1],om=Xc.map(x=>(W[0]*x[0]+W[1]*x[1])/ww);const err=Xc.reduce((a,x,n)=>a+(x[0]-om[n]*W[0])**2+(x[1]-om[n]*W[1])**2,0)/X.length;hist.push({W:W.slice(),om,err});
  const so=om.reduce((a,o)=>a+o*o,0);W=[Xc.reduce((a,x,n)=>a+om[n]*x[0],0)/so,Xc.reduce((a,x,n)=>a+om[n]*x[1],0)/so]}return{Xc,hist,s}}
// Angle between a direction and the first principal axis, in degrees (0 to 90).
const ppAngle=(W,u)=>{const c=Math.abs(W[0]*u[0]+W[1]*u[1])/Math.hypot(W[0],W[1]);return Math.acos(Math.min(1,c))*180/PI};
// Kernel PCA data (page setting, after figure 12.17): three Gaussian clusters with sd 0.1, 30 points each.
const KP_C=[[-.5,-.2],[0,.6],[.5,-.1]];
function kpData(seed){const r=rng(seed+9801),X=[];KP_C.forEach((c,k)=>{for(let i=0;i<30;i++)X.push({x:[c[0]+.1*normal(r),c[1]+.1*normal(r)],k})});return X}
const kpK=(a,b,c)=>Math.exp(-((a[0]-b[0])**2+(a[1]-b[1])**2)/c);
// Cyclic Jacobi for a symmetric matrix: eigenvalues (descending) with eigenvectors as columns.
function kpEig(A0){const n=A0.length,A=A0.map(r=>Float64Array.from(r)),V=Array.from({length:n},(_,i)=>{const v=new Float64Array(n);v[i]=1;return v});
 for(let sweep=0;sweep<60;sweep++){let off=0;for(let p=0;p<n;p++)for(let q=p+1;q<n;q++)off+=A[p][q]*A[p][q];if(off<1e-24)break;
  for(let p=0;p<n;p++)for(let q=p+1;q<n;q++){if(Math.abs(A[p][q])<1e-300)continue;const th=(A[q][q]-A[p][p])/(2*A[p][q]),t=Math.sign(th||1)/(Math.abs(th)+Math.sqrt(th*th+1)),c=1/Math.sqrt(t*t+1),s=t*c;
   for(let k=0;k<n;k++){const akp=A[k][p],akq=A[k][q];A[k][p]=c*akp-s*akq;A[k][q]=s*akp+c*akq}for(let k=0;k<n;k++){const apk=A[p][k],aqk=A[q][k];A[p][k]=c*apk-s*aqk;A[q][k]=s*apk+c*aqk}
   for(let k=0;k<n;k++){const vkp=V[k][p],vkq=V[k][q];V[k][p]=c*vkp-s*vkq;V[k][q]=s*vkp+c*vkq}}}
 const idx=Array.from({length:n},(_,i)=>i).sort((i,j)=>A[j][j]-A[i][i]);return{vals:idx.map(i=>A[i][i]),vecs:idx.map(i=>Array.from({length:n},(_,k)=>V[k][i]))}}
// Kernel PCA (12.79)-(12.87): centre the Gram matrix (12.85), solve K~ a = lambda N a, scale a so that lambda N a^T a = 1 (12.81); lambda is the eigenvalue of the feature-space covariance.
function kpFit(X,c,nc){const N=X.length,K=X.map(a=>X.map(b=>kpK(a.x,b.x,c))),rm=K.map(r=>r.reduce((s,v)=>s+v,0)/N),am=rm.reduce((s,v)=>s+v,0)/N,Kc=K.map((r,i)=>r.map((v,j)=>v-rm[i]-rm[j]+am)),E=kpEig(Kc);
 const lam=E.vals.map(v=>v/N),A=E.vecs.slice(0,nc).map((a,i)=>{const s=1/Math.sqrt(Math.max(1e-300,E.vals[i]));return a.map(v=>v*s)});return{X,c,N,rm,am,Kc,lam,A}}
// Projection of a new point onto component i (12.87 with the centred test kernel).
function kpProj(F,x,i){const N=F.N,k=F.X.map(p=>kpK(x,p.x,F.c)),km=k.reduce((s,v)=>s+v,0)/N;let y=0;for(let n=0;n<N;n++)y+=F.A[i][n]*(k[n]-km-F.rm[n]+F.am);return y}
const ppCache=new Map();
function ppCached(key,fn){if(ppCache.has(key))return ppCache.get(key);const v=fn();if(ppCache.size>30)ppCache.delete(ppCache.keys().next().value);ppCache.set(key,v);return v}
// Marching squares: segments of the level set {v = lev} on a grid G[i][j] at (xs[i], ys[j]).
function ppContour(G,xs,ys,lev,X,Y){let d='';const nx=xs.length,ny=ys.length,it=(a,b,va,vb)=>a+(b-a)*(lev-va)/(vb-va);
 for(let i=0;i<nx-1;i++)for(let j=0;j<ny-1;j++){const v=[G[i][j],G[i+1][j],G[i+1][j+1],G[i][j+1]],p=[];
  const e=[[0,1,xs[i],ys[j],xs[i+1],ys[j]],[1,2,xs[i+1],ys[j],xs[i+1],ys[j+1]],[2,3,xs[i+1],ys[j+1],xs[i],ys[j+1]],[3,0,xs[i],ys[j+1],xs[i],ys[j]]];
  e.forEach(([a,b,x0,y0,x1,y1])=>{if((v[a]>=lev)!==(v[b]>=lev)){p.push([it(x0,x1,v[a],v[b]),it(y0,y1,v[a],v[b])])}});
  for(let k=0;k+1<p.length;k+=2)d+='M'+fmt(X(p[k][0]),1)+','+fmt(Y(p[k][1]),1)+'L'+fmt(X(p[k+1][0]),1)+','+fmt(Y(p[k+1][1]),1)}
 return d}
function ppPlot(){
 const p=current(),step=state.step,seed=state.seed,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red');
 let f,h,legend='',r;
 const ell=(m,S,k,X,Y,col,w,dash)=>{const E=eigen2(S[0][0],S[0][1],S[1][1]),pts=[];for(let i=0;i<=96;i++){const t=2*PI*i/96,a=k*Math.sqrt(E.l1)*Math.cos(t),b=k*Math.sqrt(Math.max(0,E.l2))*Math.sin(t);pts.push([X(m[0]+a*Math.cos(E.angle)-b*Math.sin(E.angle)),Y(m[1]+a*Math.sin(E.angle)+b*Math.cos(E.angle))])}return polyline(pts,col,w,dash)};
 const line=(m,u,X,Y,col,w,dash,L=6)=>polyline([[X(m[0]-L*u[0]),Y(m[1]-L*u[1])],[X(m[0]+L*u[0]),Y(m[1]+L*u[1])]],col,w,dash);
 if(step<=2){
  const sig=p.sig,D=ppCached('d'+seed+'/'+sig.toFixed(3),()=>ppData(seed,sig)),X0=D.map(d=>d.x);
  f=frame(-4,4,-3,3,T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
  if(step===0){
   // Generative view (figure 12.9) in two panels: (1) draw z from N(0,1); (2) put it on the line W z + mu and add isotropic noise of size sigma.
   // Three samples A, B, C are followed through both steps; the other samples stay faint so the story is not hidden.
   const C=[[PP_W[0]**2+sig*sig,PP_W[0]*PP_W[1]],[PP_W[0]*PP_W[1],PP_W[1]**2+sig*sig]],wn=Math.hypot(...PP_W),u=[PP_W[0]/wn,PP_W[1]/wn],nv=[u[1],-u[0]];
   const pick=[];[-1.4,.3,1.4].forEach(t=>{let b=-1,bd=1e9;D.forEach((d,n)=>{if(!pick.includes(n)&&Math.abs(d.z-t)<bd){bd=Math.abs(d.z-t);b=n}});pick.push(b)});
   const names=['A','B','C'],halo='paint-order:stroke;stroke:'+color('panel')+';stroke-width:3px;';
   f=frame(0,1,0,1,'','');const W=f.W,H=f.H,wide=W>=560,gap=wide?16:8;
   // Wide screens: z panel on the left. Phones: a thin z number line on top, so the data panel keeps most of the height.
   const za=wide?[0,0,Math.round(W*.3),H]:[0,0,W,72],xa=wide?[za[2]+gap,0,W-za[2]-gap,H]:[0,za[3],W,H-za[3]];
   let A;if(wide)A=panelFrame(za[0],za[1],za[2],za[3],-3,3,0,.47,'z','① 先抽隐变量 z ~ N(0, 1)','pp-clip-a',[-2,-1,0,1,2]);
   else{const L0=44,R0=W-10,ax=50,X1=z=>L0+(z+3)/6*(R0-L0),Y1=v=>ax-v/.4*26;A={X:X1,Y:Y1,clip:'none',strip:true,h:'<text x="'+L0+'" y="14" style="font-size:12px;font-weight:600;fill:'+ink+'">① 先抽隐变量 z ~ N(0, 1)</text><path d="M'+L0+','+ax+'H'+R0+'" stroke="'+color('line')+'"/>'+[-2,-1,0,1,2].map(v=>'<text class="tick-label" x="'+fmt(X1(v),1)+'" y="'+(ax+15)+'" text-anchor="middle">'+(v<0?'−'+(-v):v)+'</text>').join('')+'<text x="'+(R0-2)+'" y="'+(ax+15)+'" text-anchor="end" style="font-size:12px;fill:'+muted+'">z</text>'}}
   // Equal scale in the data panel so that the noise circles stay round.
   const pL=xa[0]+44,pR=xa[0]+xa[2]-10,pU=xa[1]+26,pB=xa[1]+xa[3]-40,sc=Math.min((pR-pL)/8,(pB-pU)/(wide?5.2:4.2)),hx=(pR-pL)/(2*sc),hy=(pB-pU)/(2*sc);
   const Bp=panelFrame(xa[0],xa[1],xa[2],xa[3],-hx,hx,-hy,hy,'x₁（横轴）、x₂（纵轴）','② 再放到紫线上，加半径 σ 的噪声','pp-clip-b');
   h=A.h+'<g'+(A.strip?'':' clip-path="'+A.clip+'"')+'>';
   const dens=Array.from({length:121},(_,i)=>{const z=-3+6*i/120;return[A.X(z),A.Y(Math.exp(-z*z/2)/Math.sqrt(2*PI))]});
   h+='<polygon points="'+fmt(A.X(-3),1)+','+fmt(A.Y(0),1)+' '+dens.map(q=>fmt(q[0],1)+','+fmt(q[1],1)).join(' ')+' '+fmt(A.X(3),1)+','+fmt(A.Y(0),1)+'" fill="'+purple+'" fill-opacity=".1"/>'+polyline(dens,purple,1.8);
   D.forEach(d=>{h+='<line x1="'+fmt(A.X(d.z),1)+'" y1="'+fmt(A.Y(0),1)+'" x2="'+fmt(A.X(d.z),1)+'" y2="'+fmt(A.Y(0)-7,1)+'" stroke="'+muted+'" stroke-opacity=".55"/>'});
   pick.forEach((n,i)=>{const z=D[n].z,top=Math.exp(-z*z/2)/Math.sqrt(2*PI);h+='<line x1="'+fmt(A.X(z),1)+'" y1="'+fmt(A.Y(0),1)+'" x2="'+fmt(A.X(z),1)+'" y2="'+fmt(A.Y(top),1)+'" stroke="'+orange+'" stroke-width="1.6"/>'+dot(fmt(A.X(z),1),fmt(A.Y(0),1),4.5,purple)+'<text x="'+fmt(A.X(z)+(A.strip?8:0),1)+'" y="'+fmt(A.strip?A.Y(0)-6:A.Y(top)-7,1)+'" text-anchor="'+(A.strip?'start':'middle')+'" style="font-size:12px;font-weight:700;fill:'+orange+';'+halo+'">'+names[i]+'</text>'});
   h+='</g>'+Bp.h+'<g clip-path="'+Bp.clip+'">';
   const X=Bp.X,Y=Bp.Y;
   h+=D.map((d,n)=>pick.includes(n)?'':dot(fmt(X(d.x[0]),1),fmt(Y(d.x[1]),1),2.6,muted,.35)).join('');
   h+=ell([0,0],C,2,X,Y,blue,1.2,'5 4')+ell([0,0],C,1,X,Y,blue,1.8)+line([0,0],u,X,Y,purple,1.6,'7 4');
   // z ticks on the line. Labels go on the lower-right side, outside the 2-sd ellipse when that still fits in the panel (else next to the tick), with a halo so faint points never hide them; phones label only z = -2, 0, 2.
   for(let z=-2;z<=2;z++){const c=[PP_W[0]*z,PP_W[1]*z];let o=2*sig*sc+12;const lx=X(c[0])+o*nv[0],ly=Y(c[1])-o*nv[1];if(lx>pR-16||ly>pB-6||lx<pL+16||ly<pU+10)o=17;const lab=wide||z%2===0;h+='<line x1="'+fmt(X(c[0]),1)+'" y1="'+fmt(Y(c[1]),1)+'" x2="'+fmt(X(c[0])+7*nv[0],1)+'" y2="'+fmt(Y(c[1])-7*nv[1],1)+'" stroke="'+purple+'" stroke-width="1.4"/>'+(o>17?'<line x1="'+fmt(X(c[0])+7*nv[0],1)+'" y1="'+fmt(Y(c[1])-7*nv[1],1)+'" x2="'+fmt(X(c[0])+(o-8)*nv[0],1)+'" y2="'+fmt(Y(c[1])-(o-8)*nv[1],1)+'" stroke="'+purple+'" stroke-opacity=".35" stroke-dasharray="2 3"/>':'');if(lab)h+='<text x="'+fmt(X(c[0])+o*nv[0],1)+'" y="'+fmt(Y(c[1])-o*nv[1]+4,1)+'" text-anchor="middle" style="font-size:10px;fill:'+purple+';'+halo+'">z='+z+'</text>'}
   pick.forEach((n,i)=>{const d=D[n],c=[PP_W[0]*d.z,PP_W[1]*d.z],rr=Math.abs(X(sig)-X(0));h+='<circle cx="'+fmt(X(c[0]),1)+'" cy="'+fmt(Y(c[1]),1)+'" r="'+fmt(rr,1)+'" fill="'+orange+'" fill-opacity=".14" stroke="'+orange+'" stroke-dasharray="3 3"/>'+polyline([[X(c[0]),Y(c[1])],[X(d.x[0]),Y(d.x[1])]],orange,1.8)+dot(fmt(X(c[0]),1),fmt(Y(c[1]),1),4.5,purple)+dot(fmt(X(d.x[0]),1),fmt(Y(d.x[1]),1),5,orange);
    // The letter sits on the side of the line away from the sample, so it never covers the noise arrow.
    const sgn=((d.x[0]-c[0])*nv[0]+(d.x[1]-c[1])*nv[1])>=0?-1:1,off=Math.max(rr+9,16);h+='<text x="'+fmt(X(c[0])+sgn*off*nv[0],1)+'" y="'+fmt(Y(c[1])-sgn*off*nv[1]+4,1)+'" text-anchor="middle" style="font-size:12px;font-weight:700;fill:'+orange+';'+halo+'">'+names[i]+'</text>'});
   h+='</g>';
   legend=legendItem(T`紫点：抽到的 $z$ 在紫线 $\mathbf Wz+\boldsymbol\mu$ 上的位置`,purple,'point')+legendItem(T`橙色：A、B、C 各自加上的噪声（虚线圆半径 $\sigma$）`,orange)+legendItem(T`蓝色：所有样本合起来的分布 $\mathcal N(\boldsymbol\mu,\mathbf W\mathbf W^{\mathrm T}+\sigma^2\mathbf I)$，1、2 倍标准差`,blue)+legendItem('灰点：其余 57 个样本',muted,'point');
   r=readout(T`A、B、C 抽到的 $z$`,T`${fmt(D[pick[0]].z,2)},\ ${fmt(D[pick[1]].z,2)},\ ${fmt(D[pick[2]].z,2)}`)+readout(T`沿 $\mathbf W$ / 垂直方向的方差`,T`\|\mathbf W\|^2+\sigma^2=${fmt(wn*wn+sig*sig,3)}\ /\ \sigma^2=${fmt(sig*sig,3)}`)+readout(T`$\mathbf C=\mathbf W\mathbf W^{\mathrm T}+\sigma^2\mathbf I$`,T`\begin{pmatrix}${fmt(C[0][0],2)}&${fmt(C[0][1],2)}\\${fmt(C[1][0],2)}&${fmt(C[1][1],2)}\end{pmatrix}`);
   return{f,h,legend,r};
  }
  if(step===1){
   // EM with sigma^2 -> 0 (figure 12.12): springs from each point to its projection on the current W, then W moves to shorten them.
   const k=Math.round(p.it),s0=ppStats(X0),th=Math.atan2(s0.u2[1],s0.u2[0])+10*PI/180,E=ppCached('e'+seed+'/'+sig.toFixed(3),()=>ppEM(X0,[Math.cos(th),Math.sin(th)],8)),Hk=E.hist[k],Hn=E.hist[k+1],m=E.s.m,wn=Math.hypot(...Hk.W),u=[Hk.W[0]/wn,Hk.W[1]/wn],un=[Hn.W[0]/Math.hypot(...Hn.W),Hn.W[1]/Math.hypot(...Hn.W)];
   h+=line(m,E.s.u1,X,Y,muted,1.2,'2 4')+line(m,un,X,Y,red,1.4,'7 4');
   E.Xc.forEach((x,n)=>{const q=[m[0]+Hk.om[n]*Hk.W[0],m[1]+Hk.om[n]*Hk.W[1]];h+=polyline([[X(x[0]+m[0]),Y(x[1]+m[1])],[X(q[0]),Y(q[1])]],teal,1).replace('/>',' stroke-opacity=".7"/>')+dot(fmt(X(q[0]),1),fmt(Y(q[1]),1),2.6,teal)});
   h+=line(m,u,X,Y,red,2.6)+X0.map(x=>dot(fmt(X(x[0]),1),fmt(Y(x[1]),1),3.4,ink,.8)).join('')+'</g>';
   legend=legendItem(T`红线：第 ${k} 次迭代的 $\mathbf W$`,red)+legendItem('青色：E 步把每个点投到红线上（“皮筋”）',teal)+legendItem(T`红虚线：M 步后的新 $\mathbf W$`,red,'dashed')+legendItem('灰色点线：第一主轴',muted,'dashed');
   r=readout(T`迭代 / 与第一主轴的夹角`,T`${k}\ /\ ${fmt(ppAngle(Hk.W,E.s.u1),2)}^\circ`)+readout(T`平均皮筋长度平方（最小值 $\lambda_2=${fmt(E.s.l2,4)}$）`,fmt(Hk.err,4));
   return{f,h,legend,r};
  }
  // Step 2: the maximum-likelihood solution and the posterior mean, which pulls reconstructions towards the mean.
  const M=ppML(X0),wn=Math.hypot(...M.W),u=[M.W[0]/wn,M.W[1]/wn],Mm=wn*wn+M.s2;
  h+=line(M.m,u,X,Y,purple,2)+ell(M.m,[[M.W[0]**2+M.s2,M.W[0]*M.W[1]],[M.W[0]*M.W[1],M.W[1]**2+M.s2]],2,X,Y,blue,1.4,'5 4');
  X0.forEach(x=>{const d=[x[0]-M.m[0],x[1]-M.m[1]],t=d[0]*u[0]+d[1]*u[1],o=[M.m[0]+t*u[0],M.m[1]+t*u[1]],pz=ppPost(M.W,M.s2,M.m,x),q=[M.m[0]+pz.m*M.W[0],M.m[1]+pz.m*M.W[1]];h+=polyline([[X(x[0]),Y(x[1])],[X(o[0]),Y(o[1])]],muted,1).replace('/>',' stroke-opacity=".6"/>')+polyline([[X(o[0]),Y(o[1])],[X(q[0]),Y(q[1])]],orange,2)+'<circle cx="'+fmt(X(o[0]),1)+'" cy="'+fmt(Y(o[1]),1)+'" r="3.4" fill="none" stroke="'+ink+'" stroke-width="1.2"/>'+dot(fmt(X(q[0]),1),fmt(Y(q[1]),1),3,orange)+dot(fmt(X(x[0]),1),fmt(Y(x[1]),1),3,teal,.8)});
  h+='</g>';
  legend=legendItem(T`紫线：极大似然的 $\mathbf W_{\rm ML}$ 方向`,purple)+legendItem('空心圆：PCA 的正交投影',ink,'point')+legendItem(T`橙点：$\mathbf W\,\mathbb E[z\mid\mathbf x]+\boldsymbol\mu$，被拉向均值`,orange,'point')+legendItem(T`蓝虚线：$p(\mathbf x)$ 的 2 倍标准差椭圆`,blue,'dashed');
  r=readout(T`$\lambda_1$ / $\lambda_2=\sigma^2_{\rm ML}$`,T`${fmt(M.l1,3)}\ /\ ${fmt(M.s2,3)}`)+readout(T`$\|\mathbf W_{\rm ML}\|^2=\lambda_1-\sigma^2$`,fmt(wn*wn,3))+readout(T`收缩系数 $\|\mathbf W\|^2/(\|\mathbf W\|^2+\sigma^2)$`,fmt(wn*wn/Mm,3))+readout('对数似然',fmt(ppLogLik(X0,M.W,M.s2),2));
  return{f,h,legend,r};
 }
 // Kernel PCA on three clusters (figure 12.17).
 const c=p.c,Dk=ppCached('k'+seed,()=>kpData(seed)),F=ppCached('f'+seed+'/'+c.toFixed(3),()=>kpFit(Dk,c,8)),cols=[blue,orange,teal];
 if(step===3){
  f=frame(0,1,0,1,'','');const W=f.W,Hh=f.H,gap=14,pw=(W-gap)/2;h='';
  const tot=F.lam.reduce((s,v)=>s+Math.max(0,v),0),fr=F.lam.slice(0,12).map(v=>v/tot),Y1=Dk.map(q=>kpProj(F,q.x,0)),Y2=Dk.map(q=>kpProj(F,q.x,1)),ext=Math.max(...Y1.map(Math.abs),...Y2.map(Math.abs))*1.15;
  const A=panelFrame(0,0,pw,Hh,.3,12.7,0,Math.max(.5,fr[0]*1.15),'成分序号',W<560?'特征值占比':'核矩阵特征值占比（前 12 个）','pp-clip-a',[1,4,8,12]),B=panelFrame(pw+gap,0,pw,Hh,-ext,ext,-ext,ext,'第 1 核主成分 y₁',W<560?'(y₁, y₂)':'每个点在前两个核主成分上的坐标','pp-clip-b');
  h+=A.h+'<g clip-path="'+A.clip+'">'+fr.map((v,i)=>'<rect x="'+fmt(A.X(i+.65),1)+'" y="'+fmt(A.Y(v),1)+'" width="'+fmt(A.X(1.35)-A.X(.65),1)+'" height="'+fmt(A.B-A.Y(v),1)+'" fill="'+(i<2?purple:muted)+'" fill-opacity=".7"/>').join('')+'</g>';
  h+=B.h+'<g clip-path="'+B.clip+'">'+Dk.map((q,n)=>dot(fmt(B.X(Y1[n]),1),fmt(B.Y(Y2[n]),1),3.6,cols[q.k],.85)).join('')+'</g>';
  legend=legendItem('左：各成分的特征值占总和的比例',purple)+legendItem('右：三个簇（颜色只用于显示，算法不知道类别）',blue,'point');
  const nz=F.lam.filter(v=>v>F.lam[0]*.01).length;
  r=readout(T`前 4 个特征值 $\lambda_i$`,F.lam.slice(0,4).map(v=>fmt(v,4)).join(',\\ '))+readout(T`大于 $\lambda_1$ 的 $1\%$ 的成分数（数据维度 $D=2$）`,String(nz))+readout('前两个成分的占比',fmt(fr[0]+fr[1],3));
  return{f,h,legend,r};
 }
 const k=Math.round(p.kc)-1;f=frame(-1,1,-.5,1,T`x_1`,T`x_2`,true);const {X,Y}=f;h=f.h+'<g clip-path="url(#plot-clip)">';
 const xs=Array.from({length:61},(_,i)=>-1.1+2.2*i/60),ys=Array.from({length:51},(_,j)=>-.6+1.7*j/50),G=ppCached('g'+seed+'/'+c.toFixed(3)+'/'+k,()=>xs.map(x=>ys.map(y=>kpProj(F,[x,y],k))));
 let mx=0;G.forEach(rw=>rw.forEach(v=>{mx=Math.max(mx,Math.abs(v))}));
 const dx=xs[1]-xs[0],dy=ys[1]-ys[0];let cells='';for(let i=0;i<xs.length;i++)for(let j=0;j<ys.length;j++){const v=G[i][j];cells+='<rect x="'+fmt(X(xs[i]-dx/2),1)+'" y="'+fmt(Y(ys[j]+dy/2),1)+'" width="'+fmt(X(dx)-X(0)+.6,1)+'" height="'+fmt(Y(0)-Y(dy)+.6,1)+'" fill="'+(v>=0?orange:blue)+'" fill-opacity="'+fmt(.5*Math.abs(v)/mx,3)+'"/>'}
 h+='<g>'+cells+'</g>';
 const levs=[-.8,-.6,-.4,-.2,.2,.4,.6,.8].map(t=>t*mx);levs.forEach(l=>{h+='<path d="'+ppContour(G,xs,ys,l,X,Y)+'" fill="none" stroke="'+ink+'" stroke-width="1" stroke-opacity=".55"/>'});
 h+='<path d="'+ppContour(G,xs,ys,0,X,Y)+'" fill="none" stroke="'+ink+'" stroke-width="1.6" stroke-dasharray="5 3"/>';
 h+=Dk.map(q=>'<circle cx="'+fmt(X(q.x[0]),1)+'" cy="'+fmt(Y(q.x[1]),1)+'" r="3.2" fill="none" stroke="'+red+'" stroke-width="1.4"/>').join('')+'</g>';
 legend=legendItem(T`第 ${k+1} 个核主成分的投影 $y_${k+1}(\mathbf x)$：橙色为正、蓝色为负`,orange,'point')+legendItem('细线：等高线；粗虚线：投影为 0',ink)+legendItem('红圈：数据点',red,'point');
 const ym=[0,1,2].map(g=>{const v=Dk.filter(q=>q.k===g).map(q=>kpProj(F,q.x,k));return v.reduce((s,x)=>s+x,0)/v.length});
 r=readout(T`$\lambda_${k+1}$ / 占比`,T`${fmt(F.lam[k],4)}\ /\ ${fmt(F.lam[k]/F.lam.reduce((s,v)=>s+Math.max(0,v),0),3)}`)+readout('三个簇的平均投影（左下、上、右）',ym.map(v=>fmt(v,2)).join(',\\ '));
 return{f,h,legend,r};
}
defaults.ppca={sig:.4,it:0,kc:1,c:.1};
topics.ppca={name:'概率 PCA 与核 PCA',source:'PDF 第 822–870 页',steps:['生成模型：一条线加一团噪声','EM：像皮筋一样转到主轴','极大似然解与向内收缩','核 PCA：在特征空间做 PCA','核主成分的等高线'],};
state.params.ppca=structuredClone(defaults.ppca);
controlSpecs.ppca=[['sig','生成数据的噪声标准差 $\\sigma$（第 1–3 步）',.05,1,.05,2,''],['it','EM 迭代次数（第 2 步）',0,6,1,0,''],['kc','查看第几个核主成分（第 5 步）',1,8,1,0,''],['c','高斯核 $e^{-\\|\\mathbf x-\\mathbf x\'\\|^2/c}$ 的宽度 $c$（第 4、5 步）',.02,.5,.01,2,'']];
presetBank.ppca=[['σ = 0.2：噪声小',{sig:.2}],['σ = 0.4',{sig:.4}],['σ = 1：噪声大',{sig:1}]];
lessons.ppca=[
 {title:'生成模型：一条线加一团噪声',p:[T`PCA 只给出投影方向，能不能写成一个概率模型？笔记 12-018、12-019（第 822–825 页）：概率 PCA（PPCA）假设每个数据点这样产生：先从标准正态分布抽一个低维的隐变量 $z$（左图），在主成分子空间里找到点 $\mathbf Wz+\boldsymbol\mu$（右图紫色虚线上的紫点），再加上各向同性的高斯噪声 $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\sigma^2\mathbf I)$。图中跟踪 A、B、C 三个样本走完这两步。`,T`笔记第 825 页把它比作“高斯喷雾”：每次在 $\mathbf Wz$ 处喷出一团半径约 $\sigma$ 的圆形雾（橙色），很多次叠加后就是一个拉长的高斯 $p(\mathbf x)=\mathcal N(\boldsymbol\mu,\mathbf W\mathbf W^{\mathrm T}+\sigma^2\mathbf I)$（笔记 12-020，书中式 12.35、12.36）。沿 $\mathbf W$ 方向方差是 $\|\mathbf W\|^2+\sigma^2$，垂直方向只有 $\sigma^2$。`],example:{title:'例子：W = (1.2, 0.7)，σ = 0.4',p:[T`$\mathbf C=\begin{pmatrix}1.60&0.84\\0.84&0.65\end{pmatrix}$，沿 $\mathbf W$ 方向的方差是 $1.93+0.16=2.09$，垂直方向是 $0.16$。`,T`$\sigma$ 越小，椭圆越扁，数据越贴近那条线；$\sigma\to0$ 时就是 PCA 的“数据落在子空间里”。`]},eq:[T`p(z)=\mathcal N(z\mid0,\mathbf I)`,T`p(\mathbf x\mid z)=\mathcal N(\mathbf x\mid\mathbf Wz+\boldsymbol\mu,\sigma^2\mathbf I)`,T`p(\mathbf x)=\mathcal N(\mathbf x\mid\boldsymbol\mu,\ \mathbf W\mathbf W^{\mathrm T}+\sigma^2\mathbf I)`],terms:[T`笔记 12-018–12-021（第 822–826 页），书中式 (12.31)–(12.36) 与图 12.9。$\mathbf W$、$\boldsymbol\mu=\mathbf 0$、$N=60$ 是本页设定。`],try:T`先在左图找到 A，再在右图找到同一个 A：它的紫点落在紫线上 $z$ 对应的刻度处，橙色箭头是加上的噪声。然后把 $\sigma$ 从 $0.05$ 拖到 $1$，看橙色圆和蓝色椭圆怎样一起变胖。`,deeper:T`笔记 12-021（第 826 页）：把 $z$ 旋转一下（$\mathbf W\to\mathbf W\mathbf R$，$\mathbf R$ 正交），$\mathbf W\mathbf W^{\mathrm T}$ 不变，所以 $\mathbf W$ 只能确定到一个旋转。笔记 12-018 还列出 PPCA 的好处：能算似然、能处理缺失数据、能用 EM 高效求前几个主成分。`},
 {title:'EM：像皮筋一样转到主轴',p:[T`不求协方差矩阵的特征向量，也能找到主成分（笔记 12-031–12-035，第 838–846 页）。在 $\sigma^2\to0$ 的极限下，EM 算法变得很简单：E 步把每个点正交投影到当前的 $\mathbf W$ 上，得到坐标 $\Omega$（书中式 12.58）；M 步固定这些坐标，重新求让投影误差最小的 $\mathbf W$（式 12.59）。`,T`笔记第 846 页用书中图 12.12 的比喻：把每个点和它在红线上的投影之间连一根皮筋（青色）。M 步相当于让红线在皮筋拉力下转动，E 步相当于让投影点沿红线滑到皮筋最短的位置。两步交替，红线转到第一主轴（灰色点线），皮筋的总能量降到最小。`],example:{title:'例子：σ = 0.4，从离短轴 10° 的方向出发',p:[T`开始时与第一主轴夹角 $80^\circ$，平均皮筋长度平方 $2.091$；第 1 次迭代后 $20.35^\circ$、$0.384$；第 2 次 $1.39^\circ$、$0.142$；第 3 次 $0.09^\circ$，已经接近最小值 $\lambda_2=0.1407$。`,T`噪声越大收敛越慢：$\sigma=1$ 时 4 次迭代后仍差 $2.14^\circ$。本页推得每次迭代夹角的正切大约乘以 $\lambda_2/\lambda_1$。`]},eq:[T`\Omega=(\mathbf W_{\rm old}^{\mathrm T}\mathbf W_{\rm old})^{-1}\mathbf W_{\rm old}^{\mathrm T}\tilde{\mathbf X}^{\mathrm T}`,T`\mathbf W_{\rm new}=\tilde{\mathbf X}^{\mathrm T}\Omega^{\mathrm T}(\Omega\Omega^{\mathrm T})^{-1}`],terms:[T`笔记 12-035（第 844–846 页），书中式 (12.58)、(12.59) 与图 12.12。笔记指出书中 $\Omega$ 应为 $M\times N$（书中写 $D\times M$），12.58 式的 $\tilde{\mathbf X}$ 少了转置。初始方向是本页设定。`],try:T`拖动 EM 迭代次数，看青色皮筋怎样从斜拉变成垂直；再把 $\sigma$ 调到 $1$ 比较收敛速度。`,deeper:T`$\sigma^2>0$ 时的 EM（书中式 12.54–12.57）每次还要更新 $\sigma^2$。高维数据只要前几个主成分时，EM 每次的计算量是 $O(NDM)$，不用构造 $D\times D$ 的协方差矩阵（笔记 12-033，第 842 页）。EM 还能顺便补全缺失的数据（笔记 12-034）。`},
 {title:'极大似然解与向内收缩',p:[T`PPCA 的参数可以用极大似然直接求出（笔记 12-023、12-024，第 829–832 页）：$\mathbf W_{\rm ML}=\mathbf U_M(\mathbf L_M-\sigma^2\mathbf I)^{1/2}\mathbf R$，$\sigma^2_{\rm ML}$ 是被丢掉的特征值的平均（书中式 12.45、12.46）。直观地说：数据在主方向上的方差 $\lambda_1$ 由两部分组成，噪声贡献 $\sigma^2$，其余 $\lambda_1-\sigma^2$ 是“结构性方差”，由 $\mathbf W$ 负责。`,T`给定一个点，隐变量的后验均值是 $\mathbb E[z\mid\mathbf x]=M^{-1}\mathbf W^{\mathrm T}(\mathbf x-\bar{\mathbf x})$，$M=\mathbf W^{\mathrm T}\mathbf W+\sigma^2$（式 12.48）。它比 PCA 的正交投影更靠近原点：笔记 12-028（第 833–835 页）指出它和岭回归的形式一样，$\sigma^2$ 起正则化的作用。$\sigma^2\to0$ 时两者重合，PPCA 退化为 PCA（笔记 12-029，第 835–837 页）。`],example:{title:'例子：σ = 0.4（生成数据用的真实值）',p:[T`样本协方差的特征值是 $\lambda_1=2.152$、$\lambda_2=0.141$，所以 $\sigma^2_{\rm ML}=0.141$（真实 $0.16$），$\|\mathbf W_{\rm ML}\|^2=2.011$，$\mathbf W_{\rm ML}=(1.239,0.691)$（真实 $(1.2,0.7)$）。`,T`收缩系数 $\|\mathbf W\|^2/(\|\mathbf W\|^2+\sigma^2)=0.935$：每个橙点比空心圆向均值靠近约 $6.5\%$。$\sigma=1$ 时收缩系数降到 $0.715$。`]},eq:[T`\mathbf W_{\rm ML}=\mathbf U_M(\mathbf L_M-\sigma^2\mathbf I)^{1/2}\mathbf R`,T`\sigma^2_{\rm ML}=\frac{1}{D-M}\sum_{i=M+1}^{D}\lambda_i`,T`\mathbb E[z\mid\mathbf x]=M^{-1}\mathbf W^{\mathrm T}(\mathbf x-\bar{\mathbf x})`,T`M=\mathbf W^{\mathrm T}\mathbf W+\sigma^2\mathbf I`],terms:[T`笔记 12-023–12-029（第 829–837 页），书中式 (12.44)–(12.48)。笔记第 828 页指出书中 12.40（$\mathbf C^{-1}$）和 12.42（后验协方差应为 $\sigma^2M^{-1}$）有误。这里 $D=2$、$M=1$，所以 $\sigma^2_{\rm ML}=\lambda_2$。`],try:T`把 $\sigma$ 调大，看橙线（正交投影到后验均值的距离）变长。`,deeper:T`因子分析（笔记 12-041–12-043，第 853–861 页）把 $\sigma^2\mathbf I$ 换成对角矩阵 $\boldsymbol\Psi$，每个维度可以有自己的噪声，没有闭式解，要用 EM。贝叶斯 PCA（笔记 12-036–12-039）给 $\mathbf W$ 的每一列加 ARD 先验，自动关掉不需要的成分。`},
 {title:'核 PCA：在特征空间做 PCA',p:[T`数据成簇或弯曲时，直线方向抓不住结构。核 PCA（笔记 12-045–12-050，第 861–866 页）先把数据映射到高维特征空间 $\boldsymbol\phi(\mathbf x)$，在那里做 PCA。特征向量可以写成 $\sum_n a_n\boldsymbol\phi(\mathbf x_n)$，代入后只剩核函数 $k(\mathbf x,\mathbf x')=\boldsymbol\phi(\mathbf x)^{\mathrm T}\boldsymbol\phi(\mathbf x')$：解 $N\times N$ 核矩阵的特征问题 $\mathbf K\mathbf a=\lambda N\mathbf a$（书中式 12.80），不需要知道 $\boldsymbol\phi$ 本身。`,T`特征空间里的数据也要先减去均值，同样只用核函数完成（式 12.85）。笔记 12-049（第 865–866 页）：核 PCA 的成分数可以超过原始维度 $D$，但不超过 $N$。左图是各成分的特征值占比，右图是每个点在前两个核主成分上的坐标。`],example:{title:'例子：三簇数据，c = 0.1',p:[T`前 4 个特征值是 $0.2320$、$0.2246$、$0.0474$、$0.0450$，前两个占 $58.8\%$；大于 $\lambda_1$ 的 1% 的成分有 16 个，远多于 $D=2$。右图三个簇在前两个坐标上完全分开。`,T`$c$ 越大，核越“宽”，越接近线性：$c=0.5$ 时前两个占 $86.0\%$，只剩 8 个成分大于 1%；$c=0.02$ 时前两个只占 $25.5\%$，有 43 个。`]},eq:[T`\mathbf K\mathbf a_i=\lambda_iN\mathbf a_i,\qquad\lambda_iN\,\mathbf a_i^{\mathrm T}\mathbf a_i=1`,T`\tilde{\mathbf K}=\mathbf K-\mathbf 1_N\mathbf K-\mathbf K\mathbf 1_N+\mathbf 1_N\mathbf K\mathbf 1_N`],terms:[T`笔记 12-045–12-050（第 861–866 页），书中式 (12.73)–(12.85)；$\mathbf 1_N$ 是每个元素都为 $1/N$ 的矩阵。三簇数据（每簇标准差 0.1、各 30 个点）、高斯核与 $c$ 是本页设定。`],try:T`在“更多参数”里把 $c$ 从 $0.02$ 拖到 $0.5$，看特征值怎样集中到前几个成分。`,deeper:T`笔记 12-052（第 869 页）：核 PCA 要对 $N\times N$ 矩阵求特征向量，$N$ 大时代价很高，可以用数据子集近似。笔记 12-046（第 862 页）还指出书中这里的示意图漏画了数据点，并给出了重画的版本。`},
 {title:'核主成分的等高线',p:[T`每个核主成分都是数据空间上的一个函数 $y_i(\mathbf x)=\sum_n a_{in}\tilde k(\mathbf x,\mathbf x_n)$（书中式 12.82、12.87）。画出它的等高线（书中图 12.17）：同一条等高线上的点，在特征空间里投到这个主成分方向上的位置相同（笔记 12-051，第 866–869 页）。`,T`笔记的解读：前两个成分的等高线把数据分成三拨；后面的成分特征值小得多，只能把数据分成两堆。等高线越密，说明投影变化越快。注意划分是沿着垂直于等高线的方向进行的。`],example:{title:'例子：c = 0.1',p:[T`第 1 个成分在三个簇上的平均投影是 $-0.49$、$-0.16$、$0.64$，第 2 个是 $0.46$、$-0.64$、$0.18$：两个成分合起来就能区分三个簇。`,T`第 3 到第 5 个成分在三个簇上的平均都接近 $0$，它们是在某个簇内部再分成两半（看等高线集中在哪个簇上）。`]},eq:[T`y_i(\mathbf x)=\sum_{n=1}^{N}a_{in}\,\tilde k(\mathbf x,\mathbf x_n)`],terms:[T`笔记 12-051（第 866–869 页），书中式 (12.86)、(12.87) 与图 12.17。笔记里的特征空间示意图是笔记作者画的想象图（笔记自己说明不代表真实结果）；本页的等高线是实际计算的，数据与 $c$ 是本页设定。`],try:T`把“查看第几个核主成分”从 1 拖到 8，看等高线集中的位置怎样变化。`,deeper:T`笔记 12-053（第 869–870 页）：线性 PCA 用于压缩数据，核 PCA 却是先升维再在特征空间里降维，特征空间里的点一般找不到数据空间里精确对应的原像，所以核 PCA 不太适合直接重建数据。`}
];
quizBank.ppca=[
 question(T`PPCA 中 $p(\mathbf x)$ 的协方差是什么？`,[[T`$\sigma^2\mathbf I$`,T`还要加上 $\mathbf W\mathbf W^{\mathrm T}$。`],[T`$\mathbf W\mathbf W^{\mathrm T}+\sigma^2\mathbf I$`,T`书中式 12.36。`],[T`$\mathbf W^{\mathrm T}\mathbf W$`,T`那是 $M\times M$ 的。`],[T`$\mathbf W\mathbf W^{\mathrm T}$`,T`少了噪声。`]],1,T`看读数中的 $\mathbf C$。`,T`第 1 步。`,{sig:.4}),
 question(T`$\sigma^2\to0$ 的 EM 中，E 步做了什么？`,[[T`求协方差矩阵的特征向量`,T`EM 正是为了避免这一步。`],[T`把每个点正交投影到当前的 $\mathbf W$ 上`,T`书中式 12.58。`],[T`把 $\mathbf W$ 转到主轴`,T`那是 M 步的效果。`],[T`更新 $\sigma^2$`,T`$\sigma^2\to0$ 时不用更新。`]],1,T`看青色的“皮筋”。`,T`第 2 步，迭代 0 次。`,{sig:.4,it:0}),
 question(T`$D=2$、$M=1$ 时，$\sigma^2_{\rm ML}$ 等于什么？`,[[T`$\lambda_1$`,T`那是主方向的方差。`],[T`$\lambda_1-\lambda_2$`,T`那是 $\|\mathbf W_{\rm ML}\|^2$。`],[T`$\lambda_2$`,T`被丢掉的特征值的平均，书中式 12.46。`],[T`$0$`,T`只有数据全在一条线上时才为 $0$。`]],2,T`对比读数中的 $\lambda_2$ 与 $\sigma^2_{\rm ML}$。`,T`第 3 步。`,{sig:.4}),
 question(T`核 PCA 最多能有多少个非零的主成分？`,[[T`不超过原始维度 $D$`,T`那是线性 PCA。`],[T`不超过数据个数 $N$`,T`笔记 12-049。`],[T`总是无穷多个`,T`特征向量都在 $N$ 个 $\boldsymbol\phi(\mathbf x_n)$ 张成的空间里。`],[T`总是 2 个`,T`看读数中的成分数。`]],1,T`看读数中大于 1% 的成分数。`,T`第 4 步。`,{c:.1}),
 question(T`核主成分 $y_i(\mathbf x)$ 的一条等高线表示什么？`,[[T`数据密度相同的点`,T`不是密度。`],[T`在特征空间里投影到这个主成分方向后位置相同的点`,T`笔记 12-051。`],[T`核函数值为 $0$ 的点`,T`高斯核处处为正。`],[T`分类边界`,T`核 PCA 不使用类别。`]],1,T`看第 1 个成分的等高线。`,T`第 5 步。`,{kc:1,c:.1})
];
derivations.ppca=[['边缘分布',T`\mathbb E[\mathbf x]=\boldsymbol\mu,\qquad\mathrm{cov}[\mathbf x]=\mathbf W\,\mathbb E[zz^{\mathrm T}]\mathbf W^{\mathrm T}+\mathbb E[\boldsymbol\epsilon\boldsymbol\epsilon^{\mathrm T}]=\mathbf W\mathbf W^{\mathrm T}+\sigma^2\mathbf I`,T`笔记 12-020（第 825 页）：$z$ 与 $\boldsymbol\epsilon$ 独立、均值为 $0$，交叉项消失。`],['后验分布',T`p(z\mid\mathbf x)=\mathcal N\big(z\mid M^{-1}\mathbf W^{\mathrm T}(\mathbf x-\boldsymbol\mu),\ \sigma^2M^{-1}\big)`,T`笔记 12-022（第 828–829 页）：由书中式 (2.116)、(2.117) 代入 $\Lambda=\mathbf I$、$\mathbf A=\mathbf W$、$\mathbf L^{-1}=\sigma^2\mathbf I$ 得到；书中 12.42 的协方差写错了。`],['噪声方差的估计',T`\mathbf v^{\mathrm T}\mathbf C\mathbf v=\sigma^2\ (\mathbf v\perp\mathbf U_M)\ \Rightarrow\ (D-M)\sigma^2=\sum_{i=M+1}^{D}\lambda_i`,T`笔记 12-024（第 831–832 页），书中式 (12.46)：未选中的每个方向方差都是 $\sigma^2$，加起来等于丢掉的特征值之和。`],['σ² → 0 的极限',T`\mathbb E[z\mid\mathbf x]\to(\mathbf W^{\mathrm T}\mathbf W)^{-1}\mathbf W^{\mathrm T}(\mathbf x-\bar{\mathbf x})=\mathbf L_M^{-1/2}\mathbf U_M^{\mathrm T}(\mathbf x-\bar{\mathbf x})`,T`笔记 12-029（第 835–837 页）：取 $\mathbf R=\mathbf I$，正好是 PCA 的白化投影（书中式 12.24）。`],['核矩阵的特征问题',T`\frac1N\sum_n k(\mathbf x_l,\mathbf x_n)\sum_m a_{im}k(\mathbf x_n,\mathbf x_m)=\lambda_i\sum_n a_{in}k(\mathbf x_l,\mathbf x_n)\ \Rightarrow\ \mathbf K^2\mathbf a_i=\lambda_iN\mathbf K\mathbf a_i`,T`笔记 12-048（第 863–865 页），书中式 (12.78)–(12.79)；去掉一个 $\mathbf K$ 得到 (12.80)。`]];
assemblyConnections.ppca=[
 {title:'用似然发现异常零件',body:[T`测量很多零件的尺寸后，PCA 只能看重建误差；离群零件如果恰好落在主方向附近，重建误差很小，会被漏掉。PPCA 给出每个零件的似然，远离数据中心的零件似然很低（笔记 12-018 的例子）。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步沿主方向很远的点仍在 2 倍椭圆之外。`],['阈值',T`可以用似然的分位数作为报警线。`]]},
 {title:'高维传感器数据的主成分',body:[T`一台设备有上千个传感器通道时，构造 $D\times D$ 协方差矩阵很费时。只需要前几个主成分时，可以用 EM 迭代（第 2 步），每次只做投影和回归。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 2 步 3 次迭代就几乎转到主轴。`],['缺失数据',T`个别通道缺数据时，EM 可以一边估计一边补全。`]]},
 {title:'测量噪声有多大',body:[T`PPCA 的 $\sigma^2_{\rm ML}$ 是被丢掉方向上的平均方差，可以当作测量噪声的估计（第 3 步）。估计得到的投影会向均值收缩，噪声越大收缩越多。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 3 步 $\sigma=0.4$ 时估计出 $\sigma^2=0.141$，真实值 $0.16$。`],['因子分析',T`各通道噪声不同时用因子分析。`]]},
 {title:'自动区分几类工件',body:[T`同一条线上混着几种工件，测量特征成簇分布。核 PCA 的前几个成分能把簇分开（第 4 步），之后再聚类或分类会容易得多。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 4 步三个簇在前两个核主成分上完全分开。`],['核宽度',T`$c$ 太小会过度关注个别点，太大又接近线性。`]]},
 {title:'看懂每个核成分在区分什么',body:[T`把核主成分在测量空间里的等高线画出来（第 5 步），可以看出每个成分关注哪一类工件、在区分什么，帮助判断要保留几个成分。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 5 步第 3 个以后的成分只在某一簇内部变化。`],['计算量',T`样本多时用子集近似核矩阵。`]]}
];
// ---- Hidden Markov models: forward-backward, scaling, Viterbi and Baum-Welch (PRML notes 13-001 to 13-040, PDF pages 891-919).
// Page setting: K = 3 states with Gaussian emissions (means 0, 1.5, 3); state 1 and state 3 cannot jump directly to each other.
const HMM_MU=[0,1.5,3],HMM_K=3,HMM_T=60;
// Transition matrix A[j][k] = p(z_n = k | z_{n-1} = j) with stay probability a.
const hmmA=a=>[[a,1-a,0],[(1-a)/2,a,(1-a)/2],[0,1-a,a]];
const hmmPi=[1/3,1/3,1/3];
const hmmEm=(x,mu,sd)=>Math.exp(-((x-mu)**2)/(2*sd*sd))/(Math.sqrt(2*PI)*sd);
function hmmData(seed,a,sd,T){const r=rng(seed+9901),A=hmmA(a),pick=p=>{let u=r(),k=0;while(k<p.length-1&&u>=p[k]){u-=p[k];k++}return k};const z=[],x=[];for(let n=0;n<T;n++){const k=n?pick(A[z[n-1]]):pick(hmmPi);z.push(k);x.push(HMM_MU[k]+sd*normal(r))}return{z,x}}
// Model bundle: P = {pi, A, mu, sd} where sd is per state.
const hmmModel=(a,sd)=>({pi:hmmPi.slice(),A:hmmA(a),mu:HMM_MU.slice(),sd:[sd,sd,sd]});
// Scaled forward-backward (13.59)-(13.62): alpha-hat sums to 1, c_n = p(x_n | x_1..x_{n-1}), ln p(X) = sum ln c_n; gamma = alpha-hat * beta-hat; xi (13.65) with c_n^-1 as the notes correct.
function hmmFB(X,P){const T=X.length,K=P.pi.length,E=X.map(x=>P.mu.map((m,k)=>hmmEm(x,m,P.sd[k]))),ah=[],c=[];
 for(let n=0;n<T;n++){const v=Array.from({length:K},(_,k)=>E[n][k]*(n?ah[n-1].reduce((s,a,j)=>s+a*P.A[j][k],0):P.pi[k])),s=v.reduce((a,b)=>a+b,0);c.push(s);ah.push(v.map(q=>q/s))}
 const bh=Array(T);bh[T-1]=Array(K).fill(1);for(let n=T-2;n>=0;n--)bh[n]=Array.from({length:K},(_,j)=>P.A[j].reduce((s,a,k)=>s+a*E[n+1][k]*bh[n+1][k],0)/c[n+1]);
 const g=ah.map((a,n)=>a.map((v,k)=>v*bh[n][k])),xi=[];for(let n=1;n<T;n++)xi.push(Array.from({length:K},(_,j)=>Array.from({length:K},(_,k)=>ah[n-1][j]*E[n][k]*P.A[j][k]*bh[n][k]/c[n])));
 return{E,ah,bh,c,g,xi,lnp:c.reduce((s,v)=>s+Math.log(v),0)}}
// Unscaled forward pass (13.36) in plain floating point, to show the underflow: returns sum_k alpha(z_n) for each n.
function hmmNaive(X,P){const K=P.pi.length;let al=null;return X.map((x,n)=>{const e=P.mu.map((m,k)=>hmmEm(x,m,P.sd[k]));al=Array.from({length:K},(_,k)=>e[k]*(n?al.reduce((s,a,j)=>s+a*P.A[j][k],0):P.pi[k]));return al.reduce((a,b)=>a+b,0)})}
// Viterbi (max-sum, 13.68)-(13.71) in logs with back-pointers; ln 0 = -Infinity keeps forbidden moves out.
function hmmViterbi(X,P){const T=X.length,K=P.pi.length,ln=v=>v>0?Math.log(v):-Infinity,w=[],bp=[];
 for(let n=0;n<T;n++){const le=P.mu.map((m,k)=>ln(hmmEm(X[n],m,P.sd[k])));if(!n){w.push(le.map((v,k)=>v+ln(P.pi[k])));bp.push(null);continue}const row=[],ptr=[];for(let k=0;k<K;k++){let bj=0,bv=-Infinity;for(let j=0;j<K;j++){const v=w[n-1][j]+ln(P.A[j][k]);if(v>bv){bv=v;bj=j}}row.push(bv+le[k]);ptr.push(bj)}w.push(row);bp.push(ptr)}
 let k=w[T-1].indexOf(Math.max(...w[T-1]));const path=[k];for(let n=T-1;n>0;n--){k=bp[n][k];path.unshift(k)}return{w,bp,path,lmax:Math.max(...w[T-1])}}
// ln p(X, Z) of a given state path (13.10); -Infinity when it uses a forbidden transition.
function hmmLogJoint(X,Z,P){let s=Math.log(P.pi[Z[0]]);for(let n=0;n<X.length;n++){if(n)s+=P.A[Z[n-1]][Z[n]]>0?Math.log(P.A[Z[n-1]][Z[n]]):-Infinity;s+=Math.log(hmmEm(X[n],P.mu[Z[n]],P.sd[Z[n]]))}return s}
// Baum-Welch (13.17)-(13.23) with the scaled forward-backward pass; records ln p(X) before each update.
function hmmEM(X,P0,iters){let P=JSON.parse(JSON.stringify(P0));const hist=[];const T=X.length,K=P.pi.length;
 for(let it=0;it<=iters;it++){const F=hmmFB(X,P);hist.push({P:JSON.parse(JSON.stringify(P)),lnp:F.lnp});if(it===iters)break;
  const pi=F.g[0].slice(),A=Array.from({length:K},(_,j)=>{const row=Array.from({length:K},(_,k)=>F.xi.reduce((s,x)=>s+x[j][k],0)),s=row.reduce((a,b)=>a+b,0);return row.map(v=>s>0?v/s:1/K)});
  const Nk=Array.from({length:K},(_,k)=>F.g.reduce((s,g)=>s+g[k],0)),mu=Nk.map((nk,k)=>F.g.reduce((s,g,n)=>s+g[k]*X[n],0)/nk),sd=Nk.map((nk,k)=>Math.sqrt(Math.max(1e-4,F.g.reduce((s,g,n)=>s+g[k]*(X[n]-mu[k])**2,0)/nk)));P={pi,A,mu,sd}}
 return hist}
// Starting guess for Baum-Welch (page setting): means spread over the data range, equal sds, every transition allowed.
function hmmInit(X){const lo=Math.min(...X),hi=Math.max(...X),sd=(hi-lo)/4;return{pi:[1/3,1/3,1/3],A:[[.5,.25,.25],[.25,.5,.25],[.25,.25,.5]],mu:[lo+(hi-lo)*.2,lo+(hi-lo)*.5,lo+(hi-lo)*.8],sd:[sd,sd,sd]}}
const hmmCache=new Map();
function hmmCached(key,fn){if(hmmCache.has(key))return hmmCache.get(key);const v=fn();if(hmmCache.size>30)hmmCache.delete(hmmCache.keys().next().value);hmmCache.set(key,v);return v}
function hmmPlot(){
 const p=current(),step=state.step,seed=state.seed,blue=color('blue'),orange=color('orange'),purple=color('purple'),ink=color('ink'),muted=color('muted'),teal=color('teal'),red=color('red'),panel=color('panel');
 const sc=[blue,teal,orange],a=p.a,sd=p.sd,P=hmmModel(a,sd),key=seed+'/'+a.toFixed(3)+'/'+sd.toFixed(3);
 const D=hmmCached('d'+key,()=>hmmData(seed,a,sd,HMM_T)),F=hmmCached('f'+key,()=>hmmFB(D.x,P)),NT=HMM_T;
 const f=frame(0,1,0,1,'',''),W=f.W,Hh=f.H,small=W<560;let h='',legend='',r;
 const txt=(x,y,s,anchor,col,size,weight=400)=>'<text x="'+fmt(x,1)+'" y="'+fmt(y,1)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;font-weight:'+weight+';fill:'+col+'">'+s+'</text>';
 if(step===0){
  // Transition diagram (figure 13.6) and a sampled sequence: hidden states as bands, observations as dots.
  const gw=small?0:Math.min(260,W*.3),A=panelFrame(gw,0,W-gw,Hh,.5,NT+.5,-2,5,'时刻 n',small?'隐状态与观测':'隐状态（背景色）与观测 xₙ','hmm-clip-a',[1,10,20,30,40,50,60]);
  if(!small){const cx=gw/2,pos=[[cx-gw*.3,Hh*.7],[cx,Hh*.28],[cx+gw*.3,Hh*.7]],rr=24;
   const arc=(i,j,lab)=>{const t=i===1?.68:.32,[x0,y0]=pos[i],[x1,y1]=pos[j],dx=x1-x0,dy=y1-y0,L=Math.hypot(dx,dy),ux=dx/L,uy=dy/L,nx=-uy*10,ny=ux*10,sx=x0+ux*rr+nx,sy=y0+uy*rr+ny,ex=x1-ux*rr+nx,ey=y1-uy*rr+ny;return polyline([[sx,sy],[ex,ey]],muted,1.4)+polyline([[ex-8*ux-4*uy,ey-8*uy+4*ux],[ex,ey],[ex-8*ux+4*uy,ey-8*uy-4*ux]],muted,1.4)+txt(sx+(ex-sx)*t+nx*1.4,sy+(ey-sy)*t+ny*1.4+4,lab,'middle',ink,11)};
   h+=arc(0,1,fmt(P.A[0][1],2))+arc(1,0,fmt(P.A[1][0],2))+arc(1,2,fmt(P.A[1][2],2))+arc(2,1,fmt(P.A[2][1],2));
   pos.forEach(([x,y],k)=>{h+='<circle cx="'+fmt(x,1)+'" cy="'+fmt(y,1)+'" r="'+rr+'" fill="'+sc[k]+'" fill-opacity=".18" stroke="'+sc[k]+'" stroke-width="2"/>'+txt(x,y+5,'状态 '+(k+1),'middle',ink,12,600)+txt(x,y+(k===1?-rr-8:rr+18),'停留 '+fmt(P.A[k][k],2),'middle',muted,11)});
   h+=txt(cx,Hh-10,'状态 1 与 3 之间不能直接跳','middle',red,11)}
  h+=A.h+'<g clip-path="'+A.clip+'">';
  D.z.forEach((k,n)=>{h+='<rect x="'+fmt(A.X(n+.5),1)+'" y="'+fmt(A.U,1)+'" width="'+fmt(A.X(1.5)-A.X(.5)+.5,1)+'" height="'+fmt(A.B-A.U,1)+'" fill="'+sc[k]+'" fill-opacity=".16"/>'});
  HMM_MU.forEach((m,k)=>{h+=polyline([[A.X(.5),A.Y(m)],[A.X(NT+.5),A.Y(m)]],sc[k],1.2,'6 4')});
  h+=polyline(D.x.map((x,n)=>[A.X(n+1),A.Y(x)]),muted,1)+D.x.map((x,n)=>dot(fmt(A.X(n+1),1),fmt(A.Y(x),1),3.4,sc[D.z[n]])).join('')+'</g>';
  legend=legendItem('状态 1（发射均值 0）',blue)+legendItem('状态 2（均值 1.5）',teal)+legendItem('状态 3（均值 3）',orange)+legendItem(T`观测 $x_n=\mu_{z_n}+$ 噪声（标准差 $\sigma$）`,muted,'point');
  const runs=D.z.filter((k,n)=>n&&k!==D.z[n-1]).length;
  r=readout(T`停留概率 $a$ / 平均停留步数 $1/(1-a)$`,T`${fmt(a,2)}\ /\ ${fmt(1/(1-a),1)}`)+readout(T`这 ${NT} 步中状态改变的次数`,String(runs))+readout('三个状态出现的次数',[0,1,2].map(k=>D.z.filter(z=>z===k).length).join(',\\ '));
  return{f,h,legend,r};
 }
 if(step===1){
  // Filtering alpha-hat (past only) against smoothing gamma (past and future) as stacked bars.
  const n=Math.round(p.n)-1,gap=10,ph=(Hh-gap)/2,A=panelFrame(0,0,W,ph,.5,NT+.5,0,1.12,'',small?'滤波 p(zₙ|x₁…xₙ)':'滤波：只用到 n 为止的观测 p(zₙ | x₁…xₙ) = α̂(zₙ)','hmm-clip-a',[1,10,20,30,40,50,60]),B=panelFrame(0,ph+gap,W,ph,.5,NT+.5,0,1.12,'时刻 n',small?'平滑 γ(zₙ)':'平滑：用到全部观测 γ(zₙ) = p(zₙ | X)','hmm-clip-b',[1,10,20,30,40,50,60]);
  const bars=(Pn,Q)=>{let s='';Q.forEach((q,m)=>{let y0=0;q.forEach((v,k)=>{s+='<rect x="'+fmt(Pn.X(m+.55),1)+'" y="'+fmt(Pn.Y(y0+v),1)+'" width="'+fmt(Pn.X(1.45)-Pn.X(.55),1)+'" height="'+fmt(Math.max(0,Pn.Y(y0)-Pn.Y(y0+v)),1)+'" fill="'+sc[k]+'" fill-opacity=".75"/>';y0+=v})});return s};
  const mark=Pn=>D.z.map((k,m)=>dot(fmt(Pn.X(m+1),1),fmt(Pn.Y(1.06),1),2.6,sc[k])).join('')+'<rect x="'+fmt(Pn.X(n+.5),1)+'" y="'+fmt(Pn.U,1)+'" width="'+fmt(Pn.X(1.5)-Pn.X(.5),1)+'" height="'+fmt(Pn.B-Pn.U,1)+'" fill="none" stroke="'+ink+'" stroke-width="2"/>';
  h+=A.h+'<g clip-path="'+A.clip+'">'+bars(A,F.ah)+'</g>'+mark(A)+B.h+'<g clip-path="'+B.clip+'">'+bars(B,F.g)+'</g>'+mark(B);
  legend=legendItem('状态 1',blue)+legendItem('状态 2',teal)+legendItem('状态 3',orange)+legendItem('顶部小点：生成数据时的真实状态；黑框：查看的时刻',ink,'point');
  r=readout(T`时刻 ${n+1}：$x_n$ / 真实状态`,T`${fmt(D.x[n],2)}\ /\ ${D.z[n]+1}`)+readout(T`滤波 $\hat\alpha(z_n)$`,F.ah[n].map(v=>fmt(v,3)).join(',\\ '))+readout(T`平滑 $\gamma(z_n)$`,F.g[n].map(v=>fmt(v,3)).join(',\\ '))+readout(T`$\ln p(\mathbf X)=\sum_n\ln c_n$`,fmt(F.lnp,3));
  return{f,h,legend,r};
 }
 if(step===2){
  // Underflow of the unscaled forward pass on a long sequence, against the scaling factors c_n.
  const TL=800,DL=hmmCached('l'+key,()=>hmmData(seed,a,sd,TL)),FL=hmmCached('lf'+key,()=>hmmFB(DL.x,P)),NV=hmmCached('ln'+key,()=>hmmNaive(DL.x,P)),cum=[];FL.c.reduce((s,c,i)=>{const v=s+Math.log10(c);cum[i]=v;return v},0);
  const z0=NV.findIndex(v=>v===0),lo=Math.min(-340,cum[TL-1]*1.05),gap=14,pw=(W-gap)/2;
  const A=panelFrame(0,0,pw,Hh,0,TL,lo,10,'时刻 n',small?'log₁₀ p(x₁…xₙ)':'log₁₀ p(x₁…xₙ)：不缩放 vs 用 cₙ 累加','hmm-clip-a',[0,200,400,600,800]),B=panelFrame(pw+gap,0,pw,Hh,0,TL,0,1,'时刻 n',small?'缩放因子 cₙ':'缩放因子 cₙ = p(xₙ | x₁…xₙ₋₁)','hmm-clip-b',[0,200,400,600,800]);
  h+=A.h+'<g clip-path="'+A.clip+'">'+polyline([[A.X(0),A.Y(-323.3)],[A.X(TL),A.Y(-323.3)]],red,1.2,'6 4')+polyline(cum.map((v,i)=>[A.X(i+1),A.Y(v)]),teal,2.4);
  const nv=[];for(let i=0;i<TL&&NV[i]>0;i++)nv.push([A.X(i+1),A.Y(Math.log10(NV[i]))]);h+=polyline(nv,orange,2,'5 3');if(z0>=0)h+=polyline([[A.X(z0+1),A.Y(-323.3)],[A.X(z0+1),A.B]],orange,2)+txt(A.X(z0+1)+4,A.B-8,'变成 0','start',orange,11);
  h+='</g>'+B.h+'<g clip-path="'+B.clip+'">'+FL.c.map((c,i)=>dot(fmt(B.X(i+1),1),fmt(B.Y(Math.min(1,c)),1),1.6,purple,.6)).join('')+'</g>';
  legend=legendItem(T`青色：$\sum_m\log_{10}c_m$（缩放后，始终可算）`,teal)+legendItem(T`橙色虚线：不缩放的 $\sum_k\alpha(z_n)$`,orange,'dashed')+legendItem('红虚线：双精度能表示的最小正数约 10⁻³²³',red,'dashed')+legendItem(T`右图：每一步的 $c_n$`,purple,'point');
  r=readout('不缩放时第几步变成 0（序列长 800）',z0>=0?String(z0+1):T`\text{未下溢}`)+readout(T`$\log_{10}p(\mathbf X)$（缩放后求得）`,fmt(cum[TL-1],1))+readout(T`$c_n$ 的范围`,T`${fmt(Math.min(...FL.c),3)}\sim${fmt(Math.max(...FL.c),3)}`);
  return{f,h,legend,r};
 }
 if(step===3){
  // Viterbi lattice (figure 13.16) against the per-time argmax of gamma.
  const V=hmmCached('v'+key,()=>hmmViterbi(D.x,P)),gp=F.g.map(g=>g.indexOf(Math.max(...g))),L=small?26:56,R=W-(small?8:20),X=n=>L+(n+.5)*(R-L)/NT,Y=k=>Hh-46-k*(Hh-90)/2,rr=Math.max(2,Math.min(7,(R-L)/NT*.38));
  for(let k=0;k<3;k++)h+=txt(L-8,Y(k)+4,small?String(k+1):'状态 '+(k+1),'end',sc[k],small?10:12,600)+polyline([[L,Y(k)],[R,Y(k)]],sc[k],1,'2 4');
  for(let n=1;n<NT;n++)h+=polyline([[X(n-1),Y(V.path[n-1])],[X(n),Y(V.path[n])]],red,2.6);
  for(let n=0;n<NT;n++){for(let k=0;k<3;k++)h+='<circle cx="'+fmt(X(n),1)+'" cy="'+fmt(Y(k),1)+'" r="'+fmt(rr,1)+'" fill="'+panel+'" stroke="'+(D.z[n]===k?sc[k]:muted)+'" stroke-width="'+(D.z[n]===k?2.2:.8)+'"'+(D.z[n]===k?'':' stroke-opacity=".5"')+'/>';
   if(gp[n]!==V.path[n])h+='<circle cx="'+fmt(X(n),1)+'" cy="'+fmt(Y(gp[n]),1)+'" r="'+fmt(rr+4,1)+'" fill="none" stroke="'+purple+'" stroke-width="2" stroke-dasharray="3 2"/>';h+=dot(fmt(X(n),1),fmt(Y(V.path[n]),1),Math.max(1.6,rr*.5),red)}
  h+=[1,10,20,30,40,50,60].map(n=>txt(X(n-1),Hh-14,String(n),'middle',muted,10)).join('');
  legend=legendItem('红线：维特比算法得到的最可能状态序列',red)+legendItem(T`紫色虚线圈：各时刻单独取 $\gamma$ 最大、与红线不同的位置`,purple,'dashed')+legendItem('粗圈：生成数据时的真实状态',ink,'point');
  const err=q=>q.reduce((s,k,n)=>s+(k!==D.z[n]),0),lg=hmmLogJoint(D.x,gp,P);
  r=readout('与真实状态不同的个数：维特比 / 逐个取最大',T`${err(V.path)}\ /\ ${err(gp)}`)+readout(T`$\ln p(\mathbf X,\mathbf Z)$：维特比 / 逐个取最大`,T`${fmt(V.lmax,3)}\ /\ ${Number.isFinite(lg)?fmt(lg,3):'-\\infty'}`)+readout('两条路径不同的时刻数',String(gp.filter((k,n)=>k!==V.path[n]).length));
  return{f,h,legend,r};
 }
 // Step 4: Baum-Welch on a longer sequence (200 steps) from a rough start.
 const it=Math.round(p.it),D2=hmmCached('e'+key,()=>hmmData(seed,a,sd,200)),H=hmmCached('h'+key,()=>hmmEM(D2.x,hmmInit(D2.x),40)),Pk=H[it].P,tl=hmmCached('t'+key,()=>hmmFB(D2.x,P).lnp),gap=14,pw=(W-gap)/2;
 const lmin=Math.min(...H.map(q=>q.lnp),tl),lmax=Math.max(...H.map(q=>q.lnp),tl),pad=(lmax-lmin)*.08;
 const ym=1.15*Math.max(...[0,1,2].map(k=>Math.max(1/(Math.sqrt(2*PI)*sd),1/(Math.sqrt(2*PI)*Pk.sd[k])))),A=panelFrame(0,0,pw,Hh,0,40,lmin-pad,lmax+pad,'迭代次数',small?'ln p(X)':'对数似然 ln p(X) 随迭代','hmm-clip-a',[0,10,20,30,40]),B=panelFrame(pw+gap,0,pw,Hh,-2,5,0,ym,'x',small?'发射分布':'第 '+it+' 次迭代的发射分布','hmm-clip-b');
 h+=A.h+'<g clip-path="'+A.clip+'">'+polyline([[A.X(0),A.Y(tl)],[A.X(40),A.Y(tl)]],ink,1.2,'6 4')+polyline(H.map((q,i)=>[A.X(i),A.Y(q.lnp)]),purple,2.2)+dot(fmt(A.X(it),1),fmt(A.Y(H[it].lnp),1),5,red)+'</g>';
 const xs=Array.from({length:141},(_,i)=>-2+7*i/140);
 h+=B.h+'<g clip-path="'+B.clip+'">';[0,1,2].forEach(k=>{h+=polyline(xs.map(x=>[B.X(x),B.Y(hmmEm(x,HMM_MU[k],sd))]),sc[k],1.2,'5 4')+polyline(xs.map(x=>[B.X(x),B.Y(hmmEm(x,Pk.mu[k],Pk.sd[k]))]),sc[k],2.4)});
 h+=D2.x.map(x=>polyline([[B.X(x),B.B],[B.X(x),B.B-6]],muted,1)).join('')+'</g>';
 legend=legendItem('紫线：每次迭代前的对数似然；黑虚线：用真实参数时的值',purple)+legendItem('右图实线：当前估计的三个发射分布；虚线：真实分布',teal)+legendItem('底部短线：200 个观测值',muted);
 r=readout(T`第 ${it} 次：$\ln p(\mathbf X)$（真实参数 ${fmt(tl,2)}）`,fmt(H[it].lnp,2))+readout('估计的均值（真实 0, 1.5, 3）',Pk.mu.map(v=>fmt(v,2)).join(',\\ '))+readout('估计的停留概率（对角线）',Pk.A.map((q,k)=>fmt(q[k],2)).join(',\\ '));
 return{f,h,legend,r};
}
defaults.hmm={a:.8,n:13,it:5,sd:.7};
topics.hmm={name:'隐马尔可夫模型',source:'PDF 第 891–919 页',steps:['马尔可夫链与隐状态','前向-后向：滤波与平滑','缩放：防止概率下溢','维特比算法：最可能的状态序列','鲍姆-韦尔奇：用 EM 学参数'],};
state.params.hmm=structuredClone(defaults.hmm);
controlSpecs.hmm=[['a','状态 1、3 的停留概率 $a$',.5,.98,.01,2,''],['n','查看的时刻 $n$（第 2 步）',1,60,1,0,''],['it','EM 迭代次数（第 5 步）',0,40,1,0,''],['sd','发射噪声的标准差 $\\sigma$',.3,1.2,.05,2,'']];
presetBank.hmm=[['a = 0.6：状态常换',{a:.6}],['a = 0.8',{a:.8}],['a = 0.95：状态很稳定',{a:.95}]];
lessons.hmm=[
 {title:'马尔可夫链与隐状态',p:[T`序列数据前后相关，不能当作独立同分布。最简单的模型是一阶马尔可夫链：下一个值只依赖当前值（笔记 13-002–13-005，第 891–892 页）。但这太简单，高阶链参数又太多。笔记 13-007、13-008（第 893–894 页）：引入一串看不见的隐状态 $z_n$，让隐状态构成马尔可夫链、每个观测只依赖当时的隐状态，观测之间就能有很长的相关性，参数却不多。`,T`隐状态离散时就是隐马尔可夫模型（HMM），由初始概率 $\boldsymbol\pi$、转移矩阵 $\mathbf A$（$A_{jk}=p(z_n=k\mid z_{n-1}=j)$）和发射分布 $p(x_n\mid z_n)$ 决定（笔记 13-010–13-014，第 894–896 页）。采样就是祖先采样：先按 $\mathbf A$ 走隐状态，再按发射分布产生观测（笔记 13-015）。对角元越大，状态越“粘”，同一状态连续出现得越久（书中图 13.8）。`],example:{title:'例子：a = 0.8，σ = 0.7',p:[T`本页设定三个状态，发射均值 $0$、$1.5$、$3$；状态 1 和 3 只能经过状态 2 互相转换，状态 2 停留 $a$、向两边各 $(1-a)/2$。平均停留 $1/(1-a)=5$ 步。`,T`这 60 步里状态改变 11 次，三个状态分别出现 26、30、4 次。观测噪声较大时，只看单个 $x_n$ 很难判断它属于哪个状态。`]},eq:[T`p(\mathbf X,\mathbf Z)=p(z_1)\prod_{n=2}^{N}p(z_n\mid z_{n-1})`,T`\qquad\times\prod_{n=1}^{N}p(x_n\mid z_n)`,T`A_{jk}=p(z_n=k\mid z_{n-1}=j)`,T`\textstyle\sum_k A_{jk}=1`],terms:[T`笔记 13-001–13-016（第 891–898 页），书中式 (13.1)–(13.10) 与图 13.5–13.9。三个状态、发射均值、转移结构（1、3 不能直接互跳）是本页设定。`],try:T`把 $a$ 从 $0.6$ 拖到 $0.95$，看背景色块怎样从碎片变成长段。`,deeper:T`笔记 13-016（第 896 页）：限制转移矩阵可以得到特殊的 HMM，例如从左到右型（转移矩阵是上三角），常用于语音和手写识别。本页的转移矩阵里也有两个 $0$。`},
 {title:'前向-后向：滤波与平滑',p:[T`给定观测，每个时刻处于各状态的概率是多少？直接对所有状态序列求和要 $K^N$ 项。笔记 13-022–13-025（第 904–909 页）利用 HMM 的条件独立性（书中式 13.24–13.31），定义 $\alpha(z_n)=p(x_1,\dots,x_n,z_n)$ 和 $\beta(z_n)=p(x_{n+1},\dots,x_N\mid z_n)$，各自用递推算出（式 13.36、13.38），计算量 $O(NK^2)$。这正是第 8 章链上的和积算法（笔记 13-031–13-033）。`,T`上图是滤波：只用到时刻 $n$ 为止的观测，$p(z_n\mid x_1..x_n)$；下图是平滑：用到全部观测，$\gamma(z_n)=\alpha(z_n)\beta(z_n)/p(\mathbf X)$（式 13.33）。后面的观测会修正前面的判断。`],example:{title:'例子：时刻 13',p:[T`$x_{13}=0.46$，真实状态是 2。只看到第 13 步为止，滤波认为是状态 1 的概率 $0.893$（因为前面一直是状态 1）；平滑看到第 14 步 $x_{14}=3.18$ 很高，而状态 1 不能直接跳到 3，于是状态 2 的概率升到 $0.762$。`,T`第 1 步 $x_1=2.68$（真实状态 3）时，平滑给出状态 2 和 3 的概率 $0.460$、$0.540$。整个序列 $\ln p(\mathbf X)=-81.895$。`]},eq:[T`\alpha(z_n)=p(x_n\mid z_n)`,T`\qquad\times\sum_{z_{n-1}}\alpha(z_{n-1})\,p(z_n\mid z_{n-1})`,T`\beta(z_n)=\sum_{z_{n+1}}\beta(z_{n+1})`,T`\qquad\times p(x_{n+1}\mid z_{n+1})\,p(z_{n+1}\mid z_n)`,T`\gamma(z_n)=\frac{\alpha(z_n)\beta(z_n)}{p(\mathbf X)}`],terms:[T`笔记 13-019–13-025、13-031–13-033（第 898–912 页），书中式 (13.33)–(13.43)。初始概率均匀是本页设定。`],try:T`拖动“查看的时刻”到 11–14，对比上下两张图在状态切换处的差别。`,deeper:T`$p(\mathbf X)=\sum_{z_N}\alpha(z_N)$（式 13.42）；相邻两个时刻的联合后验 $\xi(z_{n-1},z_n)$ 也能用 $\alpha$、$\beta$ 算出（式 13.43），EM 要用到它。笔记 13-028（第 910 页）：用 $\alpha(z_N)$ 还能预测下一个观测 $p(x_{N+1}\mid\mathbf X)$。`},
 {title:'缩放：防止概率下溢',p:[T`$\alpha(z_n)$ 是前 $n$ 个观测的联合概率，随 $n$ 指数变小。笔记 13-034（第 912–914 页）：很快就会小到计算机表示不了；HMM 又不能简单取对数，因为对数里面还有求和。`,T`办法是改用 $\hat\alpha(z_n)=p(z_n\mid x_1..x_n)$，它总是加起来为 $1$。每一步先按原递推算一遍，再除以总和 $c_n=p(x_n\mid x_1..x_{n-1})$（式 13.59）。所有 $c_n$ 的乘积就是 $p(\mathbf X)$，取对数后变成求和，不会下溢。$\hat\beta$ 同样用 $c_n$ 缩放，$\gamma=\hat\alpha\hat\beta$。`],example:{title:'例子：同样的模型，序列长 800',p:[T`不缩放时 $\sum_k\alpha(z_n)$ 在第 521 步变成 $0$（之前已经掉进双精度的“非规格化数”，最后一个非零值是 $5\times10^{-324}$）。`,T`缩放后每个 $c_n$ 都在 $0.002$ 到 $0.468$ 之间，累加得到 $\log_{10}p(\mathbf X)=-495.6$，可以正常计算。`]},eq:[T`c_n\hat\alpha(z_n)=p(x_n\mid z_n)`,T`\qquad\times\sum_{z_{n-1}}\hat\alpha(z_{n-1})p(z_n\mid z_{n-1})`,T`p(\mathbf X)=\prod_{n=1}^{N}c_n,\qquad\gamma(z_n)=\hat\alpha(z_n)\hat\beta(z_n)`],terms:[T`笔记 13-034（第 912–914 页），书中式 (13.55)–(13.65)。笔记指出书中 13.65 式右边的 $c_n$ 应为 $c_n^{-1}$。序列长度 800 是本页设定。`],try:T`把 $\sigma$ 调小，每一步的 $c_n$ 变化更大，看橙色虚线在第几步变成 $0$。`,deeper:T`笔记 13-035（第 914 页）介绍另一种 $\alpha$-$\gamma$ 的写法：先完整算一遍 $\hat\alpha$，再直接递推 $\gamma$，线性动态系统（卡尔曼平滑）常用这种形式。`},
 {title:'维特比算法：最可能的状态序列',p:[T`想要整条最可能的状态序列，能不能把每个时刻 $\gamma$ 最大的状态拼起来？笔记 13-037（第 914 页）：不行，这样拼出的序列不一定最可能，甚至可能用到概率为 $0$ 的转移。正确做法是第 8 章的最大和算法，在 HMM 里叫维特比算法（笔记 13-038–13-040，第 914–919 页）。`,T`在栅格图上向前传 $\omega(z_n)=\max\ln p(x_1..x_n,z_1..z_n)$，每个格点记住“从哪个前一状态过来最好”；最后从末尾最大的状态沿指针往回走。复杂度和前向算法一样是 $O(NK^2)$。`],example:{title:'例子：a = 0.8，σ = 0.7',p:[T`维特比路径和逐个取 $\gamma$ 最大的路径在 2 个时刻不同（紫色虚线圈）：第 1 步和第 6 步，维特比选状态 2，逐个取最大选状态 3。两者都有 5 个时刻与真实状态不同。`,T`维特比路径的 $\ln p(\mathbf X,\mathbf Z)=-89.126$，逐个取最大拼出的路径是 $-91.311$，概率只有前者的 $e^{-2.19}\approx0.11$ 倍。`]},eq:[T`\omega(z_{n+1})=\ln p(x_{n+1}\mid z_{n+1})`,T`\qquad+\max_{z_n}\{\ln p(z_{n+1}\mid z_n)+\omega(z_n)\}`,T`z_n^{\max}=\psi(z_{n+1}^{\max})`],terms:[T`笔记 13-037–13-040（第 914–919 页），书中式 (13.66)–(13.71) 与图 13.16。笔记指出书中 13.68 式后面应为 $\ln p(z_{n+1}\mid z_n)$。`],try:T`在“更多参数”里把 $\sigma$ 调到 $1$，看两条路径的差别变多。`,deeper:T`本页这组数据里逐个取最大恰好没有用到 1、3 之间被禁止的跳转，但笔记 13-037 指出这种情况可能发生；维特比算法用 $\ln0=-\infty$ 自动排除它。`},
 {title:'鲍姆-韦尔奇：用 EM 学参数',p:[T`参数未知时用 EM（笔记 13-018–13-021、13-026，第 898–910 页）：E 步用当前参数跑一遍前向-后向，得到每个时刻的 $\gamma(z_n)$ 和相邻时刻的 $\xi(z_{n-1},z_n)$；M 步把它们当作“软计数”：转移概率 = 期望转移次数 / 期望离开次数，发射均值和方差 = 按 $\gamma$ 加权的样本均值和方差。`,T`每次迭代对数似然都不下降。笔记 13-027（第 910 页）提醒：HMM 的无监督学习对训练数据要求较高；EM 只保证似然不下降，可能停在局部最优。本步用 200 个观测，从“均值等间距、所有转移都允许”的粗略初值出发。`],example:{title:'例子：a = 0.8，σ = 0.7，200 个观测',p:[T`对数似然：初值 $-371.91$，1 次迭代后 $-306.06$，5 次 $-269.28$，40 次 $-265.14$；估计的均值 $0.08$、$1.78$、$3.18$（真实 $0$、$1.5$、$3$），停留概率 $0.87$、$0.84$、$0.75$。`,T`收敛后的似然比真实参数的 $-273.52$ 还高：极大似然的参数更贴合这一份样本。状态 1 到 3 的转移估计为 $0.032$，没有学成 $0$；本页推得：只有初值就设为 $0$ 的转移，EM 才会一直保持为 $0$。`]},eq:[T`A_{jk}=\frac{\sum_{n=2}^{N}\xi(z_{n-1,j},z_{nk})}{\sum_{l}\sum_{n=2}^{N}\xi(z_{n-1,j},z_{nl})}`,T`\mu_k=\frac{\sum_n\gamma(z_{nk})x_n}{\sum_n\gamma(z_{nk})}`],terms:[T`笔记 13-018–13-027（第 898–910 页），书中 13.2.1 节的 EM 更新式。初值与序列长度 200 是本页设定。`],try:T`把 EM 迭代次数从 $0$ 拖到 $40$，看右图三条实线怎样移向虚线。`,deeper:T`笔记 13-029（第 910 页）：也可以给参数加先验，用 MAP 代替极大似然。HMM 还有很多扩展（笔记 13-041–13-045）：自回归 HMM、输入输出 HMM、因子 HMM 等。`}
];
quizBank.hmm=[
 question(T`HMM 中观测 $x_n$ 直接依赖什么？`,[[T`前一个观测 $x_{n-1}$`,T`观测之间的相关来自隐状态。`],[T`当时的隐状态 $z_n$`,T`$p(x_n\mid z_n)$ 是发射分布。`],[T`所有过去的隐状态`,T`给定 $z_n$ 后与它们无关。`],[T`下一个隐状态`,T`箭头从 $z_n$ 指向 $x_n$。`]],1,T`看背景色与点的关系。`,T`第 1 步。`,{a:.8,sd:.7}),
 question(T`时刻 13 的滤波和平滑为什么结论不同？`,[[T`平滑用了时刻 13 之后的观测`,T`$x_{14}$ 很高，而状态 1 不能直接跳到 3。`],[T`平滑用了不同的模型`,T`模型相同。`],[T`滤波算错了`,T`滤波只是信息更少。`],[T`两者其实相同`,T`看读数。`]],0,T`对比读数中的两组概率。`,T`第 2 步，时刻 13。`,{a:.8,sd:.7,n:13}),
 question(T`缩放后的 $\hat\alpha(z_n)$ 是什么？`,[[T`$p(x_1,\dots,x_n,z_n)$`,T`那是未缩放的 $\alpha$。`],[T`$p(z_n\mid x_1,\dots,x_n)$，各状态加起来为 $1$`,T`书中式 13.55。`],[T`$\ln\alpha(z_n)$`,T`缩放不是取对数。`],[T`$p(x_n\mid z_n)$`,T`那是发射概率。`]],1,T`看右图的 $c_n$ 与左图的青线。`,T`第 3 步。`,{a:.8,sd:.7}),
 question(T`把每个时刻 $\gamma$ 最大的状态拼起来，和维特比路径相比？`,[[T`总是相同`,T`本页就有 2 个时刻不同。`],[T`联合概率可能更低，甚至用到概率为 $0$ 的转移`,T`笔记 13-037。`],[T`联合概率总是更高`,T`维特比路径的联合概率最大。`],[T`一定与真实状态完全相同`,T`两者都有错误。`]],1,T`看读数中的两个 $\ln p(\mathbf X,\mathbf Z)$。`,T`第 4 步。`,{a:.8,sd:.7}),
 question(T`鲍姆-韦尔奇算法的 M 步中，转移概率 $A_{jk}$ 怎样更新？`,[[T`数真实状态的转移次数`,T`真实状态未知。`],[T`期望的 $j\to k$ 转移次数除以从 $j$ 出发的期望次数`,T`用 $\xi$ 作软计数。`],[T`用观测的相关系数`,T`与观测值无关。`],[T`保持初值不变`,T`每次迭代都会更新。`]],1,T`看读数中的停留概率怎样变化。`,T`第 5 步，迭代 40 次。`,{a:.8,sd:.7,it:40})
];
derivations.hmm=[['前向递推',T`\alpha(z_n)=p(x_n\mid z_n)\,\allowbreak\sum_{z_{n-1}}p(x_1,\dots,x_{n-1},z_{n-1})\,p(z_n\mid z_{n-1})`,T`笔记 13-024（第 907 页），书中式 (13.36)：给定 $z_{n-1}$ 后 $z_n$ 与过去的观测独立（式 13.26），给定 $z_n$ 后 $x_n$ 与过去独立（式 13.25）。`],['后验 = 前向 × 后向',T`p(z_n\mid\mathbf X)=\frac{p(x_1..x_n,z_n)\,p(x_{n+1}..x_N\mid z_n)}{p(\mathbf X)}=\frac{\alpha(z_n)\beta(z_n)}{p(\mathbf X)}`,T`笔记 13-023（第 906–907 页），书中式 (13.33)：用到了式 (13.24) 的条件独立性。`],['缩放因子',T`c_n=\sum_{z_n}p(x_n\mid z_n)\sum_{z_{n-1}}\hat\alpha(z_{n-1})p(z_n\mid z_{n-1})=p(x_n\mid x_1..x_{n-1})`,T`笔记 13-034（第 913 页）：因为 $\sum_{z_n}\hat\alpha(z_n)=1$，对递推式两边求和即得。`],['维特比递推',T`\omega(z_{n+1})=\ln p(x_{n+1}\mid z_{n+1})+\allowbreak\max_{z_n}\{\ln p(z_{n+1}\mid z_n)+\omega(z_n)\}`,T`笔记 13-039（第 918 页），书中式 (13.68)；笔记指出书中最后一项应为 $\ln p(z_{n+1}\mid z_n)$。`],['M 步的转移概率',T`\frac{\partial}{\partial A_{jk}}\Big[\sum_n\sum_{j,k}\xi(z_{n-1,j},z_{nk})\ln A_{jk}+\lambda_j\big(\textstyle\sum_k A_{jk}-1\big)\Big]=0`,T`笔记 13-019、13-020（第 898–903 页）对 Q 函数求导，用拉格朗日乘子保证每行和为 1，得到“期望转移次数 / 期望离开次数”。`]];
assemblyConnections.hmm=[
 {title:'从传感器读数推断工位状态',body:[T`拧紧工位有“空闲、对准、拧紧”几个看不见的阶段，力传感器读数带噪声。把阶段当作隐状态、读数当作观测，就是 HMM（第 1 步）；阶段只能按顺序切换，对应转移矩阵里的 $0$。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 1 步状态 1、3 之间不能直接跳。`],['停留时间',T`对角元决定每个阶段平均持续多久。`]]},
 {title:'实时判断与事后复盘',body:[T`生产中要实时判断当前阶段，只能用滤波；事后分析一段记录时用平滑，结果更准（第 2 步）。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 2 步时刻 13 滤波和平滑的结论不同。`],['延迟',T`允许延迟几步再判断，可以兼顾两者。`]]},
 {title:'长时间记录的数值问题',body:[T`一条装配线连续记录几小时，直接相乘的概率会下溢变成 $0$。实现 HMM 时一定要用缩放或对数（第 3 步）。`,T`这是一般性提醒。`],more:[['在本页试试',T`第 3 步不缩放时第 521 步就变成 $0$。`],['对数似然',T`用 $\sum\ln c_n$ 比较不同模型。`]]},
 {title:'给整段过程打标签',body:[T`给一段操作记录逐时刻标注阶段时，要用维特比算法得到整体一致的序列（第 4 步），避免出现“空闲直接跳到拧紧”这样不可能的标注。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 4 步维特比路径的联合概率约是逐个取最大的 9 倍。`],['最大和',T`和第 8 章的最大和算法是同一个算法。`]]},
 {title:'从未标注的记录学模型',body:[T`没有人工标注时，可以用鲍姆-韦尔奇算法从大量记录中同时学出各阶段的读数分布和切换概率（第 5 步）。初值很重要，可以用少量标注数据来设定。`,T`这是教学推演，未核对。`],more:[['在本页试试',T`第 5 步 40 次迭代后估计的均值接近真实值。`],['禁止的转移',T`把不可能的转移初始化为 0，EM 会一直保持。`]]}
];
// ---- Beginner aids (added 2026-11-09). Steps that beginners find hard get extra help above the lesson:
// a one-sentence gist, an everyday analogy, a common misconception, prerequisite cards, a guided tour that
// drives the chart, and a small hand-calculation table. Analogies are the page's own and are labelled as such.
// aids[module][step] = {level, gist, analogy, myth, pre:[prereq keys], tour:[{say, setup, look:[keywords]}], calc:p=>({title, head, rows, note})}
const prereqs={},aids={};
state.aid={key:'',i:-1,shown:1};
function aidOf(m=state.module,s=state.step){return(aids[m]||[])[s]||null}
function aidHTML(){const a=aidOf(),key=state.module+':'+state.step;if(state.aid.key!==key)state.aid={key,i:-1,shown:1};if(!a)return'';
 let h='<section class="aid" aria-label="入门辅助"><div class="aid-head"><span class="aid-badge">'+(a.level==='难'?'入门难点':'要点')+'</span><strong>一句话</strong></div><p class="aid-gist">'+rich(a.gist)+'</p>';
 const names=[a.analogy&&'打个比方',a.myth&&'常见误解',(a.pre||[]).length&&'先补一块',a.tour&&'跟我看',a.calc&&'手算一遍'].filter(Boolean);
 if(!names.length)return h+'</section>';
 h+='<details class="aid-more" id="aid-more"'+(state.aidOpen||state.aid.i>=0?' open':'')+'><summary>更多帮助：'+names.join(' · ')+'</summary>';
 if(a.analogy)h+='<p class="aid-line"><b>打个比方</b>'+rich(a.analogy)+'<span class="aid-tag">本页的比喻</span></p>';
 if(a.myth)h+='<p class="aid-line"><b>常见误解</b>'+rich(a.myth)+'</p>';
 (a.pre||[]).forEach(k=>{const q=prereqs[k];h+='<details class="aid-pre"><summary>先补一块：'+rich(q.title)+'</summary>'+paragraphs(q.body)+(q.go?'<button data-aid-go="'+q.go.join(':')+'">去看“'+topics[q.go[0]].name+'”第 '+(q.go[1]+1)+' 步</button>':'')+'</details>'});
 if(a.tour)h+='<div class="aid-tour" id="aid-tour">'+tourHTML(a)+'</div>';
 if(a.calc)h+='<div class="aid-calc" id="aid-calc">'+calcHTML(a)+'</div>';
 return h+'</details></section>'}
// The fold state of "更多帮助" is the reader's choice and stays the same across steps and visits.
try{document.addEventListener('toggle',e=>{if(e.target&&e.target.id==='aid-more'&&state.aidOpen!==e.target.open){state.aidOpen=e.target.open;save()}},true)}catch{}
function tourHTML(a){const n=a.tour.length,i=state.aid.i;
 if(i<0)return'<div class="aid-row"><strong>跟我看</strong><span>共 '+n+' 句，每一句都会把图切到对应的样子。</span></div><button class="primary" data-aid="tour-start">开始</button>';
 return'<div class="aid-row"><strong>跟我看</strong><span class="aid-count">'+(i+1)+' / '+n+'</span></div><p>'+rich(a.tour[i].say)+'</p><div class="aid-buttons"><button data-aid="tour-prev" '+(i===0?'disabled':'')+'>上一句</button><button class="primary" data-aid="tour-next">'+(i===n-1?'结束':'下一句')+'</button></div>'}
function calcHTML(a){const c=a.calc(current()),k=Math.min(state.aid.shown,c.rows.length);
 return'<div class="aid-row"><strong>手算一遍</strong><span>'+rich(c.title)+'</span></div><div class="aid-table"><table><thead><tr>'+c.head.map(x=>'<th>'+rich(x)+'</th>').join('')+'</tr></thead><tbody>'+c.rows.slice(0,k).map(r=>'<tr>'+r.map(x=>'<td>'+rich(String(x))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'+(k<c.rows.length?'<div class="aid-buttons"><button class="primary" data-aid="calc-next">算下一行</button><button data-aid="calc-all">全部显示</button></div>':'')+(c.note?'<p class="aid-note">'+rich(c.note)+'</p>':'')}
function refreshAidCalc(){const a=aidOf(),el=$('aid-calc');if(a&&a.calc&&el)el.innerHTML=calcHTML(a)}
// Highlight the legend entries and readouts that the current tour sentence talks about.
function aidPulse(look){try{if(!document.querySelectorAll)return;document.querySelectorAll('.aid-pulse').forEach(e=>e.classList.remove('aid-pulse'));if(!look||!look.length)return;document.querySelectorAll('#legend .legend-item, #readouts .readout').forEach(e=>{if(look.some(w=>e.textContent.includes(w))){void e.offsetWidth;e.classList.add('aid-pulse')}})}catch{}}
function tourGo(i){const a=aidOf();if(!a||!a.tour)return;if(i>=a.tour.length){state.aid.i=-1;$('aid-tour').innerHTML=tourHTML(a);aidPulse(null);return}
 state.aid.i=Math.max(0,i);const t=a.tour[state.aid.i];state.params[state.module]={...defaults[state.module],...t.setup};state.seed=42;state.tab='learn';updateExperiment();$('aid-tour').innerHTML=tourHTML(a);aidPulse(t.look)}
// Called first by the page's click handler; returns true when the click belonged to an aid.
function aidClick(b){
 if(b.dataset.aidGo){const [m,s]=b.dataset.aidGo.split(':');selectStep(m,+s);return true}
 const act=b.dataset.aid;if(!act)return false;const a=aidOf();if(!a)return true;
 if(act==='tour-start')tourGo(0);else if(act==='tour-next')tourGo(state.aid.i+1);else if(act==='tour-prev')tourGo(state.aid.i-1);
 else if(act==='calc-next'){state.aid.shown++;refreshAidCalc()}else if(act==='calc-all'){state.aid.shown=1e9;refreshAidCalc()}
 return true}
// Prerequisite cards shared by several steps.
prereqs.kl={title:'KL 散度是什么',body:[T`$\mathrm{KL}(q\Vert p)=\int q\ln(q/p)$ 衡量“用 $q$ 代替 $p$ 差了多少”。它总是 $\ge0$，只有 $q=p$ 时等于 $0$。`,T`它不是距离：$\mathrm{KL}(q\Vert p)$ 和 $\mathrm{KL}(p\Vert q)$ 一般不相等。`],go:['info',3]};
prereqs.cov={title:'协方差与相关系数',body:[T`相关系数 $\rho$ 说明两个量“一起变”的程度：$\rho=0$ 时互不相干，椭圆是正的；$\rho$ 越接近 $1$，椭圆越斜越扁。`,T`“知道 $z_2$ 后 $z_1$ 还能变多少”叫条件方差，是 $1-\rho^2$（两个方差都为 $1$ 时）；“不管 $z_2$ 时 $z_1$ 能变多少”叫边缘方差，是 $1$。`],go:['gaussian',2]};
prereqs.precision={title:'精度：方差的倒数',body:[T`精度 $\tau=1/\sigma^2$。方差越小，精度越大，分布越窄。`,T`用精度写公式更简单：两个独立信息合并时，精度直接相加。`],go:['bayes',1]};
// ---- Aid content, one block per module (chapter order).
prereqs.eig={title:'特征向量与特征值',body:[T`一个矩阵作用在大多数方向的向量上，会把它既拉长又扭转方向。少数几个方向只被拉长、不被扭转，这就是特征向量；拉长的倍数就是特征值。`,T`对协方差矩阵来说，特征向量就是点云最分散、最集中的方向，特征值是沿这些方向的方差（开平方才是标准差）。`]};
prereqs.integral={title:'积分就是面积',body:[T`$\int f(x)\,\mathrm dx$ 是曲线下的面积。可以把 $x$ 切成很多宽 $\Delta$ 的细条，把每条的面积 $f(x)\Delta$ 加起来；细条越窄，和越接近积分。`]};
prereqs.entropy={title:'熵：平均有多不确定',body:[T`熵 $H=-\sum_i p_i\log p_i$ 衡量一个随机量平均有多不确定。以 $2$ 为底时单位是“位”：均匀硬币的熵是 $1$ 位，总是正面的硬币熵是 $0$。`],go:['info',0]};
prereqs.deriv={title:'导数就是切线的斜率',body:[T`函数在某一点的导数，就是该点切线的斜率：自变量增加一点点，函数值增加多少倍。二阶导是斜率变化得有多快，也就是曲线有多弯。`],go:['descent',0]};
prereqs.change={title:'换变量时密度要乘 |dx/dy|',body:[T`$y$ 由 $x$ 变换而来时，$p_y(y)=p_x(x)\left|\frac{\mathrm dx}{\mathrm dy}\right|$。$x$ 的一小段被拉成 $y$ 的一大段，密度就要变小，总面积才保持为 $1$（书中式 1.27）。`]};
aids.gaussian=[null,null,null,
 {level:'难',gist:T`点云真正最分散的方向不一定是横轴或纵轴。协方差矩阵的特征向量指出这些方向，特征值是沿这些方向的方差。`,
  analogy:T`斜放的筷子，沿横轴量、沿纵轴量都量不出它的真实长度；把尺子转到和筷子平行，量到的才是真长度。特征向量就是把“尺子”转到和点云对齐的方向。`,
  myth:T`以为特征值就是椭圆的半轴长。特征值是方差，开平方才是标准差；$95\%$ 椭圆的半轴还要再乘约 $2.448$。`,
  pre:['eig'],
  tour:[
   {say:T`先看 $\sigma_x=2$、$\sigma_y=1$、$\rho=0$：点云不斜，主轴就是横轴和纵轴，主方向标准差就是 $(2,1)$。`,setup:{sx:2,sy:1,rho:0},look:['主方向标准差','主轴']},
   {say:T`$\rho$ 调到 $0.5$：主轴转了约 $16.8^\circ$，主方向标准差变成 $(2.074,0.835)$，比 $\sigma_x$、$\sigma_y$ 拉得更开。`,setup:{sx:2,sy:1,rho:.5},look:['主方向标准差']},
   {say:T`$\rho=0.9$：主轴转到约 $25.1^\circ$，最窄方向的标准差只有 $0.396$。这个方向最“准”，横轴和纵轴都看不出来。`,setup:{sx:2,sy:1,rho:.9},look:['主方向标准差','半轴长']},
   {say:T`$\sigma_x=\sigma_y=1$、$\rho=0.8$：两个方向一样宽，主轴正好在 $45^\circ$，标准差 $\sqrt{1.8}=1.342$ 和 $\sqrt{0.2}=0.447$；$95\%$ 椭圆半轴再乘 $2.448$，是 $3.284$ 和 $1.095$。`,setup:{sx:1,sy:1,rho:.8},look:['半轴长']}]},
 null];
aids.info=[null,null,
 {level:'难',gist:T`把连续变量切成宽 $\Delta$ 的小格，就能用离散熵；格子越细，熵越大（多出 $-\ln\Delta$）。扣掉这部分剩下的叫微分熵，它可以是负数。`,
  analogy:T`记身高：精确到厘米要记 $3$ 位数，精确到毫米要 $4$ 位，精确到无限位就要无限多位。微分熵是扣掉“精度要求”之后剩下的部分，只适合拿来比较哪个分布更分散。`,
  myth:T`以为微分熵和离散熵一样不会是负数。$\sigma=0.1$ 的高斯，微分熵是 $-0.884$。`,
  pre:['integral','entropy'],
  tour:[
   {say:T`先用宽 $\Delta=1$ 的格子：离散化的熵 $H_\Delta=1.459$，$h-\ln\Delta=1.419$，差 $0.04$。`,setup:{dl:1},look:['离散化的熵']},
   {say:T`$\Delta=0.5$：两者是 $2.122$ 和 $2.112$，更接近了，但都变大了。`,setup:{dl:.5},look:['离散化的熵']},
   {say:T`$\Delta=0.1$：两者都是 $3.722$。格子越细，$H_\Delta$ 越大，要精确描述一个实数需要无穷多位。`,setup:{dl:.1},look:['离散化的熵']},
   {say:T`把高斯变窄到 $\sigma=0.1$（$\Delta=0.05$）：微分熵 $h=-0.884$ 是负的，但离散化的熵 $H_\Delta=2.122$ 仍然是正的。`,setup:{sig:.1,dl:.05},look:['微分熵']}]},
 {level:'难',gist:T`$\mathrm{KL}(p\Vert q)$ 是用 $q$ 代替 $p$ 时平均多花的信息量。它总不小于 $0$，只有 $q=p$ 时为 $0$，而且两个方向一般不相等。`,
  analogy:T`按一张错误的字频表给文章编码：常用字被分到长码，平均每个字就要多用几位。多用的位数就是 KL。用 $q$ 编 $p$ 的数据和用 $p$ 编 $q$ 的数据，多花的并不一样。`,
  myth:T`以为 KL 是距离，两个方向一样。$q=\mathcal N(0,1)$ 时一个是 $1.499$，另一个是 $2.136$。`,
  tour:[
   {say:T`$q=\mathcal N(0,1)$：$\mathrm{KL}(p\Vert q)=1.499$，$\mathrm{KL}(q\Vert p)=2.136$，两个方向不同。`,setup:{mu:0,sig:1},look:['两个峰']},
   {say:T`让 $q$ 贴住右峰（$\mu=2$，$\sigma=0.6$）：$\mathrm{KL}(q\Vert p)=0.692$ 很小；$\mathrm{KL}(p\Vert q)=10.419$ 很大，因为左峰处 $p$ 很大而 $q$ 几乎为 $0$。`,setup:{mu:2,sig:.6},look:['最小的']},
   {say:T`让 $q$ 盖住两个峰（$\mu=0$，$\sigma=2.09$）：$\mathrm{KL}(p\Vert q)=0.555$，是它能达到的最小值；$\mathrm{KL}(q\Vert p)=1.275$，因为 $q$ 在两峰之间的低谷放了不少概率。`,setup:{mu:0,sig:2.09},look:['最小的']},
   {say:T`贴住左峰（$\mu=-2$）和贴住右峰结果完全一样：$0.692$ 和 $10.419$。所以 $\mathrm{KL}(q\Vert p)$ 有两个一样好的解。`,setup:{mu:-2,sig:.6},look:['最小的']}]},
 {level:'难',gist:T`互信息是“知道 $y$ 之后，$x$ 的不确定性少了多少”。两者独立时为 $0$；$y$ 完全决定 $x$ 时等于 $H[x]$。`,
  analogy:T`隔着一堵墙听人报 $0$ 或 $1$：墙越薄（翻转概率越小），听到的越能说明对方报了什么，互信息越大；墙厚到只能乱猜（翻转概率 $0.5$），听到什么都没用，互信息为 $0$。`,
  myth:T`以为翻转得越多互信息就越小。翻转概率是 $1$ 时每次都翻，反过来读就完全知道 $x$，互信息又回到 $H[x]$；最没用的是 $0.5$。`,
  pre:['entropy'],
  tour:[
   {say:T`$\epsilon=0$，不会出错：收到 $y$ 就知道 $x$，$H[x\mid y]=0$，互信息 $=H[x]=1$ 位。`,setup:{a:.5,eps:0},look:['互信息']},
   {say:T`$\epsilon=0.1$：收到后还剩 $0.469$ 位不确定，互信息 $1-0.469=0.531$ 位。`,setup:{a:.5,eps:.1},look:['互信息']},
   {say:T`$\epsilon=0.25$：互信息只剩 $0.189$ 位。`,setup:{a:.5,eps:.25},look:['互信息']},
   {say:T`$\epsilon=0.5$：收到的完全随机，$H[x\mid y]=1$ 位，互信息为 $0$。`,setup:{a:.5,eps:.5},look:['互信息']},
   {say:T`换成几乎总发 $1$（$p(x=1)=0.9$，$\epsilon=0.1$）：$H[x]$ 本来就只有 $0.469$ 位，能减少的也少，互信息是 $0.211$ 位。`,setup:{a:.9,eps:.1},look:['互信息']}],
  calc:p=>{const c=infoChannel(p.a,p.eps),b=v=>v>0?-v*Math.log2(v):0,J=c.J,py1=J[0][1]+J[1][1],F=v=>fmt(v,3);return{title:T`$p(x=1)=${fmt(p.a,2)}$，$\epsilon=${fmt(p.eps,2)}$，单位：位`,head:['量','怎么算','值'],
   rows:[[T`$p(x,y)$`,T`四格：$(1-a)(1-\epsilon)$、$(1-a)\epsilon$、$a\epsilon$、$a(1-\epsilon)$`,[J[0][0],J[0][1],J[1][0],J[1][1]].map(v=>'$'+F(v)+'$').join('、')],
    [T`$H[x]$`,T`$-\sum_xp(x)\log_2p(x)$`,T`$${F(c.Hx)}$`],
    [T`$H[y]$`,T`$p(y=1)=${F(py1)}$`,T`$${F(c.Hy)}$`],
    [T`$H[x,y]$`,T`$-\sum p(x,y)\log_2p(x,y)$`,T`$${F(c.Hxy)}$`],
    [T`$H[x\mid y]$`,T`$H[x,y]-H[y]$`,T`$${F(c.HxGy)}$`],
    [T`$I[x,y]$`,T`$H[x]-H[x\mid y]$`,T`$${F(c.I)}$`]],note:T`最后一行就是图中紫色重叠部分的长度。`}}}];
aids.beta=[null,null,
 {level:'难',gist:T`三种结果的概率 $(\mu_1,\mu_2,\mu_3)$ 加起来是 $1$，所有可能的组合正好铺满一个三角形。Dirichlet 就是这个三角形上的分布；数据越多，深色区域越缩向真实概率。`,
  analogy:T`把三角形看成三方势力的地图：越靠近哪个角，那种结果的概率越大；正中心是三者各占 $1/3$。`,
  myth:T`以为三角形的横纵坐标就是 $\mu_1$、$\mu_2$。三角形里每个点同时代表三个数：离某个角的对边越远，那个角的概率越大。`,
  tour:[
   {say:T`先不掷骰子（$N=0$），$\alpha=1$：密度处处一样，三角形颜色均匀，表示对三个概率没有任何偏好。`,setup:{n:0,al:0},look:['后验']},
   {say:T`$\alpha=0.1$：概率集中到三个角，表示先验相信“某一种结果会占绝大多数”。`,setup:{n:0,al:-1},look:['后验']},
   {say:T`$\alpha$ 约为 $20$：概率集中到中心，表示先验相信三种结果差不多一样多。`,setup:{n:0,al:1.3},look:['后验']},
   {say:T`回到 $\alpha=1$，掷 $20$ 次：计数 $(13,4,3)$，后验 $\mathrm{Dir}(14,5,4)$，均值 $(0.609,0.217,0.174)$，深色区域缩小并移向黑叉。`,setup:{n:20,al:0},look:['计数','后验均值']},
   {say:T`掷 $100$ 次：计数 $(44,35,21)$，后验均值 $(0.437,0.350,0.214)$，深色区域更小，更靠近真实概率 $(0.5,0.3,0.2)$。`,setup:{n:100,al:0},look:['后验均值','真实概率']}]},
 {level:'难',gist:T`很多分布都能写成同一个模板 $h(x)g(\eta)\exp\{\eta^{\mathsf T}\mathbf u(x)\}$，$\eta$ 叫自然参数。好处是：对 $-\ln g(\eta)$ 求导就得到均值，再求一次就得到方差，不用积分。`,
  analogy:T`像各种手机都用同一种充电接口：只要会用这个接口（会对 $-\ln g(\eta)$ 求导），任何一种指数族分布的均值和方差都能直接拿到。`,
  myth:T`以为自然参数 $\eta$ 就是原来的参数 $\mu$。对伯努利分布 $\eta=\ln\frac{\mu}{1-\mu}$，$\mu=0.7$ 时 $\eta=0.847$。`,
  pre:['deriv'],
  tour:[
   {say:T`$\mu=0.5$：自然参数 $\eta=0$，右图切线斜率 $0.5$ 就是均值，二阶导 $0.25$ 就是方差 $0.5\times0.5$。`,setup:{mu:.5},look:['自然参数','切线斜率']},
   {say:T`$\mu=0.7$：$\eta=0.847$，切线斜率 $0.7$，二阶导 $0.21=0.7\times0.3$。`,setup:{mu:.7},look:['切线斜率','二阶导']},
   {say:T`$\mu=0.95$：$\eta=2.944$，曲线在这里几乎是直线，斜率 $0.95$，二阶导只有 $0.0475$，方差很小。`,setup:{mu:.95},look:['二阶导']},
   {say:T`$\mu=0.05$：$\eta=-2.944$，正好对称。左图的 S 形曲线就是 logistic 函数，它把自然参数变回 $\mu$。`,setup:{mu:.05},look:['自然参数']}]},
 {level:'难',gist:T`“什么都不知道就用均匀分布”有两个问题：取值无界时均匀分布不能归一化；换一种参数表示，均匀就不再均匀。`,
  analogy:T`把均匀刻度的尺子换成对数刻度：原来每一格一样长，换过去后有的地方挤、有的地方稀。在 $\mu$ 上“处处一样”，换到 $\theta=\ln\frac{\mu}{1-\mu}$ 上就变成中间高、两边低。`,
  myth:T`以为均匀先验就等于“没有任何倾向”。$\mu$ 均匀时，$\theta$ 落在 $[-2,2]$ 的概率是 $0.762$，这本身就是一种倾向。`,
  pre:['change'],
  tour:[
   {say:T`$a=b=1$：左图 $\mu$ 均匀；右图换成 $\theta$ 后集中在 $0$ 附近，落在 $[-2,2]$ 的概率是 $0.762$。`,setup:{a:1,b:1},look:['落在']},
   {say:T`$a=b=2$：左图中间高，右图更集中，这个概率升到 $0.922$。`,setup:{a:2,b:2},look:['落在']},
   {say:T`$a=b=0$（Haldane 先验）：左图在两端冲向无穷，不能归一化；右图却是一条水平线，$\theta$ 处处相等。在一种参数下均匀，在另一种参数下就不均匀。`,setup:{a:0,b:0},look:['处处相等']}]}];
prereqs.chain={title:'链式法则',body:[T`$y$ 依赖 $z$、$z$ 又依赖 $w$ 时，$\frac{\mathrm dy}{\mathrm dw}=\frac{\mathrm dy}{\mathrm dz}\cdot\frac{\mathrm dz}{\mathrm dw}$。一条长链就是一路乘下去：每一环只要知道自己这一段的导数。`]};
aids.blr=[
 {level:'难',gist:T`不再只求一组“最好的” $\mathbf w$，而是给出 $\mathbf w$ 的一整个分布。每来一个数据点，就排除掉一批和它不符的 $\mathbf w$，分布随之变窄。`,
  analogy:T`每个数据点相当于一根绳子：“$w_0+w_1x_n\approx t_n$”只能把你限制在这根绳子附近（细长的椭圆）。两根方向不同的绳子一交叉，位置就定住了。`,
  myth:T`以为贝叶斯回归最后给出的还是一条线。它给的是一族线（右图）；线越分散，说明越没把握。`,
  pre:['cov'],
  tour:[
   {say:T`$N=0$，还没有数据：左图的后验就是先验，以原点为中心的圆，两个参数的标准差都是 $0.707$；右图抽出的直线五花八门。`,setup:{n:0},look:['标准差','抽']},
   {say:T`$N=1$，只有点 $(0.9,0.1)$：椭圆被压成沿橙色虚线的细长条，相关系数 $-0.92$。截距大一点，斜率就得小一点，都能穿过这个点。`,setup:{n:1},look:['约束','相关系数']},
   {say:T`$N=2$，第二个点从另一个方向约束：椭圆缩成小块，均值 $(-0.387,0.527)$，标准差 $0.140$ 和 $0.171$。`,setup:{n:2},look:['后验均值','标准差']},
   {say:T`$N=5$：标准差 $0.091$ 和 $0.153$，真实参数 $(-0.3,0.5)$ 大约在 $1$ 倍标准差椭圆上。右图的直线开始收拢。`,setup:{n:5},look:['真实参数']},
   {say:T`$N=20$：标准差缩到 $0.045$ 和 $0.073$，直线挤成一束。真实参数离均值约 $2.7$ 个标准差：后验收缩了，但一组随机数据仍会让它偏一点。`,setup:{n:20},look:['真实参数','标准差']}]},
 null,
 {level:'难',gist:T`预测值其实是所有训练标签的加权和：离预测位置近的点权重大，远的点权重小，有的甚至是负的。权重只由位置决定，和标签的值无关。`,
  analogy:T`估一套房子的价格时参考周围的成交价：越近的房子参考价值越大。等价核就是这套“参考权重”，它只取决于房子在哪，不取决于房价本身。`,
  myth:T`以为权重都在 $0$ 到 $1$ 之间。$x_0=0.5$ 时 $25$ 个权重里有 $8$ 个是负的，所以预测值不一定落在标签的取值范围内。`,
  tour:[
   {say:T`$N=25$，$x_0=0.5$：权重的峰在 $x\approx0.53$ 的点上（最大权重 $0.298$）。$25$ 个权重之和 $0.998$，加权和 $-0.246$ 正好等于预测均值。`,setup:{n:25,x0:.5},look:['权重之和','预测位置']},
   {say:T`把 $x_0$ 挪到 $0.1$：权重的峰跟着移到 $x\approx0.08$ 的点，预测值变成 $0.670$。`,setup:{n:25,x0:.1},look:['预测位置']},
   {say:T`$x_0=0.9$：峰移到 $x\approx0.89$，预测值 $-0.555$。数据没变，变的只是“听谁的”。`,setup:{n:25,x0:.9},look:['预测位置']},
   {say:T`只用 $4$ 个点（$x_0=0.5$）：离得最近的点拿到 $0.928$ 的权重，几乎是它一个说了算；权重之和是 $0.978$，不严格等于 $1$，因为先验 $\alpha=2$ 不是 $0$。`,setup:{n:4,x0:.5},look:['权重之和']}]},
 {level:'难',gist:T`模型证据是“这个模型事先认为这组数据出现的可能性有多大”。太简单的模型解释不了数据；太复杂的模型把可能性分给了太多数据集，每个都分得少。中间的得分最高。`,
  analogy:T`两个天气预报员：一个说“明天 $20^\circ$C 左右”，一个说“明天在 $-30$ 到 $50^\circ$C 之间”。明天真是 $20^\circ$C，前者得分高；后者说得太宽，每个温度只分到很小的概率。复杂模型就像后者。`,
  myth:T`以为拟合得越好证据越高。$M=9$ 的拟合得分 $-3.13$ 比 $M=3$ 的 $-3.32$ 还高，但惩罚更重，证据反而更低。`,
  pre:['integral'],
  tour:[
   {say:T`$M=0$（常数）：拟合得分 $-16.87$，拟合得很差；惩罚只有 $-5.00$。对数证据 $-21.88$。`,setup:{M:0},look:['拟合得分','奥卡姆惩罚']},
   {say:T`$M=1$（直线）：拟合 $-9.95$，惩罚 $-8.87$，证据 $-18.82$。`,setup:{M:1},look:['对数证据']},
   {say:T`$M=3$：拟合升到 $-3.32$，惩罚 $-14.04$，证据 $-17.35$，是这组数据的最大值。`,setup:{M:3},look:['对数证据','最大']},
   {say:T`$M=9$：拟合只好一点点（$-3.13$），惩罚却加重到 $-17.26$，证据降到 $-20.38$。多出来的参数没换来值得的拟合。`,setup:{M:9},look:['奥卡姆惩罚','比最佳阶数差']}]},
 {level:'难',gist:T`$\alpha$ 控制先验把参数往 $0$ 拉得多紧。证据近似让数据自己定 $\alpha$：反复做“算拟合结果 → 数一数有几个参数被数据确定（$\gamma$）→ 更新 $\alpha$”，直到不再变。`,
  analogy:T`像收音机的降噪旋钮：拧得太紧（$\alpha$ 大），声音被压成一条平线；拧得太松（$\alpha$ 小），杂音也放大。证据近似是一个自动调节器，停在接近最清楚的位置。`,
  myth:T`以为 $\gamma$ 就是参数个数 $9$。$\gamma$ 是“被数据确定的参数个数”，在 $\hat\alpha$ 处约为 $7$。`,
  pre:['eig'],
  tour:[
   {say:T`$\ln\alpha=-6$，先验几乎不管：$\gamma=8.99$，$9$ 个参数都由数据决定，曲线追着噪声走，测试误差 $0.290$。`,setup:{lna:-6},look:['测试误差','有效参数个数']},
   {say:T`$\ln\alpha=6$，先验管得太紧：$\gamma$ 只有 $1.43$，曲线被压平，测试误差 $0.475$。`,setup:{lna:6},look:['测试误差']},
   {say:T`$\ln\alpha=1.1$，接近迭代结果 $\ln\hat\alpha=1.06$：$\gamma=6.94$，紫线和橙线在这里相交，测试误差 $0.247$。`,setup:{lna:1.1},look:['迭代']},
   {say:T`测试误差最小的 $0.232$ 出现在 $\ln\alpha=2.9$。证据给出的最优点和它不完全重合，但很接近，而且不需要留出测试数据。`,setup:{lna:2.9},look:['测试误差最小']}],
  calc:p=>{const C=blrCached('acurve'+state.seed,()=>blrAlphaCurve(state.seed,25,BLR_B));return{title:T`从 $\alpha=1$ 出发，每一行用上一行算出的 $\alpha$`,head:['次',T`$\ln\alpha$`,T`$\gamma$`,T`$m_N^{\mathsf T}m_N$`,T`新的 $\ln\alpha=\ln(\gamma/m_N^{\mathsf T}m_N)$`],
   rows:C.path.slice(0,7).map((al,k)=>{const R=blrEvidence(C.D,'gauss',al,BLR_B,C.eig);return[k,T`$${fmt(Math.log(al),3)}$`,T`$${fmt(R.gamma,3)}$`,T`$${fmt(R.mm,3)}$`,T`$${fmt(Math.log(R.gamma/R.mm),3)}$`]}),
   note:T`前 $6$ 次已经很接近；共 $${C.path.length-1}$ 次收敛到 $\ln\hat\alpha=${fmt(Math.log(C.alpha),2)}$。`}}}];
aids.lincls=[null,null,null,null,
 {level:'难',gist:T`后验太复杂、积分算不出来时，就在它的峰顶用一个高斯去“贴”：中心放在峰顶，宽度由峰顶的弯曲程度（二阶导）决定。`,
  analogy:T`像用一个碗去描山顶的形状：只看山顶附近有多弯来选碗。山对称时描得很像；山一边陡一边缓时，碗只贴住了山顶，缓的那一边差得远。`,
  myth:T`以为近似高斯的中心就是分布的平均值。拉普拉斯近似对准的是峰顶（众数）：$k=20$ 时峰顶在 $0.077$，真实均值在 $0.673$。`,
  pre:['deriv'],
  tour:[
   {say:T`$k=0$：$\sigma(4)$ 是常数，$p$ 本身就是高斯，紫色近似和橙色完全重合，归一化常数都是 $2.462$。`,setup:{k:0},look:['归一化常数']},
   {say:T`$k=5$：$p$ 开始偏斜，峰顶 $0.065$，均值 $0.365$；近似的归一化常数 $2.147$，真实值 $1.941$。`,setup:{k:5},look:['众数']},
   {say:T`$k=20$（书中图 4.14）：峰顶 $0.077$，均值 $0.673$；近似标准差 $0.627$，真实 $0.643$；归一化常数 $1.561$ 对 $1.451$。`,setup:{k:20},look:['众数','标准差']},
   {say:T`$k=40$：更偏斜，峰顶 $0.062$，均值 $0.735$，近似标准差 $0.537$ 而真实是 $0.622$。紫色始终对准峰顶，均值离峰顶越来越远。`,setup:{k:40},look:['众数','标准差']}]}];
aids.descent=[null,
 {level:'难',gist:T`误差在最小点附近像一个碗。Hessian 描述碗在各个方向有多陡：它的特征向量是最陡和最缓的方向，特征值是那个方向的陡峭程度。`,
  analogy:T`一条山谷：横穿山谷两侧很陡（特征值大），顺着谷底走很缓（特征值小）。等高线就是山谷画在地图上的样子：陡的方向线挤在一起，缓的方向线拉得很开。`,
  myth:T`以为特征值大的方向椭圆更长。正好相反，半轴长与 $1/\sqrt{\lambda}$ 成正比：特征值大的方向又陡又窄。`,
  pre:['eig'],
  tour:[
   {say:T`读数均值 $\bar x=0$：$\mathbf H$ 是对角阵，特征值 $1$ 和 $0.25$，椭圆主轴与坐标轴平行，长短半轴之比 $\sqrt{1/0.25}=2$。`,setup:{xbar:0},look:['特征值','长短半轴']},
   {say:T`$\bar x=0.5$：特征值 $1.309$ 和 $0.191$，比值 $2.62$，陡的方向 $\mathbf u_1$ 转到约 $31.7^\circ$。偏置和斜率的误差开始耦合。`,setup:{xbar:.5},look:['特征值']},
   {say:T`$\bar x=1$：特征值 $2.133$ 和 $0.117$，长短半轴之比 $4.27$，椭圆更扁。`,setup:{xbar:1},look:['长短半轴']},
   {say:T`$\bar x=2$：特征值 $5.202$ 和 $0.048$，比值 $10.40$，一个方向比另一个陡 $100$ 多倍。第 4 步会讲这为什么让梯度下降变慢。`,setup:{xbar:2},look:['特征值','长短半轴']}]},
 null,null,null];
aids.nn=[null,null,
 {level:'难',gist:T`反向传播就是链式法则：先从前往后算出每个单元的值，再从输出往回传“误差信号” $\delta$。每个参数的偏导 = 后一层的 $\delta$ × 这条连线输入端的值。`,
  analogy:T`像追查生产线上的次品：先看成品差了多少（输出端的 $\delta$），再往回问每道工序“你这一步让成品差了多少”。每道工序的责任 = 下游传回来的责任 × 自己这一步的放大倍数。`,
  myth:T`以为每个参数都要单独算一遍。一次前向加一次反向就得到全部参数的偏导，计算量只和参数个数成正比。`,
  pre:['chain','deriv'],
  tour:[
   {say:T`图中是误差 $E$ 沿一个参数 $w_2$ 的切片。紫色切线的斜率就是反向传播算出的偏导 $-0.06658$，和中心差分的结果一样。`,setup:{logiter:0,logeps:-3},look:['切线','反向传播']},
   {say:T`差分要拿 $w_2$ 前后各挪一小步 $\varepsilon$ 去算误差，参数多时要算很多次。把 $\varepsilon$ 放大到 $10^{-1}$：中心差分的相对误差升到约 $10^{-3}$，前向差分升到约 $10^{-1}$，因为曲线在这么大的范围里已经不是直线了。`,setup:{logiter:0,logeps:-1},look:['相对误差','差分步长']},
   {say:T`把 $\varepsilon$ 缩到 $10^{-8}$：两种差分的相对误差都降到约 $10^{-8}$。但 $\varepsilon$ 不能无限缩小，太小时计算机的舍入误差会占上风。所以差分只拿来检查反向传播有没有写错，训练时用反向传播。`,setup:{logiter:0,logeps:-8},look:['相对误差','差分步长']}],
  calc:()=>{const w=2,b=-.5,v=1.5,c=0,x=.5,t=1,a=w*x+b,z=Math.tanh(a),y=v*z+c,dk=y-t,dj=(1-z*z)*v*dk,F=u=>T`$${fmt(u,3)}$`;return{title:T`讲解中的例子：$w=2$，$b=-0.5$，$v=1.5$，$c=0$，样本 $x=0.5$，$t=1$`,head:['方向','式子','值'],
   rows:[['前向',T`$a=wx+b$`,F(a)],['前向',T`$z=\tanh a$`,F(z)],['前向',T`$y=vz+c$`,F(y)],['反向',T`$\delta_k=y-t$`,F(dk)],['反向',T`$\delta_j=(1-z^2)\,v\,\delta_k$`,F(dj)],
    ['偏导',T`$\partial E/\partial v=\delta_kz$`,F(dk*z)],['偏导',T`$\partial E/\partial c=\delta_k$`,F(dk)],['偏导',T`$\partial E/\partial w=\delta_jx$`,F(dj*x)],['偏导',T`$\partial E/\partial b=\delta_j$`,F(dj)]],
   note:T`每个偏导都是“后一层的 $\delta$ × 这条连线输入端的值”，偏置的输入看作 $1$。这张表不随滑块变化。`}}},
 null,null];
prereqs.kernel={title:'核函数是什么',body:[T`核函数 $k(x,x')$ 给出两个输入有多相似。本站用高斯核 $k(x,x')=\exp\bigl(-(x-x')^2/(2\ell^2)\bigr)$：两点重合时为 $1$，相距 $\ell$ 时约 $0.61$，相距 $3\ell$ 时只剩约 $0.011$。`,T`$\ell$ 叫长度尺度，决定“多远算远”。`],go:['gp',0]};
prereqs.evidence={title:'边缘似然（证据）',body:[T`把模型里的参数按先验“平均掉”之后，这组训练数据出现的概率 $p(\mathbf t)$，叫边缘似然，也叫证据。`,T`它只用训练数据打分，却会自动惩罚太灵活的模型：太灵活的模型能解释的数据集太多，分到每一个上的概率就少。`],go:['blr',3]};
aids.gp=[null,
 {level:'难',gist:T`预测曲线是 $N$ 座小山的和：每个训练点上放一座形状相同的山 $k(x,x_n)$，只调它的高低 $a_n$。不用再求权重 $\mathbf w$，只要解出 $N$ 个系数 $a_n$。`,
  analogy:T`像在沙盘上堆土：每个训练点上堆一座同样形状的小山，有的堆高，有的挖成坑（$a_n<0$）。所有山叠在一起，就是预测曲线。$\ell$ 决定每座山多宽，$\lambda$ 决定曲线能不能不完全穿过训练点。`,
  myth:T`以为 $a_n$ 就是标签 $t_n$。$a_n$ 是解方程 $(\mathbf K+\lambda\mathbf I)\mathbf a=\mathbf t$ 得到的：本页标签都在 $-1$ 到 $1$ 附近，但 $\lambda=0.0001$ 时 $a_n$ 从 $-21.74$ 到 $17.92$，一正一负交替出现。`,
  pre:['kernel'],
  tour:[
   {say:T`默认 $\lambda=0.0631$：图中细线是每一座小山 $a_nk(x,x_n)$，粗线是它们的和。最大的 $|a_n|$ 是 $3.05$，训练误差 $0.010$，验证误差 $0.112$。`,setup:{},look:['各项','核回归'],expect:['0.0631','3.05','0.010','0.112']},
   {say:T`把 $\lambda$ 降到 $0.0001$：曲线几乎穿过每个训练点，训练误差 $0.000$。代价是小山高得离谱（最大 $|a_n|=21.74$），一正一负互相抵消，验证误差升到 $0.236$。这是过拟合。`,setup:{logsn:-2},look:['系数','训练 / 验证误差'],expect:['21.74','0.000','0.236']},
   {say:T`把 $\lambda$ 加到 $1$：每座山都很矮（最大 $|a_n|=0.43$），曲线被压低，训练误差 $0.057$、验证误差 $0.127$。这是欠拟合。`,setup:{logsn:0},look:['系数','训练 / 验证误差'],expect:['0.43','0.057','0.127']},
   {say:T`$\lambda$ 回到默认，把 $\ell$ 缩到 $0.02$：每座山变得很窄，训练点之间的曲线掉回 $0$，验证误差 $0.249$。`,setup:{logell:-1.7},look:['核回归'],expect:['0.95','0.002','0.249']},
   {say:T`把 $\ell$ 放大到 $0.5$：山很宽，弯不出正弦的起伏，训练误差也升到 $0.101$，验证误差 $0.155$。$\ell$ 和 $\lambda$ 都要适中。`,setup:{logell:-.3},look:['核回归'],expect:['10.72','0.101','0.155']}],
  calc:p=>{const l=10**p.logell,lam=(10**p.logsn)**2,k=Math.exp(-.01/(2*l*l)),A=1+lam,det=A*A-k*k,a1=(A-k*.5)/det,a2=(A*.5-k)/det,kh=Math.exp(-.0025/(2*l*l));
   return{title:T`两个训练点 $x=0,\ 0.1$，标签 $t=(1,\ 0.5)$；用当前的 $\ell=${fmt(l,3)}$、$\lambda=${fmt(lam,4)}$`,head:['步骤','算式','结果'],
    rows:[['两点的核值',T`$k(0,0.1)=e^{-0.1^2/(2\ell^2)}$`,T`$${fmt(k,4)}$`],
     ['行列式',T`$(1+\lambda)^2-k^2$`,T`$${fmt(det,4)}$`],
     [T`解出 $a_1$`,T`$\dfrac{(1+\lambda)-0.5k}{\text{行列式}}$`,T`$${fmt(a1,3)}$`],
     [T`解出 $a_2$`,T`$\dfrac{0.5(1+\lambda)-k}{\text{行列式}}$`,T`$${fmt(a2,3)}$`],
     [T`在 $x=0.05$ 预测`,T`$a_1k(0.05,0)+a_2k(0.05,0.1)$，两个核值都是 $${fmt(kh,4)}$`,T`$${fmt((a1+a2)*kh,3)}$`]],
    note:a2<0?T`$a_2$ 是负的：第二座山被挖成了坑，用来抵消第一座山在 $x=0.1$ 处多出来的高度。$\lambda$ 越小，这种一正一负越明显。`:T`现在两个系数都是正的：$\lambda$ 较大或 $\ell$ 很短时，两座山互不干扰或被一起压低，不需要互相抵消。`}}},
 {level:'难',gist:T`不写出函数的公式，而是直接规定“任意两点的函数值有多相关”：两点越近越相关。这样抽出来的每一条曲线都是平滑的。`,
  analogy:T`像走山路：相邻两步的海拔几乎一样，走远了，海拔就和起点没什么关系了。$\ell$ 就是“多远算远”：$\ell$ 大是平缓的丘陵，$\ell$ 小是崎岖的乱石滩。`,
  myth:T`以为 $\ell$ 越小曲线越“高”。$\ell$ 只改变起伏的快慢，不改变高度：每一点的标准差始终是 $1$，灰色带的宽度不变。`,
  pre:['kernel','cov'],
  tour:[
   {say:T`$\ell=0.1$：$f(x)$ 和 $f(x+0.1)$ 的相关系数是 $0.607$，相距 $0.1$ 的两点还“记得”彼此一大半，曲线起伏适中。`,setup:{},look:['相关系数','样本函数'],expect:['0.607','0.10']},
   {say:T`$\ell=0.02$：相关系数降到 $0.000$，相距 $0.1$ 就几乎毫无关系，五条曲线剧烈抖动。`,setup:{logell:-1.7},look:['相关系数'],expect:['0.000','0.020']},
   {say:T`$\ell=0.25$：相关系数 $0.924$，曲线明显变缓。`,setup:{logell:-.6},look:['相关系数'],expect:['0.924','0.25']},
   {say:T`$\ell=1$：相关系数 $0.995$，在图的范围内每条曲线几乎只是一段缓缓的弧。注意灰色带始终是 $\pm1.96$，高度没有变。`,setup:{logell:0},look:['1.96','先验标准差'],expect:['0.995','1.00']}],
  calc:p=>{const l=10**p.logell;return{title:T`当前 $\ell=${fmt(l,3)}$：两点相距 $d$ 时，函数值的相关系数`,head:[T`距离 $d$`,T`$d/\ell$`,T`相关系数 $e^{-d^2/(2\ell^2)}$`],
   rows:[0,.05,.1,.2,.3,.5].map(d=>[T`$${d}$`,T`$${fmt(d/l,2)}$`,T`$${fmt(Math.exp(-d*d/(2*l*l)),3)}$`]),
   note:T`相距 $1$ 个 $\ell$ 时相关系数约 $0.61$，$2$ 个 $\ell$ 约 $0.14$，$3$ 个 $\ell$ 只剩约 $0.011$。所以 $\ell$ 就是曲线“记得住”的距离。`}}},
 null,
 {level:'难',gist:T`长度尺度 $\ell$ 可以不靠验证集来选：算出“在这个 $\ell$ 下，生成这组训练数据的概率”（边缘似然），选让它最大的 $\ell$。`,
  analogy:T`像配眼镜：度数不够，细节看不清（$\ell$ 太长，曲线太僵）；度数太深，连灰尘都放大（$\ell$ 太短，连噪声都当成规律）。验光师一档一档地试，挑最清楚的那一档。边缘似然就是这个“清楚程度”的打分，而且只用训练数据。`,
  myth:T`以为边缘似然一定能选出好模型。它依赖你对噪声的假设：把假设的 $\sigma$ 改成 $0.05$（比真实噪声小），它选出 $\ell=0.089$，验证误差 $0.201$，远不如默认假设下的 $0.072$。`,
  pre:['evidence'],
  tour:[
   {say:T`$\ell=0.1$：$\ln p=-9.29$，验证误差 $0.112$。`,setup:{},look:['当前'],expect:['-9.29','0.112']},
   {say:T`$\ell=0.02$：太灵活，什么数据都能解释，所以分给这组数据的概率小：$\ln p=-13.92$，验证误差 $0.249$。`,setup:{logell:-1.7},look:['当前'],expect:['-13.92','0.249']},
   {say:T`$\ell=1$：太僵硬，解释不了这组数据：$\ln p=-19.30$，验证误差 $0.271$。`,setup:{logell:0},look:['当前'],expect:['-19.30','0.271']},
   {say:T`$\ell=0.25$：蓝线最高处，$\ln p=-6.44$，验证误差 $0.072$。验证误差真正最小的地方在 $\ell=0.28$（$0.071$），两者很接近，但边缘似然没有用到验证数据。`,setup:{logell:-.6},look:['边缘似然最大处','验证误差最小处'],expect:['-6.44','0.072','0.28','0.071']},
   {say:T`把假设的噪声 $\sigma$ 改成 $0.05$：最高点移到 $\ell=0.089$（$\ln p=-9.54$），验证误差却是 $0.201$。假设噪声太小，模型只好把噪声也当成规律去拟合。`,setup:{logsn:-1.3,logell:-1.05},look:['边缘似然最大处'],expect:['0.089','-9.54','0.201']}],
  calc:p=>{const ls=[.02,.05,.1,.25,.5,1],R=ls.map(l=>gpFit({...p,logell:Math.log10(l)},state.seed));return{title:T`当前 $\sigma=${fmt(10**p.logsn,3)}$：把 $\ln p$ 拆成两项`,head:[T`$\ell$`,T`拟合项 $-\frac12\mathbf t^{\mathsf T}\mathbf C_N^{-1}\mathbf t$`,T`复杂度项 $-\frac12\ln|\mathbf C_N|$`,T`$\ln p$`],
   rows:ls.map((l,i)=>[T`$${l}$`,T`$${fmt(R[i].fit,2)}$`,T`$${fmt(R[i].complexity,2)}$`,T`$${fmt(R[i].evidence,2)}$`]),
   note:T`$\ell$ 短时模型灵活，拟合项好，但复杂度项低（它能解释太多种数据）；$\ell$ 长时复杂度项高，拟合项却急剧变差。两项之和最大处就是蓝线最高点。$\ln p$ 里还有常数 $-\frac N2\ln2\pi$。“拟合 + 复杂度”的说法是常见解释，笔记中没有展开。`}}}];
aids.svm=[null,
 {level:'难',gist:T`最大间隔的分界线只由离它最近的几个点决定，这几个点叫支持向量。其余的点挪动一下、甚至删掉，分界线都不变。`,
  analogy:T`在两群人之间修一条尽量宽的路：路的两条边线只会碰到站在最前排的几个人。后排的人往后站多远，都不影响路修在哪里。这几个“顶住边线”的人就是支持向量。`,
  myth:T`以为每个样本都参与决定分界线。默认数据 $28$ 个点里只有 $3$ 个 $a_n>0$，其余 $25$ 个点的 $a_n=0$，对分界线毫无贡献。`,
  tour:[
   {say:T`默认数据：只有 $3$ 个支持向量（带圆圈的点）。$\|\mathbf w\|=1.097$，间隔 $1/\|\mathbf w\|=0.912$，而且 $\sum a_n=1.203$ 正好等于 $\|\mathbf w\|^2$。`,setup:{},look:['支持向量','间隔'],expect:['1.097','0.912','1.203']},
   {say:T`把两类中心拉近到 $2.6$：路变窄，间隔只有 $0.477$。支持向量还是 $3$ 个，但“顶得更用力”：$\sum a_n$ 涨到 $4.404$。`,setup:{sep:2.6},look:['间隔','支持向量'],expect:['0.477','4.404']},
   {say:T`拉开到 $4.5$：间隔 $1.395$，支持向量只剩 $2$ 个，$\sum a_n=0.514$。`,setup:{sep:4.5},look:['支持向量'],expect:['1.395','0.514']},
   {say:T`拉开到 $5$：间隔 $1.637$，仍是 $2$ 个支持向量。不管数据怎样变，分界线始终只由最前排的少数几个点决定。`,setup:{sep:5},look:['支持向量'],expect:['1.637','0.373']}]},
 null,null,
 {level:'难',gist:T`把“两点的内积”换成“两点的相似度” $k(\mathbf x,\mathbf x')$，在原平面上直线就变成了曲线。高斯核的 $\ell$ 决定分界线能弯得多细。`,
  analogy:T`在每个支持向量上插一面小旗，旗的影响范围是 $\ell$。平面上某处判给哪一类，看附近哪一类的旗“声音更大”（$\sum_na_nt_nk(\mathbf x,\mathbf x_n)$ 的正负）。$\ell$ 太小，每面旗只管脚下一小块，分界线就绕着训练点打转。`,
  myth:T`以为训练准确率 $100\%$ 就是最好的。$\ell=0.1$ 时训练全对，新样本却只有 $86.5\%$；$\ell=0.5$ 时训练 $93.3\%$，新样本反而有 $94.5\%$。`,
  pre:['kernel'],
  tour:[
   {say:T`$\ell=0.5$、$C=1$：$60$ 个点中 $31$ 个支持向量，训练准确率 $93.3\%$，$400$ 个新样本上 $94.5\%$。`,setup:{},look:['支持向量','准确率'],expect:['31','93.3','94.5']},
   {say:T`$\ell=0.1$：每面旗只管一小块，$59$ 个点都成了支持向量，分界线绕着点打转。训练 $100\%$，新样本降到 $86.5\%$：过拟合。`,setup:{logell:-1},look:['支持向量','准确率'],expect:['59','100.0','86.5']},
   {say:T`$\ell=2$：每面旗管得很远，分界线变得很圆滑，$40$ 个支持向量，训练 $95.0\%$，新样本 $94.5\%$。`,setup:{logell:.3},look:['准确率'],expect:['40','95.0','94.5']},
   {say:T`回到 $\ell=0.5$，把 $C$ 加到 $100$（不许越界）：支持向量减到 $18$ 个，训练全对，新样本却降到 $90.8\%$。$C$ 太大也会过拟合。`,setup:{logC:2},look:['支持向量','准确率'],expect:['18','100.0','90.8']}]}];
aids.rvm=[null,
 {level:'难',gist:T`每个基函数都有自己的旋钮 $\alpha_i$（权重先验的精度）。反复用证据更新，大多数 $\alpha_i$ 越来越大，直到无穷：这等于把这个权重钉死在 $0$，相当于把这个基函数剪掉。`,
  analogy:T`像精简一个团队：每轮考核后，没有独特贡献的人被要求“少说话”（$\alpha_i$ 变大），最后完全不说话（剪掉）。留下的少数人（相关向量）照样能把事情做完。`,
  myth:T`以为剪掉基函数会让模型变差。从第 $0$ 次的 $31$ 个剪到第 $300$ 次的 $5$ 个，对数证据反而从 $-12.105$ 升到 $-3.063$。`,
  pre:['evidence'],
  tour:[
   {say:T`第 $0$ 次：所有 $\alpha_i=1$，$31$ 个基函数全部保留，对数证据 $-12.105$。`,setup:{it:0},look:['保留的基函数','对数证据'],expect:['31','-12.105']},
   {say:T`第 $5$ 次：已经有 $8$ 个越过红线被剪掉，剩 $23$ 个，对数证据升到 $-4.692$。`,setup:{it:5},look:['保留的基函数','门槛'],expect:['23','-4.692']},
   {say:T`第 $10$ 次：剩 $15$ 个，对数证据 $-4.160$。`,setup:{it:10},look:['保留的基函数'],expect:['15','-4.160']},
   {say:T`第 $30$ 次：只剩 $8$ 个，对数证据 $-3.065$，已经接近最终值。`,setup:{it:30},look:['保留的基函数','对数证据'],expect:['30','-3.065']},
   {say:T`第 $300$ 次：剩 $5$ 个，对数证据 $-3.063$。后面这 $270$ 次几乎不再提高证据，主要是把已经没用的 $\alpha_i$ 继续推向无穷。`,setup:{it:300},look:['保留的基函数'],expect:['300','-3.063']}]},
 {level:'难',gist:T`有限的 $\alpha$ 会把数据的分布沿 $\boldsymbol\varphi$ 方向拉长。概率总量不变，拉长后旁边就变薄。目标 $\mathbf t$ 不在 $\boldsymbol\varphi$ 方向上时，拉长只会让 $p(\mathbf t)$ 变小，于是 $\alpha\to\infty$，这个基函数被剪掉。`,
  analogy:T`像擀一块分量固定的面团：往 $\boldsymbol\varphi$ 方向擀长，这个方向的面多了，两旁的面就薄了。$\mathbf t$ 站在两旁时，擀面只会让它脚下的面更薄。`,
  myth:T`以为多加一个基函数，总能把数据解释得更好。$\boldsymbol\varphi$ 指向 $120^\circ$ 时，用上它（$\ln\alpha=0$）$\ln p(\mathbf t)=-3.365$，反而比不用它（$\alpha=\infty$）的 $-2.835$ 更低。`,
  pre:['cov'],
  tour:[
   {say:T`$\boldsymbol\varphi$ 指向 $120^\circ$，和 $\mathbf t$ 差 $97^\circ$。$\ln\alpha=0$ 时红色椭圆沿 $\boldsymbol\varphi$ 拉长，$\ln p(\mathbf t)=-3.365$，比青色圆（$\alpha=\infty$）的 $-2.835$ 低。`,setup:{th:120,la:0},look:['基向量','当前'],expect:['-3.365','-2.835']},
   {say:T`把 $\ln\alpha$ 加到 $3$：椭圆接近圆，$\ln p(\mathbf t)=-2.880$。$\alpha$ 越大越接近 $-2.835$，但永远超不过，所以最优是剪掉。`,setup:{th:120,la:3},look:['最优'],expect:['-2.880','剪掉']},
   {say:T`$\boldsymbol\varphi$ 转到 $23^\circ$，和 $\mathbf t$ 几乎同向：$\ln\alpha=0$ 时 $\ln p(\mathbf t)=-2.257$，比 $-2.835$ 高。拉长有帮助，最优 $\ln\alpha=-0.17$，保留。`,setup:{th:23,la:0},look:['最优','目标向量'],expect:['-2.257','-0.17']},
   {say:T`$\boldsymbol\varphi$ 转到 $60^\circ$（差约 $37^\circ$）：最优 $\ln\alpha=0.57$，$\ln p(\mathbf t)=-2.647$，仍然保留。`,setup:{th:60,la:.6},look:['最优'],expect:['0.57','-2.647']},
   {say:T`转到 $90^\circ$：又被剪掉了。读数里 $q^2=1.00$ 小于 $s=2.00$；下一步会说明，这正是“留下还是剪掉”的判断标准。`,setup:{th:90,la:0},look:['最优'],expect:['1.00','2.00','剪掉']}]},
 {level:'难',gist:T`把证据里只和 $\alpha_i$ 有关的部分画成曲线 $\lambda(\alpha_i)$，看最高点在哪：$q_i^2>s_i$ 时最高点在有限处，基函数保留；$q_i^2\le s_i$ 时曲线一路上升到无穷远，基函数剪掉。`,
  analogy:T`像决定要不要留一个人：$q_i^2$ 好比他能解决、而现在没人解决的问题有多少，$s_i$ 好比他和现有成员的能力重叠有多少。独特的贡献超过重叠，就留下；否则就是多余的。`,
  myth:T`以为 $q_i^2$ 只要是正的，基函数就有用。要和 $s_i$ 比：$q_i^2=1$、$s_i=2$ 时它和别的基函数重叠太多，最优 $\alpha_i=\infty$，仍被剪掉。`,
  tour:[
   {say:T`书中图 7.11 左：$q_i^2=4$、$s_i=1$。最高点在 $\ln\alpha_i=-1.0986$（即 $\alpha_i=\frac13$），$\lambda=0.8069$；当前 $\ln\alpha_i=0$ 处只有 $0.6534$。`,setup:{q2:4,s:1},look:['最大值点','当前'],expect:['-1.0986','0.8069','0.6534']},
   {say:T`$q_i^2=2$：按公式 $\alpha_i=\frac{s_i^2}{q_i^2-s_i}=1$，最高点移到 $\ln\alpha_i=0$，高度降到 $0.1534$。`,setup:{q2:2,s:1},look:['最大值点'],expect:['0.0000','0.1534']},
   {say:T`$q_i^2=1.2$：$\alpha_i=5$，最高点右移到 $\ln\alpha_i=1.6094$，峰已经很低（$0.0088$）。`,setup:{q2:1.2,s:1},look:['最大值点'],expect:['1.6094','0.0088']},
   {say:T`$q_i^2=1=s_i$：正好到门槛，最高点跑到无穷远，基函数被剪掉。`,setup:{q2:1,s:1},look:['最大值点'],expect:['+\\infty']},
   {say:T`书中图 7.11 右：$q_i^2=1$、$s_i=2$。在 $\ln\alpha_i=5$ 处 $\lambda=-0.0034$：曲线在 $0$ 的下方一直上升、逐渐逼近 $0$，没有有限的最高点。`,setup:{q2:1,s:2,la:5},look:['当前'],expect:['-0.0034']}],
  calc:p=>{const L=la=>{const a=Math.exp(la);return.5*(la-Math.log(a+p.s)+p.q2/(a+p.s))};return{title:T`当前 $q_i^2=${fmt(p.q2,1)}$、$s_i=${fmt(p.s,1)}$：逐点算 $\lambda=\frac12\bigl[\ln\alpha_i-\ln(\alpha_i+s_i)+\frac{q_i^2}{\alpha_i+s_i}\bigr]$`,head:[T`$\ln\alpha_i$`,T`$\alpha_i$`,T`$\lambda$`],
   rows:[-3,-2,-1,0,1,2,3,5].map(la=>[T`$${la}$`,T`$${fmt(Math.exp(la),3)}$`,T`$${fmt(L(la),4)}$`]),
   note:p.q2>p.s?T`$q_i^2>s_i$：最大值在 $\alpha_i=\frac{s_i^2}{q_i^2-s_i}=${fmt(p.s*p.s/(p.q2-p.s),3)}$，表中 $\lambda$ 先升后降。`:T`$q_i^2\le s_i$：表中 $\lambda$ 一路上升、逼近 $0$，没有有限的最大值，所以 $\alpha_i=\infty$，剪掉。`}}},
 null];
aids.pgm=[null,null,
 {level:'难',gist:T`三个变量连成一串时，中间的 $c$ 被观察到会怎样？共同原因、链条：观察 $c$ 把 $a$、$b$ 的联系切断。共同结果正相反：观察 $c$ 把原本无关的 $a$、$b$ 连了起来。`,
  analogy:T`共同原因：下雨（$c$）让地面湿（$a$），也让行人打伞（$b$）。不知道下没下雨时，看到打伞就会猜地面湿；已经知道下雨了，打不打伞就不再提供新信息。共同结果：电池没电（$a$）和油箱没油（$b$）本来无关，但知道车发动不了（$c$）之后，查到电池是好的，就更怀疑没油。`,
  myth:T`以为观察的变量越多，变量之间就越独立。头对头正相反：$c$ 未观察时 $a$、$b$ 的“差”为 $0$，观察 $c$ 后变成 $0.428$。`,
  tour:[
   {say:T`先看左列（尾对尾，共同原因）上行：$c$ 未观察，“差” $=0.375$，知道 $b$ 能帮你判断 $a$。`,setup:{},look:['上行']},
   {say:T`同一列下行：$c$ 已观察（灰色），“差”变成 $0$。$a$、$b$ 的联系全靠 $c$ 传递，知道了 $c$，联系就断了。`,setup:{},look:['尾对尾、头对尾']},
   {say:T`中间一列（头对尾，链条）也一样：未观察时 $0.409$，观察 $c$ 后为 $0$。`,setup:{},look:['尾对尾、头对尾']},
   {say:T`右列（头对头，共同结果）反过来：未观察时 $0$，$a$、$b$ 独立；观察 $c$ 后变成 $0.428$，两个原因变得相关。这就是第 2 步的“解释消除”。`,setup:{},look:['头对头']}],
  calc:()=>{const T0=PGM_TAB,pb1=(1-T0.pc)*T0.bc[0]+T0.pc*T0.bc[1],j11=(1-T0.pc)*T0.ac[0]*T0.bc[0]+T0.pc*T0.ac[1]*T0.bc[1],j10=(1-T0.pc)*T0.ac[0]*(1-T0.bc[0])+T0.pc*T0.ac[1]*(1-T0.bc[1]);
   return{title:T`尾对尾 $a\leftarrow c\rightarrow b$，本页的概率表：$p(c{=}1)=${T0.pc}$，$p(a{=}1\mid c)=${T0.ac[0]},\ ${T0.ac[1]}$，$p(b{=}1\mid c)=${T0.bc[0]},\ ${T0.bc[1]}$（$c=0,1$）`,head:['要算的量','怎么算','结果'],
    rows:[[T`$p(b{=}1)$`,T`$${1-T0.pc}\times${T0.bc[0]}+${T0.pc}\times${T0.bc[1]}$`,T`$${fmt(pb1,3)}$`],
     [T`$p(a{=}1,b{=}1)$`,T`$${1-T0.pc}\times${T0.ac[0]}\times${T0.bc[0]}+${T0.pc}\times${T0.ac[1]}\times${T0.bc[1]}$`,T`$${fmt(j11,3)}$`],
     [T`$p(a{=}1\mid b{=}1)$`,T`$${fmt(j11,3)}\div${fmt(pb1,3)}$`,T`$${fmt(j11/pb1,3)}$`],
     [T`$p(a{=}1\mid b{=}0)$`,T`$${fmt(j10,3)}\div${fmt(1-pb1,3)}$`,T`$${fmt(j10/(1-pb1),3)}$`],
     ['差（未观察 c）',T`$${fmt(j11/pb1,3)}-${fmt(j10/(1-pb1),3)}$`,T`$${fmt(j11/pb1-j10/(1-pb1),3)}$`],
     ['差（已知 c=1）',T`$p(a{=}1\mid b,c{=}1)=p(a{=}1\mid c{=}1)$，与 $b$ 无关`,T`$0$`]],
    note:T`已知 $c$ 后，$a$ 只看 $c$ 的脸色，$b$ 再说什么都没用，所以差为零。`}}},
 null,
 {level:'难',gist:T`求一个结点的边缘分布，不用把 $3^8=6561$ 种组合都加一遍：从左往右、从右往左各传一遍“消息”，每一步只处理相邻两个结点，两边的消息一乘就是答案。`,
  analogy:T`像排队报数：每个人只把“到我为止的汇总”告诉下一个人，不必每个人都从队头重新数一遍。`,
  myth:T`以为消息传递只是一种近似。在链上（以及树上）它是精确的：和逐个枚举 $6561$ 种组合的结果相差不到 $10^{-14}$。`,
  tour:[
   {say:T`$J=0$：相邻结点之间没有耦合，两端的观察传不过来，中间结点全是 $(0.33,0.33,0.33)$。`,setup:{J:0},look:['耦合强度'],expect:['0.33']},
   {say:T`$J=1$：影响开始传进来，$p(x_4)=(0.36,0.31,0.33)$，但很弱。`,setup:{J:1},look:['p(x'],expect:['0.36','0.31']},
   {say:T`$J=2$：$p(x_4)=(0.46,0.19,0.35)$。靠左的结点偏向状态 $1$，靠右的偏向状态 $3$。`,setup:{J:2},look:['p(x'],expect:['0.46','0.19','0.35']},
   {say:T`$J=5$：相邻结点几乎必须同状态。从左端的状态 $1$ 变到右端的状态 $3$，最省事的是中途直接跳一次，所以 $x_4$ 几乎不取状态 $2$：$p(x_4)=(0.57,0.01,0.42)$。`,setup:{J:5},look:['p(x'],expect:['0.57','0.01','0.42']}],
  calc:p=>{const c=pgmChain(p.J),e=fmt(Math.exp(-p.J),3);return{title:T`当前 $J=${fmt(p.J,1)}$：从左往右的消息 $\mu_\alpha(x_n)=\sum_{j}\psi(j,x_n)\,\mu_\alpha(x_{n-1})$（相同状态 $\psi=1$，不同 $\psi=e^{-J}=${e}$）`,head:['结点',T`状态 1`,T`状态 2`,T`状态 3`],
   rows:c.al.map((a,n)=>[T`$x_{${n+1}}$`+(n===0?'（已观察为 1）':n===c.al.length-1?'（已观察为 3）':''),...a.map(v=>T`$${fmt(v,3)}$`)]),
   note:T`每一行只用上一行的 $3$ 个数，做 $3\times3$ 次乘法。第 $2$ 行是 $(1,\ e^{-J},\ e^{-J})$：从状态 $1$ 出发，保持不变得 $1$，换状态得 $e^{-J}$。再从右往左算一遍，两边相乘、归一化，就得到柱状图里的边缘分布。`}}}];
aids.sumprod=[
 {level:'难',gist:T`每个结点的结论 = 自己的读数 × 左边传来的消息 × 右边传来的消息。消息是“那一侧所有结点的意见汇总”，每传一步只用到相邻两个结点，所以不用把 $6561$ 种组合都列出来。`,
  analogy:T`像一排人传话：左边的人把“我们左边这些人的意见汇总”递给你，右边的人把“右边的汇总”递给你。你把自己的看法和两边的汇总一乘，就得到结论，不用挨个去问每一个人。`,
  myth:T`以为结点的结论只看它自己的读数。$x_1$ 的读数 $1.37$ 更像状态 $1$，单看自己是 $0.581$；$J=1.5$ 时邻居都偏向状态 $2$，$x_1$ 被拉过去，状态 $2$ 的概率变成 $0.679$。`,
  tour:[
   {say:T`$J=0$，看 $x_1$：结点之间没有联系，$x_1$ 只听自己的读数，$p=(0.581,0.402,0.017)$。`,setup:{J:0,node:1},look:['边缘概率'],expect:['0.581','0.402','0.017']},
   {say:T`$J=1.5$：邻居的意见通过消息传过来，$x_1$ 被拉向状态 $2$：$p=(0.311,0.679,0.010)$。`,setup:{J:1.5,node:1},look:['向右的消息','向左的消息'],expect:['0.311','0.679']},
   {say:T`看 $x_4$：$p=(0.031,0.744,0.226)$。用消息算出的 $Z=440.35$，和直接对 $6561$ 项求和完全一样，乘法却只要 $63$ 次。`,setup:{J:1.5,node:4},look:['配分函数','计算量'],expect:['0.744','440.35','63']},
   {say:T`$J=3$：耦合更强，邻居的意见分量更重，$x_4$ 取状态 $2$ 的概率升到 $0.851$。`,setup:{J:3,node:4},look:['边缘概率'],expect:['0.851']}],
  calc:p=>{const y=spData(state.seed),n=Math.round(p.node)-1,C=spChain(y,p.J,null),nz=v=>{const s=v.reduce((a,b)=>a+b,0);return v.map(u=>u/s)},ph=nz(C.P[n]),al=nz(C.a[n]),be=nz(C.b[n]),pr=nz(ph.map((v,k)=>v*al[k]*be[k]));
   return{title:T`当前 $J=${fmt(p.J,1)}$，结点 $x_{${n+1}}$（读数 $${fmt(y[n],2)}$）：三样东西相乘`,head:['状态',T`自己的读数 $\phi$`,T`左边消息 $\mu_\alpha$`,T`右边消息 $\mu_\beta$`,T`相乘再归一化`],
    rows:[0,1,2].map(k=>[T`$${k+1}$`,T`$${fmt(ph[k],3)}$`,T`$${fmt(al[k],3)}$`,T`$${fmt(be[k],3)}$`,T`$${fmt(pr[k],3)}$`]),
    note:T`每一列只看比例，已缩放成和为 $1$。最后一列就是读数里的边缘概率。$x_1$ 没有左邻居，$\mu_\alpha=1$；$x_8$ 没有右邻居，$\mu_\beta=1$。`}}},
 {level:'难',gist:T`观测到一个结点，就把它“钉”在观测值上：求和时只留下这一项。它的影响顺着链传开，越近的邻居变化越大，越远越小。`,
  analogy:T`一排人互相看齐站队（耦合）。把其中一个人按在原地，旁边的人会跟着调整，再远一点的人只动一点，最远的人几乎感觉不到。`,
  myth:T`以为固定一个结点只影响它自己。$J=1.5$ 时把 $x_4$ 固定为 $3$，邻居 $x_5$ 取状态 $3$ 的概率从 $0.60$ 升到 $0.95$；只有 $J=0$ 时才互不影响。`,
  tour:[
   {say:T`把 $x_4$ 固定为 $3$：邻居 $x_5$ 从 $(0.00,0.39,0.60)$ 变成 $(0.00,0.05,0.95)$，几乎肯定也是 $3$。`,setup:{J:1.5,node:4,cv:3},look:['固定前','固定后'],expect:['0.39','0.95']},
   {say:T`改成固定为 $1$：$x_5$ 变成 $(0.03,0.18,0.79)$。固定前 $x_4$ 多半是 $2$，会把 $x_5$ 往 $2$ 拉；现在不拉了，$x_5$ 更听自己的读数 $2.59$（更像 $3$）。`,setup:{J:1.5,node:4,cv:1},look:['固定后'],expect:['0.18','0.79']},
   {say:T`固定为 $2$：$x_5$ 被往 $2$ 拉，变成 $(0.00,0.51,0.49)$。`,setup:{J:1.5,node:4,cv:2},look:['固定后'],expect:['0.51','0.49']},
   {say:T`$J=0$ 再固定为 $3$：固定前后都是 $(0.02,0.43,0.55)$。没有耦合，钉住一个结点不会影响别人。`,setup:{J:0,node:4,cv:3},look:['固定前','固定后'],expect:['0.43','0.55']},
   {say:T`$J=3$：耦合很强，$x_5$ 从 $(0.00,0.62,0.38)$ 变成 $(0.00,0.01,0.99)$，几乎完全跟着 $x_4$ 走。`,setup:{J:3,node:4,cv:3},look:['固定后'],expect:['0.62','0.99']}],
  calc:p=>{const y=spData(state.seed),n=Math.round(p.node)-1,cv=Math.round(p.cv),A=spChain(y,p.J,null),B=cv?spChain(y,p.J,[n,cv]):null,f=v=>T`$${v.map(u=>fmt(u,2)).join(',\ ')}$`;
   return{title:cv?T`当前 $J=${fmt(p.J,1)}$，把 $x_{${n+1}}$ 固定为 $${cv}$：每个结点的变化`:T`现在没有固定结点（把“固定为”调到 $1$–$3$ 再看）`,head:['结点','离固定点',T`固定前 $p(x=1,2,3)$`,T`固定后`],
    rows:A.marg.map((q,i)=>[T`$x_{${i+1}}$`,String(Math.abs(i-n)),f(q),B?f(B.marg[i]):'—']),
    note:T`大体上，离固定点越远，前后差得越少。传播得多远，取决于耦合强度 $J$。`}}},
 {level:'难',gist:T`树形的图都能画成因子图：圆圈是变量，方块是因子。消息沿每条边两个方向各传一次：因子传给变量是“乘上再求和”，变量传给因子是“把其他消息乘起来”。一个变量收到的所有消息相乘，就是它的边缘分布（未归一化）。`,
  analogy:T`像一棵树形的组织：每个人把“自己这一枝上所有人的意见汇总”交给邻居。谁想知道全局意见，只要把来自各个方向的汇总乘起来，不必去问每一个人。`,
  myth:T`以为想知道哪个变量，就要重新算一遍。消息从叶子传到中间、再传回叶子，两遍之后每条边两个方向的消息都存好了，每个变量的边缘概率都只要相乘一次。`,
  tour:[
   {say:T`看 $x_2$：它连着三个因子，收到三条消息 $(4,3)$、$(3,4)$、$(3,5)$。相乘得 $(36,60)$，$Z=96$，$p(x_2=1)=0.6250$，和直接对 $16$ 种组合求和一样。`,setup:{node:2},look:['传给','相乘'],expect:['(4,3)','(36,60)','0.6250']},
   {say:T`看 $x_1$：它是叶子，只连着 $f_a$，收到一条消息 $(47,49)$，$p(x_1=1)=0.5104$。`,setup:{node:1},look:['传给'],expect:['(47,49)','0.5104']},
   {say:T`看 $x_3$：$f_b$ 传来 $(57,39)$。这一条消息已经包含了另一侧 $x_1,x_2,x_4$ 的全部信息，$p(x_3=1)=0.4063$。`,setup:{node:3},look:['传给'],expect:['(57,39)','0.4063']},
   {say:T`看 $x_4$：收到 $(36,60)$，加起来还是 $Z=96$。同一个图里，从哪个变量算 $Z$ 都一样。`,setup:{node:4},look:['相乘'],expect:['96']}],
  calc:()=>{const fa=SP_FA,fb=SP_FB,fc=SP_FC,ma=[0,1].map(i=>fa[0][i]+fa[1][i]),mb=[0,1].map(i=>fb[i][0]+fb[i][1]),mc=[0,1].map(i=>fc[i][0]+fc[i][1]),pr=[0,1].map(i=>ma[i]*mb[i]*mc[i]);
   return{title:T`传给 $x_2$ 的三条消息：叶子 $x_1,x_3,x_4$ 发出 $1$，因子把自己的表对另一个变量求和`,head:['消息',T`$x_2=0$`,T`$x_2=1$`],
    rows:[[T`$f_a\to x_2=\sum_{x_1}f_a(x_1,x_2)$`,T`$${fa[0][0]}+${fa[1][0]}=${ma[0]}$`,T`$${fa[0][1]}+${fa[1][1]}=${ma[1]}$`],
     [T`$f_b\to x_2=\sum_{x_3}f_b(x_2,x_3)$`,T`$${fb[0][0]}+${fb[0][1]}=${mb[0]}$`,T`$${fb[1][0]}+${fb[1][1]}=${mb[1]}$`],
     [T`$f_c\to x_2=\sum_{x_4}f_c(x_2,x_4)$`,T`$${fc[0][0]}+${fc[0][1]}=${mc[0]}$`,T`$${fc[1][0]}+${fc[1][1]}=${mc[1]}$`],
     ['三条相乘',T`$${ma[0]}\times${mb[0]}\times${mc[0]}=${pr[0]}$`,T`$${ma[1]}\times${mb[1]}\times${mc[1]}=${pr[1]}$`],
     [T`归一化（$Z=${pr[0]+pr[1]}$）`,T`$${fmt(pr[0]/(pr[0]+pr[1]),4)}$`,T`$${fmt(pr[1]/(pr[0]+pr[1]),4)}$`]],
    note:T`因子表是本页设定的数。每条消息都只用到一个因子表，做一次求和，不需要同时考虑全部 $16$ 种组合。`}}},
 null,
 {level:'难',gist:T`要找“一起最可能”的整套状态，不能各个结点各挑各的最大。做法：从左往右传“到这里为止的最好得分”（求和换成取最大），同时记下“这个最好是从前一个结点的哪个状态来的”；走到末尾，再顺着记录倒着找回去。`,
  analogy:T`像导航找路线：每到一个路口，都记下“从起点到这里最好的走法是从哪个路口过来的”。到了终点，顺着记录倒着走，就得到整条路线。每个路口单独选最好的方向，往往拼不成一条好路线。`,
  myth:T`以为把各结点边缘概率最大的状态拼起来，就是最可能的配置。$J=3$ 时拼出的 $22222311$ 概率 $0.108$；真正最可能的 $22222221$ 概率 $0.213$，是它的 $1.98$ 倍。`,
  tour:[
   {say:T`$J=0$：结点互不相关，一起最大就等于各自最大，两种做法都得到 $12223321$。`,setup:{J:0},look:['最可能的配置'],expect:['12223321']},
   {say:T`$J=1.5$：两者仍然相同，都是 $22223311$，概率之比 $1.00$。`,setup:{J:1.5},look:['最可能的配置','概率之比'],expect:['22223311','1.00']},
   {say:T`$J=2.5$：开始不一样了。最可能的是 $22223311$，各自最大拼出 $22222311$，前者概率是后者的 $1.29$ 倍。`,setup:{J:2.5},look:['概率之比'],expect:['1.29']},
   {say:T`$J=3$：红线（回溯）给出 $22222221$，紫色虚线圈（各自最大）拼出 $22222311$，$\ln\tilde p$ 分别是 $11.911$ 和 $11.227$，概率差 $1.98$ 倍。耦合越强，相邻状态怎么搭配越重要。`,setup:{J:3},look:['红线','紫色虚线圈'],expect:['22222221','11.911','1.98']}]}];
aids.gmm=[null,null,null,
 {level:'难',gist:T`EM 每一轮都保证对数似然不下降：E 步造一个正好贴住对数似然的下界，M 步把这个下界推高，对数似然被托着一起上升。但它只保证上升，不保证到达最高峰。`,
  analogy:T`像一个只许往上走的登山者：每一步都不会下降，但可能在一片平台上走很久，也可能停在一个小山头，看不到旁边更高的峰。`,
  myth:T`以为“只升不降”就能找到最好的解。对称初值让两个分量一模一样，之后一直一样，对数似然停在 $-444.45$，比其他初值的 $-416.6$ 低约 $28$。`,
  pre:['kl'],
  tour:[
   {say:T`第 $0$ 次（初值 $4$）：对数似然 $-616.73$，低于纵轴范围。`,setup:{iter:0},look:['初值 4'],expect:['-616.73']},
   {say:T`第 $1$ 次：一步就升到 $-442.71$，涨了约 $174$。`,setup:{iter:1},look:['当前迭代次数'],expect:['-442.71']},
   {say:T`第 $5$ 次：$-438.70$。前几次只在一片平台上慢慢爬，但每一次都没有下降。`,setup:{iter:5},look:['初值 4'],expect:['-438.70']},
   {say:T`第 $10$ 次：离开平台，升到 $-420.06$。`,setup:{iter:10},look:['初值 4'],expect:['-420.06']},
   {say:T`第 $50$ 次：四个初值都到了 $-416.61$ 到 $-416.60$。对称初值始终是 $-444.45$：它也“只升不降”，却卡在一个更低的地方。`,setup:{iter:50},look:['对称初值','四个初值'],expect:['-416.60','-444.45']}]}];
aids.hmc=[null,
 {level:'难',gist:T`把样本想成在山谷里滑行的小球：势能是 $-\ln p$，再随机给它一个初速度（动量 $r$）。小球沿“总能量不变”的轨道滑出很远，停下的位置就是新样本。每次重新抽速度，才能换到别的轨道。`,
  analogy:T`像滑板场：滑板手被随机推一把（抽 $r$），沿着 U 形坡滑来滑去，高度和速度此消彼长，总能量不变。推得越猛，冲得越高，才有机会翻过中间的坡，滑进另一个池子。`,
  myth:T`以为 HMC 是沿梯度往峰顶走，像优化一样。它是能量守恒的滑行：下坡加速、上坡减速，会冲过峰顶跑到另一边。梯度只决定小球的加速度。`,
  tour:[
   {say:T`默认 $\epsilon=0.2$、$L=20$：第 $1$ 次迭代 $H$ 从 $0.631$ 走到 $0.647$，几乎不变；接受率 $0.990$。右峰样本比例 $0.314$（真实 $0.365$）。`,setup:{},look:['等高线','接受率'],expect:['0.647','0.990','0.314']},
   {say:T`$L=1$：每次只滑一小步，跟随机游走差不多，几乎翻不过中间的山，右峰比例只有 $0.054$。`,setup:{L:1},look:['右峰样本比例'],expect:['0.054']},
   {say:T`$L=60$：每次滑得很远，跨峰频繁多了，右峰比例 $0.418$（$5000$ 个样本仍有随机波动）。`,setup:{L:60},look:['右峰样本比例'],expect:['0.418']},
   {say:T`回到 $L=20$，把步长加到 $\epsilon=0.5$：同样的步数滑得更远，右峰比例 $0.386$；步子大了，$H$ 守恒得没那么好，接受率降到 $0.934$。`,setup:{eps:.5},look:['接受率','右峰样本比例'],expect:['0.934','0.386']}]},
 {level:'难',gist:T`轨迹只能一步一步数值计算。欧拉法每走一步都悄悄“多加一点能量”，轨迹越转越往外；蛙跳法把动量的更新拆成前后两个半步，能量几乎不漂移，所以 HMC 用它。`,
  analogy:T`像沿圆形跑道跑步，每一步都朝“当前的切线方向”迈出：欧拉法每一步都迈到圆外一点点，跑一圈就偏到外圈；蛙跳法先半步调方向、迈一步、再半步调方向，前后两次的偏差大体抵消。`,
  myth:T`以为蛙跳法步长随便取都稳定。对这个 $H$，蛙跳法只在 $\epsilon<2$ 时稳定：$\epsilon=1.9$ 时 $H$ 还是 $0.585$，$\epsilon=2.1$ 时三种方法都飞出去了（$H>10^4$）。`,
  tour:[
   {say:T`$\epsilon=0.2$ 走 $20$ 步：欧拉法 $H=1.096$，改进的欧拉法 $0.555$，蛙跳法 $0.503$（真实 $0.5$）。`,setup:{eps:.2},look:['欧拉法','蛙跳法'],expect:['1.096','0.555','0.503']},
   {say:T`$\epsilon=0.3$：欧拉法已经转到 $H=2.802$，蛙跳法 $0.501$，仍然贴在圆上。`,setup:{eps:.3},look:['欧拉法','蛙跳法'],expect:['2.802','0.501']},
   {say:T`$\epsilon=1.2$ 走 $5$ 步：欧拉法飞到 $43.243$，蛙跳法 $0.506$。步子很大，但能量几乎没变。`,setup:{eps:1.2,L:5},look:['蛙跳法'],expect:['43.243','0.506']},
   {say:T`$\epsilon=1.9$：欧拉法超过 $10^4$，蛙跳法终点 $H=0.585$。轨迹已经大幅乱跳，中途的 $H$ 也忽高忽低，但还没有发散。`,setup:{eps:1.9},look:['蛙跳法'],expect:['0.585']},
   {say:T`$\epsilon=2.1$：超过 $2$ 以后，三种方法都超过 $10^4$。所以步长不能太大；HMC 还会用“接受或拒绝”来纠正剩下的小误差。`,setup:{eps:2.1},look:['20 步后'],expect:['0.5\\ /\\ 2.10']}]},
 null,
 {level:'难',gist:T`要算两个分布配分函数之比，可以从一个分布抽样，再对另一个分布求权重的平均。两个分布离得远时，权重忽大忽小，估计很不稳。在中间插一串过渡分布，相邻两个都很接近，每段分别估计，再把比值连乘。`,
  analogy:T`像过河：河太宽，一步跳过去很容易摔（直接估计误差大）；在中间放一排踏脚石，每一步都很短，就能稳稳走到对岸。`,
  myth:T`以为样本总数一样，分段只是把样本拆散，不会更好。总数都是 $1000$ 个：$\mu=3$ 时直接估计 $-1.016\pm0.535$，分 $10$ 段是 $-0.853\pm0.164$，标准差小了约三分之二。`,
  tour:[
   {say:T`$\mu=0$：两个分布中心重合、差别不大，直接估计就很准：$-0.921\pm0.027$（真实 $-0.916$）。`,setup:{mu:0,nc:1},look:['直接估计','真实'],expect:['-0.921','0.027']},
   {say:T`$\mu=3$：两个分布离远了，直接估计 $-1.016\pm0.535$，重复 $40$ 次结果很分散。`,setup:{mu:3,nc:1},look:['直接估计'],expect:['-1.016','0.535']},
   {say:T`插入 $10$ 个中间分布：链式估计 $-0.853\pm0.164$，橙色点明显向红虚线收拢。`,setup:{mu:3,nc:10},look:['链式','中间分布'],expect:['-0.853','0.164']},
   {say:T`$\mu=4$，不分段：直接估计 $-3.160\pm2.108$，已经差得很远。`,setup:{mu:4,nc:1},look:['直接估计'],expect:['-3.160','2.108']},
   {say:T`$\mu=4$，分 $20$ 段：$-0.962\pm0.232$，回到真实值附近。两个分布差得越远，越需要踏脚石。`,setup:{mu:4,nc:20},look:['链式'],expect:['-0.962','0.232']}]}];
aids.ppca=[null,null,
 {level:'难',gist:T`数据在主方向上的方差 $\lambda_1$ 分成两份：噪声 $\sigma^2$ 和结构 $\|\mathbf W\|^2$。PPCA 把一个点换算回低维坐标时，知道其中一部分偏差是噪声，所以坐标比 PCA 的正交投影更靠近中心一点，这叫收缩。`,
  analogy:T`像听一段有杂音的录音猜原话：杂音越大，你越不敢完全相信听到的细节，猜测就越往“最常见的说法”靠。$\sigma^2$ 就是杂音，收缩就是这种谨慎。`,
  myth:T`以为 PPCA 和 PCA 给出的低维坐标一样。只有 $\sigma\to0$ 时才一样；$\sigma=1$ 时收缩系数是 $0.715$，每个点的坐标比 PCA 小约 $28.5\%$。`,
  pre:['eig'],
  tour:[
   {say:T`$\sigma=0.4$：$\lambda_1=2.152$，$\lambda_2=0.141$。被丢掉的方向只剩噪声，所以 $\sigma^2_{\rm ML}=0.141$，$\|\mathbf W\|^2=2.152-0.141=2.011$，收缩系数 $0.935$。`,setup:{sig:.4},look:['收缩系数','橙点'],expect:['2.152','0.141','2.011','0.935']},
   {say:T`$\sigma=0.1$：噪声几乎没有，收缩系数 $0.996$，橙点和空心圆几乎重合，PPCA 退化成 PCA。`,setup:{sig:.1},look:['收缩系数','空心圆'],expect:['0.009','0.996']},
   {say:T`$\sigma=0.7$：$\sigma^2_{\rm ML}=0.432$，收缩系数降到 $0.829$，橙线变长。`,setup:{sig:.7},look:['收缩系数','橙点'],expect:['0.432','0.829']},
   {say:T`$\sigma=1$：$\lambda_1=3.096$ 里有 $0.882$ 是噪声，收缩系数 $0.715$，每个点都被明显拉向中心。`,setup:{sig:1},look:['收缩系数'],expect:['3.096','0.882','0.715']}],
  calc:p=>{const M=ppML(ppData(state.seed,p.sig).map(d=>d.x)),w2=M.l1-M.s2;return{title:T`当前 $\sigma=${fmt(p.sig,2)}$ 生成的数据：从特征值算到收缩系数`,head:['要算的量','怎么算','结果'],
   rows:[[T`$\lambda_1,\ \lambda_2$`,'样本协方差的两个特征值',T`$${fmt(M.l1,3)},\ ${fmt(M.l2,3)}$`],
    [T`$\sigma^2_{\rm ML}$`,'丢掉的特征值的平均（这里只有 λ₂）',T`$${fmt(M.s2,3)}$`],
    [T`$\|\mathbf W_{\rm ML}\|^2$`,T`$\lambda_1-\sigma^2_{\rm ML}$`,T`$${fmt(w2,3)}$`],
    [T`$M$`,T`$\|\mathbf W\|^2+\sigma^2=\lambda_1$`,T`$${fmt(M.l1,3)}$`],
    ['收缩系数',T`$\|\mathbf W\|^2/M$`,T`$${fmt(w2/M.l1,3)}$`]],
   note:T`收缩系数就是“结构占总方差的比例”。噪声占得越多，越不敢把偏差都算到隐变量头上。`}}},
 {level:'难',gist:T`先把数据映射到一个很高维的空间，再在那里做 PCA。不需要真的算出这个映射，只要会算任意两点的核函数 $k$，解一个 $N\times N$ 的特征值问题就行。`,
  analogy:T`三堆豆子平铺在桌上，用直线分不开。从桌布下面往上顶出几个包（映射到高维），豆子就按高度分开了。核函数只需要告诉你“两颗豆子在新空间里有多近”，不必知道桌布具体怎么顶。`,
  myth:T`以为主成分的个数不能超过数据维度 $D=2$。核 PCA 的成分数最多可到 $N$：$c=0.1$ 时，大于 $\lambda_1$ 的 $1\%$ 的成分有 $16$ 个。`,
  pre:['kernel','eig'],
  tour:[
   {say:T`$c=0.1$：前两个特征值 $0.2320$、$0.2246$ 占了 $58.8\%$，有 $16$ 个成分大于 $\lambda_1$ 的 $1\%$。右图三个簇在前两个坐标上完全分开。`,setup:{c:.1},look:['特征值','三个簇'],expect:['0.2320','16','0.588']},
   {say:T`$c=0.02$：核很窄，每个点只和很近的点相似，特征值分散到很多成分上：前两个只占 $25.5\%$，有 $43$ 个成分。`,setup:{c:.02},look:['前两个成分的占比'],expect:['43','0.255']},
   {say:T`$c=0.3$：前两个占 $79.7\%$，只剩 $9$ 个成分。`,setup:{c:.3},look:['前两个成分的占比'],expect:['9','0.797']},
   {say:T`$c=0.5$：核很宽，越来越接近普通的线性 PCA：前两个占 $86.0\%$，只剩 $8$ 个成分。`,setup:{c:.5},look:['前两个成分的占比'],expect:['0.860']}]},
 {level:'难',gist:T`每个核主成分都是平面上的一个函数 $y_i(\mathbf x)$，等高线连着“投影相同”的点。前两个成分在三个簇上的取值各不相同，能把三簇分开；后面的成分只在某个簇内部起伏，把这个簇分成两半。`,
  analogy:T`像给三座城市画海拔图：第 $1$、$2$ 张图上三座城市的海拔各不相同，看海拔就知道在哪座城市；后面几张图只在某一座城市里有起伏，只能把这座城市分成东西两半。`,
  myth:T`以为每个核主成分都能用来区分三个簇。第 $3$ 个成分在三个簇上的平均投影是 $0.00$、$0.00$、$0.01$，几乎一样，它只在簇的内部把点分开。`,
  tour:[
   {say:T`第 $1$ 个成分：特征值 $0.2320$，占 $29.9\%$。三个簇的平均投影 $-0.49$、$-0.16$、$0.64$，右边的簇和另外两个分开了。`,setup:{kc:1,c:.1},look:['平均投影','橙色为正'],expect:['0.2320','-0.49','0.64']},
   {say:T`第 $2$ 个成分：平均投影 $0.46$、$-0.64$、$0.18$，上面的簇被单独分出来。前两个成分合起来就能区分三个簇。`,setup:{kc:2,c:.1},look:['平均投影'],expect:['0.46','-0.64']},
   {say:T`第 $3$ 个成分：特征值降到 $0.0474$，三个簇的平均投影都接近 $0$。等高线集中在某一个簇上，把它切成两半。`,setup:{kc:3,c:.1},look:['平均投影','等高线'],expect:['0.0474','0.00']},
   {say:T`第 $8$ 个成分：特征值 $0.0309$，占 $4.0\%$。越往后，成分越“局部”，描述的是更细的结构。`,setup:{kc:8,c:.1},look:['等高线'],expect:['0.0309','0.040']}]}];
aids.hmm=[null,
 {level:'难',gist:T`滤波只用到“现在为止”的观测，边走边更新；平滑把“将来”的观测也算进来，回头修正。前向的 $\alpha$ 带着过去的信息，后向的 $\beta$ 带着将来的信息，两者相乘就是平滑。`,
  analogy:T`像看侦探小说：读到第 $13$ 章时你猜凶手是 A（滤波）；读完全书再回头看第 $13$ 章，后面的线索让你改判是 B（平滑）。`,
  myth:T`以为平滑只是比滤波“更准一点”，结论大体一样。时刻 $13$ 滤波认为是状态 $1$（$0.893$），平滑却认为是状态 $2$（$0.762$），结论完全反过来。`,
  tour:[
   {say:T`时刻 $12$：读数 $-0.32$，真实状态 $1$。滤波 $0.964$、平滑 $0.899$，两者都认为是状态 $1$。`,setup:{a:.8,sd:.7,n:12},look:['滤波','平滑'],expect:['0.964','0.899']},
   {say:T`时刻 $13$：读数 $0.46$，真实状态 $2$。滤波只看到这里，前面一直是状态 $1$，所以给状态 $1$ 的概率 $0.893$。平滑看到下一步 $x_{14}=3.18$ 很高，而状态 $1$ 不能直接跳到 $3$，于是改判状态 $2$，概率 $0.762$。`,setup:{a:.8,sd:.7,n:13},look:['滤波','平滑'],expect:['0.893','0.762']},
   {say:T`时刻 $14$：读数 $3.18$，真实状态是 $2$。但这个读数太像状态 $3$，平滑给状态 $3$ 的概率 $0.649$。平滑也会错：它给的是概率，不是答案。`,setup:{a:.8,sd:.7,n:14},look:['平滑'],expect:['3.18','0.649']}],
  calc:p=>{const D=hmmData(state.seed,p.a,p.sd,HMM_T),P=hmmModel(p.a,p.sd),F=hmmFB(D.x,P),n=Math.round(p.n)-1,prev=n?F.ah[n-1]:null,pred=[0,1,2].map(k=>n?prev.reduce((s,a,j)=>s+a*P.A[j][k],0):P.pi[k]),e=F.E[n],raw=pred.map((v,k)=>v*e[k]),s=raw.reduce((a,b)=>a+b,0);
   return{title:T`时刻 $${n+1}$（读数 $${fmt(D.x[n],2)}$）的滤波：先按转移预测，再乘读数的可能性`,head:['状态',n?T`上一步滤波`:T`初始 $\pi$`,T`转移后（预测）`,T`读数的可能性 $p(x_n\mid z_n)$`,T`相乘再归一化`],
    rows:[0,1,2].map(k=>[T`$${k+1}$`,T`$${fmt(n?prev[k]:P.pi[k],3)}$`,T`$${fmt(pred[k],3)}$`,T`$${fmt(e[k],3)}$`,T`$${fmt(raw[k]/s,3)}$`]),
    note:T`最后一列就是读数里的滤波 $\hat\alpha(z_n)$。平滑还要再乘上从后往前传回来的 $\hat\beta(z_n)$。`}}},
 null,
 {level:'难',gist:T`要整条最可能的状态序列，不能把每个时刻最可能的状态拼起来。维特比算法沿时间向前传“到这里为止最好路径的得分”，记下每一步从哪个状态来，最后从末尾倒着找回整条路径。`,
  analogy:T`像拼图：每块单独看都放在“最像”的位置，拼起来边缘却可能对不上。要整体最合理，就得同时考虑相邻两块能不能接上（转移概率）。`,
  myth:T`以为维特比路径在每个时刻都更准。$\sigma=1$ 时维特比路径有 $15$ 个时刻和真实状态不同，逐个取最大只有 $13$ 个；但作为一整条路径，维特比的概率更高（$\ln p$ 为 $-105.794$ 对 $-109.642$）。两者回答的是不同的问题。`,
  tour:[
   {say:T`默认 $a=0.8$、$\sigma=0.7$：两条路径在 $2$ 个时刻不同（紫色虚线圈），各错 $5$ 个时刻。维特比路径 $\ln p(\mathbf X,\mathbf Z)=-89.126$，比拼出来的 $-91.311$ 高。`,setup:{a:.8,sd:.7},look:['紫色虚线圈','红线'],expect:['-89.126','-91.311']},
   {say:T`$\sigma=0.4$（数据重新生成）：噪声小，每个时刻都很清楚，两条路径完全相同，都只错 $2$ 个。`,setup:{a:.8,sd:.4},look:['两条路径不同的时刻数'],expect:['-59.195']},
   {say:T`$\sigma=1$：噪声大，两条路径有 $8$ 个时刻不同。维特比错 $15$ 个、逐个取最大错 $13$ 个，但维特比整条路径的概率更高：$-105.794$ 对 $-109.642$。`,setup:{a:.8,sd:1},look:['与真实状态不同的个数','ln'],expect:['15','13','-105.794','-109.642']},
   {say:T`$\sigma=0.7$、停留概率 $a=0.95$：状态很少切换，读数也就更容易判断，两条路径又完全相同。`,setup:{a:.95,sd:.7},look:['两条路径不同的时刻数'],expect:['-72.113']}]},
 {level:'难',gist:T`参数不知道时用 EM：先用当前参数算出每个时刻“处于各状态的概率”和“相邻两刻怎样转移的概率”（软计数），再按这些软计数重新估计转移概率和发射分布，反复进行。`,
  analogy:T`像没有记录的天气统计：你不确定每天是晴是雨，就先按目前的规则给每天打个“几成是晴”的分；再按这些分数数一数“晴转雨”大约发生几次，更新规则；规则变了，再重新打分。`,
  myth:T`以为 EM 学到的参数应该和真实参数一模一样。收敛后对数似然 $-265.14$，比真实参数的 $-273.52$ 还高：极大似然的参数更贴合这一份样本。状态 $1$ 到 $3$ 的转移也学成了 $0.032$，而不是真实的 $0$。`,
  pre:['kl'],
  tour:[
   {say:T`第 $0$ 次（粗略初值）：对数似然 $-371.91$，三个均值 $-0.20$、$1.71$、$3.61$，停留概率都是 $0.50$。`,setup:{a:.8,sd:.7,it:0},look:['对数似然','估计的均值'],expect:['-371.91','-0.20']},
   {say:T`第 $1$ 次：一下升到 $-306.06$，均值变成 $0.46$、$1.57$、$2.49$。`,setup:{a:.8,sd:.7,it:1},look:['估计的均值'],expect:['-306.06','0.46']},
   {say:T`第 $5$ 次：$-269.28$，均值 $0.09$、$1.68$、$2.75$，停留概率涨到 $0.87$、$0.74$、$0.74$。`,setup:{a:.8,sd:.7,it:5},look:['估计的停留概率'],expect:['-269.28','0.87']},
   {say:T`第 $40$ 次：$-265.14$，均值 $0.08$、$1.78$、$3.18$（真实 $0$、$1.5$、$3$），停留概率 $0.87$、$0.84$、$0.75$。右图实线已经靠近虚线，但不会完全重合。`,setup:{a:.8,sd:.7,it:40},look:['右图实线','估计的均值'],expect:['-265.14','3.18','0.84']}]}];
aids.ens=[null,null,null,
 {level:'难',gist:T`AdaBoost 每加一个弱分类器（桩），都在让“指数误差”变小：分对的点贡献小于 $1$，分错的点贡献大于 $1$，错得越离谱，罚得越重（按指数增长）。上一步的权重更新公式，就是从这个目标推出来的。`,
  analogy:T`像一个按“错得多离谱”罚分的老师，而且罚分成倍往上涨。于是他会把大量精力花在少数怎么也教不会的学生身上；如果这些学生的标准答案本身就印错了（标签被翻转），这些力气就白费了。`,
  myth:T`以为训练误差和指数误差一直下降，测试误差也会一直下降。翻转 $5\%$ 时，测试错误率在 $m=29$ 时最低（$15.8\%$），到 $m=150$ 反而升到 $19.6\%$，而训练只剩 $2.5\%$。`,
  tour:[
   {say:T`$m=1$：只有一个桩，训练 $31.7\%$、测试 $33.1\%$，平均指数误差 $0.930$。`,setup:{m:1},look:['训练错误率','平均指数误差'],expect:['31.7','33.1','0.930']},
   {say:T`$m=10$：训练 $13.3\%$、测试 $22.1\%$，指数误差 $0.614$。这一轮的因子 $2\sqrt{\epsilon_m(1-\epsilon_m)}=0.972$，小于 $1$，所以指数误差还在下降。`,setup:{m:10},look:['因子'],expect:['13.3','22.1','0.614','0.972']},
   {say:T`$m=29$：测试错误率最低，$15.8\%$。`,setup:{m:29},look:['测试错误率'],expect:['15.8']},
   {say:T`$m=150$：训练降到 $2.5\%$，指数误差 $0.179$，测试却回升到 $19.6\%$。翻转的点被罚得越来越重，后面的桩都被它们牵着走。`,setup:{m:150},look:['测试错误率','平均指数误差'],expect:['2.5','19.6','0.179']},
   {say:T`把翻转比例调到 $0$：$150$ 轮后训练 $0.0\%$、测试 $7.2\%$。没有错标签时，盯住难点正是 AdaBoost 的长处。`,setup:{m:150,flip:0},look:['测试错误率'],expect:['0.0','7.2']}],
  calc:()=>({title:T`一个点的指数误差 $e^{-z}$，其中 $z=t_nf_m(\mathbf x_n)$：$z>0$ 表示分对，越大越有把握`,head:[T`$z$`,'这个点的情况',T`指数误差 $e^{-z}$`],
   rows:[[-3,'错得很离谱'],[-2,'错得离谱'],[-1,'分错'],[0,'正好在分界上'],[1,'分对'],[2,'分对且有把握'],[3,'很有把握']].map(([z,s])=>[T`$${z}$`,s,T`$${fmt(Math.exp(-z),3)}$`]),
   note:T`分对时误差最多是 $1$，分错时会涨到 $7.4$、$20.1$。所以几个被翻转的错标签就能占掉大部分误差，权重也随之集中到它们身上。`})}];
aids.lt=[null,null,
 {level:'难',gist:T`$l$ 个点有 $2^l$ 种标法。如果直线能把每一种都分开，就说这组点被“打散”。能被打散的最多点数叫 VC 维，衡量一类模型有多灵活。平面上的直线，VC 维是 $3$。`,
  analogy:T`像考一个人能不能“用一根绳子把任意分组隔开”：$3$ 个人站成三角形，怎么分两组都能隔开；$4$ 个人时总有一种分法（对角的两人同组）怎么拉绳子都隔不开。`,
  myth:T`以为 VC 维是 $3$，就是任意 $3$ 个点都能被打散。只要“存在”一组 $3$ 个点能被打散就够了：$3$ 个点排成一条线时只有 $6/8$ 种能分开，VC 维仍然是 $3$。`,
  tour:[
   {say:T`$2$ 个点：$4$ 种标法全能用直线分开，被打散。`,setup:{npts:2},look:['被打散'],expect:['4\\ /\\ 4']},
   {say:T`$3$ 个点（一般位置）：$8/8$，被打散。`,setup:{npts:3},look:['被打散','能分开它们的一条直线'],expect:['8\\ /\\ 8']},
   {say:T`$3$ 个点排成一条线：中间一点和两端不同类的那 $2$ 种分不开，只有 $6/8$（红框）。但 VC 维看的是“最好的摆法”，所以还是 $3$。`,setup:{npts:3,layout:1},look:['红框'],expect:['6\\ /\\ 8']},
   {say:T`$4$ 个点：$14/16$。对角两两同类的那 $2$ 种，怎么画直线都分不开。换一种摆法（三角形加中心）也是 $14/16$。`,setup:{npts:4},look:['红框'],expect:['14\\ /\\ 16']},
   {say:T`$5$ 个点：$32$ 种标法里只有 $22$ 种能分开。点越多，直线能做到的占比越小。`,setup:{npts:5},look:['红框'],expect:['22\\ /\\ 32']}]},
 {level:'难',gist:T`VC 维有限时，$l$ 个点能分出的标法数在 $l$ 超过 $h$ 之后，就不再按 $2^l$ 指数增长，只按多项式增长。正因为如此，“训练误差接近真实误差”才有了不依赖数据分布的保证。`,
  analogy:T`想象一个只会画直线的画家。点少时他能画出任意分组；点一多，他能画出的分组只占全部分组的极小一部分。如果这样他仍然把训练数据分得很好，那多半是真本事，而不是碰运气。`,
  myth:T`以为 VC 界算出的样本数可以直接拿来用。$h=3$、$\epsilon=\delta=0.1$ 时界要求 $29299$ 个样本。这些界很宽，主要用来说明“VC 维有限就能学会”，不是用来精确估计需要多少数据。`,
  tour:[
   {say:T`$h=3$（平面上的直线），$l=40$：最多只能分出 $1562$ 种，而全部标法有 $2^{40}\approx1.1\times10^{12}$ 种。`,setup:{h:3},look:['分法'],expect:['1562']},
   {say:T`同一组数字取对数：实际 $\ln m=7.4$，资料的界 $h(\ln\frac lh+1)=10.8$，而 $l\ln2=27.7$。蓝线在 $l=h$ 之后迅速弯下来。`,setup:{h:3},look:['资料的界','全部打散'],expect:['7.4\\ /\\ 10.8']},
   {say:T`$h=2$：$l=40$ 时只有 $80$ 种分法，界要求的样本数降到 $19897$。`,setup:{h:2},look:['样本数'],expect:['80','19897']},
   {say:T`$h=10$：$5.9\times10^8$ 种，仍远少于 $10^{12}$；样本数要求涨到 $100652$。模型越灵活，需要的数据越多，大致随 $h$ 线性增长。`,setup:{h:10},look:['样本数'],expect:['100652']}],
  calc:p=>{const h=Math.round(p.h),C=(n,k)=>{let r=1;for(let i=1;i<=k;i++)r=r*(n-k+i)/i;return r},cnt=l=>{let s=0;for(let i=0;i<h&&i<=l-1;i++)s+=C(l-1,i);return 2*s},big=v=>{if(v<1e6)return String(Math.round(v));const e=Math.floor(Math.log10(v));return(v/10**e).toFixed(1)+'\\times10^{'+e+'}'};
   return{title:T`当前 $h=${h}$（$\mathbb R^{${h-1}}$ 中的线性分类器）：$l$ 个点最多能分出几种`,head:[T`$l$`,T`全部标法 $2^l$`,T`实际最多 $2\sum_{i<h}\binom{l-1}{i}$`,'占比'],
    rows:[1,2,3,4,5,10,20,40].map(l=>{const a=2**l,b=Math.min(a,cnt(l));return[T`$${l}$`,T`$${big(a)}$`,T`$${big(b)}$`,b/a>=.001?T`$${fmt(b/a,3)}$`:(r=>{const e=Math.floor(Math.log10(r));return T`$${(r/10**e).toFixed(1)}\times10^{${e}}$`})(b/a)]}),
   note:T`$l\le h$ 时占比是 $1$（全部打散）；$l$ 一超过 $h$，占比就迅速掉向 $0$。$h=3$ 时 $l=3,4,5$ 对应 $8$、$14$、$22$，就是上一步数出来的数。`}}}];
aids.ddpm=[null,null,
 {level:'难',gist:T`去噪一步要猜 $x_{t-1}$ 在哪。有两条线索：从 $x_0$ 往后推（蓝线），从 $x_t$ 往回推（橙线）。两条线索都是高斯，相乘还是高斯，比两条都窄，并且更相信更窄（更可靠）的那条。`,
  analogy:T`两个目击者报告同一个人的位置：一个看得清（窄），一个看得模糊（宽）。综合判断会落在两人说法之间、更靠近看得清的那位，而且比任何一个人单独的说法都更有把握。`,
  myth:T`以为后验均值就是 $x_t$ 和 $x_0$ 的简单平均。权重随 $t$ 变化：$t=2$ 时 $x_t$ 占 $0.455$、$x_0$ 占 $0.545$；$t=5$ 时 $0.743$ 对 $0.257$；$t=200$ 时 $x_0$ 只剩 $0.010$。`,
  pre:['precision'],
  tour:[
   {say:T`$t=1$：从 $x_1$ 回到 $x_0$ 不需要猜，$x_0$ 已经给定：权重 $0/1$，$\tilde\beta_1=0$，后验均值正好是 $x_0=0.5000$。`,setup:{t:1},look:['权重'],expect:['0.000\\ /\\ 1.000','0.5000']},
   {say:T`$t=2$：两条线索差不多一样可靠，$x_t$ 占 $0.455$、$x_0$ 占 $0.545$，是真正的折中。`,setup:{t:2},look:['两者相乘','权重'],expect:['0.455\\ /\\ 0.545']},
   {say:T`$t=5$：$x_5=0.5263$，橙线比蓝线窄，于是 $x_t$ 的权重升到 $0.743$，后验均值 $0.5195$，紫线贴近橙线。`,setup:{t:5},look:['只看','两者相乘'],expect:['0.5263','0.5195','0.743']},
   {say:T`$t=20$：$x_0$ 的权重降到 $0.083$。离 $x_0$ 越远，只看 $x_0$ 就越模糊。`,setup:{t:20},look:['权重'],expect:['0.917\\ /\\ 0.083']},
   {say:T`$t=200$：$x_0$ 只剩 $0.010$，$\tilde\beta_t/\beta_t=0.992$：这时后验几乎完全由 $x_t$ 决定。`,setup:{t:200},look:['权重'],expect:['0.990\\ /\\ 0.010','0.992']}]},
 {level:'难',gist:T`训练时不让网络直接猜干净的图，而是猜“加进去的噪声” $\epsilon$。损失就是猜的噪声和真噪声的平方差。猜出噪声，就能反推出 $x_0$ 的估计，也就知道反向一步该往哪走。`,
  analogy:T`像修复一张被泼了墨的照片：与其凭空画出原图，不如先猜“墨迹长什么样”，再把墨迹从照片上减掉。`,
  myth:T`以为损失越小，还原得越好。$t=1000$ 时理想网络的损失是 $0.000$（$x_t$ 几乎就是噪声本身，很好猜），但反推的 $\hat x_0$ 平均偏差 $0.596$，比 $t=1$ 时的 $0.012$ 大得多。`,
  tour:[
   {say:T`$t=1$：噪声只有 $0.01$，比数据本身的抖动还小，连理想网络也猜不出噪声，损失 $1.886$，和总猜 $0$ 的 $1.942$ 差不多。但 $\hat x_0$ 只差 $0.012$。`,setup:{t:1},look:['理想网络的损失','总猜'],expect:['1.886','1.942','0.012']},
   {say:T`$t=20$：损失降到 $1.200$，$\hat x_0$ 平均差 $0.074$。`,setup:{t:20},look:['理想网络的损失'],expect:['1.200','0.074']},
   {say:T`$t=200$：损失 $0.582$，$\hat x_0$ 平均差 $0.503$，连线变长了。`,setup:{t:200},look:['连线'],expect:['0.582','0.503']},
   {say:T`$t=600$：损失只有 $0.011$，噪声几乎一猜就中；但 $\hat x_0$ 全都缩到螺旋中间，平均差 $0.596$：原图只能猜个“平均的样子”。`,setup:{t:600},look:['由预测噪声反推'],expect:['0.011','0.596']},
   {say:T`$t=1000$：损失 $0.000$，$\hat x_0$ 仍差 $0.596$。所以生成时要一步一步走，不能从纯噪声一步跳回原图。`,setup:{t:1000},look:['理想网络的损失'],expect:['0.000','0.596']}]}];
aids.vi=[
 {level:'难',gist:T`真后验算不出来，就在简单的分布里挑一个 $q$ 去贴近它。$\mathcal L(q)$ 能算，把 $\mathcal L$ 推高，就等于把 $q$ 推近后验。`,
  analogy:T`$\ln p(x)$ 像一根长度固定的绳子，被一个分界点分成 $\mathcal L$ 和 KL 两段。$\mathcal L$ 这段变长，KL 这段就变短；KL 不会是负数，所以 $\mathcal L$ 永远不会超过整根绳子。`,
  myth:T`以为最大化 $\mathcal L$ 会改变 $\ln p(x)$。其实 $\ln p(x)$ 由数据和模型定死，与 $q$ 无关；调 $q$ 只是在挪分界点。`,
  pre:['kl'],
  tour:[
   {say:T`先把 $q$ 放在离后验很远的左边（$m=-2$，$s=0.5$）。看上方数轴：橙色线段（KL）很长，$\mathcal L=-4.700$，离深蓝色的点 $\ln p(x)=-1.975$ 很远。`,setup:{m:-2,s:.5},look:['橙色线段','下界']},
   {say:T`把 $q$ 挪到中间并放宽（$m=0$，$s=1$）：KL 缩短到 $0.665$，$\mathcal L$ 升到 $-2.640$。深蓝色的点没动，还是 $-1.975$。`,setup:{m:0,s:1},look:['橙色线段','证据']},
   {say:T`再把 $q$ 对准右峰（$m=1.24$，$s=0.47$）：KL $=0.537$，$\mathcal L=-2.512$。三次的 $\mathcal L+\mathrm{KL}$ 都等于 $-1.975$。`,setup:{m:1.24,s:.47},look:['下界','差距']},
   {say:T`这已经是从右边出发能找到的最好的高斯了，KL 仍然降不到 $0$：一个高斯画不出两个峰。这就是“近似”二字的代价。`,setup:{m:1.24,s:.47},look:['差距']}]},
 {level:'难',gist:T`把多维的 $q$ 拆成几个互相独立的小分布相乘，每个小分布分别求最好的。代价是丢掉了变量之间的相关性，结果偏窄。`,
  analogy:T`问“已知身高时体重还能差多少”，答案比“不知道身高时体重能差多少”小得多。平均场给出的宽度正是前一种：条件标准差 $\sqrt{1-\rho^2}$，而不是边缘标准差 $1$。`,
  myth:T`以为平均场的均值也会算偏。在这个高斯例子里均值是对的，偏的只是宽度。`,
  pre:['cov','kl'],
  tour:[
   {say:T`先看 $\rho=0$：两个变量互不相关，绿色真实分布本来就是正圆，红色 $q$ 和它完全重合，标准差都是 $1$。`,setup:{rho:0},look:['真实分布','相关系数']},
   {say:T`$\rho=0.5$：绿色椭圆斜过来了，红色圆只能是正的，标准差缩到 $\sqrt{1-0.25}=0.866$。`,setup:{rho:.5},look:['标准差']},
   {say:T`$\rho=0.8$：红色圆的半径只有 $0.6$，而椭圆长轴方向的标准差是 $1.34$。沿长轴的不确定度被低估了一大截。`,setup:{rho:.8},look:['标准差','最窄方向']},
   {say:T`$\rho=0.95$：红色半径只剩 $0.31$。蓝色虚线圆（最小化另一个方向的 KL）的半径始终是 $1$，它又太宽，盖到了绿色椭圆外面。`,setup:{rho:.95},look:['标准差']}]},
 {level:'难',gist:T`KL 不对称。$\mathrm{KL}(q\Vert p)$ 惩罚“$q$ 有、$p$ 没有”，所以 $q$ 只敢待在一个峰里；$\mathrm{KL}(p\Vert q)$ 惩罚“$p$ 有、$q$ 没有”，所以 $q$ 要把两个峰都盖住。`,
  analogy:T`$\mathrm{KL}(q\Vert p)$ 像一个谨慎的人：宁可只押一个地方，也不在不可能的地方下注。$\mathrm{KL}(p\Vert q)$ 像一个怕漏掉的人：每个可能的地方都要覆盖，哪怕中间空出一大块。`,
  myth:T`以为 KL 是距离，两个方向结果一样。图中红线和蓝线差得很远。`,
  pre:['kl'],
  tour:[
   {say:T`从左边出发（$m=-1.5$）最小化 $\mathrm{KL}(q\Vert p)$：红线停在左峰，$m=-1.11$，$s=0.48$。`,setup:{m:-1.5,s:.6},look:['起点','结果']},
   {say:T`起点换到右边（$m=1.5$）：红线停在右峰，$m=1.24$，$s=0.47$。两个都是局部最好，停在哪个取决于起点。`,setup:{m:1.5,s:.6},look:['起点','结果']},
   {say:T`起点放在正中间（$m=0$，$s=1$）：红线停在一个横跨两峰的宽解，$m=0.20$，$s=1.12$。`,setup:{m:0,s:1},look:['结果']},
   {say:T`蓝色虚线（最小化 $\mathrm{KL}(p\Vert q)$）不管起点在哪都一样：$m=0.25$，$s=1.27$，正好是后验的均值和标准差，中心落在两峰之间的低谷。`,setup:{m:-1.5,s:.6},look:['结果']}]},
 null,
 {level:'难',gist:T`均值 $\mu$ 和精度 $\tau$ 都不知道时，$q(\mu)$ 要用到 $\tau$ 的估计，$q(\tau)$ 又要用到 $\mu$ 的估计，于是两边轮流更新，几步就稳定下来。`,
  analogy:T`像两个人互相对表：A 按 B 的表调，B 再按 A 的表调，来回几次就一致了。一开始 B 的表错得很离谱（$\mathbb E[\tau]=12$），也只多花一两轮。`,
  myth:T`以为收敛后 $q$ 和精确后验一样。$\mathbb E[\tau]$ 一致，但 $\mu$ 的标准差低估约 $10\%$，因为 $q$ 画不出上窄下宽的形状。`,
  pre:['precision'],
  tour:[
   {say:T`第 $0$ 步是故意给的很差的初始猜测：$\mathbb E[\tau]=12$，相当于以为读数非常准。红色等高线的中心在 $\tau=12$ 附近，远高于绿色的真实后验。`,setup:{k:0},look:['分解近似']},
   {say:T`第 $1$ 步更新 $q(\mu)$：均值跳到 $1.284$，但用的还是错误的 $\mathbb E[\tau]=12$，所以标准差只有 $0.091$，太窄。`,setup:{k:1},look:['的标准差']},
   {say:T`第 $2$ 步更新 $q(\tau)$：按现在的 $q(\mu)$ 重新算，$\mathbb E[\tau]$ 修正为 $3.97$。`,setup:{k:2},look:['真实']},
   {say:T`第 $8$ 步已经收敛：$\mathbb E[\tau]=3.72$，和真实一样；$\mu$ 的标准差 $0.163$，真实是 $0.182$。红色是“正放”的椭圆，画不出绿色上窄下宽的样子。`,setup:{k:8},look:['的标准差']}],
  calc:p=>{const st=viGaussStats(viGaussData(Math.round(p.N),state.seed)),H=viVB(st,6).hist;return{title:T`按 $N=${st.N}$ 个读数，轮流更新 6 次`,head:['步','更新了谁',T`$q(\mu)$ 的均值`,T`$q(\mu)$ 的标准差`,T`$\mathbb E[\tau]$`],
   rows:H.map((q,i)=>[i,i===0?'初始猜测':i%2?T`$q(\mu)$`:T`$q(\tau)$`,T`$${fmt(q.mu,3)}$`,T`$${fmt(1/Math.sqrt(q.lam),3)}$`,T`$${fmt(q.a/q.b,3)}$`]),
   note:T`奇数步只改 $q(\mu)$ 的两列，偶数步只改 $\mathbb E[\tau]$ 一列；每次都用另一边的最新结果。`}}}
];
// Medium steps: only the one-sentence gist (level 中). Added after all hard-step blocks so the array literals above do not overwrite them.
function mid(m,s,gist){(aids[m]=aids[m]||[])[s]={level:'中',gist}}
mid('gaussian',2,T`两个标准差只说明每个方向各自有多散，协方差再说明两个方向是不是“一起变”：常常同大同小，点云就向右上倾斜；一个大另一个就小，就向右下倾斜。`);
mid('gaussian',4,T`$95\%$ 椭圆是说：再抽一个新样本，它落在椭圆里的概率是 $95\%$。它不保证每 $100$ 个点里恰好有 $95$ 个在里面，也不是在说均值的位置。`);
mid('bayes',1,T`新观测和旧判断都有误差，融合时谁更可靠就更听谁的：旧判断越没把握、观测越准，新估计就往观测那边挪得越多。`);
mid('bayes',3,T`曲线变窄，说明我们对固定偏差 $\theta$ 越来越有把握；每次读数本身的噪声并没有变小。`);
mid('regression',2,T`阶数越高，训练点总能拟合得更好（至少不会更差），但训练点之间和外面的曲线可能乱摆，没见过的数据上反而预测得更差。`);
mid('regression',4,T`正则化给“系数太大”也算一份代价，让曲线在“贴近训练点”和“别摆得太厉害”之间折中；代价加得太重，又会把真实的起伏也压平。`);
mid('info',0,T`越意外的事带来的信息越多。熵是平均信息量，也是给每种结果编码时平均最少要用几位：常见的用短码，少见的用长码。`);
mid('beta',0,T`Beta 先验相当于“事先已经看过 $a$ 次正面、$b$ 次反面”。看到新数据，只要把正反面次数加上去，后验仍是 Beta 分布。`);
mid('kde',1,T`估计某处的密度，就是在它周围取一段，数里面有几个点。区域太小，点太少，估计忽高忽低；区域太大，又把远处的密度也平均进来，估计偏了。`);
mid('kde',3,T`平滑参数 $h$ 太小，曲线满是尖刺；太大，几个峰被抹平成一个。不知道真实密度时，可以用“留一法”只靠数据来挑 $h$。`);
mid('blr',1,T`预测不再只用一组参数，而是把所有可能的参数按可信程度平均。不确定性有两部分：数据本身的噪声，加上“参数还没学准”；后者随数据增多而缩小。`);
mid('classification',1,T`后验概率是对数几率 $a$ 经过 S 形函数的结果。两类方差相同时，$a$ 是读数的一次函数，所以后验是一条 S 形曲线：$w$ 管陡峭程度，$w_0$ 管左右位置。`);
mid('classification',3,T`不去估计每一类的分布，而是直接假设后验是一条 S 形曲线，用带标签的数据把这条曲线拟合出来。衡量拟合好坏用交叉熵，它对“很自信却错了”罚得很重。`);
mid('classification',4,T`两类完全分开时，把 S 形曲线越拉越陡，交叉熵就越来越小，永远到不了最优，$w$ 会无限增大。给 $w$ 加一点惩罚就能得到有限的解。`);
mid('lincls',1,T`Fisher 判别把点投影到一条线上再分类。好的方向不只要两类中心离得远，还要每一类自己挤得紧，两者之比最大的方向最好。`);
mid('descent',2,T`换到特征向量的坐标看，梯度下降在每个方向上都是每步乘一个固定的因子。学习率太大，最陡的方向会来回振荡甚至发散；太小，平缓的方向几乎不动。`);
mid('descent',3,T`山谷越狭长（最陡和最平方向的曲率差越多），学习率就越受最陡方向限制，平缓方向走得越慢。把输入减去均值，往往能让山谷变圆、收敛变快。`);
mid('nn',1,T`神经网络也是沿负梯度一步步改参数，但误差不再是碗形，没有公式能一步算出最优解，只能从随机的初值出发慢慢调。`);
mid('nn',4,T`神经网络的误差曲面有很多低谷，初值不同就可能停在不同的地方。还有一些“不同”只是表面的：把隐单元换个顺序、或把参数整体取反，输出完全一样。`);
mid('gp',0,T`核函数直接给出“两个输入有多相似”：两个输入相同时最大，离得越远越小。长度尺度 $\ell$ 决定多远就算不相似了。`);
mid('gp',3,T`高斯过程回归给出预测值，也给出不确定度：训练点附近很有把握，离数据越远越没把握，最后回到先验的宽度。不确定度只和输入的位置有关，和标签的值无关。`);
mid('svm',2,T`软间隔允许少数点越界，但每越界一点都要付代价。$C$ 越大越不肯让步，分界线容易被个别点牵着走；$C$ 小则间隔宽，容忍更多越界。`);
mid('svm',3,T`合页误差只惩罚“分错或离分界线太近”的点；分得足够对的点误差是零，对结果毫无影响，所以最后只剩少数支持向量。`);
mid('rvm',0,T`RVM 在每个训练点上放一个核函数，再给每个权重配一个单独的“开关”。用证据把开关调好后，大多数权重被关成零，只留下少数相关向量。`);
mid('rvm',4,T`RVM 在远离所有相关向量的地方，预测方差反而缩小到噪声大小：没有数据的地方它却“更有把握”。高斯过程没有这个问题，离数据越远越没把握。`);
mid('pgm',0,T`有向图用箭头表示“谁直接影响谁”。联合分布按箭头拆成一个个小表的乘积，每个结点只要一张“给定父结点时”的表，参数就少多了。`);
mid('pgm',1,T`油量表显示没油，油箱空的可能性升高；如果又知道电池没电，读数已经被电池“解释”了，油箱空的可能性反而回落。观察共同结果，会让本来无关的两个原因产生联系。`);
mid('pgm',3,T`无向图只说哪些变量直接相互作用。去噪时每个像素既想和邻居一样，又想和自己的观测一样；一个孤立的噪点，会被周围多数邻居纠正过来。`);
mid('sumprod',3,T`每个变量各自取最可能的值，拼起来的组合不一定是最可能的组合，甚至可能根本不可能出现。找整体最可能的配置要一起考虑，这是下一步最大和算法的任务。`);
mid('gmm',1,T`责任度是“这个读数有几成可能来自第 $k$ 批”，由贝叶斯公式算出，几批加起来是 $1$。它是对看不见的标签的一种“软”猜测。`);
mid('gmm',2,T`EM 交替做两件事：先按当前参数猜每个读数属于哪一批（责任度），再把责任度当权重重新估计每一批的均值、方差和占比，反复直到不再变化。`);
mid('gmm',4,T`让一个分量正好套住一个读数并无限缩窄，似然就能无限变大，但这个“最大值”毫无意义。实际使用时，要防止某个分量的方差缩到零。`);
mid('vi',3,T`两个因子互相依赖，就轮流更新：固定一个，把另一个调到最好，再反过来。每一步都让 KL 不增；两个变量相关越强，走得越慢。`);
mid('mcmc',2,T`Metropolis 每次随机试走一步：去的地方概率更高就一定去，更低就按比值决定去不去，不去就原地再记一次。步长太小走得慢，太大老被拒绝。`);
mid('mcmc',3,T`吉布斯采样一次只改一个坐标，从“其他坐标固定时”的条件分布里抽新值，从不拒绝。两个变量相关越强，每步能走的距离越短，走遍整个分布越慢。`);
mid('hmc',0,T`切片采样先在曲线下方随机选一个高度，再在“曲线高过这个高度”的那一段里均匀抽新位置。不需要提议分布，也不会拒绝样本。`);
mid('hmc',3,T`蛙跳法有一点误差，所以每次滑完要按能量变化决定接受与否。步长要小于最窄方向的尺度，否则老被拒绝；轨迹要够长，才能走到远处。`);
mid('pca',1,T`第一主成分是数据最分散的方向，它正好是协方差矩阵最大特征值对应的特征向量，投影后的方差就等于这个特征值。`);
mid('pca',2,T`把每个点只用一个坐标来重建，误差最小的方向，恰好就是方差最大的方向：总方差固定，投影保留的越多，丢掉的误差就越少。`);
mid('pca',4,T`白化先旋转到主轴，再把每个方向按自己的标准差缩放，椭圆形的点云就变成圆形。白化后的普通距离，就是原来的马氏距离。`);
mid('ppca',0,T`概率 PCA 把数据想成两步产生：先在一条直线（主成分方向）上随机取一个点，再在它周围喷一团圆形的噪声。很多次叠加起来，就是一个拉长的高斯。`);
mid('ppca',1,T`不用求特征向量也能找到主轴：把每个点投影到当前直线上，再让直线转到投影误差最小的位置，反复几次，直线就转到第一主轴。`);
mid('hmm',0,T`隐马尔可夫模型背后有一串看不见的状态，按转移概率一步步变化；每个观测只取决于当时的状态。状态越“粘”，同一状态连续出现得越久。`);
mid('hmm',2,T`很多小概率连乘，很快就小到计算机表示不了。办法是每一步都把概率重新归一化，把除掉的系数取对数累加，结果不变，也不会下溢。`);
mid('kalman',2,T`新读数到来后，在“预测”和“读数”之间折中：新估计 = 预测 + 增益 ×（读数 − 预测）。预测越没把握、读数越准，增益越大，越相信读数。`);
mid('kalman',3,T`反复“预测—更新”，估计就是过去所有读数的加权平均，越早的读数权重越小。这条轨迹比读数平滑，又能跟上位置的变化。`);
mid('kalman',4,T`滤波器要知道两种噪声有多大。设错了，增益就不对：以为位置几乎不动，就跟不上变化；以为读数很准，就没把噪声平均掉。它报告的误差也会不准。`);
mid('ens',1,T`如果每个模型的误差互不相关，取平均能把误差降到 $1/M$。实际中模型的误差往往相关，改善要小得多，但平均之后至少不会比单个模型的平均水平更差。`);
mid('ens',2,T`AdaBoost 一轮轮加入只会画横线或竖线的弱分类器：每轮都加大上一轮分错的点的权重，让下一个分类器更照顾它们，最后按各自的表现加权投票。`);
mid('lt',0,T`训练误差是用有限的样本估计真实误差。对一个事先定好的分类器，样本越多，估计越准，偏差超过某个范围的概率按指数减小。`);
mid('lt',1,T`同时试很多模型、挑训练误差最低的那个，它很可能只是运气好。可选的模型越多，训练误差和真实误差之间需要留的余地就越大。`);
mid('lt',4,T`模型越复杂，训练误差越低，但对真实误差的保证越宽松。结构风险最小化把两者加起来，挑总和最小的那一档复杂度。`);
mid('rl',1,T`【未核对】一个格子的价值 = 走一步的平均奖励 + 打折后下一格的平均价值。反复用这个关系更新所有格子，好坏的信息就从终点一圈圈往外传。`);
mid('rl',2,T`【未核对】价值迭代每个格子都挑最好的动作来更新价值；迭代收敛后，每格选让价值最大的动作，就是最优策略。环境越容易打滑，路线越会离危险远一点。`);
mid('rl',3,T`【未核对】Q 学习不需要知道环境怎么转移，只靠试错：每走一步，就用得到的奖励和下一格最好的分数修正当前动作的分数；大多数时候选最好的动作，偶尔随便试一个。`);
mid('ddpm',1,T`一步步加的噪声互相独立，方差可以直接相加，所以从 $x_0$ 一步就能算出任意一步的 $x_t$，训练时不必真的走 $t$ 步。`);
mid('ddpm',4,T`生成时从纯噪声出发，每一步先减掉网络猜出的噪声，再加回一点新的随机性，一步步走回数据。随机项不能省，否则生成的点会挤到一起。`);
// ---- End of aid content.
// Navigation follows the chapter order of PRML (modules are defined above in the order they were written).
const NAV_ORDER='gaussian,bayes,regression,info,beta,kde,blr,classification,lincls,descent,nn,gp,svm,rvm,pgm,sumprod,gmm,vi,mcmc,hmc,pca,ppca,hmm,kalman,ens,lt,rl,ddpm'.split(',');{const o={};for(const k of NAV_ORDER)if(topics[k])o[k]=topics[k];for(const k of Object.keys(topics))if(!o[k])o[k]=topics[k];for(const k of Object.keys(topics))delete topics[k];Object.assign(topics,o);}
// The table of contents is split into parts (same order as NAV_ORDER). Only the part being studied is expanded.
// Code tab: a short Python (NumPy) program per topic, written with the current slider values.
// CODES[module](p) returns sections [step, text]; step -1 belongs to every step, otherwise the section is highlighted on that step.
// Numbers in "# = ..." comments are computed here from the same functions as the chart; "# 接近 ..." marks results that depend on the random sample.
// tests/browser.cjs runs the program with Python and checks both kinds of comment.
const pyNum=v=>{const t=String(+(+v).toFixed(6));return /[.e]/.test(t)?t:t+'.0'};
// Like fmt, but an exact tie rounds to even, as NumPy and Python print it (0.5625 -> 0.562).
const pyFix=(x,d=3)=>{const s=fmt(x,d),e=Math.abs(x).toFixed(100),i=e.indexOf('.')+1+d;if(!/^50*$/.test(e.slice(i))||+e[i-1-(d?0:1)]%2)return s;return(x<0?'-':'')+e.slice(0,d?i:i-1)};
const CODES={gaussian:p=>{const g=gaussianGeometry(p),N=pyNum,s=g.axes.map(a=>pyFix(a.std,3)),h=g.axes.map(a=>pyFix(a.half,3));return[
[-1,`import numpy as np
np.set_printoptions(precision=3, floatmode='fixed', suppress=True)   # 打印时保留 3 位小数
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
print(f"{np.mean(d2 <= q):.3f}")   # 接近 0.95`]]}};
function codeText(m=state.module,p=state.params[m]){return CODES[m]?CODES[m](p).map(c=>c[1]).join('\n\n'):''}
function renderCode(){const f=CODES[state.module];if(!f)return;const hl=t=>esc(t).replace(/(^|[ \t])(# [^\n]*)/gm,'$1<span class="code-comment">$2</span>');
 $('code-view').innerHTML='<div class="code-head"><p>Python · NumPy　高亮的部分对应当前第 '+(state.step+1)+' 步；数字随滑块变化。“= …”是确定的结果，“接近 …”的结果取决于随机样本。</p><button id="code-copy">复制代码</button></div><pre class="code-block"><code>'+f(current()).map(([s,t])=>'<span class="code-sec'+(s===state.step?' now':'')+'">'+hl(t)+'</span>').join('')+'</code></pre>';
 const key=state.module+state.step,v=$('code-view'),now=v.querySelector('.code-sec.now');if(now&&key!==codeShown&&!v.hidden){codeShown=key;v.scrollTop=Math.max(0,now.offsetTop-v.querySelector('.code-block').offsetTop-8)}}
let codeShown='';
function copyCode(){const t=codeText(),b=$('code-copy'),done=ok=>{b.textContent=ok?'已复制':'复制失败，请手动选中代码';setTimeout(()=>{if(b.isConnected)b.textContent='复制代码'},1800)};try{navigator.clipboard.writeText(t).then(()=>done(true),()=>done(false))}catch{done(false)}}
const NAV_GROUPS=[['基础：概率与拟合',['gaussian','bayes','regression','info','beta','kde']],['线性模型与神经网络',['blr','classification','lincls','descent','nn']],['核方法',['gp','svm','rvm']],['图模型与近似推断',['pgm','sumprod','gmm','vi']],['采样方法',['mcmc','hmc']],['降维与序列模型',['pca','ppca','hmm','kalman']],['组合模型与学习理论',['ens','lt']],['扩展专题',['rl','ddpm']]];
// Topics worth studying first (a reading suggestion shown under the open topic; it is the site's own, not from the notes).
const TOPIC_PRE={bayes:['gaussian'],beta:['bayes'],kde:['gaussian'],blr:['bayes','regression'],classification:['gaussian','bayes'],lincls:['regression','classification'],descent:['regression'],nn:['regression','descent'],gp:['blr'],svm:['lincls'],rvm:['blr','svm'],pgm:['bayes'],sumprod:['pgm'],gmm:['gaussian','bayes'],vi:['info','gmm'],mcmc:['gaussian','bayes'],hmc:['mcmc'],pca:['gaussian'],ppca:['pca','gmm'],hmm:['sumprod','gmm'],kalman:['bayes','hmm'],ens:['classification'],lt:['classification'],ddpm:['gaussian','nn']};
document.documentElement.classList.toggle('dark',state.dark);
{const start=parseHash()||(topics[saved.module]?[saved.module,Math.min(4,Math.max(0,saved.step|0))]:null);if(start&&(start[0]!==state.module||start[1]!==state.step))selectStep(start[0],start[1]);else renderAll();}
try{addEventListener('hashchange',()=>{const h=parseHash();if(h&&(h[0]!==state.module||h[1]!==state.step))selectStep(h[0],h[1])})}catch{}
// Exposed pure computations and state enable reproducible offline checks.
globalThis.PRML={state,lessons,quizBank,derivations,controlSpecs,assemblyConnections,gaussianGeometry,GAUSS95,mathErrors,tex,rich,selectStep,setupExperiment,renderPlot,updateExperiment,renderQuiz,showRecords,frame,gaussSamples,eigen2,bayesHistory,regressionData,fit,predict,mse,lambdaValue,classTheory,classData,logisticFit,crossEntropy,classSeparable,normCdf,sigmoid,classLambda,descentData,descentRun,descentGeometry,descentHessian,descentExcess,descentGradient,descentLoss,DESCENT_OPT,DESCENT_START,pcaData,pcaStats,pcaProject,pcaWhiten,pcaAngle,nnRun,nnAt,nnK,NN_KS,NN_MAX,nnInit,nnPredict,nnLoss,nnBackprop,nnNumGrad,nnFlat,nnUnflat,nnFlip,nnSymmetry,nnCopy,nnTanh,gmmRun,gmmData,gmmTrue,gmmInit,gmmStep,gmmResp,gmmLogLik,gmmDensity,gmmExpNeg,gmmSpike,gmmBest,gmmCrossing,GMM_MAX,GMM_SMIN,gpK,gpChol,gpForward,gpBack,gpData,gpFit,gpFitData,gpPrior,gpEvidenceCurve,GP_GRID,GP_JITTER,topics,defaults,getGeometry:()=>lastGeometry,kfData,kfFilter,kfSteady,kfErrVar,kfRun,kfTuneCurve,KF_N,svmSep,svmOver,svmRing,svmSolve,svmLinear,svmHard,svmSoft,svmDirMargin,svmKernel,svmContour,svmLinK,svmRbfK,SVM_HARD_C,pgmJoint,pgmFuel,pgmJunction,pgmNoisy,pgmICM,pgmEnergy,pgmErr,pgmDenoise,pgmChain,pgmChainBrute,PGM_IMG,PGM_N,PGM_K,viPost,viKL,viBound,viFitQP,viFitPQ,viMeanField,viGaussData,viGaussStats,viExact,viVB,viPdf,mcPt,mcMoments,mcDirect,mcRunning,mcRejectK,mcReject,mcMetro2,mcGibbs2,mcStats2,mcMetro1,mcRightProb,ensBag,ensRegData,ensTrain,ensTest,ensStump,ensAda,ensAdaCurve,ensGini,ensTree,ensTreeEval,ENS_GRID,ltRuns,ltHoeff,ltGuessers,ltSeparate,ltPoints,ltDichotomies,ltChoose,ltSauer,ltCover,ltLogBound,ltVapnik,ltPacN,ltLineData,ltErm,ltPredict,ltSrm,rlTrans,rlQ,rlEvalRandom,rlValueIter,rlEvalPolicy,rlPolicyOf,rlEpisode,rlReturn,rlQLearn,rlQPolicy,rlCurve,rlStates,rlTerminal,rlGreedy,rlStep,DD_BETA,DD_ABAR,DD_MU,ddData,ddForward,ddNoise1d,ddWrongStd,ddPost,ddPostMean,ddEps,ddTrain,ddSample,ddNearest,ddSpread,blrPhi,blrData,blrEig,blrPost,blrPredict,blrKernel,blrEvidence,blrAlphaIter,blrAlphaCurve,blrRms,panelFrame,INFO_Q,INFO_B30,infoFlat,infoH,infoHuffman,infoMult,infoCounts,infoGaussH,infoUnifH,infoLapH,infoBinned,infoKL,infoBestQ,infoChannel,infoP,betaLnGamma,betaLnB,betaPdf,betaTosses,betaPost,betaDecomp,dirCounts,dirLnPdf,betaSig,betaSoftplus,betaLogitDens,BETA_MU,DIR_P,kdeTrue,kdeTrueCdf,kdeData,kdeHist,kdeHistAt,kdeBox,kdeGauss,kdeIse,kdeLoo,kdeRegion,kdeKnn,knnData,knnClass,knnBayes,lcSolve,lcLsData,lcLeastSq,lcLogistic,lcErrs,lcFiData,lcFisher,lcJ,lcAng,lcPcData,lcPerceptron,lcNovikoff,lcXorData,lcLaplace,lcLnF,rvmData,rvmBasis,rvmInv,rvmPost,rvmFit,rvmPredict,rvmGp,rvmTwo,rvmLambda,rvmAlphaOpt,spData,spPhi,spPsi,spNode,spChain,spBrute,spLogP,spViterbi,spTree,spTreeBrute,spTable,HMC_NORM,hmcPt,hmcE,hmcdE,hmcSliceStep,hmcSliceChain,hmcSliceSet,hmcLeap,hmc1d,hmcIntegrators,hmcG2,hmc2d,hmcAccCurve,hmcAlpha,hmcChain,hmcChainRuns,PP_W,ppData,ppStats,ppML,ppLogLik,ppPost,ppEM,ppAngle,kpData,kpK,kpEig,kpFit,kpProj,HMM_MU,hmmA,hmmPi,hmmEm,hmmData,hmmModel,hmmFB,hmmNaive,hmmViterbi,hmmLogJoint,hmmEM,hmmInit,aids,prereqs,aidOf,tourGo,kdeCurves,kdeCurvesDirect,STEP_CONTROLS,stepKeys,CODES,codeText,pyNum,pyFix,presetBank,NAV_GROUPS,TOPIC_PRE,citeOut,parseHash};

