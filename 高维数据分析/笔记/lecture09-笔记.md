# 第九讲 降维方法介绍

> [!info] 本讲概要
>
> **内容概要**：主成分分析、因子分析、Fisher 判别分析、核主成分分析
>
> **配套程序**：`lecture09_code` 中的 `treasury.R` 与 `mnist_kpca.R`

| 章节 | 核心问题 |
| :--- | :--- |
| 一、主成分分析 | 投影方差最大化如何给出第一主成分的方向 |
| 二、因子分析 | 不可观测因子如何解释可观测变量的方差，参数如何由 EM 算法估计 |
| 三、Fisher 判别分析 | 如何在拉开类间距离的同时控制类内分散，并把 $p$ 维自变量降到 $d-1$ 维 |
| 四、核主成分分析 | 非线性结构下如何只通过核矩阵完成特征空间中的主成分分析 |

---

## 一、主成分分析

设 $p$ 个连续自变量为 $X_1,\dots,X_p$，令 $X=(X_1,\dots,X_p)^\top$；样本记为 $x_1,\dots,x_n$，样本均值记为 $\bar x=\frac1n\sum_{i=1}^{n}x_i$。**主成分分析**（*principal component analysis*, PCA）求解

$$
\max_{a}\ \operatorname{Var}(a^\top X),
\qquad \text{s.t.}\ \lVert a\rVert=1 .
\tag{1}
$$

给定样本后，把 (1) 中的总体方差换成 $a^\top x_1,\dots,a^\top x_n$ 的样本方差 $\widehat{\operatorname{Var}}(a^\top X)$，得到样本版本的优化问题。展开该样本方差可得

$$
\widehat{\operatorname{Var}}(a^\top X)
=\frac1{n-1}\sum_{i=1}^{n}\left(a^\top x_i-a^\top\bar x\right)^2
=a^\top\left\{\frac1{n-1}\sum_{i=1}^{n}(x_i-\bar x)(x_i-\bar x)^\top\right\}a
=a^\top\widehat\Gamma a ,
\tag{2}
$$

其中 $\widehat\Gamma$ 是 $x_1,\dots,x_n$ 的样本协方差矩阵。于是 (1) 的样本版本等价于在单位球面上最大化二次型 $a^\top\widehat\Gamma a$，其解为 $\widehat\Gamma$ 最大特征值对应的特征向量（见第四讲；课件 P1）。

由于 $\lVert a\rVert=1$，$a^\top x_i$ 就是 $x_i$ 在方向 $a$ 上投影的坐标。因此**第一主成分是使 $n$ 个投影点最为分散的方向**：它不改变投影长度的度量方式，只选择使投影后离散程度最大的那个方向（课件 P1）。

![第一主成分与投影点](assets/lecture09/pca-projection.png)

也就是说，主成分分析把方向选择化成了样本协方差矩阵的特征值问题。后面三种方法都沿用这一思路，但把矩阵换成了刻画其他结构的对象：隐变量模型下的协方差、类别标签下的散度矩阵，以及非线性变换下的核矩阵。

## 二、因子分析

### 1. 因子模型与方差分解

设 $X=(X_1,\dots,X_p)^\top$；再设 $q$ 个不可观测的**因子**（*factor*）$Z=(Z_1,\dots,Z_q)^\top$ 按如下关系决定 $X$ 的分布：

$$
Z\sim N(0,I),
\qquad X\mid Z\sim N(b+AZ,\Omega).
\tag{3}
$$

其中 $b\in\mathbb R^p$ 表示 $X$ 的总体均值，$A\in\mathbb R^{p\times q}$ 表示 $X$ 在 $Z$ 上的**因子载荷**（*factor loading*），$\Omega\in\mathbb R^{p\times p}$ 表示条件协方差矩阵并假设为对角矩阵；$b,A,\Omega$ 均为未知参数。把 (3) 逐分量写出，就是

$$
X_j=b_j+\sum_{k=1}^{q}A_{jk}Z_k+\epsilon_j,
\qquad j=1,\dots,p,
\tag{4}
$$

其中 $Z_1,\dots,Z_q$ 独立同分布于 $N(0,1)$，$\epsilon_j\sim N(0,\Omega_{jj})$ 且互相独立。由于 $Z$ 不可观测，它们也被称为**隐变量**（*latent variable*）（课件 P2）。

若以 $\operatorname{Var}(X_j)$ 表示 $X_j$ 中包含的信息，由 (4) 中各分量独立可得

$$
\operatorname{Var}(X_j)
=\sum_{k=1}^{q}A_{jk}^2\operatorname{Var}(Z_k)+\operatorname{Var}(\epsilon_j)
=\sum_{k=1}^{q}A_{jk}^2+\Omega_{jj}.
\tag{5}
$$

因此 $\operatorname{Var}(X_j)$ 中被 $Z_k$ 解释的部分为 $A_{jk}^2$，合计起来第 $k$ 个因子解释的信息比例为

$$
\eta_k=\frac{\sum_{j=1}^{p}A_{jk}^2}{\sum_{j=1}^{p}\operatorname{Var}(X_j)} .
\tag{6}
$$

若 $\sum_{k=1}^{q}\eta_k$ 充分接近 1，则认为因子模型解释力较强（课件 P2）。也就是说，因子分析不保留全部投影方差，而是用少数隐变量承担各变量方差中的共同部分，剩下的部分归入对角的条件方差。

### 2. 边际分布、后验分布与极大似然的困难

由 (3) 与全期望、全方差公式，$X$ 的无条件分布仍是多元正态分布，其均值与协方差矩阵为

$$
E(X)=E\{E(X\mid Z)\}=b,
\qquad
\operatorname{Cov}(X)=\operatorname{Cov}\{E(X\mid Z)\}+E\{\operatorname{Cov}(X\mid Z)\}=AA^\top+\Omega .
\tag{7}
$$

进一步，$Z\mid X$ 也服从多元正态分布，其均值与协方差矩阵分别为

$$
E(Z\mid X)=(I+A^\top\Omega^{-1}A)^{-1}A^\top\Omega^{-1}(X-b),
\qquad
\operatorname{Cov}(Z\mid X)=(I+A^\top\Omega^{-1}A)^{-1}.
\tag{8}
$$

于是 (7) 给出了可观测数据的分布，据此可写出关于 $b,A,\Omega$ 的对数似然函数

$$
\ell_X=-\frac{np}{2}\log(2\pi)-\frac n2\log\det(AA^\top+\Omega)
-\frac12\sum_{i=1}^{n}(x_i-b)^\top(AA^\top+\Omega)^{-1}(x_i-b).
\tag{9}
$$

其中 $b$ 的极大似然估计为 $\widehat b=\bar x$，但 $A$ 与 $\Omega$ 的极大似然估计很难直接求出（课件 P3）。因此需要改变估计路径：先把隐变量写进似然，再交替求期望与最大值。

### 3. EM 算法的 E-步骤与 M-步骤

考虑**期望最大化算法**（*expectation-maximization*, EM）：它用于含隐变量的模型，一次迭代分为 E-步骤与 M-步骤，前者计算完整对数似然在隐变量后验分布下的期望，后者把该期望关于参数最大化。由 (3)，$(X,Z)$ 的联合密度是两个正态密度的乘积；记不可观测的因子样本为 $z_1,\dots,z_n$，把与 $b,A,\Omega$ 无关的项并入常数 $C$，并利用 $\operatorname{tr}(AB)=\operatorname{tr}(BA)$，完整对数似然可整理成

$$
\ell_{X,Z}=-\frac n2\log\det(\Omega)-\frac12\operatorname{tr}(S\Omega^{-1})+C,
\qquad
S=\sum_{i=1}^{n}(x_i-b-Az_i)(x_i-b-Az_i)^\top .
\tag{10}
$$

记当前参数估计为 $\widehat b,\widehat A,\widehat\Omega$，更新后的估计记为 $\widetilde b,\widetilde A,\widetilde\Omega$。由 (8)，在当前估计下 $z_i\mid x_i$ 为正态分布，其均值与协方差矩阵分别为

$$
\widehat\mu_i=(I+\widehat A^\top\widehat\Omega^{-1}\widehat A)^{-1}
\widehat A^\top\widehat\Omega^{-1}(x_i-\widehat b),
\qquad
\widehat\Gamma=(I+\widehat A^\top\widehat\Omega^{-1}\widehat A)^{-1}.
\tag{11}
$$

其中 $\widehat\Gamma$ 与下标 $i$ 无关，因为 $\operatorname{Cov}(Z\mid X)$ 不含 $X$。E-步骤只需把 (10) 中的 $S$ 换成其在后验分布下的期望；由 $E(z_i z_i^\top\mid x_i)=\widehat\mu_i\widehat\mu_i^\top+\widehat\Gamma$，且 (10) 只用到 $\operatorname{tr}(S\Omega^{-1})$，两个互为转置的交叉项在迹下相等，于是

$$
\widehat E(S\mid x_1,\dots,x_n)
=\sum_{i=1}^{n}(x_i-\widehat b)(x_i-\widehat b)^\top
-2\widehat A\sum_{i=1}^{n}\widehat\mu_i(x_i-\widehat b)^\top
+\widehat A\sum_{i=1}^{n}(\widehat\mu_i\widehat\mu_i^\top+\widehat\Gamma)\widehat A^\top .
\tag{12}
$$

M-步骤把 (12) 代入 (10) 后关于参数求极大值点，可得

$$
\begin{aligned}
\widetilde b&=\bar x,\\
\widetilde A&=\left\{\sum_{i=1}^{n}(x_i-\bar x)\widehat\mu_i^\top\right\}
\left\{\sum_{i=1}^{n}(\widehat\mu_i\widehat\mu_i^\top+\widehat\Gamma)\right\}^{-1},\\
\widetilde\Omega&=\frac1n\operatorname{diag}\left\{
\sum_{i=1}^{n}(x_i-\bar x)(x_i-\bar x)^\top
-\widetilde A\sum_{i=1}^{n}\widehat\mu_i(x_i-\bar x)^\top\right\}.
\end{aligned}
\tag{13}
$$

其中 $\operatorname{diag}\{\cdot\}$ 只保留对角元素，与 $\Omega$ 为对角矩阵的假设一致（课件 P4）。把两步合起来，就得到讲义给出的迭代步骤。

1. 设置参数初始值 $\widehat b^{(0)},\widehat A^{(0)},\widehat\Omega^{(0)}$。
2. 对 $m=0,\dots,M-1$ 依次执行：
   1. E-步骤：以 $\widehat b^{(m)},\widehat A^{(m)},\widehat\Omega^{(m)}$ 代入 (11)，计算 $\widehat\mu_i^{(m)}$ 与 $\widehat\Gamma^{(m)}$。
   2. M-步骤：以 (13) 计算 $\widehat b^{(m+1)},\widehat A^{(m+1)},\widehat\Omega^{(m+1)}$。
   3. 若满足某种收敛标准，停止并输出 $\widehat b^{(m+1)},\widehat A^{(m+1)},\widehat\Omega^{(m+1)}$。

> [!note] 延伸阅读：EM 的全局视角
>
> 上面的 (10)–(13) 只说明了"算什么"，没有说明"为什么这样交替一定有效"。完整推导见 [[高维数据分析/笔记/lecture09-补充-EM的全局视角]]：把 EM 看成对 $(\text{隐变量后验 }q,\ \text{参数 }\theta)$ 的坐标上升，由恒等式 $\ell_X=\mathrm{ELBO}+\mathrm{KL}$ 得到"在当前点造相切下界、再爬到下界顶点"的 MM 解释，并由此推出单调性、识别性与线性收敛。

> [!example] 例：利率期限结构数据
>
> 配套程序 `treasury.R` 读取 `daily-treasury-rates.csv`，对 9 个期限的利率作 `prcomp(scale(rates))`，并把前三个主成分得分分别与利率均值、10 年期与 2 年期之差、以及由 10 年期与 6 月期均值减去 5 年期得到的曲率画在同一坐标系中；因子分析部分调用 `factanal(rates, 3, scores = "Bartlett")` 拟合 3 个因子。
>
> ```r
> pca <- prcomp(scale(rates))
> scores <- predict(pca)
> rates_curve <- rates[, 7] - rates[, 3]
> fa <- factanal(rates, 3, scores = "Bartlett")
> ```

至此，因子分析把 $p$ 个可观测变量的协方差写成 $AA^\top+\Omega$，并由 EM 算法绕开了隐变量存在时直接求极大似然的困难；与第一节相比，方差结构由样本协方差矩阵换成了带参数的模型。

## 三、Fisher 判别分析

前两节只用自变量的分布，没有用到类别标签；**Fisher 判别分析**（*Fisher LDA*）把类别信息引入投影方向的选择。

### 1. 投影与类别间散度矩阵

设 $Y$ 只有两个类别 $\{1,2\}$，样本为 $(x_1,y_1),\dots,(x_n,y_n)$，两类样本数分别为 $n_1,n_2$；记待选的单位向量为 $v\in\mathbb R^p$，$\lVert v\rVert=1$。任取 $x_i\in\mathbb R^p$，其在 $v$ 上的投影为 $\alpha_i v=(v^\top x_i)v$。以 $p=2$ 为例，记 $v^\perp$ 为与 $v$ 正交的单位向量，则 $x_i=\alpha_i v+\beta_i v^\perp$，两边对 $v$ 求内积得 $v^\top x_i=\alpha_i\lVert v\rVert^2=\alpha_i$；因此投影坐标就是 $v^\top x_i$（课件 P5）。

两类自变量的中心及其投影中心分别为

$$
\widehat\mu_k=\frac1{n_k}\sum_{i=1}^{n}x_i I_{\{y_i=k\}},
\qquad
\frac1{n_k}\sum_{i=1}^{n}v^\top x_i I_{\{y_i=k\}}=v^\top\widehat\mu_k,
\qquad k=1,2 .
\tag{14}
$$

于是两个投影中心距离的平方为

$$
\left\lVert (v^\top\widehat\mu_1)v-(v^\top\widehat\mu_2)v\right\rVert^2
=v^\top(\widehat\mu_1-\widehat\mu_2)(\widehat\mu_1-\widehat\mu_2)^\top v .
\tag{15}
$$

记 $S_B=(\widehat\mu_1-\widehat\mu_2)(\widehat\mu_1-\widehat\mu_2)^\top\in\mathbb R^{p\times p}$，称为**类别间散度矩阵**（*between-class scatter matrix*），它代表类别间的方差结构。于是目标可写为 $\max_{\lVert v\rVert=1}v^\top S_B v$（课件 P5–P6）。方向的选择直接改变两类的可分程度：图 2 中同样是投影到一维，一个方向使两类投影点大量重叠，另一个方向则把它们分开（课件 P5）。

![自变量在不同方向的投影](assets/lecture09/fisher-projection-directions.png)

### 2. 类别内散度与广义特征值问题

只最大化 (15) 会忽略投影自身的分散程度。图 3 中，两类中心在水平轴上的投影距离更大，但垂直轴的投影反而更易于分离，原因就在于水平轴投影的类内分散程度更高（课件 P6）。

![投影中心距离与类内分散的取舍](assets/lecture09/fisher-scatter-tradeoff.png)

把两类样本各自围绕类中心的偏差平方和写成二次型，记

$$
S_W=\sum_{k=1}^{2}\sum_{i=1}^{n}(x_i-\widehat\mu_k)(x_i-\widehat\mu_k)^\top I_{\{y_i=k\}},
\tag{16}
$$

称为**类别内散度矩阵**（*within-class scatter matrix*），它代表类别内的方差结构。于是目标改为同时考虑分子与分母：

$$
\max_{v}\ \frac{v^\top S_B v}{v^\top S_W v},
\qquad \text{s.t.}\ \lVert v\rVert=1 .
\tag{17}
$$

该比值对 $v$ 的尺度不敏感，因此可先去掉单位长度约束，改写为带约束 $\widehat w^\top S_W\widehat w=1$ 的拉格朗日形式

$$
\max_{w}\ w^\top S_B w-\lambda(w^\top S_W w-1),
\qquad
\widehat v=\frac{\widehat w}{\lVert\widehat w\rVert}.
\tag{18}
$$

对 $w$ 与 $\lambda$ 求一阶条件可得

$$
S_B\widehat w=\lambda S_W\widehat w,
\qquad
\widehat w^\top S_W\widehat w=1 ;
\tag{19}
$$

若 $S_W$ 满秩（变量之间不线性相关时该假设合理），则由 (19) 有

$$
S_W^{-1}S_B\widehat w=\lambda\widehat w .
\tag{20}
$$

因此 $\lambda$ 是 $S_W^{-1}S_B$ 的特征值，$\widehat w$ 落在其对应特征向量的方向上；再由 (19) 可知原目标函数值 $\widehat v^\top S_B\widehat v/\widehat v^\top S_W\widehat v=\lambda$，故应取 $S_W^{-1}S_B$ 的最大特征值，其对应的单位特征向量即为 $\widehat v$（课件 P7）。求得 $\widehat v$ 后，按投影到哪一类投影中心最近作点预测：

$$
\widehat y(x)=\arg\min_{k=1,2}\left\lvert \widehat v^\top x-\widehat v^\top\widehat\mu_k\right\rvert .
\tag{21}
$$

### 3. 多类别情形与降维解释

现在设 $Y$ 有 $d$ 个类别 $\{1,\dots,d\}$，第 $k$ 类样本数为 $n_k=\sum_{i=1}^{n}I_{\{y_i=k\}}$，全部样本的均值记为 $\widehat\mu=\frac1n\sum_{i=1}^{n}x_i$。为分离 $d$ 个类别，需要 $d-1$ 个互相正交的单位投影方向，此时两类散度矩阵推广为

$$
S_B=\sum_{k=1}^{d}n_k(\widehat\mu_k-\widehat\mu)(\widehat\mu_k-\widehat\mu)^\top,
\qquad
S_W=\sum_{k=1}^{d}\sum_{i=1}^{n}(x_i-\widehat\mu_k)(x_i-\widehat\mu_k)^\top I_{\{y_i=k\}} .
\tag{22}
$$

讲义特别注明：当 $d=2$ 时，这里的 $S_B$ 与 (15) 之后的定义相差 $n_1n_2/(n_1+n_2)$ 倍，但不影响 (17) 的最优解（课件 P7）。按同样的推导，$\widehat v_1,\dots,\widehat v_{d-1}$ 应取 $S_W^{-1}S_B$ 最大的 $d-1$ 个特征值对应的特征向量。记 $\widehat V=(\widehat v_1,\dots,\widehat v_{d-1})\in\mathbb R^{p\times(d-1)}$，则任意 $x\in\mathbb R^p$ 的投影为 $\widehat V^\top x\in\mathbb R^{d-1}$，点预测为

$$
\widehat y(x)=\arg\min_{1\le k\le d}\left\lVert \widehat V^\top x-\widehat V^\top\widehat\mu_k\right\rVert .
\tag{23}
$$

可以证明，若进一步假设给定 $Y=k$ 时 $X$ 服从正态分布，则 Fisher 判别分析与第八讲的 LDA 给出相同的决策边界。另一方面，当 $p\gg d$ 时，$\widehat V^\top x$ 把 $p$ 维自变量压缩为 $d-1$ 维，于是该方法也可当作降维方法使用（课件 P8）。

> [!tip] 要点
>
> 主成分分析与 Fisher 判别分析都归结为矩阵的特征向量问题，差别只在所用的矩阵：前者是样本协方差矩阵 $\widehat\Gamma$，后者是 $S_W^{-1}S_B$。**前者的投影方向由方差结构决定，后者的投影方向由类别间的分离程度决定**，于是投影维数也由主成分个数转为由类别数 $d$ 决定。

至此，判别方向的求解从后验概率的比较转成了散度矩阵的广义特征值问题，投影本身同时承担了降维的角色。

## 四、核主成分分析

前述方法都在原自变量空间中作线性投影；当数据呈现非线性结构时，线性投影未必能保留主要变化。图 4 给出两种对照：数据沿直线分布时，第一主成分可以解释 99% 的方差；数据呈环形分布时，第一主成分只能解释 55% 的方差（课件 P9）。因此考虑先把样本作非线性变换，再对变换后的样本做主成分分析。

![线性与非线性数据下的第一主成分](assets/lecture09/kpca-linear-vs-nonlinear.png)

### 1. 非线性变换与核矩阵

设 $\phi:\mathbb R^p\to\mathbb R^d$ 把 $x_1,\dots,x_n\in\mathbb R^p$ 映射为 $\phi(x_1),\dots,\phi(x_n)\in\mathbb R^d$。讲义给出的例子是 $p=2$ 时取 $\phi=(\phi_1,\phi_2)^\top$，其中 $\phi_1(x)=x_1^2$、$\phi_2(x)=x_2^2$；原始环形数据经此变换后表现出线性（图 5，课件 P9）。

![环形数据经平方变换后的散点](assets/lecture09/kpca-nonlinear-transform.png)

不失一般性，可先假设变换后的样本已中心化：

$$
\frac1n\sum_{i=1}^{n}\phi(x_i)=0,
\tag{24}
$$

否则把 $\phi$ 重新定义为原变换减去其样本均值即可。记变换后样本的样本协方差矩阵为

$$
\Sigma=\frac1n\sum_{i=1}^{n}\phi(x_i)\phi(x_i)^\top .
\tag{25}
$$

**核函数**（*kernel function*）$K(\cdot,\cdot):\mathbb R^p\times\mathbb R^p\to\mathbb R$ 由内积定义，即 $K(x,x')=\phi(x)^\top\phi(x')$；由样本得到的**核矩阵**（*kernel matrix*）$K\in\mathbb R^{n\times n}$ 的第 $(i,j)$ 个元素为 $K(x_i,x_j)=\phi(x_i)^\top\phi(x_j)$，因而 $K$ 是半正定矩阵（课件 P9）。也就是说，变换后的点只以内积的形式进入计算，$\phi$ 的具体表达式可以不必显式写出。

### 2. 从特征空间协方差到核矩阵特征值

设 $\Sigma$ 的特征值为 $\lambda_1\ge\cdots\ge\lambda_d\ge0$，相应特征向量为 $v_1,\dots,v_d$。任取非零特征值 $\lambda>0$ 及其特征向量 $v$，由 $\Sigma v=\lambda v$ 得

$$
\frac1n\sum_{i=1}^{n}\phi(x_i)\phi(x_i)^\top v=\lambda v,
\qquad
v=\sum_{i=1}^{n}a_i\phi(x_i),
\quad a_i=\frac{\phi(x_i)^\top v}{n\lambda}.
\tag{26}
$$

因此**特征向量必落在变换后样本张成的空间内**。把 $v=\sum_{j=1}^{n}a_j\phi(x_j)$ 代回 $\Sigma v=\lambda v$，两边左乘 $\phi(x_k)^\top$ 并把内积写成核函数，可得

$$
K^2 a=n\lambda K a,
\qquad a=(a_1,\dots,a_n)^\top .
\tag{27}
$$

令 $\mu=n\lambda$。若 $\mu$ 是 $K$ 的非零特征值、$a$ 是相应特征向量，则 (27) 成立；$K$ 的零特征值可忽略，因为它不会在主成分分析中提供额外信息（课件 P10）。此时 $a$ 尚未归一化，由 $v^\top v=1$ 可得

$$
1=v^\top v=\sum_{i=1}^{n}\sum_{j=1}^{n}a_i a_j K(x_i,x_j)=a^\top K a=\mu\lVert a\rVert^2,
\qquad
\lVert a\rVert=\frac1{\sqrt\mu}.
\tag{28}
$$

当 (24) 不成立时，中心化操作等价于把核矩阵调整为

$$
\widetilde K=K-E_n K-K E_n+E_n K E_n,
\tag{29}
$$

其中 $E_n$ 是所有元素都为 $1/n$ 的 $n\times n$ 矩阵（课件 P11）。

> [!warning] 注意
>
> 式 (26) 中的 $\lambda$ 是特征空间样本协方差矩阵 $\Sigma$ 的特征值，式 (27) 之后的 $\mu$ 是核矩阵的特征值，两者相差 $n$ 倍。相应地，核矩阵的单位特征向量 $u$ 还不是 (26) 中 $v$ 的系数，需按 (28) 缩放为 $a=u/\sqrt{\mu}$；上述推导在 (24) 成立时以 $K$ 为对象，中心化不成立时应以 (29) 的 $\widetilde K$ 代替。

### 3. 算法步骤与常见核函数

综合以上推导，**核主成分分析**（*kernel principal component analysis*, kernel PCA）的步骤如下（课件 P11）。

1. 选取核函数 $K(\cdot,\cdot):\mathbb R^p\times\mathbb R^p\to\mathbb R$。
2. 计算调整后的核矩阵 $\widetilde K=K-E_n K-K E_n+E_n K E_n$。
3. 求 $\widetilde K$ 最大的 $q$ 个特征值 $\mu_1\ge\cdots\ge\mu_q$ 及相应单位特征向量 $u_j=(u_{1j},\dots,u_{nj})^\top$，$j=1,\dots,q$；令 $a_j=u_j/\sqrt{\mu_j}$。
4. 对任意样本点 $x$（样本内或样本外均可），它在第 $j$ 个主成分上的得分为

   $$
   z_j=\sum_{i=1}^{n}a_{ij}K(x,x_i),
   \qquad j=1,\dots,q .
   \tag{30}
   $$

讲义列出的常见核函数如下（课件 P11–P12）。

| 核函数 | $K(x,x')$ |
| :--- | :--- |
| 高斯核函数 | $\exp\left\{-\lVert x-x'\rVert^2/(2\sigma^2)\right\}$ |
| 齐次多项式核函数 | $(x^\top x')^m$，$m$ 为正整数 |
| 非齐次多项式核函数 | $(1+x^\top x')^m$，$m$ 为正整数 |
| 双曲正切函数 | $\tanh(\beta_0+\beta_1 x^\top x')$ |

> [!example] 例：MNIST 手写数字数据
>
> 配套程序 `mnist_kpca.R` 从 `dslabs` 读入 MNIST 数据，取 1000 张训练图像与 1000 张测试图像。程序注释说明，直接在原始像素上拟合需要估计 7860 个参数，因此先降维再分类：一条路径用 `prcomp` 保留 $q=50$ 个主成分，另一条路径用 `kernlab::kpca` 以三次齐次多项式核作核主成分分析；两者都把得分交给 `nnet::multinom` 拟合多分类 Logistic 回归，并以混淆矩阵与正确率比较预测结果。
>
> ```r
> pca_obj <- prcomp(images_train)
> scores_train1 <- predict(pca_obj)[, 1:q]
> kpca_obj <- kpca(images_train, kernel = "polydot",
>                  kpar = list(degree = 3), features = q)
> scores_train2 <- predict(kpca_obj, images_train)
> fit2 <- multinom(y ~ ., data = dat_train2)
> ```

也就是说，核主成分分析把 $\phi$ 的作用全部收拢到内积上：算法只需选定核函数并求解核矩阵的特征值问题，不必在 $\mathbb R^d$ 中逐个计算 $\phi(x_i)$（课件 P11）。

---

## 本讲小结

| 主题 | 关键对象 | 一句话要点 |
| :--- | :--- | :--- |
| 主成分分析 | 样本协方差矩阵 $\widehat\Gamma$、单位方向 $a$ | 最大化投影方差等价于取 $\widehat\Gamma$ 最大特征值的特征向量 |
| 因子分析 | 隐变量 $Z$、因子载荷 $A$、条件协方差 $\Omega$ | 以 $AA^\top+\Omega$ 刻画边际协方差，由 EM 算法交替求期望与最大值 |
| Fisher 判别分析 | $S_B$、$S_W$、$S_W^{-1}S_B$ | 取最大特征值对应的方向，把 $p$ 维投影到 $d-1$ 维后按投影中心判别 |
| 核主成分分析 | 核函数、核矩阵 $\widetilde K$、$\mu=n\lambda$ | 特征空间中的主成分可由核矩阵的特征向量与缩放后的系数得到 |

**贯穿全讲的一条线索**：四种方法都在寻找一组新的低维表示，差别在于用什么矩阵刻画结构。样本协方差矩阵、$AA^\top+\Omega$、$S_W^{-1}S_B$ 与核矩阵分别对应无监督方差、隐变量模型、类别信息与非线性内积，于是低维表示依次由方差、因子解释比例、类别分离程度与核矩阵特征值决定。
