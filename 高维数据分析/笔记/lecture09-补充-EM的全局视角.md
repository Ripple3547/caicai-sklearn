# 补充：EM 算法的全局视角

> [!info] 这篇笔记解决什么问题
>
> [[高维数据分析/笔记/lecture09-笔记]] 的第二节给出了因子分析的 EM 迭代公式 (10)–(13)：E-步骤算 $\widehat\mu_i,\widehat\Gamma$，M-步骤解出 $\widetilde b,\widetilde A,\widetilde\Omega$，然后交替。但这套流程**只说明了"算什么"，没有说明"为什么这样交替一定有效"**。
>
> 本文补上全局视角：EM 不是直接最大化观测似然，而是在对 $(\text{隐变量后验 }q,\ \text{参数 }\theta)$ 这一对对象做**坐标上升**；每一步都在当前点构造一个与观测似然**相切的下界**，再把这个下界推到最高点。由此可以推出 EM 的三条典型性质：只保证单调不保证全局最优、受识别性影响、线性收敛。
>
> **前置**：因子模型 (3)、边际协方差 (7)、后验分布 (8)、对数似然 (9)、完整对数似然 (10)。本文公式独立编号为 (E1)–(E9)，与讲义编号不冲突。

---

## 0. 符号表

先把符号固定下来，后面每一步都只用到这几个量。

| 记号 | 含义 | 维度 |
| :--- | :--- | :--- |
| $x=(x_1,\dots,x_n)$ | **观测数据**，即实际看到的东西 | 每个 $x_i\in\mathbb R^p$ |
| $z=(z_1,\dots,z_n)$ | **隐变量**，即因子得分，永远看不到 | 每个 $z_i\in\mathbb R^q$ |
| $\theta=(b,A,\Omega)$ | 待估参数 | — |
| $p(x,z\mid\theta)$ | **完整数据**的联合密度 | — |
| $p(x\mid\theta)=\int p(x,z\mid\theta)\,dz$ | **观测数据**的边际密度，隐变量被积掉了 | — |
| $\ell_X(\theta)=\log p(x\mid\theta)$ | 观测对数似然，**真正想最大化的东西** | 标量 |
| $\ell_{X,Z}(\theta)=\log p(x,z\mid\theta)$ | 完整对数似然，即讲义 (10) | 标量 |
| $q(z)$ | 一个**我们自己随便挑**的、$z$ 的任意密度 | — |

关键区别只有一处：$\ell_X$ 里 $z$ 被积分积掉了，$\ell_{X,Z}$ 里 $z$ 是已知的。

---

## 1. 为什么必须换成下界

### 1.1 困难的真正来源是"对积分取对数"

因子模型里 $X\mid Z\sim N(b+AZ,\Omega)$、$Z\sim N(0,I)$，所以

$$
p(x_i\mid\theta)=\int_{\mathbb R^q} \underbrace{p(x_i\mid z_i,\theta)}_{\text{一个正态}}\ \underbrace{p(z_i)}_{\text{另一个正态}}\ dz_i .
$$

这个积分能算出来，结果就是讲义 (7) 的 $N(b,\,AA^\top+\Omega)$。麻烦在下一步：取对数后

$$
\ell_X(\theta)=-\frac n2\log\det(AA^\top+\Omega)-\frac12\sum_{i=1}^n (x_i-b)^\top(AA^\top+\Omega)^{-1}(x_i-b)+\text{常数},
$$

也就是讲义 (9)。要最大化它，得同时对付 $AA^\top+\Omega$ 的**行列式**和**逆**，而 $A$ 与 $\Omega$ 在 $AA^\top+\Omega$ 里是纠缠在一起的，对 $A$ 求导得不到闭式解。这就是讲义说"$A$ 与 $\Omega$ 的极大似然估计很难直接求出"的具体含义。

对比一下 $\ell_{X,Z}$：一旦 $z_i$ 被当成已知数据，模型就退化成 $p$ 个独立的线性回归 $x_i-b-Az_i\sim N(0,\Omega)$，$\Omega$ 还是对角的，于是 $A$ 的最小二乘解、$\Omega$ 的残差方差都有闭式。

**所以思路是：想办法把"对 $\ell_X$ 求极大"换成"对 $\ell_{X,Z}$ 求极大"，代价是 $z$ 不知道。**

### 1.2 引入辅助密度 $q$，用 Jensen 造下界

既然 $z$ 不知道，就给它一个**猜测的分布** $q(z)$（先别管它从哪来，任何密度都行）。把 $p(x\mid\theta)$ 写成对一个"$1$"的积分：

$$
p(x\mid\theta)=\int p(x,z\mid\theta)\,dz=\int q(z)\,\frac{p(x,z\mid\theta)}{q(z)}\,dz=E_q\!\left[\frac{p(x,z\mid\theta)}{q(z)}\right].
$$

现在外面套 $\log$。$\log$ 是**凹函数**，由 Jensen 不等式 $\log E[Y]\ge E[\log Y]$：

$$
\ell_X(\theta)=\log E_q\!\left[\frac{p(x,z\mid\theta)}{q(z)}\right]\ \ge\ E_q\!\left[\log\frac{p(x,z\mid\theta)}{q(z)}\right].
$$

右边拆成两项：

$$
\boxed{\ \mathrm{ELBO}(\theta,q)\ :=\ E_q\big[\ell_{X,Z}(\theta)\big]+H(q)\ }\qquad H(q)=-E_q[\log q(z)] .
\tag{E1}
$$

第一项是**完整对数似然在猜测分布 $q$ 下的平均值**，第二项是 $q$ 的**熵**，只跟 $q$ 有关、跟 $\theta$ 无关。

一句话：$\mathrm{ELBO}$ 只用到 $\ell_{X,Z}$（好算的那一个）和 $q$ 的熵，却永远是 $\ell_X$ 的下界。

### 1.3 下界和真值差多少？差一个 KL

用 $p(x,z\mid\theta)=p(z\mid x,\theta)\,p(x\mid\theta)$ 把 $\ell_{X,Z}$ 拆开，再对 $q$ 取期望：

$$
E_q[\ell_{X,Z}]=E_q\big[\log p(z\mid x,\theta)\big]+\ell_X(\theta).
$$

代回 (E1)：

$$
\mathrm{ELBO}(\theta,q)=\ell_X(\theta)+\underbrace{E_q\!\left[\log\frac{q(z)}{p(z\mid x,\theta)}\right]}_{\mathrm{KL}(q\,\|\,p(z\mid x,\theta))\ \ge\ 0}.
$$

整理即

$$
\ell_X(\theta)=\mathrm{ELBO}(\theta,q)+\mathrm{KL}\big(q\,\|\,p(z\mid x,\theta)\big).
\tag{E2}
$$

这就是全局视角的核心等式，值得逐字读：

- $\ell_X$ 是**固定的**（给定 $\theta$ 就是一个数），$\mathrm{ELBO}$ 是它的下界，缺口恰好是 $q$ 与**真实后验** $p(z\mid x,\theta)$ 的 KL 距离。
- $\mathrm{KL}\ge0$，等号**当且仅当** $q=p(z\mid x,\theta)$。
- 所以：**给定 $\theta$，把 $q$ 取成后验，下界就与 $\ell_X$ 完全贴合（相切）；$q$ 取别的，下界就严格低于 $\ell_X$。**

### 1.4 "相切"为什么重要

因为这意味着我们有了一个**可控的替代品**：$\mathrm{ELBO}(\theta,q)$ 比 $\ell_X$ 好算（它只用 $\ell_{X,Z}$），而且在 $q$ 取后验的那一点上它与 $\ell_X$ **数值相等**。于是可以不去碰 $\ell_X$，只在 ELBO 上爬山；只要保证每次爬山时下界是"贴着"的，爬升就不会是假象。

---

## 2. 两步各自在最大化什么

### 2.1 先注意一件容易被忽略的事：$\ell_X$ 里根本没有 $q$

$q$ 是我们为了造下界**自己塞进去的辅助变量**，不是模型的一部分。所以 $\mathrm{ELBO}(\theta,q)$ 有两个自变量，而 $\ell_X(\theta)$ 只有一个。这就自然给出一个策略：**轮流对两个自变量各自求极大**（坐标上升）。

- 固定 $\theta$，对 $q$ 求极大 → E-步骤
- 固定 $q$，对 $\theta$ 求极大 → M-步骤

### 2.2 E-步骤 = 对 $q$ 求极大，解就是后验

$$
q^{(m)}=\arg\max_q \mathrm{ELBO}(\theta^{(m)},q).
$$

由 (E2)，$\theta$ 固定时 $\mathrm{ELBO}=\ell_X(\theta^{(m)})-\mathrm{KL}(q\,\|\,\text{后验})$，所以最大化等价于让 KL 最小，唯一解是

$$
q^{(m)}(z)=p(z\mid x,\theta^{(m)}).
$$

**这一步不需要任何数值优化**，因为因子模型的后验有闭式解。具体地，样本独立 $\Rightarrow$ 后验对 $i$ 可分解 $p(z\mid x,\theta)=\prod_i p(z_i\mid x_i,\theta)$，而每个 $p(z_i\mid x_i,\theta)$ 是正态，由讲义 (8) 给出：

$$
z_i\mid x_i \sim N(\widehat\mu_i,\ \widehat\Gamma),\qquad
\widehat\mu_i=(I+\widehat A^\top\widehat\Omega^{-1}\widehat A)^{-1}\widehat A^\top\widehat\Omega^{-1}(x_i-\widehat b),
$$

$$
\widehat\Gamma=(I+\widehat A^\top\widehat\Omega^{-1}\widehat A)^{-1}.
\tag{E3}
$$

这正是讲义 (11)。两点值得强调：

1. **$\widehat\Gamma$ 与 $i$ 无关**，因为 $\operatorname{Cov}(Z\mid X)$ 不含 $X$，所以 $n$ 个样本共用同一个协方差，只有均值 $\widehat\mu_i$ 逐样本不同。
2. 所以"后验"这个无穷维的对象，被压缩成了**两个充分统计量**：$\widehat\mu_i$（$n$ 个 $q$ 维向量）和 $\widehat\Gamma$（一个 $q\times q$ 矩阵）。E-步骤要存的就是这些。

此时下界是紧的：$\mathrm{ELBO}(\theta^{(m)},q^{(m)})=\ell_X(\theta^{(m)})$。

### 2.3 M-步骤 = 对 $\theta$ 求极大，熵项自动消失

$$
\theta^{(m+1)}=\arg\max_\theta \mathrm{ELBO}(\theta,q^{(m)}).
$$

因为 $H(q^{(m)})$ 不含 $\theta$，这一项在求极大时是常数，可以扔掉，于是只剩

$$
Q(\theta\mid\theta^{(m)}):=E_{q^{(m)}}\big[\ell_{X,Z}(\theta)\big]
=\int q^{(m)}(z)\,\ell_{X,Z}(\theta)\,dz .
\tag{E4}
$$

这就是讲义里"把 (10) 中的 $S$ 换成它在后验下的期望"的来源。为什么只换 $S$？看 (10)：

$$
\ell_{X,Z}=-\frac n2\log\det\Omega-\frac12\operatorname{tr}(S\Omega^{-1})+C,\qquad S=\sum_{i=1}^n(x_i-b-Az_i)(x_i-b-Az_i)^\top .
$$

$z$ 只通过 $S$ 进入 $\ell_{X,Z}$，而 $S$ 对 $z_i$ 是**二次的**。所以取期望时只需要 $z_i$ 的一阶、二阶矩：

$$
E(z_i\mid x_i)=\widehat\mu_i,\qquad E(z_iz_i^\top\mid x_i)=\widehat\mu_i\widehat\mu_i^\top+\widehat\Gamma
\tag{E5}
$$

（第二式就是 $\operatorname{Cov}+\text{均值外积}$）。代进去就得到讲义 (12) 的 $\widehat E(S\mid x)$。**注意 $\widehat\Gamma$ 这一项不能丢**：它代表"$z_i$ 的真实值在 $\widehat\mu_i$ 附近还有抖动"，丢掉就等于假装后验没有不确定性，估计会有偏。

有了 $\widehat E(S\mid x)$，$Q$ 就是 $b,A,\Omega$ 的普通二次型加对数行列式，对 $A$ 求导得到的是**加权最小二乘**：

$$
\widetilde A=\Big\{\sum_i (x_i-\bar x)\widehat\mu_i^\top\Big\}\Big\{\sum_i(\widehat\mu_i\widehat\mu_i^\top+\widehat\Gamma)\Big\}^{-1},
\tag{E6}
$$

即"以 $\widehat\mu_i$ 为自变量、$x_i-\bar x$ 为因变量回归"，分母里的 $\widehat\Gamma$ 是对隐变量不确定性的修正；$\widetilde\Omega$ 是残差协方差取对角。这就是讲义 (13)。

### 2.4 单调性：把链条每一项对上号

$$
\ell_X(\theta^{(m+1)})\ \ge\ \mathrm{ELBO}(\theta^{(m+1)},q^{(m)})\ \ge\ \mathrm{ELBO}(\theta^{(m)},q^{(m)})\ =\ \ell_X(\theta^{(m)}).
\tag{E7}
$$

- **第一个 $\ge$**：(E2) 的恒等式，$\ell_X=\mathrm{ELBO}+\mathrm{KL}$，KL $\ge0$。这里 $q^{(m)}$ 已经不是 $\theta^{(m+1)}$ 下的后验了，所以下界是松的。
- **第二个 $\ge$**：M-步骤的定义——$\theta^{(m+1)}$ 就是让 $\mathrm{ELBO}(\cdot,q^{(m)})$ 取最大的那个 $\theta$。
- **最后的 $=$**：E-步骤把下界拉紧，$q^{(m)}$ 恰是 $\theta^{(m)}$ 下的后验。

合起来就是 $\ell_X$ 单调不减。**这条链只用了"E 步取后验、M 步取极大"这两个事实，没有用正态性、没有用对角 $\Omega$**，所以它对任何 EM 都成立。

### 2.5 几何图像：EM 是 MM 算法

把 $\ell_X(\theta)$ 想成一条曲线。第 $m$ 次迭代时：

1. **E-步骤**：在 $\theta^{(m)}$ 处造一个下界曲面 $\mathrm{ELBO}(\cdot,q^{(m)})$，它与 $\ell_X$ **在该点相切**（值相等）。
2. **M-步骤**：跳到这个下界曲面的最高点 $\theta^{(m+1)}$。因为下界处处不超过 $\ell_X$，所以新点上的 $\ell_X$ 不低于旧点。
3. 回到 1，在新点重新造一个相切的下界。

"在当前点造相切下界、再爬到下界顶点"这一类算法叫 **minorize–maximize（MM）**，EM 是它的特例。这也解释了 EM 的两个典型性质：

- **只保证单调，不保证全局最优**：每次只爬到当前下界的顶点，下界是多峰的，所以收敛到的是驻点，初值敏感。
- **收敛是线性的（不是二次的）**：越接近最优点，相切下界与 $\ell_X$ 的差距越小，可爬的高度越小，步长自动缩短。速率由"缺失信息比例" $I_{\text{obs}}=I_{\text{com}}-I_{\text{miss}}$ 决定；因子分析里隐变量承担了大部分方差，缺失信息多，所以 EM 偏慢。

### 2.6 把两套说法对照一下

| 全局视角的说法 | 讲义 (10)–(13) 的说法 |
| :--- | :--- |
| $q(z)$ 取后验 $p(z\mid x,\theta)$ | 由 (8) 算 $\widehat\mu_i,\widehat\Gamma$ |
| $E_q[\ell_{X,Z}]$，即 $Q(\theta\mid\theta^{(m)})$ | 把 (10) 的 $S$ 换成 $\widehat E(S\mid x)$，即 (12) |
| $\arg\max_\theta Q$ | (13) 的 $\widetilde b,\widetilde A,\widetilde\Omega$ |

两套说法是同一件事：**讲义在算"期望"，全局视角在说"这个期望恰好就是 ELBO 里对 $\theta$ 求极大的那一半"**。全局视角多给的信息是：为什么这样交替就一定单调上升（因为有 KL $\ge0$ 这个缺口），以及为什么 E-步骤必须是后验而不能是别的分布（否则下界不紧，M-步骤爬的高度是虚假的）。

---

## 3. 由全局视角推出的三条结论

### 3.1 识别性：似然面上有平坦方向

$A\to AR$（$R$ 为任意 $q\times q$ 正交矩阵）给出同一个 $AA^\top$，于是 $\ell_X$ 沿这些方向**完全不变**。EM 收敛到的只是等价类中的一点，所以载荷本身不可解释，必须再旋转（`factanal` 默认 varimax）或加约束。这也是讲义 (13) 的解不唯一、但 (6) 的解释比例 $\eta_k$ 在正交旋转下不变的原因。

### 3.2 与 PCA 的接口

当 $\Omega=\sigma^2 I$ 且 $\sigma^2\to 0$ 时，$\widetilde A$ 的列张成的子空间趋于样本协方差前 $q$ 个特征向量张成的子空间，即 PCA 的方向。于是第一节与第二节在极限意义下衔接：**因子分析是"带噪声的、有模型的 PCA"，PCA 是它的退化特例。**

### 3.3 统一性

从全局视角看，因子分析、高斯混合、缺失数据、变分自编码器是同一件事——**观测数据只是完整数据的一部分信息，E-步骤补全，M-步骤用补全后的数据做闭式估计**。差别只在"补全"用的是精确后验（EM）还是近似分布（变分推断，此时 (E2) 的 KL 不为零，下界不紧，得到的是有偏但可扩展的估计）。

---

## 回到讲义

| 讲义中的位置 | 本文对应 |
| :--- | :--- |
| (9) 观测对数似然难解 | 1.1 |
| (11) E-步骤 | 2.2、2.6 |
| (12) 把 $S$ 换成期望 | 2.3、2.6 |
| (13) M-步骤闭式解 | 2.3、2.6 |
| 迭代为何有效 | 1.3、2.4、2.5 |
