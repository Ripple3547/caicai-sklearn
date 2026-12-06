# 第十讲 嵌入方法介绍

> [!info] 本讲概要
>
> **内容概要**：多维缩放、随机邻域嵌入、推荐系统中的低秩嵌入、词嵌入
>
> **配套程序**：`lecture10_code` 中的 `mnist_tSNE.R`、`movielens_matrix_recovery.R` 与 `word-embedding.py`

| 章节 | 核心问题 |
| :--- | :--- |
| 一、嵌入的含义 | 什么是嵌入，主成分分析与核主成分分析分别保留什么结构 |
| 二、多维缩放 | 怎样由距离矩阵恢复低维坐标，距离近似与 Gram 矩阵近似为何等价 |
| 三、随机邻域嵌入 | 怎样把邻域关系变成概率分布，t-SNE 为什么要换用重尾分布 |
| 四、奇异值分解与低秩嵌入 | 奇异值分解怎样给出最佳低秩逼近与行、列的低维表示 |
| 五、推荐系统中的嵌入 | 用户和商品怎样由少量潜在因子表示，核范数为何产生低秩解 |
| 六、词嵌入 | 词怎样由低维向量表示，跳字模型与负采样在优化什么 |

---

## 一、嵌入的含义

设原始对象 $x_i$ 来自集合 $\mathcal X$，它们可以是网络中的节点、用户、商品或一段文本。**嵌入**（*embedding*）寻找一个映射

$$
x_i\in\mathcal X\ \longmapsto\ z_i\in\mathbb R^q,\qquad i=1,\dots,n .
\tag{1}
$$

新向量 $z_i$ 要尽量保留 $x_i$ 之间某些重要的结构或关系。由于 $\mathcal X$ 不一定是欧氏空间，低维空间 $\mathbb R^q$ 才是后续统计分析可以直接使用的对象。

设样本为 $x_1,\dots,x_n\in\mathbb R^p$，样本协方差矩阵的前 $q$ 个特征向量为 $u_1,\dots,u_q$，记 $U=(u_1,\dots,u_q)\in\mathbb R^{p\times q}$。**主成分分析**（*principal component analysis*, PCA）把 $x_i$ 映射为前 $q$ 个主成分上的得分

$$
z_i=U^\top x_i\in\mathbb R^q .
\tag{2}
$$

由于 $U$ 的列由样本协方差矩阵的最大特征值确定，**主成分分析是一种线性嵌入**：它在所有 $q$ 维线性投影中尽量保留原数据的总方差。

**核主成分分析**（*kernel principal component analysis*, kernel PCA）先通过特征映射 $\phi:\mathbb R^p\to\mathbb R^d$ 把原始数据送入特征空间，再在 $\phi(x_1),\dots,\phi(x_n)$ 上做主成分分析。核函数

$$
K(x_i,x_j)=\langle \phi(x_i),\phi(x_j)\rangle
\tag{3}
$$

是特征空间中样本之间的内积，表示样本相似性。于是核主成分分析并不直接给出原空间中的线性投影，而是用核函数规定相似性，再保留特征空间中的主要方差结构。

也就是说，嵌入的关键在于先指定要保留的结构：主成分分析保留线性投影方差，核主成分分析保留特征空间中的内积结构。后面几种方法依次把这一结构换成距离、邻域概率、低秩乘积与共现关系。

## 二、多维缩放

**多维缩放**（*multidimensional scaling*, MDS）处理的问题是：给定 $x_1,\dots,x_n\in\mathbb R^p$，能否找到 $z_1,\dots,z_n\in\mathbb R^q$（$q<p$），使点间距离尽量保持不变。距离函数 $d$ 需满足非负且仅在同一点取零、对称与三角不等式；由此得到距离矩阵 $D=[d(x_i,x_j)]$，低维坐标则给出 $D'=[d'(z_i,z_j)]$，目标是 $D'\approx D$。

当 $d$ 与 $d'$ 都取欧氏距离时，通常无法做到 $D'=D$。例如三维空间中可以存在四个两两距离相等的点，但映射到二维后，四个点不可能再保持两两等距。

![三维中等距四点无法在二维保持等距](assets/lecture10/mds-distance-preserving.png)

为了把距离条件化为矩阵问题，先对两组点作中心化，即 $\bar x=\frac1n\sum_{i=1}^n x_i=0$、$\bar z=\frac1n\sum_{i=1}^n z_i=0$。记 $X\in\mathbb R^{n\times p}$、$Z\in\mathbb R^{n\times q}$，以及 $B=XX^\top$、$B'=ZZ^\top$。由 $\lVert x_i-x_j\rVert^2=\lVert x_i\rVert^2+\lVert x_j\rVert^2-2x_i^\top x_j$ 可得

$$
D_{ij}^2=B_{ii}+B_{jj}-2B_{ij} .
\tag{4}
$$

中心化给出 $\sum_{j=1}^n B_{ij}=0$ 与 $\sum_{i=1}^n B_{ij}=0$，于是分别对固定的 $i$ 或 $j$ 求和可得

$$
\sum_{j=1}^n D_{ij}^2=nB_{ii}+\operatorname{tr}(B),\qquad
\sum_{i=1}^n D_{ij}^2=nB_{jj}+\operatorname{tr}(B),\qquad
\sum_{i=1}^n\sum_{j=1}^n D_{ij}^2=2n\operatorname{tr}(B).
\tag{5}
$$

记行均值 $r_i=\frac1n\sum_{j=1}^n D_{ij}^2$、列均值 $c_j=\frac1n\sum_{i=1}^n D_{ij}^2$ 与总均值 $\bar D=\frac1{n^2}\sum_{i=1}^n\sum_{j=1}^n D_{ij}^2$。这些量代回 (4) 得

$$
B_{ij}=\frac12\left(r_i+c_j-D_{ij}^2-\bar D\right).
\tag{6}
$$

这就是对平方距离矩阵作双重中心化。由于 $B'$ 与 $D'$ 满足同样的关系，**使 $D'$ 接近 $D$ 等价于使 $B'$ 接近 $B$**。

由 $B'=ZZ^\top$ 有 $\operatorname{rank}(B')\le q$。在这个秩约束下按弗罗贝尼乌斯范数寻找最接近 $B$ 的矩阵，标准结论是保留 $B$ 的前 $q$ 个特征值。设

$$
B=V^\top\Lambda V,\qquad
\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_n),
$$

其中 $V$ 的行向量为单位正交特征向量，$\lambda_1\ge\cdots\ge\lambda_n$。取 $\Lambda'=\operatorname{diag}(\lambda_1,\dots,\lambda_q,0,\dots,0)$；记 $V_q^\top$ 为 $V^\top$ 的前 $q$ 列，$\Lambda_q=\operatorname{diag}(\lambda_1,\dots,\lambda_q)$，则

$$
B'=V^\top\Lambda' V,\qquad
Z=V_q^\top\Lambda_q^{1/2}.
\tag{7}
$$

因为 $B=XX^\top$ 是中心化样本的 Gram 矩阵，这里的 $Z$ 正好是前 $q$ 个主成分得分，所以经典多维缩放在欧氏距离下与主成分分析给出同一组坐标。

> [!warning] 注意
>
> 上述等价关系以 $D$ 来自欧氏距离、样本已中心化为前提。若改用其他距离，$B$ 未必是中心化样本的 Gram 矩阵，此时通常直接最小化压力函数，而不再用特征值分解给出闭式解。

除了欧氏距离，还可以使用其他距离函数：

| 距离 | 定义 |
| :--- | :--- |
| 曼哈顿距离 | $d(x,x')=\lVert x-x'\rVert_1$ |
| 切比雪夫距离 | $d(x,x')=\lVert x-x'\rVert_\infty=\max_{1\le i\le p}\lvert x_i-x_i'\rvert$ |
| 角度距离 | $d(x,x')=\arccos\dfrac{x^\top x'}{\lVert x\rVert\lVert x'\rVert}$ |
| 相关系数距离 | $d(x,x')=1-\operatorname{Corr}(x,x')$ |

还可以允许映射时对距离作单调增变换 $f$：当只关心距离的排序时，可要求 $D'_{ij}\approx f(D_{ij})$，例如 $f(d)=\alpha+\beta d$（$\beta>0$）。对选定的 $f$，定义**压力函数**（*stress function*）

$$
L=\left\{\sum_{1\le i<j\le n}w_{ij}\left[D'_{ij}-f(D_{ij})\right]^2\right\}^{1/2},
\tag{8}
$$

其中 $w_{ij}$ 为给定权重，目标为 $\min_Z L$。

因此，多维缩放把几何上的保距问题化为距离矩阵的逼近问题；在欧氏距离下它有与主成分分析相同的闭式解，在一般距离下则转为压力函数的最小化。

## 三、随机邻域嵌入

**随机邻域嵌入**（*stochastic neighbor embedding*, SNE）不再要求保持全部距离，而是保持每个点周围的邻域结构。固定 $x_i$，用高斯核把 $x_j$ 与它的距离转成条件概率

$$
p_{j\mid i}=
\frac{\exp\left\{-\lVert x_i-x_j\rVert^2/(2\sigma_i^2)\right\}}
{\sum_{k\ne i}\exp\left\{-\lVert x_i-x_k\rVert^2/(2\sigma_i^2)\right\}},
\qquad j\ne i .
\tag{9}
$$

其中 $\sigma_i$ 控制第 $i$ 个点的邻域尺度；$p_{j\mid i}$ 越大，表示 $x_j$ 越可能是 $x_i$ 的近邻。低维坐标 $z_i$ 则用方差 $1/2$ 的正态密度定义相应的条件概率

$$
q_{j\mid i}=
\frac{\exp\left(-\lVert z_i-z_j\rVert^2\right)}
{\sum_{k\ne i}\exp\left(-\lVert z_i-z_k\rVert^2\right)},
\qquad j\ne i .
\tag{10}
$$

若 $Q_i$ 与 $P_i$ 尽可能接近，则低维点之间的邻近关系与原空间一致。

**KL 散度**（*Kullback–Leibler divergence*, KL divergence）给出两个分布之间的距离：

$$
\operatorname{KL}(P_i\parallel Q_i)
=\sum_{j\ne i}p_{j\mid i}\log\frac{p_{j\mid i}}{q_{j\mid i}} .
\tag{11}
$$

取这个方向使目标对高概率邻域在低维被低估更敏感，于是优先保留近邻关系。总目标为

$$
\min_Z L(Z)=\sum_{i=1}^n\operatorname{KL}(P_i\parallel Q_i).
\tag{12}
$$

该目标可用带动量的**梯度下降法**（*gradient descent*）求解：

$$
Z^{(m+1)}
=Z^{(m)}-\eta\frac{\partial L(Z^{(m)})}{\partial Z}
+\alpha(t)\left(Z^{(m)}-Z^{(m-1)}\right),
\tag{13}
$$

其中 $\eta$ 是学习率，$\alpha(t)$ 是动量系数。

带宽 $\sigma_i$ 通常不预先固定，而是对每个 $i$ 调整，使 $P_i$ 的**困惑度**（*perplexity*）相同：

$$
\operatorname{Perp}(P_i)=\prod_{j\ne i}p_{j\mid i}^{-p_{j\mid i}} .
\tag{14}
$$

它衡量点 $i$ 的有效邻居个数，常用取值范围为 5 至 50。

普通随机邻域嵌入能够保持相对近的点之间的距离，但距离较远的点映射到低维后往往被推得过远。**t 分布随机邻域嵌入**（*t-distributed stochastic neighbor embedding*, t-SNE）把低维分布改为自由度为 1 的 $t$ 分布密度：

$$
q_{j\mid i}=
\frac{(1+\lVert z_i-z_j\rVert^2)^{-1}}
{\sum_{k\ne i}(1+\lVert z_i-z_k\rVert^2)^{-1}},
\qquad j\ne i .
\tag{15}
$$

自由度为 1 的 $t$ 分布尾部比高斯分布更厚，给中远距离分配更高概率，从而缓解远点被过度推开的问题。

为简化梯度，t-SNE 进一步在全部点对 $(i,j)$ 上定义联合分布 $P,Q$：

$$
p_{ij}=
\frac{\exp\left\{-\lVert x_i-x_j\rVert^2/(2\sigma^2)\right\}}
{\sum_{l=1}^n\sum_{k\ne l}\exp\left\{-\lVert x_l-x_k\rVert^2/(2\sigma^2)\right\}},
\qquad
q_{ij}=
\frac{(1+\lVert z_i-z_j\rVert^2)^{-1}}
{\sum_{l=1}^n\sum_{k\ne l}(1+\lVert z_l-z_k\rVert^2)^{-1}} .
\tag{16}
$$

目标变为 $\min_Z\operatorname{KL}(P\parallel Q)=\sum_{i=1}^n\sum_{j=1}^n p_{ij}\log(p_{ij}/q_{ij})$，仍用梯度下降求解。

> [!example] 例：MNIST 手写数字
>
> 配套程序 `mnist_tSNE.R` 取 1000 张训练图像，先用 `cmdscale` 分别对欧氏距离与余弦距离作多维缩放，再用 `Rtsne` 取困惑度 10 作二维与三维 t-SNE，并以数字标签给散点上色。
>
> ```r
> D1 <- dist(images_train)
> mds_obj1 <- cmdscale(D1, eig = TRUE, k = 2)
> tsne_obj <- Rtsne(images_train, dims = 2, perplexity = 10)
> ```

因此，随机邻域嵌入把降维从保持距离改为保持邻域概率；t-SNE 的重尾低维分布则处理了远点距离被放大的问题。

## 四、奇异值分解与低秩嵌入

**奇异值分解**（*singular value decomposition*, SVD）适用于任意矩阵 $X\in\mathbb R^{m\times n}$：

$$
X=U\Sigma V^\top,
\tag{17}
$$

其中 $U\in\mathbb R^{m\times m}$ 与 $V\in\mathbb R^{n\times n}$ 为正交矩阵，$\Sigma\in\mathbb R^{m\times n}$ 的对角元素非负且从大到小排列。非零奇异值记为

$$
\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_s>0,
\qquad s=\operatorname{rank}(X).
\tag{18}
$$

$U$ 与 $V$ 的列分别称为左、右奇异向量。由矩阵乘法可得

$$
X=\sum_{i=1}^{s}\sigma_i u_i v_i^\top .
\tag{19}
$$

每一项都是秩一矩阵，于是秩为 $s$ 的矩阵可以理解为 $s$ 个秩一结构之和；如果只有少数奇异值显著不为零，矩阵的信息就集中在少数几个方向上。

令 $U_s=[u_1,\dots,u_s]$、$V_s=[v_1,\dots,v_s]$、$\Sigma_s=\operatorname{diag}(\sigma_1,\dots,\sigma_s)$，紧致形式为 $X=U_s\Sigma_s V_s^\top$。由此

$$
XX^\top=U_s\Sigma_s^2 U_s^\top,
\qquad
X^\top X=V_s\Sigma_s^2 V_s^\top .
\tag{20}
$$

因此 $XX^\top$ 与 $X^\top X$ 的非零特征值都是 $\sigma_1^2,\dots,\sigma_s^2$，对应特征向量分别是 $u_1,\dots,u_s$ 与 $v_1,\dots,v_s$；若 $X$ 本身半正定，则其奇异值分解与特征值分解重合。

只保留前 $r$ 项得到

$$
X_r=\sum_{i=1}^{r}\sigma_i u_i v_i^\top,
\qquad \operatorname{rank}(X_r)\le r .
\tag{21}
$$

标准结论是 $X_r$ 在所有秩不超过 $r$ 的矩阵中使**弗罗贝尼乌斯范数**（*Frobenius norm*）$\lVert\cdot\rVert_F$ 误差最小：

$$
X_r=\arg\min_{\operatorname{rank}(Y)\le r}\lVert X-Y\rVert_F,
\qquad
\lVert X-X_r\rVert_F^2=\sum_{k=r+1}^{s}\sigma_k^2 .
\tag{22}
$$

因此奇异值的衰减速度直接决定低秩逼近的可用程度：前几个奇异值占优时，较小的 $r$ 就能保留主要信息。

把低秩逼近看成嵌入：把 $X$ 的第 $i$ 行写成 $x_i^\top$，令 $V_r=[v_1,\dots,v_r]$。投影到 $V_r$ 的坐标是 $x_i^\top V_r$；按行堆叠为 $XV_r=U_r\Sigma_r$，再用同一组基还原得到 $X_r=(XV_r)V_r^\top$。因此截断奇异值分解给出了各行的 $r$ 维嵌入，并使平方重构误差之和最小；若 $X$ 的各列已中心化，这些行坐标就是前 $r$ 个主成分得分。

还可以把奇异值的权重平均分配给行与列：

$$
P=U_r\Sigma_r^{1/2},
\qquad
Q=V_r\Sigma_r^{1/2},
\qquad
X_r=PQ^\top .
\tag{23}
$$

若 $p_i^\top$ 与 $q_j^\top$ 分别表示 $P,Q$ 的第 $i$ 行与第 $j$ 行，则 $X_{ij}\approx p_i^\top q_j$。下一节把行对应到用户、列对应到商品；评分只观测到一部分时，就直接用已观测评分估计这两组嵌入。

于是，奇异值分解同时给出了低秩逼近与行、列两侧的嵌入，这也解释了它为什么会自然进入推荐系统。

## 五、推荐系统中的嵌入

**推荐系统**（*recommender system*）中的原始对象不是欧氏向量，而是用户与商品。设共有 $m$ 个用户和 $n$ 个商品，$M_{ij}$ 表示用户 $i$ 对商品 $j$ 的评分，观测集合为 $\Omega=\{(i,j):M_{ij}\text{ 被观测}\}$；实际数据中 $\Omega$ 往往只覆盖矩阵的一小部分。

![电影评分矩阵](assets/lecture10/movie-rating-matrix.png)

### 1. 矩阵分解

基本假设是用户偏好与商品属性可由少数**潜在因子**（*latent factors*）描述。给用户 $i$ 一个向量 $p_i\in\mathbb R^r$，给商品 $j$ 一个向量 $q_j\in\mathbb R^r$，预测评分为

$$
X_{ij}=p_i^\top q_j,
\qquad
X=PQ^\top,
\qquad
\operatorname{rank}(X)\le r .
\tag{24}
$$

这种**矩阵分解**（*matrix factorization*）既可看成低秩矩阵估计，也可看成嵌入：用户 $i\mapsto p_i$，商品 $j\mapsto q_j$。常见估计问题为

$$
\min_X\sum_{(i,j)\in\Omega}(M_{ij}-X_{ij})^2
+\lambda\operatorname{rank}(X),
\qquad \lambda>0 .
\tag{25}
$$

其中 $\lambda$ 控制潜在因子个数所带来的复杂度。若 $p_i^\top q_j$ 较大，说明用户与商品在潜在特征上较匹配；两个商品之间可用余弦相似度

$$
\cos(q_j,q_k)=\frac{q_j^\top q_k}{\lVert q_j\rVert\lVert q_k\rVert}
\tag{26}
$$

比较相似性。每一维不必有预先规定的含义，有用信息通常编码在整向量的联合结构中。

> [!warning] 注意
>
> 秩罚项中的 $\operatorname{rank}(X)$ 对矩阵元素既不连续也不凸，直接优化困难。核范数松弛就是为绕开这一点而引入的，它把“非零奇异值的个数”换成“奇异值之和”。

### 2. 核范数松弛

秩等于非零奇异值的个数，相当于对奇异值向量取 $L_0$ 范数；与 *lasso* 类似，可改用 $L_1$ 范数作**凸松弛**（*convex relaxation*）。定义**核范数**（*nuclear norm*）

$$
\lVert X\rVert_*=\sum_i\sigma_i(X).
\tag{27}
$$

于是 (25) 松弛为

$$
\min_{X\in\mathbb R^{m\times n}}
\sum_{(i,j)\in\Omega}(X_{ij}-M_{ij})^2
+\lambda\lVert X\rVert_* .
\tag{28}
$$

同时定义**谱范数**（*spectral norm*）$\lVert X\rVert_2=\sigma_1(X)$。二者互相对偶：

$$
\lVert X\rVert_*=\max_{\lVert Y\rVert_2\le 1}\langle X,Y\rangle,
\qquad
\langle X,Y\rangle=\operatorname{tr}(X^\top Y).
\tag{29}
$$

利用对偶性，(28) 可以写成关于 $X,Y$ 的极大极小问题；再对 $Y$ 一侧取对偶，得到**半正定规划**（*semidefinite programming*, SDP）形式：

$$
\min_{X,W_1,W_2}\ \frac12\left\{\operatorname{tr}(W_1)+\operatorname{tr}(W_2)\right\}
\tag{30}
$$

$$
\text{s.t.}\quad
X_{ij}=M_{ij},\ (i,j)\in\Omega,
\qquad
\begin{pmatrix}
W_1 & X\\
X^\top & W_2
\end{pmatrix}\succeq 0 .
$$

其中 $W_1\in\mathbb R^{m\times m}$、$W_2\in\mathbb R^{n\times n}$，$\succeq 0$ 表示半正定。这给出了矩阵恢复的一条凸优化路径。

### 3. 奇异值阈值化

核范数为何会产生低秩解？先看所有元素都观测到的简化问题

$$
\widehat X=\arg\min_X\frac12\lVert M-X\rVert_F^2+\lambda\lVert X\rVert_* .
\tag{31}
$$

设 $M=U\operatorname{diag}(\sigma_1,\dots,\sigma_s)V^\top$，其解为

$$
\widehat X=U\operatorname{diag}\{(\sigma_i-\lambda)_+\}V^\top .
\tag{32}
$$

也就是说，**软阈值化**（*soft thresholding*）把每个奇异值映射为 $(\sigma_i-\lambda)_+$，较小的奇异值直接变为零，从而自动得到低秩矩阵。这与 *lasso* 缩减回归系数的作用相同，只是这里缩减的是奇异值。

对部分观测的矩阵补全问题，可以把“按观测误差修正矩阵”与“对奇异值作阈值化”交替进行，这构成**奇异值阈值化**（*singular value thresholding*, SVT）算法的基本思想。将松弛问题改写为

$$
\min_{X\in\mathbb R^{m\times n}}\ \tau\lVert X\rVert_*+\frac12\lVert X\rVert_F^2,
\qquad
\text{s.t.}\quad X_{ij}=M_{ij},\ (i,j)\in\Omega .
\tag{33}
$$

拉格朗日乘子法给出迭代

$$
X^{(k)}=D_\tau\left(Y^{(k-1)}\right),
\qquad
Y^{(k)}=Y^{(k-1)}+\delta_k P_\Omega\left(M-X^{(k)}\right),
\tag{34}
$$

其中 $P_\Omega(A)_{ij}=A_{ij}$ 当 $(i,j)\in\Omega$，否则为 0；$D_\tau$ 对 $Y=U\operatorname{diag}(\sigma_1,\dots,\sigma_k)V^\top$ 的作用为

$$
D_\tau(Y)=U\operatorname{diag}\{(\sigma_i-\tau)_+\}V^\top .
\tag{35}
$$

因此每轮先根据已观测误差修正 $Y$，再用 $D_\tau$ 去掉较小奇异值，抑制细小扰动。

> [!example] 例：MovieLens 评分矩阵补全
>
> 配套程序 `movielens_matrix_recovery.R` 随机隐藏 10% 的已知评分，分别用 `filling::fill.SVT` 与 `softImpute` 补全，再在被隐藏的评分上计算 RMSE。
>
> ```r
> fill1 <- fill.SVT(MM)
> fit1 <- softImpute(MM, rank.max = 1, lambda = lambda_seq[k], type = "als")
> ```

### 4. 低秩矩阵的恢复条件

低秩并不意味着一定可以从少量观测中恢复矩阵。若矩阵只有一个非零元素且该元素未被观测，那么无论矩阵秩多低，都无法从其余全零的观测中判断它的存在；相反，$M_2=\mathbf 1_m\mathbf 1_n^\top$ 虽然秩也为 1，但信息均匀分散在整个矩阵中，随机观测少量元素就能获得更多整体结构。因此还需要低秩结构不过度集中在少数坐标上。

设秩为 $r$ 的矩阵 $M=U\Sigma V^\top$，其中 $U\in\mathbb R^{m\times r}$、$V\in\mathbb R^{n\times r}$。常用的**相干性**（*coherence*）条件要求

$$
\max_{1\le i\le m}\lVert U^\top e_i\rVert_2^2\le\frac{\mu r}{m},
\qquad
\max_{1\le j\le n}\lVert V^\top e_j\rVert_2^2\le\frac{\mu r}{n},
\tag{36}
$$

其中 $e_i,e_j$ 是相应空间的标准基向量。$\mu$ 越小，奇异向量越分散；$\mu$ 越大，信号越集中在少数坐标上。秩为 $r$ 的 $m\times n$ 矩阵约有 $r(m+n-r)$ 个自由度，若观测数 $|\Omega|$ 远小于这个数量，通常不可能唯一恢复矩阵。

在适当的随机采样与**非相干性**（*incoherence*）条件下，经典矩阵补全理论表明，核范数方法可以用远少于 $mn$ 的观测恢复低秩矩阵；所需样本量通常与 $r(m+n)$ 同阶，再乘以依赖维数与相干性的对数因子。

因此，推荐系统中的嵌入把用户与商品放进同一个低秩空间；核范数提供可求解的凸松弛，相干性条件则说明何种低秩结构才可能被部分观测确定。

## 六、词嵌入

文本数据提供了另一个例子。词本身不是 $\mathbb R^p$ 中的连续向量，但统计学习要求数值表示。设词典大小为 $V$，**独热编码**（*one-hot encoding*）把第 $j$ 个词表示为

$$
e_j=(0,\dots,0,1,0,\dots,0)^\top\in\mathbb R^V .
\tag{37}
$$

它有两个问题：词典很大时向量维度高且稀疏；任意两个不同词满足

$$
e_i^\top e_j=0,
\qquad
\lVert e_i-e_j\rVert=\sqrt2 ,
\tag{38}
$$

因此独热表示本身无法反映语义相似程度。**词嵌入**（*word embedding*）学习映射 $w\mapsto z_w\in\mathbb R^d$，使语义或用法相近的词在嵌入空间中相近。

### 1. [[跳字模型]]

基本思想是：经常出现在相似上下文中的词通常具有相近语义。对每个中心词 $w$，观察其前后一定窗口内出现的上下文词 $c$，用共现关系学习向量。以 Word2Vec 中的**跳字模型**（*skip-gram*）为例，每个词有两个 $d$ 维向量：**中心词向量**（*center word vector*）$u_w$ 用于给候选上下文词打分，**上下文词向量**（*context word vector*）$v_c$ 作为预测目标的参数。内积 $u_w^\top v_c$ 越大，模型越认为 $c$ 出现在 $w$ 附近。

把两组向量按行排成 $U,V\in\mathbb R^{V\times d}$，所有词对的打分组成 $UV^\top$，其秩最多为 $d$；这与上一节的低秩打分矩阵形式相同。通过 **softmax 函数**（*softmax*）得到条件概率

$$
P(c\mid w)=
\frac{\exp(u_w^\top v_c)}
{\sum_{c'=1}^{V}\exp(u_w^\top v_{c'})}.
\tag{39}
$$

记 $C$ 为从文本中提取的中心词—上下文词对序列，同一词对的重复出现分别计入。训练最大化

$$
\sum_{(w,c)\in C}\log P(c\mid w)
\tag{40}
$$

来学习所有词的嵌入。

### 2. 负采样

当词表很大时，softmax 的分母需要对所有候选词打分，计算代价高。**负采样**（*negative sampling*）把任务改成区分真实词对与随机构造的词对：从真实词对 $(w,c)$ 出发，按噪声分布抽取 $K$ 个词 $c_1^-,\dots,c_K^-$，最大化

$$
\log\sigma(u_w^\top v_c)
+\sum_{k=1}^{K}\log\sigma\left(-u_w^\top v_{c_k^-}\right),
\qquad
\sigma(t)=\frac1{1+e^{-t}} .
\tag{41}
$$

该目标鼓励真实共现词对有较大的内积、随机负样本有较小的内积。负样本是相对于当前训练步骤而言的，抽到的词也可能在语料其他位置与 $w$ 共现。

### 3. 应用

训练后通常取中心词向量作为词嵌入，即 $z_w=u_w$。两个词的相似度可用余弦相似度 $\cos(z_w,z_{w'})=z_w^\top z_{w'}/(\lVert z_w\rVert\lVert z_{w'}\rVert)$ 衡量。更重要的是，文本经词嵌入后变成普通高维向量数据，可继续用于分类、聚类、回归与检索。

经典 Word2Vec 为每个词学习一个固定向量，同一个词在不同句子中的表示相同。现代语言模型进一步学习**上下文嵌入**（*contextual embedding*）：

$$
(w_1,\dots,w_T)\ \longrightarrow\ (h_1,\dots,h_T),
\tag{42}
$$

其中 $h_t$ 同时取决于第 $t$ 个词和整个上下文，因此同一个词在不同句子中可以有不同向量。

> [!example] 例：《西游记》词嵌入
>
> 配套程序 `word-embedding.py` 从 Project Gutenberg 获取原文，繁体转简体并去掉回目后用 Jieba 分词，并把“孙悟空”“唐僧”“猪八戒”等人物名加入词典；预处理后得到 423 678 个词次，为至少出现 5 次的词建立 40 维向量，词表大小为 7 558。
> 以窗口半径 2 构造中心词—上下文词对，每个正例抽 5 个负样本，负样本权重与词频的 0.75 次方成正比，训练 15 轮。程序输出“孙悟空”等词的最近邻，并把 40 维向量用多维缩放降到二维作图。
>
> ```python
> model = Word2Vec(sentences, sg=1, vector_size=40, window=2,
>                  min_count=5, negative=5, ns_exponent=0.75,
>                  epochs=15)
> ```

因此，词嵌入把离散词项转化为低维连续向量，其核心仍是用可观测的共现结构约束一个低秩的打分矩阵。

---

## 本讲小结

| 主题 | 关键对象 | 一句话要点 |
| :--- | :--- | :--- |
| 嵌入 | 映射 $x_i\mapsto z_i$ | 先指定要保留的结构，再把对象送入低维空间 |
| 多维缩放 | 距离矩阵 $D$、Gram 矩阵 $B$、压力函数 $L$ | 欧氏距离下由双重中心化化为特征值问题，一般距离下最小化压力函数 |
| 随机邻域嵌入 | 条件概率 $P,Q$、KL 散度、困惑度 | 把邻域结构转成概率分布，t-SNE 用重尾分布缓解远点过度分离 |
| 奇异值分解 | 奇异值 $\sigma_i$、截断矩阵 $X_r$、$P=U_r\Sigma_r^{1/2}$ | 前 $r$ 个奇异三元组给出最佳低秩逼近与行、列嵌入 |
| 推荐系统 | 观测集合 $\Omega$、核范数、奇异值阈值化、相干性 | 用户与商品由潜在因子内积匹配，核范数软阈值化产生低秩解 |
| 词嵌入 | 独热编码、$U,V$、softmax、负采样 | 用共现关系学习低维词向量，负采样降低大词表下的计算代价 |

**贯穿全讲的一条线索**：无论原始对象是向量、距离、用户商品还是词，嵌入都先选定一种可观测的关系结构，再把它写成低维坐标上的近似问题；距离矩阵、Gram 矩阵、邻域概率、低秩乘积与打分矩阵，分别给出了不同关系下的可优化形式。
