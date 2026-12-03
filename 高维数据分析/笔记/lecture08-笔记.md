# 第八讲 分类问题选讲

> [!info] 本讲概要
>
> **内容概要**：LDA、QDA、朴素贝叶斯、高维分类方法、集成方法
>
> **配套程序**：`lecture08_code` 中的模拟实验、FIFA 18、Leukemia、Influenza 与 Heart disease 示例

| 章节 | 核心问题 |
| :--- | :--- |
| 一、线性判别分析 | 各类别共享协方差矩阵时，如何由类条件分布得到线性决策边界 |
| 二、二次判别分析 | 允许各类别有不同协方差矩阵后，判别函数与决策边界如何变化 |
| 三、朴素贝叶斯 | 条件独立假设如何把联合分布估计分解为逐变量估计 |
| 四、高维分类方法 | 完全可分或协方差矩阵不可逆时，正则化如何使估计重新可行 |
| 五、集成方法 | 提升、装袋与堆叠分别以什么方式组合多个预测算法 |

---

## 一、线性判别分析

### 1. 从类条件分布到后验概率

分类问题不仅关心类别如何取决于自变量，也可以反向刻画不同类别下自变量的分布。设有 $p$ 个连续自变量 $X_1,\dots,X_p$，记 $X=(X_1,\dots,X_p)^\top$；因变量 $Y$ 有 $d$ 个类别 $\{1,\dots,d\}$，第 $k$ 类出现的概率为 $\omega_k$，且 $\sum_{k=1}^{d}\omega_k=1$。给定 $Y=k$ 时，$X$ 的密度函数记为 $f_k(x)$。**分类器**（*classifier*）要解决的问题，就是由观测到的 $X=x$ 给出 $Y$ 的预测。

根据贝叶斯定理，给定 $X=x$ 后，第 $k$ 类的后验概率为

$$
p_k(x)=P(Y=k\mid X=x)
=\frac{\omega_k f_k(x)}{\sum_{\ell=1}^{d}\omega_\ell f_\ell(x)},
\qquad k=1,\dots,d.
\tag{1}
$$

于是，点预测可以取后验概率最大的类别，即 $\widetilde y(x)=\arg\max_{1\le k\le d}p_k(x)$。这一规则把类别先验概率 $\omega_k$ 与类条件密度 $f_k(x)$ 结合起来：前者描述类别原本出现的可能性，后者描述观测 $x$ 在各类别下出现的可能性（课件 P1）。

### 2. 共同协方差矩阵与线性判别函数

进一步假设各类别内部均服从正态分布，且共享同一个协方差矩阵：给定 $Y=k$ 时，$X\sim N(\mu_k,\Sigma)$，其中 $\mu_k\in\mathbb R^p$，$\Sigma\in\mathbb R^{p\times p}$。把正态密度代入 (1) 并取对数后，凡是不含类别下标 $k$ 的项都不影响各类别之间的大小比较，因此只需保留

$$
\delta_k(x)
=\log\omega_k+\mu_k^\top\Sigma^{-1}x
-\frac12\mu_k^\top\Sigma^{-1}\mu_k .
\tag{2}
$$

这里 $\delta_k(x)$ 称为**判别函数**（*discriminant function*），预测规则等价于 $\widetilde y(x)=\arg\max_k\delta_k(x)$。也就是说，后验概率的比较被转化为若干个判别分数的比较，而共同的分母与共同的正态密度常数均可略去（课件 P1）。

当 $p=1$、$d=2$、$\omega_1=\omega_2=1/2$ 且 $\mu_1<\mu_2$ 时，比较 $\delta_1(x)$ 与 $\delta_2(x)$ 可得

$$
\widetilde y(x)=
\begin{cases}
1, & x\le(\mu_1+\mu_2)/2,\\
2, & x>(\mu_1+\mu_2)/2 .
\end{cases}
\tag{3}
$$

因此，$x=(\mu_1+\mu_2)/2$ 构成两类之间的**决策边界**（*decision boundary*）：在边界两侧，最大后验概率对应的类别不同（课件 P2）。

### 3. 参数估计与估计后的决策边界

实际使用时，$\omega_k$、$\mu_k$ 与 $\Sigma$ 通常未知。设样本为 $(x_1,y_1),\dots,(x_n,y_n)$；记第 $k$ 类的样本数为 $n_k=\sum_{i=1}^{n}I_{\{y_i=k\}}$。各类别比例、类内均值与共同协方差矩阵分别估计为

$$
\begin{aligned}
\widehat\omega_k&=\frac{n_k}{n},\\
\widehat\mu_k&=\frac1{n_k}\sum_{i=1}^{n}x_iI_{\{y_i=k\}},\\
\widehat\Sigma&=\frac1{n-d}\sum_{k=1}^{d}\sum_{i=1}^{n}
(x_i-\widehat\mu_k)(x_i-\widehat\mu_k)^\top I_{\{y_i=k\}} .
\end{aligned}
\tag{4}
$$

其中 $\widehat\Sigma$ 把各类别围绕自身均值的偏差合并起来，分母 $n-d$ 对应估计 $d$ 个类别均值所消耗的自由度。把这些估计代入 (2)，得到

$$
\widehat\delta_k(x)
=\log\widehat\omega_k
+\widehat\mu_k^\top\widehat\Sigma^{-1}x
-\frac12\widehat\mu_k^\top\widehat\Sigma^{-1}\widehat\mu_k ,
\qquad
\widehat y(x)=\arg\max_{1\le k\le d}\widehat\delta_k(x).
\tag{5}
$$

第 $\ell$ 类与第 $k$ 类的决策边界满足 $\widehat\delta_\ell(x)=\widehat\delta_k(x)$，即

$$
(\widehat\mu_\ell-\widehat\mu_k)^\top\widehat\Sigma^{-1}x
+\left(\log\widehat\omega_\ell-\log\widehat\omega_k
-\frac12\widehat\mu_\ell^\top\widehat\Sigma^{-1}\widehat\mu_\ell
+\frac12\widehat\mu_k^\top\widehat\Sigma^{-1}\widehat\mu_k\right)=0 .
\tag{6}
$$

由于 (6) 是关于 $x$ 的线性方程，这一方法称为**线性判别分析**（*linear discriminant analysis*, LDA）。因此，LDA 的线性边界并非直接规定一条直线或超平面，而是“类条件正态分布 + 共同协方差矩阵”这两项假设的结果（课件 P2）。

## 二、二次判别分析

LDA 要求所有类别共享 $\Sigma$，这一约束使二次项在类别比较时被抵消。若改为给定 $Y=k$ 时 $X\sim N(\mu_k,\Sigma_k)$，则各类别不仅均值不同，协方差结构也可以不同。此时后验概率中依赖 $k$ 的部分为

$$
\delta_k(x)
=\log\omega_k-\frac12\log\det(\Sigma_k)
+\mu_k^\top\Sigma_k^{-1}x
-\frac12\mu_k^\top\Sigma_k^{-1}\mu_k
-\frac12x^\top\Sigma_k^{-1}x .
\tag{7}
$$

与 (2) 相比，(7) 额外保留了 $-\tfrac12x^\top\Sigma_k^{-1}x$ 与 $-\tfrac12\log\det(\Sigma_k)$。前者含有随类别变化的二次项，后者反映各类别协方差矩阵的行列式差异；二者都不能再作为共同常数删去（课件 P3）。

类别比例与类内均值仍按 (4) 估计，而第 $k$ 类的协方差矩阵单独由其类内样本估计：

$$
\widehat\Sigma_k
=\frac1{n_k-1}\sum_{i=1}^{n}
(x_i-\widehat\mu_k)(x_i-\widehat\mu_k)^\top I_{\{y_i=k\}} .
\tag{8}
$$

把 $\widehat\omega_k$、$\widehat\mu_k$、$\widehat\Sigma_k$ 代入 (7)，并以 $\arg\max_k\widehat\delta_k(x)$ 作预测。第 $\ell$ 类与第 $k$ 类的边界仍为 $\widehat\delta_\ell(x)=\widehat\delta_k(x)$，但此时它是关于 $x$ 的二次方程，因此该方法称为**二次判别分析**（*quadratic discriminant analysis*, QDA）。

| 对照 | LDA | QDA |
| :--- | :--- | :--- |
| 类条件分布 | 正态分布 | 正态分布 |
| 协方差结构 | 所有类别共享 $\Sigma$ | 第 $k$ 类使用自身的 $\Sigma_k$ |
| 判别函数 | 关于 $x$ 线性 | 关于 $x$ 二次 |
| 决策边界 | 线性边界 | 二次边界 |

> [!example] 例：LDA 与 QDA 的模拟比较
>
> 配套程序 `simulation_LDA.R` 先生成共享协方差矩阵的两类二维正态样本，再生成协方差矩阵不同的两类样本。代码既手动计算判别边界，也调用 `MASS` 包中的函数进行对照。
>
> ```r
> library(MASS)
> fit_lda <- lda(y ~ ., data = dat)
> fit_qda <- qda(y ~ ., data = dat)
> ```
>
> 第一段模拟对应 LDA 的共同协方差设定；第二段模拟同时画出真实与估计的二次边界，并加入 LDA 边界作比较。

由此可见，LDA 与 QDA 使用同一套贝叶斯决策框架，差别集中在协方差矩阵是否允许随类别变化；这一差别最终决定了边界的函数形式。

## 三、朴素贝叶斯

### 1. 条件独立与逐变量建模

LDA 与 QDA 直接对 $X$ 的联合类条件分布建模。**朴素贝叶斯**（*naive Bayes*）转而假设：给定 $Y=k$ 后，$X_1,\dots,X_p$ 相互独立。记联合密度函数或概率质量函数为 $f_k(x_1,\dots,x_p)$，第 $j$ 个变量的类条件边缘密度函数或概率质量函数为 $f_{k,j}(x_j)$，则

$$
f_k(x_1,\dots,x_p)=f_{k,1}(x_1)\cdots f_{k,p}(x_p).
\tag{9}
$$

将 (9) 代入贝叶斯公式，后验概率变为

$$
p_k(x)
=\frac{\omega_k f_{k,1}(x_1)\cdots f_{k,p}(x_p)}
{\sum_{\ell=1}^{d}\omega_\ell f_{\ell,1}(x_1)\cdots f_{\ell,p}(x_p)},
\qquad
\widetilde y(x)=\arg\max_{1\le k\le d}p_k(x).
\tag{10}
$$

因此，联合分布的估计被拆成 $p$ 个单变量分布的估计。对每个 $1\le j\le p$，只需在第 $k$ 类样本内估计 $f_{k,j}$，再按 (10) 合并各类别得分（课件 P4）。

### 2. 连续变量与离散变量的估计

若 $X_j$ 为连续变量，可在给定 $Y=k$ 时假设 $X_j\sim N(\mu_{k,j},\sigma_{k,j}^2)$，并使用类内样本均值与样本方差：

$$
\widehat\mu_{k,j}
=\frac1{n_k}\sum_{i=1}^{n}x_{ij}I_{\{y_i=k\}},
\qquad
\widehat\sigma_{k,j}^2
=\frac1{n_k-1}\sum_{i=1}^{n}(x_{ij}-\widehat\mu_{k,j})^2I_{\{y_i=k\}} .
\tag{11}
$$

若所有变量都采用这一正态假设，朴素贝叶斯就等价于额外要求所有自变量相互独立的 QDA。连续变量并不限于正态分布：也可以指定其他连续分布并估计参数，或采用**核密度估计**（*kernel density estimation*）等非参数方法（课件 P4）。

若 $X_j$ 为离散变量，有 $d_j$ 个不同取值 $\{1,\dots,d_j\}$，可以直接用第 $k$ 类中的实际频数估计概率质量函数：

$$
\widehat f_{k,j}(x_j)
=\frac1{n_k}\sum_{i=1}^{n}I_{\{x_{ij}=x_j\}}I_{\{y_i=k\}},
\qquad x_j=1,\dots,d_j .
\tag{12}
$$

也可以给定某种离散分布，再估计其中的未知参数。因此，朴素贝叶斯的“朴素”主要指 (9) 中的条件独立分解，而不是要求所有变量必须服从同一种分布。

| 变量类型 | 可采用的类条件分布估计 |
| :--- | :--- |
| 连续变量 | 正态分布假设，以类内均值和方差估计参数 |
| 连续变量 | 其他连续分布假设，再估计未知参数 |
| 连续变量 | 核密度估计等非参数方法 |
| 离散变量 | 按类内实际频数估计各取值的概率 |
| 离散变量 | 指定离散分布，再估计未知参数 |

> [!example] 例：FIFA 18 数据
>
> 配套程序 `FIFA.R` 以球员能力指标预测 `Position`，分别拟合 LDA、QDA、朴素贝叶斯与多分类 Logistic 回归，并用测试集混淆矩阵和正确率比较预测结果。其中朴素贝叶斯部分为：
>
> ```r
> library(e1071)
> nb.fit <- naiveBayes(fmla, data = fifa_train)
> nb.class <- predict(nb.fit, fifa_test)
> table(fifa_test$Position, nb.class)
> mean(nb.class == fifa_test$Position)
> ```
>
> 程序注释说明，`naiveBayes` 对连续变量采用高斯分布假设，因而对应 (11) 的估计方式。

至此，朴素贝叶斯用条件独立换取了分布估计的简化；它与 QDA 的差别不再是后验决策规则，而是类条件协方差结构是否被限制为对角形式。

## 四、高维分类方法

前述方法在样本量相对变量数充足时可以直接估计，但当 $p$ 增大、尤其是 $p>n$ 时，优化问题可能不再具有有限解，协方差矩阵也可能不可逆。高维分类方法因此分别针对 Logistic 回归的系数估计与判别分析的协方差估计引入修正。

### 1. 完全可分与正则化 Logistic 回归

设二分类样本为 $(x_1,y_1),\dots,(x_n,y_n)$，其中 $y_i\in\{0,1\}$；记 $z_i=(1,x_{i1},\dots,x_{ip})^\top$。Logistic 回归通过最大化对数似然估计系数，这等价于最小化

$$
f(\beta)=\sum_{i=1}^{n}
\left[\log\{1+\exp(z_i^\top\beta)\}-y_i(z_i^\top\beta)\right].
\tag{13}
$$

若存在 $\widetilde\beta$，使得

$$
z_i^\top\widetilde\beta
\begin{cases}
>0, & y_i=1,\\
<0, & y_i=0,
\end{cases}
\tag{14}
$$

则称样本数据是**完全可分**（*completely separable*）的。此时，一个线性预测子已经把所有 $Y=1$ 与 $Y=0$ 的样本分隔在其两侧的符号区域中（课件 P5）。

![完全可分样本的线性边界](assets/lecture08/complete-separation.png)

完全可分会使普通极大似然估计失去有限解。对 $y_i=1$ 的样本，$\log(1+e^t)-t$ 关于 $t$ 递减；对 $y_i=0$ 的样本，$\log(1+e^t)$ 关于 $t$ 递增。于是对任意 $c>1$，沿 $\widetilde\beta$ 的方向放大为 $c\widetilde\beta$ 后，两类样本对应的目标函数项都会减小，即 $f(c\widetilde\beta)<f(\widetilde\beta)$。随着 $c$ 不断增大，目标函数可以持续下降，因而不存在有限的极大似然估计（课件 P6）。

当 $n$ 固定而 $p$ 增加时，完全可分更容易出现。下图中，同一批类别在二维平面内相互混杂，但增加第三个方向后，可以由一个平面把两类分开；特别地，$p>n$ 时这一问题尤为常见（课件 P6）。

![自变量在不同方向的投影](assets/lecture08/dimension-projection.png)

正则化在负对数似然后追加惩罚项，构造新的目标函数

$$
\min_\beta\ g(\beta)=f(\beta)+P_\lambda(\beta).
\tag{15}
$$

当系数各分量的绝对值增大时，$P_\lambda(\beta)$ 随之增大，从而避免目标函数仅因系数尺度扩张而不断减小。讲义列出三种惩罚形式，并说明通常可用**坐标下降法**（*coordinate descent*）求解（课件 P6）。

| 方法 | $P_\lambda(\beta)$ |
| :--- | :--- |
| 岭回归 | $\lambda\sum_{j=1}^{p}\beta_j^2$ |
| lasso | $\lambda\sum_{j=1}^{p}\lvert\beta_j\rvert$ |
| 弹性网 | $\lambda\sum_{j=1}^{p}\{\alpha\lvert\beta_j\rvert+(1-\alpha)\beta_j^2/2\}$ |

> [!example] 例：Leukemia 数据
>
> 配套程序 `leukemia_regression.R` 用 `glmnet` 拟合二分类正则化 Logistic 回归，并通过交叉验证选取调节参数。`alpha = 1` 对应 lasso，代码将 `cv_lasso$lambda.1se` 保存为 `bestlam`。
>
> ```r
> cv_lasso <- cv.glmnet(x_train, y_train,
>                       family = "binomial", alpha = 1)
> bestlam <- cv_lasso$lambda.1se
> fit_lasso <- glmnet(x_train, y_train,
>                     family = "binomial", alpha = 1)
> coeff_lasso <- predict(fit_lasso, s = bestlam,
>                        type = "coefficients")
> ```

因此，正则化 Logistic 回归处理的是“系数沿某个方向无限增大”的问题；它不仅使完全可分情形下的优化重新可行，也可以通过所选惩罚项完成变量选择。

### 2. 正则化判别分析

QDA 与 LDA 在高维情形下的障碍来自协方差矩阵求逆。由 (4) 与 (8)，两者的共同协方差矩阵满足

$$
\widehat\Sigma
=\frac1{n-d}\sum_{k=1}^{d}(n_k-1)\widehat\Sigma_k .
\tag{16}
$$

虽然 $\widehat\Sigma_k,\widehat\Sigma\in\mathbb R^{p\times p}$，但讲义给出的秩上界分别为 $\operatorname{rank}(\widehat\Sigma_k)\le n_k$ 与 $\operatorname{rank}(\widehat\Sigma)\le n$。因此，$p>n_k$ 时 $\widehat\Sigma_k$ 不可逆，$p>n$ 时 $\widehat\Sigma$ 不可逆，原始的 QDA 与 LDA 判别函数也随之无法计算（课件 P7）。

若 $p>n_k$ 但 $p\le n$，可以先把各类别协方差矩阵向共同协方差矩阵收缩：

$$
\widetilde\Sigma_k(\lambda)
=(1-\lambda)\widehat\Sigma_k+\lambda\widehat\Sigma,
\qquad 0\le\lambda\le1 .
\tag{17}
$$

其中 $\lambda$ 是**调节参数**（*tuning parameter*）。若 $\widehat\Sigma$ 可逆且 $\lambda>0$，则 $\widetilde\Sigma_k(\lambda)$ 可逆；将其代替 QDA 中的 $\widehat\Sigma_k$ 即可。

若进一步有 $p>n$，共同协方差矩阵本身也不可行，于是再向对角矩阵方向收缩：

$$
\widetilde\Sigma_k'(\lambda,\gamma)
=(1-\gamma)\widetilde\Sigma_k(\lambda)
+\gamma\frac1p\operatorname{tr}\{\widetilde\Sigma_k(\lambda)\}I,
\qquad 0\le\gamma\le1 .
\tag{18}
$$

当 $\gamma>0$ 时，可以保证 $\widetilde\Sigma_k'(\lambda,\gamma)$ 可逆。以上两种修正样本协方差矩阵再进行分类判别的方法统称为**正则化判别分析**（*regularized discriminant analysis*, RDA）。其中 $\lambda$ 调节类内协方差与共同协方差之间的比例，$\gamma$ 调节一般协方差结构与对角结构之间的比例（课件 P7）。

| 参数端点 | 修正后的协方差结构 | 对应的分类解释 |
| :--- | :--- | :--- |
| $\lambda=0,\gamma=0$ | 第 $k$ 类使用 $\widehat\Sigma_k$ | QDA |
| $\lambda=1,\gamma=0$ | 所有类别共同使用 $\widehat\Sigma$ | LDA |
| $\lambda=0,\gamma=1$ | 各类别分别使用对角矩阵 | 假设各类别内部的 $X_1,\dots,X_p$ 相互独立 |
| $\lambda=1,\gamma=1$ | 所有类别使用同一个对角矩阵 | 类样本数相等时等价于最近类中心判别 |

在 $\lambda=1,\gamma=1$ 且 $n_1=\cdots=n_d$ 时，RDA 等价于按欧氏距离选择最近的类别均值：

$$
\widehat y(x)=\arg\min_{1\le k\le d}\lVert x-\widehat\mu_k\rVert .
\tag{19}
$$

也就是说，此时不再利用类别间不同的方向与尺度信息，而是把待判样本分给类中心最近的一类（课件 P7）。

> [!warning] 注意
>
> 讲义第 7 页在定义 (18) 后仍写“使用 $\widetilde\Sigma_k(\lambda)$ 代替 $\widehat\Sigma_k$”，按该段的两步修正关系，此处应使用 $\widetilde\Sigma_k'(\lambda,\gamma)$。同页最后的平衡样本条件应对应全部 $d$ 个类别，即 $n_1=\cdots=n_d$。

### 3. 高维情形下的朴素贝叶斯

朴素贝叶斯假设各自变量在类别内部相互独立，因此在 $p>n$ 时仍然适用。若给定 $Y=k$ 后，$X_\ell\sim N(\mu_{k,\ell},\sigma_{k,\ell}^2)$ 且各变量相互独立，记

$$
\widehat\mu_k=(\widehat\mu_{k,1},\dots,\widehat\mu_{k,p})^\top,
\qquad
\widehat\Sigma_k=\operatorname{diag}
(\widehat\sigma_{k,1}^2,\dots,\widehat\sigma_{k,p}^2),
$$

则此时的朴素贝叶斯就是以 $\widehat\mu_k,\widehat\Sigma_k$ 为参数的 QDA。由于只需估计并求逆对角矩阵，即使 $p>n$，也不受一般 $p\times p$ 协方差矩阵秩不足的限制（课件 P8）。

若进一步假定不同类别共享方差，即 $\sigma_{k,\ell}^2$ 不依赖 $k$，则可合并各类别样本估计

$$
\widehat\sigma_\ell^2
=\frac1{n-d}\sum_{k=1}^{d}\sum_{i=1}^{n}
(x_{i\ell}-\widehat\mu_{k,\ell})^2I_{\{y_i=k\}},
\qquad
\widehat\Sigma=\operatorname{diag}
(\widehat\sigma_1^2,\dots,\widehat\sigma_p^2).
\tag{20}
$$

此时朴素贝叶斯等价于以 $\widehat\mu_k,\widehat\Sigma$ 为参数的 LDA。因此，高维情形下的三种方法形成清晰联系：一般协方差矩阵需要正则化，而对角协方差假设直接给出了可计算的朴素贝叶斯；是否共享方差进一步决定它对应 QDA 还是 LDA。

> [!example] 例：Influenza 数据
>
> 配套程序 `influenza.R` 在同一训练集与测试集上比较正则化 Logistic 回归、RDA 与朴素贝叶斯。RDA 使用 `crossval = TRUE, fold = 5` 进行五折交叉验证，朴素贝叶斯则直接拟合各类别下的逐变量分布。
>
> ```r
> fit_rda <- rda(Y_train ~ ., data = flu_train,
>                crossval = TRUE, fold = 5)
> nb.fit <- naiveBayes(Y_train ~ ., data = flu_train)
> rda.class <- predict(fit_rda, flu_test)$class
> nb.class <- predict(nb.fit, flu_test)
> ```

由此可见，高维分类的三条路径分别修正不同对象：正则化 Logistic 回归约束系数，RDA 修正协方差矩阵，朴素贝叶斯则通过条件独立减少需要估计的协方差参数。

## 五、集成方法

**集成方法**（*ensemble methods*）是指合并不同预测算法，以获得更好预测效果的方法。本讲介绍提升、装袋与堆叠三种思路：它们分别通过逐轮调整样本权重、对重抽样样本平行拟合、在基模型输出上再拟合回归来完成组合（课件 P8–P10）。

### 1. 提升与 AdaBoost

**提升法**（*boosting*）是把一组**弱学习器**（*weak learner*，预测效果较差的算法）转化为**强学习器**（*strong learner*，预测效果较强的算法）的方法。分类问题中常见的形式是**自适应提升**（*adaptive boosting*, AdaBoost）。

考虑类别编号为 $\{-1,1\}$ 的二分类问题，样本为 $(x_1,y_1),\dots,(x_n,y_n)$，并计划依次训练 $M$ 个分类器。AdaBoost 的算法如下（课件 P8–P9）。

1. 初始化每条样本的权重 $w_i^{(1)}=1/n$，$i=1,\dots,n$。
2. 对 $m=1,\dots,M$ 依次执行以下步骤：
   1. 用当前权重拟合第 $m$ 个分类器，使其加权误分类损失最小。记该分类器的预测为 $\widehat y_m(x_i)$，则

      $$
      J_m=\sum_{i=1}^{n}w_i^{(m)}I_{\{\widehat y_m(x_i)\ne y_i\}},
      \qquad
      \operatorname{err}_m
      =\frac{\sum_{i=1}^{n}w_i^{(m)}I_{\{\widehat y_m(x_i)\ne y_i\}}}
      {\sum_{i=1}^{n}w_i^{(m)}} .
      \tag{21}
      $$

   2. 根据加权错误率计算第 $m$ 个分类器的权重

      $$
      \alpha_m=\log\left(\frac{1-\operatorname{err}_m}{\operatorname{err}_m}\right).
      \tag{22}
      $$

   3. 更新样本权重

      $$
      w_i^{(m+1)}
      =w_i^{(m)}\exp\left\{\alpha_m I_{\{\widehat y_m(x_i)\ne y_i\}}\right\},
      \qquad i=1,\dots,n .
      \tag{23}
      $$

3. 对新的自变量 $x$，以各分类器预测的加权符号作为最终预测：

   $$
   \widehat y(x)=\operatorname{sign}
   \left\{\sum_{m=1}^{M}\alpha_m\widehat y_m(x)\right\}.
   \tag{24}
   $$

当 $\alpha_m>0$ 时，被第 $m$ 个分类器误判的样本会按 (23) 获得更大权重，分类正确的样本权重保持不变。因此，后续分类器会更侧重修正此前分错的样本；与此同时，$\operatorname{err}_m$ 越小，由 (22) 得到的 $\alpha_m$ 越大，最终组合中该分类器的影响也越强。

> [!note] (21)–(24) 逐步解读
>
> **符号对照**
>
> | 符号 | 含义 | 取值/性质 |
> | :--- | :--- | :--- |
> | $w_i^{(m)}$ | 第 $m$ 轮开始时第 $i$ 条样本的权重 | $>0$，**不要求和为 1** |
> | $\widehat y_m(x_i)$ | 第 $m$ 个分类器的预测 | $\in\{-1,1\}$ |
> | $I_{\{\widehat y_m(x_i)\ne y_i\}}$ | 误分类指示函数 | $0$ 或 $1$ |
> | $J_m$ | 加权误分类损失，**用于训练**分类器 | 原始量纲 |
> | $\operatorname{err}_m$ | 加权错误率，**用于算 $\alpha_m$** | $[0,1]$ |
> | $\alpha_m$ | 分类器的**投票权重** | 可正可负 |
>
> **每一步发生什么**
>
> | 步骤 | 公式 | 变化 |
> | :--- | :--- | :--- |
> | 初始化 | $w_i^{(1)}=1/n$ | 所有样本等权，此时 $\operatorname{err}_1$ 就是普通错误率 |
> | 训练 | (21) 最小化 $J_m$ | 用当前权重拟合分类器；$J_m$ 与 $\operatorname{err}_m$ 分子相同，只差分母 $\sum_i w_i^{(m)}$ |
> | 打分 | (22) | 把错误率翻译成该分类器的投票权重 $\alpha_m$ |
> | 重加权 | (23) | 错分样本 $\times e^{\alpha_m}$，判对样本 $\times 1$ |
> | 投票 | (24) | 各分类器按 $\alpha_m$ 加权后取符号 |
>
> 注意 (21) 中 $J_m$ 与 $\operatorname{err}_m$ 的分母差异不是冗余：$J_m$ 是"让分类器去最小化的目标"，$\operatorname{err}_m$ 是"给 (22) 用的比例"。因为 (23) 的更新**不归一化**，$\sum_i w_i^{(m)}$ 逐轮变大，若不除以它，$\operatorname{err}_m$ 可能超过 $1$，而 (22) 的对数要求自变量落在 $(0,1)$。
>
> **为什么 (22) 是 log-odds**
>
> AdaBoost 真正最小化的是**指数损失**。第 $m$ 轮固定前面的分类器，只优化 $\alpha$：
>
> $
> L(\alpha)=\sum_{i=1}^{n}w_i^{(m)}\exp\{-\alpha\,y_i\widehat y_m(x_i)\}
> =e^{-\alpha}(1-\operatorname{err}_m)W+e^{\alpha}\operatorname{err}_m W,
> \qquad W=\sum_i w_i^{(m)} .
> $
>
> 令 $dL/d\alpha=0$ 得 $e^{2\alpha}=(1-\operatorname{err}_m)/\operatorname{err}_m$，即 $\alpha=\tfrac12\log\{(1-\operatorname{err})/\operatorname{err}\}$。讲义 (22) 省略了 $\tfrac12$，与 (23) 的非对称写法配套（见下）。因此 $\alpha_m$ 就是**该分类器一次预测值多少分**，单位是"预测正确的对数优势"：
>
> | $\operatorname{err}_m$ | $\alpha_m$ | 含义 |
> | :--- | :--- | :--- |
> | $<0.5$ | $>0$ | 比随机猜好，投正票 |
> | $=0.5$ | $=0$ | 与随机猜无异，弃权 |
> | $>0.5$ | $<0$ | 比随机猜差，投反向票（等价于用其补集） |
> | $\to0$ | $\to+\infty$ | 完美分类器，票重无限 |
>
> 这正是"当 $\alpha_m>0$ 时"这一前提的来源：$\alpha_m>0\iff\operatorname{err}_m<0.5$。
>
> **关键 insight 1：放大倍数自适应**
>
> 由 (23)，判错样本的放大倍数恰为 $e^{\alpha_m}=(1-\operatorname{err}_m)/\operatorname{err}_m$：
>
> | $\operatorname{err}_m$ | 放大倍数 |
> | :--- | :--- |
> | 0.05 | 19.0 |
> | 0.10 | 9.0 |
> | 0.30 | 2.33 |
> | 0.45 | 1.22 |
> | 0.50 | 1.00（不动） |
>
> 分类器越准，它犯的错越"反常"，越值得重点盯；一个勉强及格的分类器（$\operatorname{err}\approx0.45$）几乎不改变权重分布，因为它错得没什么信息量。
>
> **关键 insight 2：两处"偏差"互相抵消**
>
> 标准写法是对称更新 $w_i\exp\{-\alpha y_i\widehat y_m(x_i)\}$ 配 $\alpha_{\text{标准}}=\tfrac12\log\{(1-\operatorname{err})/\operatorname{err}\}$；讲义是非对称更新（判对 $\times1$、判错 $\times e^{\alpha}$）配 $\alpha_{\text{讲义}}=\log\{(1-\operatorname{err})/\operatorname{err}\}$。两者的**相对权重完全相同**：
>
> $
> \frac{w_{\text{判错}}'}{w_{\text{判对}}'}
> =\frac{1-\operatorname{err}}{\operatorname{err}}
> =\frac{e^{+\alpha_{\text{标准}}}}{e^{-\alpha_{\text{标准}}}} .
> $
>
> 而 $\operatorname{err}_m$ 是比例、对全局尺度不敏感，(24) 又只取符号，所以少掉的 $\tfrac12$ 在整条链上都不影响结果。**(22) 与 (23) 必须配套看。**
>
> **关键 insight 3：每轮结束后错分样本恰好占总权重一半**
>
> 更新后未归一化的总权重为
>
> $
> Z=(1-\operatorname{err})W+\operatorname{err}W\cdot\frac{1-\operatorname{err}}{\operatorname{err}}
> =2(1-\operatorname{err})W,
> $
>
> 而错分样本的总权重是 $(1-\operatorname{err})W$，恰为 $Z$ 的一半。也就是说，无论 $\operatorname{err}_m$ 是多少，每轮结束后"会错的"与"不会错的"样本各承担总权重的一半——每一轮都把注意力重新对半分给这两组。
>
> **关键 insight 4：(24) 是证据累加，不是简单投票**
>
> $\alpha_m$ 是 log-odds，$\widehat y_m(x)\in\{\pm1\}$ 是方向，故 $\alpha_m\widehat y_m(x)$ 是第 $m$ 个分类器投出的**带符号对数优势**。求和即累加证据：
>
> $
> \sum_{m=1}^{M}\alpha_m\widehat y_m(x)
> =\log\frac{P(Y=\widehat y(x)\mid x)}{P(Y\ne\widehat y(x)\mid x)}
> \quad\text{（分类器条件独立的意义下）}.
> $
>
> 所以 (24) 本质上是把 $M$ 个分类器当作相互独立的证据做朴素贝叶斯合成，与 (10) 同一思想，只是"似然比"来自每个分类器自己的训练错误率。这也解释了为什么必须用 $\alpha_m$ 加权：$\alpha_m$ 承载可信度，简单投票等于强行令所有 $\alpha_m$ 相等。
>
> **数值走一遍**（$n=10$，初始 $w_i^{(1)}=0.1$）
>
> 第 1 轮：分类器 A 判错 $\{3,7,9\}$，$\operatorname{err}_1=0.30$，$\alpha_1=\log(0.7/0.3)=0.847$，放大倍数 $2.333$。归一化后判对 $0.0714$、判错 $0.1667$，错分总权重 $=0.5$ ✓。
>
> 第 2 轮：分类器 B 判错 $\{3,5\}$，$\operatorname{err}_2=0.1667+0.0714=0.238$，$\alpha_2=\log(0.762/0.238)=1.163$。
>
> | 样本 | 初始 | 第 1 轮后 | 第 2 轮后 | 变化 |
> | :--- | :--- | :--- | :--- | :--- |
> | 3（两轮都错） | 0.100 | 0.1667 | 0.3500 | $\times3.5$ |
> | 5（第 2 轮错） | 0.100 | 0.0714 | 0.1500 | $\times1.5$ |
> | 7、9（第 1 轮错） | 0.100 | 0.1667 | 0.1094 | 回落 |
> | 其余 6 个 | 0.100 | 0.0714 | 0.0469 | 被压低 |
>
> 最终投票权重 $\alpha_1=0.847$、$\alpha_2=1.163$。三件事同时发生：误判样本权重变大（样本 3 涨到 3.5 倍）；判对样本在 (23) 中不被乘任何因子；$\operatorname{err}$ 越小 $\alpha$ 越大，故分类器 B 话语权更大。


> [!warning] 注意
>
> 上文"分类正确的样本权重保持不变"对 (23) 的字面表述成立，但**归一化之后它们实际是下降的**（上表第 2 轮判对样本由 $0.1667$ 降到 $0.1094$）。真正的不变量是"错分/判对"的**相对比值**，而非权重的绝对值。
>
> 另外两点实践提醒：其一，$\operatorname{err}_m$ 是在**训练权重**上算的，不是验证集错误率，故 $\alpha_m$ 随轮次越来越乐观，这也是 AdaBoost 在噪声数据上易过拟合、需要早停或学习率收缩的原因；其二，$\operatorname{err}_m=0$ 时 $\alpha_m=\infty$，权重更新会数值爆炸，实现中必须对 $\operatorname{err}_m$ 加下限（如 $10^{-10}$）或对 $\alpha_m$ 截断。

### 2. 装袋与自助重抽样

**装袋法**（*bagging*）利用重抽样集成不同算法。考虑 $d$ 分类问题，从原样本中独立、重复地进行有放回抽样，每次抽取容量仍为 $n$ 的样本；这种方法称为**自助重抽样**（*bootstrap*）。由此生成 $M$ 组样本

$$
\left\{(x_1^{(m)},y_1^{(m)}),\dots,(x_n^{(m)},y_n^{(m)})\right\},
\qquad m=1,\dots,M,
$$

再让第 $m$ 个分类器在第 $m$ 组样本上训练（课件 P9）。

若第 $m$ 个分类器在 $x$ 处的预测为 $\widehat y_m(x)$，分类问题按各类别所得票数作出最终预测：

$$
\widehat y(x)
=\arg\max_{1\le k\le d}\sum_{m=1}^{M}I_{\{\widehat y_m(x)=k\}} .
\tag{25}
$$

也就是说，$M$ 个分类器分别投票，得票最多的类别成为最终类别。若 $Y$ 为连续变量，则不再投票，而是对 $M$ 个预测值作简单平均：

$$
\widehat y(x)=\frac1M\sum_{m=1}^{M}\widehat y_m(x).
\tag{26}
$$

**随机森林**（*random forest*）是装袋法的一个典型例子。配套 `heart.R` 还指出，装袋对树等方差较高的方法可能更有效；程序中的演示则使用 Logistic 回归，以便直接观察重抽样拟合与逐步平均预测误差的过程（课件 P10；配套程序 `heart.R`）。

### 3. 堆叠与二级回归

**堆叠法**（*stacking*）在 $M$ 个基分类器的结果之上再拟合一个回归模型。考虑类别编号为 $\{0,1\}$ 的二分类问题，设第 $m$ 个分类器给出 $\widehat y_m(x)=1$ 的预测概率 $\widehat p_m(x)$。堆叠把这些预测概率作为新的自变量，进一步拟合 Logistic 回归，讲义用模型公式记为

$$
y_i\sim\widehat p_1(x_i)+\cdots+\widehat p_M(x_i),
\tag{27}
$$

并以该回归的预测结果作为最终预测。这里的 $\sim$ 表示模型拟合关系，而不是说 $y_i$ 服从某个由右侧给出的分布（课件 P10）。

若 $Y$ 为连续变量，且第 $m$ 个基模型给出预测值 $\widehat y_m(x)$，则把这些预测值作为自变量拟合线性回归：

$$
y_i\sim\widehat y_1(x_i)+\cdots+\widehat y_M(x_i).
\tag{28}
$$

因此，装袋法直接汇总 $M$ 个预测，而堆叠法额外学习如何组合这些预测；前者的分类规则是多数投票，后者则通过二级回归确定各基模型输出的组合方式。

> [!example] 例：Heart disease 数据
>
> 配套程序 `heart.R` 在同一数据上演示三种集成方法：AdaBoost 使用深度为 3 的树并逐轮增加迭代次数；装袋部分进行 100 次有放回重抽样，每次拟合 Logistic 回归；堆叠部分把 Logistic 回归、LDA、QDA 与朴素贝叶斯的预测概率组成新数据，再拟合二级 Logistic 回归。
>
> ```r
> stacking.fit <- glm(y ~ ., data = dat_train,
>                     family = binomial)
> stacking.prob_test <- predict(stacking.fit, dat_test,
>                               type = "response")
> ```
>
> 其中 `dat_train` 的四个自变量正是四种基模型在训练样本上的预测概率，体现了 (27) 的建模方式。

---

## 本讲小结

| 主题 | 关键对象 | 一句话要点 |
| :--- | :--- | :--- |
| LDA | 类条件正态分布、共同协方差矩阵 | 后验概率比较可化为线性判别函数比较，决策边界因而是线性的 |
| QDA | 类别特异的协方差矩阵 | 保留随类别变化的二次项后，判别函数与决策边界均为二次形式 |
| 朴素贝叶斯 | 条件独立、逐变量密度或概率质量函数 | 联合分布被分解为单变量分布的乘积，对角协方差结构使其适用于高维数据 |
| 正则化 Logistic 回归 | 完全可分、负对数似然、惩罚项 | 惩罚系数尺度可避免目标函数沿可分方向无限下降，并可结合惩罚形式进行变量选择 |
| RDA | 协方差矩阵的秩、$\lambda$ 与 $\gamma$ | 先向共同协方差收缩，再向对角结构收缩，使高维判别中的矩阵求逆重新可行 |
| AdaBoost | 样本权重、分类器权重 | 逐轮提高误分类样本的权重，并按分类器加权错误率组合预测 |
| 装袋法 | 自助重抽样、投票或平均 | 在不同重抽样样本上平行训练，再以多数投票或简单平均汇总 |
| 堆叠法 | 基模型输出、二级回归 | 把基模型的预测概率或预测值作为新自变量，再学习组合规则 |

**贯穿全讲的一条线索**：分类的核心仍是比较各类别的预测依据。LDA、QDA 与朴素贝叶斯从类条件分布出发构造后验概率，高维方法修正这些模型在估计环节的不可行性，集成方法则进一步组合多个已有预测算法，以改善最终预测。
