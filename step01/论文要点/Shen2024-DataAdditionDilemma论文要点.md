# Shen, Raji & Chen (2024), *The Data Addition Dilemma* —— 论文要点与复用方法

> 原文：The Data Addition Dilemma
> 作者：Judy Hanwen Shen (Stanford), Inioluwa Deborah Raji (UC Berkeley), Irene Y. Chen (UC Berkeley & UCSF)
> 出处：MLHC 2024, *Proceedings of Machine Learning Research* **252:1–43**
> arXiv：2408.04154 · 代码：https://github.com/the-chen-lab/data-addition-dilemma
> 已核对本地 PDF：`step01/reference/The Data Addition Dilemma.pdf`（43 页，PMLR 正式版）

---

## 0. 一句话结论

**"再加一个数据源有没有用"不能靠数据量判断，要靠分布散度判断。作者用 f-散度的凸性证明：加入新源可能让训练-测试散度不降反升，即使样本数在增。并用 eICU 12 家医院 × 3 模型 × 28,000 次训练实证：加错源会把 AUC 从 0.842 拉到 0.826。给出的低成本决策规则是——用域分类器的 Score XY 选"最近"的源，不是选"最大"的源。**

---

## 1. 问题形式化：三种 scaling 设定必须区分

| 设定 | 定义 | 已知结论 |
|---|---|---|
| Single-source scaling | 单一采样过程放大，分布固定 | 性能随 n **单调改善**（"more data is better"） |
| OOD single-source scaling | 从与测试分布不一致的源增采样 | n 增大使偏移恶化，性能**可能下降** |
| **Multi-source scaling**（本文焦点） | 为扩大规模而汇聚多个异构来源 | D_train 与 n_train 由各源的**规模与组成共同动态定义** |

关键一句（原文）：

> "D_train and n_train are dynamically defined by the collective size and composition of the individual sources that compose the overall training set."

**这一点直接对应你的问题**：把 dataset3 加进训练集，改的不只是"训练集从 409 行变成 455 行"，还改了**训练集的组成**。规模收益和组成漂移是同时发生的两股力。

---

## 2. 理论核心：Lemma 1（f-散度凸性）

> **编号说明**：主文第 3 节为 **Lemma 1**；附录 E（p.42）的同一命题记为 **Lemma 2**，措辞完全一致（"Proof for Lemma 3.1"）。引用时建议写"Lemma 1 (main text) / Lemma 2 (Appendix E)"。另外 §3 引用的"Theorem 3"是 Acuna et al. (2021) 的泛化界，也放在附录 E.1，不是本文原创定理。

### 2.1 记号

- 数据 $\{x,y\}^n \sim \mathcal{D}$，$\mathcal{D}$ 为潜在真实分布
- $D_{S_1},\dots,D_{S_m}$：带不同采样偏差的经验分布，规模固定为 $n_{s_1},\dots,n_{s_m}$
- $D_{test}$：**直接从 $\mathcal{D}$ 无偏采样**的参考分布
- $\delta$：分布间散度，$\delta:\mathcal{P}(\mathcal{X},\mathcal{Y})\times\mathcal{P}(\mathcal{X},\mathcal{Y})\to\mathbb{R}_{\geq0}$

### 2.2 Lemma 1 原文（p.7）

设 $D_{train,n}$ 由 $k$ 个源顺序加入构成，若

$$\delta(D_{S_k},D_{test})-\frac{c\,n}{n_{s_k}}\ \ge\ \delta(D_{train,n},D_{test})$$

则

$$\delta(D_{train,n},D_{test})\ \ge\ \delta(D_{train,\,n-n_{s_k}},D_{test})$$

其中 $\delta$ 属 f-散度族，$c$ 为散度相关常数，满足

$$\delta(D_{train,n},D_{test})+c=\sum_{i=1}^{m}\frac{n_{s_i}}{n}\,\delta(D_{S_i},D_{test})$$

**读法**：当新加入源相对于测试集的散度**足够大**（扣除凸性修正项 $\frac{cn}{n_{s_k}}$ 之后仍不低），加入它会让训练-测试散度**不降反升**。这是"加数据 ≠ 更接近测试分布"的正式反例。

### 2.3 证明思路（附录 E，p.42–43）

用 Jensen 不等式（f-散度凸性）从 $k-1$ 源推到 $k$ 源，核心不等式一步：

$$\delta(D_{train,n'},D_{test})\ \le\ \frac{n}{n'}\left[\delta(D_{train,n},D_{test})+c-\frac{n_k}{n}\delta(D_{S_k},D_{test})\right],\qquad n'=n-n_k$$

整理后解出上面那个条件。作者对 $c$ 的定性：

> "How much larger depends on $c$ which we can think of as the convexity constant of the divergence for f-divergences."

**性质**：充分条件，非充要条件；$c$ 不可直接估计。所以该引理的作用是**建立直觉边界**，可计算的判据在 §4。

### 2.4 与泛化界的衔接（Theorem 3 = Acuna et al. 2021，附录 E.1，p.43）

$$\mathbb{E}_{(x,y)\sim D_{test}}[l(h(x),y)]\ \le\ \mathbb{E}_{(x,y)\sim D_{train,n}}[l(h(x),y)]+\delta^h_{\phi,H}(D_{train,n},D_{test})+\lambda$$

散度上升 → 测试风险上界上升。所以 §2.2 的散度上升直接翻译成"泛化上界变差"。$\lambda$ 是理想联合假设 $h^*$ 在两分布上的风险之和。

---

## 3. 顺序追加模型

为达到目标规模 $n$，先耗尽第一个源，再依次引入下一源（对应"获取新数据有成本"的现实）：

$$\hat{D}_{train,n}=\left(\bigcup_{i=1}^{k-1}\hat{D}_{S_i}\right)\cup\frac{n-\sum_{i=1}^{k-1}n_{s_i}}{n_{S_k}}\hat{D}_{S_k}$$

混合形式：

$$D_{train,n}=\sum_{i=1}^{k}\alpha_i D_{S_i},\qquad \alpha_i=\frac{n_{s_i}}{n}$$

**关键观察**：混合权重 $\alpha_i$ 是 $n$ 的函数，所以**散度本身随规模漂移**。这就是 Dilemma 的数学根源——你没法固定"数据质量"，因为质量由配比决定，配比由规模决定。

---

## 4. 可落地的三级决策算法（本文最实用部分）

### 4.1 四个可计算的散度度量

密度比估计机制：取训练分布 $P$、参考分布 $Q$，训练域分类器 $s:\mathcal{X}\to[0,1]$（P 的样本标 1，Q 的标 0），则

$$r(x)=\frac{P(x)}{Q(x)}=\frac{s_{PQ}(x)}{1-s_{PQ}(x)}$$

| 名称 | 公式 | 说明 |
|---|---|---|
| **KL Ratio X** | $\mathbb{E}_{x\in P}\left[\log\frac{P(x)}{Q(x)}\right]$ | 仅协变量/特征 |
| **KL Ratio XY** | $\mathbb{E}_{(x,y)\in P}\left[\log\frac{P(x,y)}{Q(x,y)}\right]$ | 特征 + 标签**联合分布** |
| **Score X** | $\mathbb{E}_{x\in P}[s_{PQ}(x)]$ | 域分类器在 P 上的期望输出 |
| **Score XY** | $\mathbb{E}_{(x,y)\in P}[s_{PQ}(x,y)]$ | 同上，含标签 |

**Score 的直觉**：若 P、Q 很相似，$s$ 在 P 上的输出应接近 0.5 或更低；若差异大，接近 1。

**实现细节**：$s$ 用**逻辑回归**估计，输出截断（clip）到 $[0.01, 0.99]$ 保证数值稳定。之所以不用核密度估计——eICU 任务需 40 个主成分才能解释 95% 方差，高维下 KDE 不可行。

### 4.2 三级算法（成本由高到低）

```
输入：参考集 H_j（你的主表），候选源集合 {H_1..H_M}（你的 d1/d3/d4）
输出：要追加的源子集 S

Step 0  base = 性能(仅 H_j 训练, H_j 测试)        # 你的 07 主表结果

# 方案 A：最精确，最贵
Step A  对每个 i：训练于 H_i ∪ H_j，在 H_j 上评估
        H* = argmax_i [ 性能(H_i∪H_j, H_j) − base ]
        ⚠ m>1 时组合数 M!/(M−m)! 指数爆炸，不可行

# 方案 B：中等成本，单源 OOD 代理
Step B  H̃* = argmax_i [ 性能(H_i, H_j) − base ]
        依据：数据追加效应与单源 OOD 效应显著相关（ρ=0.47, p<2.7e-9）

# 方案 C：最廉价，论文主推 —— 不训练下游模型
Step C1 用 H_i（标1）+ H_j（标0）训练域分类器 s（逻辑回归），clip 到 [0.01,0.99]
Step C2 Score XY = E_{(x,y)~H_i}[ s(x,y) ]
Step C3 按 Score XY 升序排序，取最小的 m 个（最"近"的源）
Step C4 顺序加入训练集（呼应 §3 的顺序追加模型）
```

### 4.3 各度量的实测相关性（图 5b，与 LR AUC 变化）

| 度量 | 相关性 | 显著性 |
|---|---|---|
| **Score XY** | **−0.30** | p = 5×10⁻⁴ ← 最强 |
| KL Ratio X（特征） | −0.301 | p = 4.5×10⁻⁴ |
| KL Ratio XY（联合） | −0.300 | p = 4.6×10⁻⁴ |
| All Demo Mortality（人口统计） | 不显著 | p = 0.90 |
| Race Distribution | 不显著 | p = 0.05 |

**两条重要判读**：
1. **人口统计汇总距离完全失效**。别用"均值/中位数差"这类简单统计去判断能不能合并——必须用域分类器类指标。
2. **特征版与联合版几乎等价**（−0.301 vs −0.300）。只用协变量即可，不需要标签就能做判断——**这对你极有用，因为 d3 只有 46 个标签，用 Score X 不需要标签就能算散度**。

---

## 5. 实证设置与关键数字

### 5.1 设置

| 项 | 内容 |
|---|---|
| 数据 | eICU-CRD：**200,859** 条 encounter，**208** 家美国医院 |
| 任务 | 24 小时死亡率预测（二分类），沿用 van de Water et al. (2023) 的清洗口径 |
| 医院筛选 | encounter 数 > 2,000 的 **top 12** 家 |
| 规模 | 每院训练 1,500 / 测试 400 |
| 模型 | LR、LightGBM、LSTM（YAIB v2.0 框架） |
| 评估 | **5 折 × 5 重复 = 25 个模型/划分**，共 **> 28,000 个模型**；标准差取 N=5（5 次完整 CV） |
| 指标 | AUC、最差组准确率、Disparity |
| 预处理 | **不做缺失值插补**（"以最好地捕捉各医院观测数据分布差异"） |
| 补充实验 | MIMIC-IV（附录）+ 合成数据实验（附录 D） |

### 5.2 单源 OOD 效应（方向不定）

- 用医院 199 训练 → 医院 **73** 的 AUC **+0.06**
- 用医院 199 训练 → 医院 **338** 的 AUC **−0.04**

**模型无关性**：AUC 变化模式跨模型高度一致
- LGBM vs LSTM：ρ = 0.47, p = 2×10⁻⁹
- LGBM vs LR：ρ = 0.76, p = 8×10⁻²⁹

→ 说明这是**数据驱动**效应，不是模型特性。

### 5.3 加一家医院的分化（核心结果）

| 操作 | AUC 变化 |
|---|---|
| 加入医院 443 到 243 | **+0.08** |
| 加入医院 443 到 420 | **−0.01** |
| 数据追加效应 vs 单源 OOD 效应 | ρ = 0.47, **p < 2.7×10⁻⁹** |

### 5.4 顺序追加三策略（LR，参考医院 199）

| 策略 | AUC |
|---|---|
| 仅医院 199 自身（in-distribution） | 0.842 |
| 加**最近三家**（Score XY 最小） | **0.855** ↑ |
| 加**最远三家**（Score XY 最大） | **0.826** ↓ |
| 全医院混合采样基线 | 0.842 |

**掉 0.016 AUC**。数据规模扩大了，性能反而低于只用自身数据。

> ⚠️ 原文 p.14–15 有一处笔误：正文写 "Adding the worst three hospitals improves AUC (AUC=0.855) whereas adding the worst three hospitals worsens overall performance (AUC=0.826)"，前一句应为 **best three**。图 6(b) 的曲线支持 best=0.855、worst=0.826。

按 Score XY 选出的名单：

| 参考医院 | Best 3（最近） | Worst 3（最远） |
|---|---|---|
| 443 | 458, 167, 300 | 73, 252, 338 |
| 199 | 300, 458, 167 | 73, 252, 443 |

**跨模型一致性**：LGBM、LSTM 同样是"加最近三家"最好。**例外**：LSTM 在医院 443 上即使加最差三家也略有提升——"深度学习模型更能从增数据中获益"。

### 5.5 公平性的反直觉结果

| 参考医院 | 指标 | 加 Best 3 | 混合基线 |
|---|---|---|---|
| 443 | Disparity | 0.329 → **0.050**（改善） | 0.329 → 0.414（恶化） |
| 443 | Worst-group acc | 0.583 → **0.833**（改善） | — |
| 199 | Disparity | 0.198 → **0.448**（恶化） | — |
| 199 | Worst-group acc | 0.750 → **0.500**（恶化） | — |

**同一个启发式，在两个参考集上方向相反**。作者归因于小样本。启示：**总体指标改善不能推断子群改善，必须单独监控。**

### 5.6 数据集异质性有多剧烈

| 统计量 | 跨 12 家医院范围 |
|---|---|
| 男性患者死亡率 | 1.6% – 9.8% |
| 黑人患者占比 | 1% – 53% |
| 医院 73 总体死亡率 | 1.9%（其余 5–10%） |

---

## 6. 六条可操作建议（原文提炼）

1. **选"分布最近"的源，不是"最大"的源**。加最近三家 > 混合基线 > 加最远三家。
2. **不要用人口统计汇总距离做决策**。ρ 不显著（p=0.90）。
3. **用密度比/域分类器类指标**（Score XY / KL），与性能下降显著负相关。
4. **特征版足够**。KL Ratio X（−0.301）与 KL Ratio XY（−0.300）几乎相同，可用更易获得的无标签版本。
5. **贪心顺序选择**替代穷举。m 个源按 Score 排序取最小的 m 个。
6. **深度模型更耐脏**。LSTM 加最差源也可能有收益；LR/LGBM 更敏感。
7. **公平性从总体指标不可推断**。同一启发式在 443 改善、在 199 恶化。

---

## 7. 局限（写 related work 时要点出来）

1. **任务面窄**：仅 ICU 时间序列二分类（24h 死亡率）。未验证回归任务、单细胞、分子性质等领域。
2. **累积策略简化**：只比较"顺序追加"与"全体混合采样"两极，中间策略未建模。
3. **干预手段单一**：只用"加数据"，未涉及数据剪枝（Sorscher 2022）与合成数据（Nikolenko 2019）。
4. **理论保证不足**：Lemma 1 是充分条件，$c$ 不可估计；$\delta$ 与性能的相关性也只是经验观测（ρ≈−0.30），不是定理。
5. **样本量小**：每院仅 1,500 训练 / 400 测试；作者自己把 199 号医院的公平性反常归因于 small sample sizes。
6. **单数据集族**：eICU + MIMIC-IV，外部效度待验。

---

## 8. 对你的 08 实验的三个直接影响

### 8.1 你已有的"方向"判断被这篇论文正式化了

你在 06 得到的三条 probe 结果，正是 Shen 论文的"单源 OOD 效应"（§5.2）：

| 源 | 06 probe MAE/ref | Shen 的对应概念 |
|---|---|---|
| d1 (Tc) | 0.829 | < 1，源与参考一致 |
| d3 (Tg) | **1.319** | > 1，源与参考分布错位 |
| d4 (FFV) | 0.969 | ≈ 1，源与参考一致 |

**而且你的数据里有一个天然对照组，Shen 没有**：

| 源 | 与主表重叠 | probe 比值 | 结论 |
|---|---|---|---|
| d3 | **0** | **1.319** | 零重叠 **且** 分布错位 → 退化 |
| d4 | **0** | **0.969** | 零重叠 **但** 分布对齐 → 不退化 |

这组对照的价值在于：它**证明了"零重叠"本身不是问题**。d3 和 d4 都与主表零重叠，但 d3 退化、d4 不退化。所以 d3 的问题是**分布散度**，不是"没有共享分子"。

**这一条建议写进 08 的解读段，也建议写进论文**——它比 Shen 原文的论证更干净，因为 Shen 没有这个"同重叠、不同散度"的对照。

### 8.2 08 应该补一个 Score X 计算（无标签，成本极低）

Shen §4.3 的关键发现是**特征版与联合版等价**（−0.301 vs −0.300）。这意味着：

- 你**不需要 d3 的 46 个标签**就能算它和主表的散度
- 方法：用主表 Train 的 Morgan 指纹（标 0）+ d3 的指纹（标 1）训练一个**逻辑回归**域分类器，输出 clip 到 [0.01, 0.99]，取 d3 样本上的期望输出
- 对 d1、d3、d4 各算一个 Score X，和 06 的 probe 比值做相关

**如果 Score X 与 probe 比值同向**（d3 最高），你就复现了 Shen 的结论，且用在自己的数据上——这是很强的一个结果。**如果不同向**，更有意思，说明分子指纹域的散度和标签域的散度不同步，值得单独讨论。

代码量很小：

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def score_x(fp_ref, fp_src, clip=(0.01, 0.99)):
    """Domain-classifier divergence score; no labels required."""
    X = np.vstack([fp_ref, fp_src])
    y = np.r_[np.zeros(len(fp_ref)), np.ones(len(fp_src))]
    clf = LogisticRegression(max_iter=1000).fit(X, y)
    p = np.clip(clf.predict_proba(fp_src)[:, 1], *clip)
    return float(p.mean())
```

### 8.3 08 的评估口径要按 Shen 的"参考集"思路定

Shen 的核心是"性能要在**参考集**上衡量"。你的参考集是**主表的验证折**，不是补充源。

所以 08 的双向评估里，**主口径必须是主表验证折的 R²/MAE**，补充源内部的表现是**次要口径**。

**为什么**：如果把"在 d3 上的表现"当成主口径，那加 d3 一定会变好（毕竟训练见过），但这对你关心的"主表泛化"毫无意义。Shen 的教训是——加源后**参考集性能可能下降**，所以必须盯住参考集。

---

## 9. 与 Parrondo-Pizarro (2025) 的分工

这两篇容易混，但角色完全不同：

| | **Parrondo-Pizarro 2025**（DCA） | **Shen 2024**（Data Addition Dilemma） |
|---|---|---|
| 问题 | 两个数据源**能不能合** | 加源之后**会不会变差** |
| 判据 | 化学空间重叠 × 共享分子标注一致性（2×2 定性） | 域分类器的散度（Score XY 定量） |
| 手段 | AssayInspector 工具，统计表 + 可视化 + 报告 | 三级算法 + f-散度理论 |
| 实证 | ADME 端点，XGBoost + ECFP4 | eICU，LR/LGBM/LSTM |
| 结论 | divergent 源单独建；标准化不总有效 | 选最近的源；规模收益与组成漂移权衡 |
| **对你的用途** | **dataset1 判定**（可合，但要处理 3 对异常 + 上尾） | **08 的 d3 行判定**（加/不加） |

**合起来是一条完整的判断链**：

1. **Parrondo-Pizarro 第一层筛**：重叠 + 标注一致性 → 决定"这个源是不是同源"。d1 命中"可合"，d3/d4 零重叠，进入第二层
2. **Shen 第二层筛**：域分类器散度 → 决定"加进去收益是否为负"。d4 散度低，d3 散度高
3. **07 第三层校**：划分策略 → 保证评估口径不虚高
4. **08 最终验**：实际训练对比 → 给出 5×5 误差表

**引用时注意**：Parrondo-Pizarro 讲"合不合"，Shen 讲"加了会不会掉"，07 讲"评得准不准"。三者是串联关系，不是并列关系。

---

## 10. 引用格式

**GB/T 7714**
> SHEN J H, RAJI I D, CHEN I Y. The Data Addition Dilemma[C]//Proceedings of Machine Learning Research: Vol. 252. Machine Learning for Healthcare, 2024: 1–43.

**APA**
> Shen, J. H., Raji, I. D., & Chen, I. Y. (2024). The Data Addition Dilemma. *Proceedings of Machine Learning Research, 252*, 1–43.

**BibTeX**
```bibtex
@inproceedings{shen2024dataaddition,
  title     = {The Data Addition Dilemma},
  author    = {Shen, Judy Hanwen and Raji, Inioluwa Deborah and Chen, Irene Y.},
  booktitle = {Proceedings of Machine Learning for Healthcare},
  series    = {Proceedings of Machine Learning Research},
  volume    = {252},
  pages     = {1--43},
  year      = {2024},
  url       = {https://arxiv.org/abs/2408.04154}
}
```

---

*整理日期：2026-12-16*
