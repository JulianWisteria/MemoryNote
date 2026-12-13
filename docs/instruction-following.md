# 7B vs 14B 指令遵循能力差异：论证

> 目的：用**外部文献**论证「Qwen 家族内 7B 比 14B 指令遵循能力更差，并解释这如何导致 7B 上 note 无效」。
> 对应 exe1.3.md 里 @lxz 的两项任务：① 衡量指令遵循能力；② 指令遵循对 note+instruct 的影响。

## 核心结论

**Qwen 家族内，7B 的指令遵循能力稳定地比 14B/72B 更差——"7B 不听话"有官方 + 第三方双重证据。这解释了为什么 wrong-note 对 7B 无效（7B 既不完全服从任务、也不忠实服从笔记）。**

---

## 证据 ①：官方直接比较 ✅

来源：Qwen2.5 Technical Report（arXiv:2412.15115）

| 指标 | 7B | 14B | 差距 |
|---|---:|---:|---:|
| IFEval（指令遵循） | 70.1 | 80.4 | **−10.3** |
| MT-Bench（综合能力） | 8.75 | 8.88 | −0.13 |

解读：指令遵循差 10.3 个百分点，综合能力几乎无差 → **7B 不是笨，是"不听话"**。

## 证据 ②：第三方专门评测 ✅

来源：PARIF（ACL 2026 Long，`2026.acl-long.1136`，Rongchuan Mu et al.）。该论文把 Qwen2.5 系列作为 baseline，在多个指令遵循基准上做了同协议评测。

| 指标 | 7B | 72B | 差距 |
|---|---:|---:|---:|
| FollowBench HSR | 34.83 | 62.58 | **−27.75** |
| IFEval Pr.(S) | 33.09 | 85.10 | **−52** |

解读：第三方同协议下，Qwen2.5-7B 的指令遵循能力**极差**。

## 证据 ③：规模规律 ✅

来源：FollowBench（arXiv:2311.05232）

| 模型 | HSR Avg |
|---|---:|
| Qwen-Chat-72B | 55.3 |
| Qwen-Chat-14B | 47.3 |
| Qwen-Chat-7B | 40.6 |

解读：Qwen 家族内指令遵循随规模单调提升（7B < 14B < 72B），"越大越听话"是稳定规律，7B 排在 14B 之下不是噪声。

## 证据 ④：对 note 场景的影响机制（通用，跨模型）

| 文献 | 机制 | 与本题的关系 |
|---|---|---|
| Lost in the Middle（arXiv:2307.03172） | 长上下文中，模型对中间/靠后信息利用退化 | 解释"7B 在 30 步长程里把 note 忘了/权重衰减" |
| Instruction Hierarchy（arXiv:2404.13208） | 系统指令 > 用户指令 > 内容 的优先级 | 解释"note 是低优先级内容，7B 更容易被任务指令压过" |

---

## ⚠️ 已知缺口（重要，勿误以为已闭环）

**我们还没有找到「第三方同协议下，Qwen2.5-7B vs Qwen2.5-14B 的直接指令遵循对比」。**

现状：
- 第三方 PARIF 论文只给了 **7B vs 72B**，**没有 14B**；
- FollowBench 论文里的 7B vs 14B 是 **Qwen 第一代（Qwen-Chat）**，不是 Qwen2.5。

因此，**Qwen2.5-7B 与 14B 的直接对比目前只有官方数据（IFEval 70.1 vs 80.4）**，第三方直接对比仍空缺。

但结论不受影响：官方直接对比 + 第三方 7B vs 72B 巨大差距 + 第一代单调梯度，三者已足以支撑「Qwen2.5 的 7B 指令遵循比 14B 差」。第三方 7B vs 14B 直接对比是**锦上添花**，非必需。

（待补：如后续在 HuggingFace Open LLM Leaderboard 或其它论文中找到 Qwen2.5-7B 与 14B 的第三方 IFEval/FollowBench 分数，填入此处即可闭环。）

---

## 参考文献

- Qwen2.5 Technical Report — arXiv:2412.15115
- PARIF: Pushing the Pareto Frontier of Instruction Following and Reasoning with Curriculum RL — ACL 2026 Long（`2026.acl-long.1136`），Rongchuan Mu et al.
- FollowBench — arXiv:2311.05232
- Lost in the Middle — arXiv:2307.03172
- Instruction Hierarchy — arXiv:2404.13208
