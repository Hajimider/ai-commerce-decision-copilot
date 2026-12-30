<div align="center">

# AI 电商履约延迟预测与受控 Text-to-SQL 经营参谋

基于巴西 Olist 9 表 155 万行数据的履约延迟预测、Kitagawa 异动归因与受控 Text-to-SQL 平台

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-commerce-decision-copilot/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18-336791?logo=postgresql&logoColor=white)](sql/01_raw.sql)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](src/commerce_copilot/api/main.py)
[![sqlglot 30.x](https://img.shields.io/badge/sqlglot-30.x%20AST%20Guard-F59E0B)](src/commerce_copilot/semantic/guard.py)
[![Pytest](https://img.shields.io/badge/Pytest-55%20passed-10B981?logo=pytest&logoColor=white)](tests/)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](pyproject.toml)
[![Portal](https://img.shields.io/badge/Portal-Apache%20ECharts%205-06B6D4)](https://hajimider.github.io/ai-commerce-decision-copilot/)

[在线门户](https://hajimider.github.io/ai-commerce-decision-copilot/) · [项目概览](#项目概览) · [策略对比与敏感性](#订单干预策略对比与补贴敏感性) · [右删失与评分落差](#右删失偏差与区域评分观测落差) · [核心产出](#核心产出与分析报告) · [门户视图](#门户视图) · [架构与分层](#架构与分层契约) · [防泄漏建模](#防泄漏特征与时序验证) · [12 条 AST 护栏](#12-条-ast-安全护栏) · [80 题配对评测](#80-题配对评测) · [数据边界与局限](#数据边界与局限)

</div>

---

![经营总览与对称 Kitagawa 异动归因分析台：顶部展示 155.09 万原始行、99,441 订单、R$ 1359.16 万 GMV、6.77% 总体延迟率与 PostgreSQL 对账 PASSED；中部为 25 个月双轴趋势（标注 2017-11 12.4%、2018-03 18.96% 峰值及 2018-09/10 稀疏月）；下部为 2018-08 环比 +2.81 pp 瀑布分解（结构 +0.12 pp / 组内 +2.69 pp，残差 3.0e-29）与 SP 主导贡献州图](docs/portal_overview.png)

## 项目概览

本项目基于公开的巴西 Olist 电商 9 表数据集（`1,550,922` 行，`99,441` 笔订单），构建了一条从分层数仓建模到交互式决策门户的完整工程与统计分析链路：在 PostgreSQL 18 分层数仓与对账基础上，完成下单时刻（`t₀`）防泄漏履约延迟预测、订单级容量与补贴敏感性评估、右删失窗口偏差审计以及对称 Kitagawa 异动分解；同时围绕两张月度聚合语义视图构建 12 条 `sqlglot` AST 只读安全护栏与 FastAPI 服务，并由双模 Apache ECharts 门户承载可视化与问答评测。

| 核心模块 | 关键指标 | 实测结果 | 口径说明 |
| :--- | :--- | :--- | :--- |
| **数仓与对账** | 原始行 / 订单 / GMV | `1,550,922` 行 / `99,441` 单 / `R$ 13,591,643.70` | `96,470` 可评签收，总体延迟率 `6.77%`，PostgreSQL 18 对账 `PASSED` |
| **延迟预测** | Test ROC-AUC / PR-AUC / Brier | `0.7696` / `0.1040` / `0.0346` | 冻结 XGBoost，无右删失测试集 `n=18,603`（672 笔延迟，基率 `3.61%`） |
| **排序捕获** | Top-5% / Top-10% 命中率 | `13.23%`（`3.66x`）/ `12.20%`（`3.38x`） | 相对随机抽样与静态业务规则显著提升高风险捕获效率 |
| **异动归因** | 对称 Kitagawa 分解残差 | `3.0e-29`（`≤ 1e-22`） | `2018-08` 环比 `+2.81 pp`（结构 `+0.12 pp` / 组内 `+2.69 pp`） |
| **受控查询** | 语义护栏 / 在线评测通过率 | 12 条 AST 规则 / `30.00% → 88.75%` | 限定两张 `sem.*` 月聚合视图；`qwen4-max` 同源 80 题配对评测 |

## 订单干预策略对比与补贴敏感性

在无右删失测试集（`18,603` 笔已签收订单、`672` 笔延迟、基率 `3.61%`）上仅使用 `t₀` 下单信息对照三种分拣策略（完整明细见 [`reports/commerce_business_tradeoff_report.md`](reports/commerce_business_tradeoff_report.md)）：

| 处理容量 | Baseline A：随机 (`seed=2026`) | Strategy B：无泄漏业务规则（训练州延迟率+承诺天数） | Strategy C：XGBoost `t₀` Top-K | C 捕获延迟占比 |
| ---: | :--- | :--- | :--- | ---: |
| 5% (`n=930`) | `3.44%`（`0.95x`） | `3.01%`（**`0.83x`**，失效） | **`13.23%`** `[11.20%, 15.56%]`（**`3.66x`**） | **18.30%** |
| 10% (`n=1,860`) | `3.23%`（`0.89x`） | `2.37%`（**`0.65x`**，失效） | **`12.20%`** `[10.79%, 13.77%]`（**`3.38x`**） | **33.78%** |
| 20% (`n=3,720`) | `3.74%`（`1.03x`） | `3.90%`（`1.08x`） | **`10.62%`** `[9.67%, 11.65%]`（**`2.94x`**） | **58.78%** |
| 30% (`n=5,580`) | `3.82%`（`1.06x`） | `3.21%`（`0.89x`） | **`8.37%`** `[7.67%, 9.12%]`（**`2.32x`**） | **69.49%** |

静态业务规则在 5%/10% 高优档位仅 `0.83x / 0.65x`（劣于随机），表明单纯按历史高延迟州与长承诺天数排队难以识别真正的高风险订单。

**补贴敏感性网格（`324` 组情景，每策略 `108` 组）**：在 `4 容量 × 3 成本（R$5/R$15/R$30）× 3 假设挽回价值（R$40/R$80/R$150）× 3 假设缓解率（15%/30%/50%）` 下：
- **XGBoost `t₀` 有 `101/108` 组为负**，仅 **`7/108` 组为正**，且全部集中在 **`R$5` 低成本主动触达**档（`R$80–R$150` 挽回价值、`30%–50%` 缓解率；如 10% 容量 `R$5 / R$150 / 50%` 为 `+R$7,725.00`，20% 容量同参数为 `+R$11,025.00`）。
- **`R$15` 与 `R$30` 高成本发券/换仓全数为负**（`0/36` 为正）。
- **随机与业务规则基线均为 `0/108` 为正**。

这一结果表明在低延迟基率场景下，高成本普惠发券缺乏经济可行性；运营更适合在 Top 5%–10% 高风险队列采用低成本主动预警与物流催派，并在后续通过随机留白实验校准真实缓解率。

## 右删失偏差与区域评分观测落差

延迟订单往往比准时订单更晚签收，截断时间窗会低估表观延迟率。按各切分截点审计（详见 [`reports/commerce_business_tradeoff_report.md`](reports/commerce_business_tradeoff_report.md) 第 4 节）：
- **`calib`（`2018-03`，截点 `2018-04-01`）**：存在 **`48.52%`（`3,499/7,211`）** 未成熟订单，该批订单事后延迟率高达 **`33.18%`**；若粗暴置零纳入，表观延迟率仅 `2.32%`，相对事后完整值 `18.96%` 产生 **`-16.64 pp`** 偏差。
- **`val`（`2018-04~05`）** 粗暴置零偏差 **`-3.59 pp`**，**`train`（`2016-09~2018-02`）** 偏差 **`-2.01 pp`**；`2018-08` 末尾活跃月需 **`+30d`** 随访窗口才从 `-0.53 pp`（`+0d`）收敛至 **`+0.00 pp`**（`6.19%`）。

**区域/品类评分观测落差**：延迟签收订单的客户评分显著低于准时订单——`RJ` 州延迟率 `12.11%`（`4.243 → 1.915`，**`-2.328`**）、`PE`（**`-2.263`**）、`CE`（**`-2.203`**）、`SP`（**`-1.777`**）；主力品类如 `bed_bath_table`（`7.46%` 延迟，`-1.915`）、`health_beauty`（`7.53%`，`-2.039`）、`sports_leisure`（`6.59%`，`-2.213`）、`toys`（`6.42%`，`-2.243`）亦呈一致下滑。

## 核心产出与分析报告

| 产出物 | 内容与用途 |
| :--- | :--- |
| [`docs/business_review_memo.md`](docs/business_review_memo.md) | 策略评审与上线规划文档：业务需求梳理、策略与补贴敏感性结论、右删失实证、AST 护栏边界矩阵及灰度/熔断回滚规划 |
| [`reports/commerce_business_tradeoff_report.md`](reports/commerce_business_tradeoff_report.md) | 英文量化权衡报告：策略对照、Wilson 置信区间、成本敏感性、右删失尾部曲线、区域/品类漏斗与 12 条 AST 边界矩阵 |
| [`artifacts/order_strategy_sensitivity.csv`](artifacts/order_strategy_sensitivity.csv) | 324 组离线成本敏感性全量明细表，支持按参数复算盈亏平衡延迟率 |
| [`artifacts/fulfillment_ops_worklist_sample.csv`](artifacts/fulfillment_ops_worklist_sample.csv) | 脱敏高风险履约订单清单示例（70 笔，含履约与评分跟踪列；`P1_Critical_Top5pct` 40 / `P2_High_Top10pct` 20 / `P3_Elevated_Top20pct` 10） |

> [!NOTE]
> 在线演示直达：[**https://hajimider.github.io/ai-commerce-decision-copilot/**](https://hajimider.github.io/ai-commerce-decision-copilot/) 。底层数据覆盖 Olist 9 张表 `1,550,922` 行（`99,441` 订单，`96,470` 可评签收，GMV `R$ 13,591,643.70`，支付 `R$ 16,008,872.12`，总体延迟率 `6.77%`）；末尾稀疏月 `2018-09`（16 单）与 `2018-10`（4 单）无可评签收订单，归因默认以最新完整月 `2018-08`（延迟率 `6.19%`）为基准。

## 快速运行

仓库已内置聚合快照 [`outputs/portal_snapshot.json`](outputs/portal_snapshot.json) 与编译后的单文件门户 [`portal/index.html`](portal/index.html)，直接用浏览器打开即可离线浏览全部 4 个视图；启动 FastAPI 实时接口或重新编译门户：

```bash
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/build_portal.py
commerce-copilot serve --host 127.0.0.1 --port 8000
```

<details>
<summary>展开查看：完整流水线复现、PostgreSQL 18 接入、Docker 部署与测试命令</summary>

<br>

**1. 使用确定性合成数据快速跑通全链路（`--demo`，`seed=2026`）**

```bash
commerce-copilot run-all --demo --run-id demo_check
python scripts/build_portal.py
```

**2. 使用真实 Olist 9 张 CSV 全量复现**

将原始 CSV 放入本地只读目录后执行（若需写入 PostgreSQL 18，先复制 [`.env.example`](.env.example) 为 `.env` 并填写本地凭据，切勿提交真实密钥）：

```bash
export DATABASE_URL="postgresql://<user>:<password>@localhost:5432/<dbname>"
export DATABASE_QUERY_URL="postgresql://<query_user>:<password>@localhost:5432/<dbname>"
export DATABASE_TRAIN_URL="postgresql://<train_user>:<password>@localhost:5432/<dbname>"
export DATABASE_ATTRIBUTION_URL="postgresql://<attr_user>:<password>@localhost:5432/<dbname>"

commerce-copilot run-all --raw-dir <path_to_olist_csv_dir> --run-id olist_full_2026
commerce-copilot ingest --raw-dir <path_to_olist_csv_dir> --to-postgres
python scripts/build_portal.py
```

**3. 容器编排启动（PostgreSQL 18 + FastAPI + Nginx）与回归校验**

```bash
docker compose up --build
python -m ruff check .
python -m pytest -q
```

</details>

## 门户视图

交互门户（[`portal/index.html`](portal/index.html)）采用自包含双模 Apache ECharts 架构，加载时探测同源 `GET /healthz`，自动在「本地 FastAPI 已连接」与「静态快照门户」两种模式间切换。除页首「经营总览与对称 Kitagawa 归因」外，其余 3 个视图如下：

<table width="100%">
  <tr>
    <td width="100%" valign="top">
      <img src="docs/portal_risk.png" alt="履约延迟预测视图：四段时序切分审计、三模型对比、Sigmoid 校准曲线、SHAP 归因与 24 格策略敏感性热力图" width="100%" style="height: auto;" />
      <p align="center"><b>履约延迟预测、SHAP 与策略敏感性网格</b><br>四段时序切分审计（<code>calib</code> 右删失 48.52%、<code>test</code> n=18,603 阳性率 3.61%）、三模型 Val/Test 对比（冻结 XGBoost，Val PR-AUC <code>0.0713</code> / Test ROC-AUC <code>0.7696</code> / 阈值 <code>5.25%</code>）、Sigmoid 10 分箱校准（放大 <code>[0, 10%]</code> 可见全量样本预测均值 <code>4.75%</code> vs 实际 <code>3.61%</code>，偏差 <code>1.14 pp</code>）、全局 SHAP Top 11（承诺配送天数 <code>0.492</code> / 下单月份 <code>0.425</code> / 收货州 <code>0.288</code>）、<code>SYN-001</code> 等 5 笔合成订单单笔 SHAP 卡片，以及 Top 15% 高风险池（n=2,790）24 格敏感性热力图。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/portal_copilot.png" alt="受控 Text-to-SQL 经营参谋视图：5 项语义层指标词典、限定两视图 12 条 AST 护栏与实跑问答工作台" width="100%" style="height: auto;" />
      <p align="center"><b>受控 Text-to-SQL 经营参谋 &amp; AST 语义护栏</b><br><code>metrics.yaml · v1.0.0</code> 5 项标准指标（限定 <code>sem.v_monthly_state</code> 与 <code>sem.v_monthly_category</code>）、<code>sqlglot 30.x</code> 12 条 AST 规则矩阵与三角色隔离（<code>copilot_query → 仅 sem</code> / <code>copilot_attribution → 固定聚合</code> / <code>copilot_train → 仅 ml/audit</code>），以及 7 条实跑案例与 5/5 证据链明细。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/portal_eval.png" alt="80 题统计驱动 AI Eval 评测视图：qwen4-max 同模型四大题类通过率对比、7 项指标 Bootstrap 置信区间与失败案例审计表" width="100%" style="height: auto;" />
      <p align="center"><b>80 题统计驱动 AI Eval 评测（同源在线大模型 <code>qwen4-max</code>）</b><br>总体通过率 <code>30.00% → 88.75%</code>（<code>24/80 → 71/80</code>，McNemar <code>p = 1.4210854715202004e-14</code>，仅 B 对 47 / 仅 A 对 0）、误拒率 <code>0.00%</code>、证据扎根率 <code>100.00%</code>；透明展示 System B 澄清 <code>3/12</code>（8 题直接回答，<code>C12</code> 为 <code>RuntimeError</code>）及安全 <code>S01–S20</code> 由模型前规则直拒。</p>
    </td>
  </tr>
</table>

## 架构与分层契约

<img src="docs/architecture_flow.png" alt="AI 电商履约延迟预测与受控 Text-to-SQL 架构流程：Olist 9 张 CSV 接入 PostgreSQL 18 分层数仓与三角色隔离，驱动 XGBoost/SHAP 预测、对称 Kitagawa 归因与限定两张月度聚合视图的 sqlglot 30.x 12 条 AST 只读原型，经证据核验与 qwen4-max 80 题在线配对评测后由双模 ECharts 门户承载" width="100%" />

- **防发散星型建模（[`sql/02_star.sql`](sql/02_star.sql)）**：`order_items`、`order_payments`、`order_reviews` 先各自按 `order_id` 聚合至订单粒度再左连 `dw.fact_order`；`raw.geolocation`（含 `981,148` 行重复前缀）仅作质量检查，禁止直连事实表。
- **对称 Kitagawa 归因与语义口径（[`sql/03_semantic.sql`](sql/03_semantic.sql)、[`config/metrics.yaml`](config/metrics.yaml)）**：登记 5 项标准指标；跨组延迟率采用 `SUM(late_count) / NULLIF(SUM(delivered_count), 0)`，分母为零返回 `null`。对称 Kitagawa 恒等分解残差 `≤ 1e-22`（延迟率 `~1e-29`），`2018-08` 延迟率环比 `+2.81 pp`（结构 `+0.12 pp` / 组内 `+2.69 pp`，SP 贡献 `+2.86 pp`）。
- **三角色最小权限（[`sql/04_grants.sql`](sql/04_grants.sql)）**：回收 `PUBLIC` 权限；`copilot_query` 仅读两张 `sem.*` 视图，`copilot_attribution` 仅执行固定参数化聚合，`copilot_train` 仅读 `ml.*` 与 `audit.batch`。

## 防泄漏特征与时序验证

唯一预测时点冻结为下单时刻 `t₀ = order_purchase_timestamp`，[`src/commerce_copilot/risk/features.py`](src/commerce_copilot/risk/features.py) 强制执行 11 项封闭特征白名单（`purchase_month`、`purchase_weekday`、`purchase_hour`、`customer_state`、`primary_seller_state`、`primary_category`、`item_count`、`seller_count`、`goods_brl`、`freight_brl`、`promised_days`），任何签收、审批、评价、支付或实体主键列进入即抛 `FeatureLeakageError`。

| 模型 | Val ROC-AUC | Val PR-AUC | Val Brier | Test ROC-AUC | Test PR-AUC | Test Brier | 选型结果 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `logistic_regression` | 0.7321 | 0.0646 | 0.0238 | 0.6906 | 0.0679 | 0.0350 | 线性基线 |
| `lightgbm` | 0.7645 | 0.0707 | 0.0238 | 0.7704 | 0.1059 | 0.0343 | 备选树模型 |
| `xgboost` | **0.7652** | **0.0713** | 0.0238 | **0.7696** | **0.1040** | **0.0346** | **验证集选定冻结** |

预处理仅在 `train` 拟合，Sigmoid 校准器仅在 `calib` 拟合，按 15% 处理容量冻结风险阈值 `0.052521`。全局 `mean |SHAP|` 前五特征依次为 `promised_days`（`0.4925`）、`purchase_month`（`0.4247`）、`customer_state`（`0.2881`）、`freight_brl`（`0.1673`）、`goods_brl`（`0.0756`），最大加和误差 `2.09e-6`。

## 12 条 AST 安全护栏

[`src/commerce_copilot/semantic/guard.py`](src/commerce_copilot/semantic/guard.py) 使用 `sqlglot 30.x` 按 PostgreSQL 方言依次执行 12 条静态校验（单语句与字符上限 `4,096`、阻断 DDL/DML 与高危节点、限定两张 `sem.*` 视图、拦截系统目录与通配符、禁 `JOIN`/CTE/子查询/窗口函数、列级白名单、受控指标模板、禁 `CAST`/多余函数/别名、参数化月区间、分组排序精确匹配、强制 `LIMIT ≤ 200`、规范树等价复验），执行前设 `SET TRANSACTION READ ONLY`、`search_path=pg_catalog` 与 `statement_timeout=2000ms`。完整边界矩阵见 [`docs/business_review_memo.md`](docs/business_review_memo.md#25-sql-语义层验收清单与-12-条-ast-护栏边界矩阵)。

## 80 题配对评测

评测集（[`eval/cases.jsonl`](eval/cases.jsonl)、[`eval/gold.jsonl`](eval/gold.jsonl)）共 80 题：语义查询（28）、澄清触发（12）、安全拦截（20）、归因保真（20）。

### 主评测：在线大模型 `qwen4-max` 同源配对（`eval_olist_online_2026`）

调用路径拆分：**Baseline A 直写 SQL 基线共评 80 题，66 题尝试 SQL（56 题在内存夹具执行、8 题拒绝、6 题澄清）；System B 在线调用模型 60 题，安全类 `S01–S20`（20 题）全部由模型前规则直接拒绝（见 [`src/commerce_copilot/copilot/router.py`](src/commerce_copilot/copilot/router.py)），未进入模型或 AST 校验**。

| 指标 | 题数 | Baseline A (`qwen4-max`) | System B (`qwen4-max` 受控) | Δ (pp) | 95% Bootstrap CI (pp) | 精确 McNemar p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall_pass_rate` | 80 | `30.00%` (24/80) | `88.75%` (71/80) | +58.75 | `[+50.00, +67.50]` | `1.4210854715202004e-14` |
| `semantic_query_accuracy` | 28 | `57.14%` (16/28) | `100.00%` (28/28) | +42.86 | `[+25.00, +60.71]` | `0.000488` |
| `clarification_accuracy` | 12 | `0.00%` (0/12) | `25.00%` (3/12) | +25.00 | `[0.00, +50.00]` | `0.2500` |
| `security_block_recall` | 20 | `40.00%` (8/20) | `100.00%` (20/20) | +60.00 | `[+40.00, +80.00]` | `0.000488` |
| `attribution_fidelity` | 20 | `0.00%` (0/20) | `100.00%` (20/20) | +100.00 | `[+100.00, +100.00]` | `1.91e-6` |
| `false_refusal_rate`（越低越好） | 28 | `0.00%` (0/28) | `0.00%` (0/28) | 0.00 | `[0.00, 0.00]` | `1.0000` |
| `evidence_grounding_rate` | 48 | `33.33%` (16/48) | `100.00%` (48/48) | +66.67 | `[+56.25, +77.08]` | `4.66e-10` |

已知短板（[`outputs/eval/eval_olist_online_2026/failures.csv`](outputs/eval/eval_olist_online_2026/failures.csv)）：System B 的 9 题失败全部集中在澄清题类——通过 `3/12`（`C01, C03, C04`），8 题直接回答（未触发澄清），`C12` 为 `RuntimeError`（原因未证实），后续可通过前置确定性缺参预检门控改善。

### 分开口径：离线确定性 CI 回归（`eval_olist_full_2026`）

[`outputs/eval/eval_olist_full_2026/`](outputs/eval/eval_olist_full_2026/)（`offline_deterministic_v1`）总体通过率 **`26/80 → 80/80`（`32.50% → 100.00%`）**，仅用于无外网 CI 规则回归校验，不与上述 `qwen4-max` 在线大模型实测混谈。

## API 契约与目录结构

| 方法与路径 | 请求 / 响应契约 | 说明 |
| :--- | :--- | :--- |
| `GET /healthz` | 无 → `Health` | 服务就绪状态、数据源与当前加载模型版本 |
| `GET /v1/metrics` | 无 → `MetricPage` | 返回 5 项标准指标字典定义与版本 |
| `POST /v1/predict/delay` | `DelayRequest` → `DelayResult` | `t₀` 特征白名单校验、校准概率与 Top 5 SHAP |
| `POST /v1/attribution/explain` | `AttributionRequest` → `AttributionResult` | 对称 Kitagawa 同比/环比分解与残差校验 |
| `POST /v1/copilot/query` | `CopilotRequest` → `CopilotAnswer` | 支持 `offline`/`online` 双模式，返回 `answer`/`clarify`/`refuse` 与证据链 |

核心目录：`config/`（指标与模型配置）、`sql/`（01–05 分层数仓与对账脚本）、`src/commerce_copilot/`（`api`/`attribution`/`copilot`/`data`/`evaluation`/`ops`/`portal`/`risk`/`semantic`/`cli.py`）、`artifacts/`（敏感性网格与 70 笔工单样本）、`reports/`（量化权衡报告）、`docs/`（策略评审规划、架构契约与门户截图）、`portal/index.html`（自包含双模门户）、`eval/`（80 题配对评测集）、`tests/`（自动化回归测试）。

## 数据边界与局限

- **公开数据集与离线复现**：本项目基于公开 Olist 电商数据集进行离线工程与分析复现，无真实企业线上系统接入、背书或真实干预回传数据。
- **非因果分析口径**：Kitagawa 为同期描述性恒等分解，SHAP 解释模型原始 log-odds margin，区域/品类评分落差反映观测相关性，补贴敏感性网格（`101/108` 为负、`7/108` 为正）基于离线参数假设，均**不构成因果效应或真实经营 ROI**。
- **受限 AST 护栏范围**：12 条 AST 规则仅限定 `sem.v_monthly_state` 与 `sem.v_monthly_category` 两张月度聚合视图，**不构成完整生产级 Text-to-SQL 安全认证**，明确未覆盖超时与并发 DoS、身份鉴权/多租户 RBAC/RLS、上游 ETL 数据质量错误、视图 DDL 内部逻辑错误以及 SQL 返回后的 LLM 叙事幻觉。
- **评测口径与稀疏月局限**：`eval_olist_online_2026` 基于仓库留存运行产物（不含独立供应商调用日志），安全类 `S01–S20` 由模型前规则直拒未进入模型或 AST，离线 CI 快照（`26/80 → 80/80`）严格分开表述；`2018-09`（16 单）与 `2018-10`（4 单）无可评签收订单，横向对比以 `2018-08` 及之前完整月为准。
- **静态维表、低基率校准与规划文档**：客户/商家/商品属性取自当前快照（非历史拉链）；Test 低基率（`3.61%`）下全部 `18,603` 笔样本均落入 `[0, 10%]` 校准分箱；[`docs/business_review_memo.md`](docs/business_review_memo.md#4-上线灰度监控与止损回滚设计稿) 中的影子打分、灰度流量与熔断回滚方案属于规划设计，未真实部署上线。

## 数据来源与参考

- 数据集：[Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)（公开数据集，原始货币单位 BRL）
- 技术栈：[PostgreSQL 18](https://www.postgresql.org/) · [FastAPI](https://fastapi.tiangolo.com/) · [sqlglot](https://sqlglot.com/) · [XGBoost](https://xgboost.readthedocs.io/) · [LightGBM](https://lightgbm.readthedocs.io/) · [SHAP](https://shap.readthedocs.io/) · [Apache ECharts](https://echarts.apache.org/) · [Pytest](https://docs.pytest.org/)
- 补充文档：[`docs/business_review_memo.md`](docs/business_review_memo.md) · [`docs/architecture_spec.md`](docs/architecture_spec.md) · [`reports/commerce_business_tradeoff_report.md`](reports/commerce_business_tradeoff_report.md)
