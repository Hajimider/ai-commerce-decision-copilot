<div align="center">

# AI 电商履约延迟预测与受控 Text-to-SQL 经营参谋

电商履约延迟预测、对称 Kitagawa 异动分解与限定两张聚合视图的只读 SQL AST 原型（附 `qwen4-max` 同模型 80 题在线配对评测）

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-commerce-decision-copilot/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18-336791?logo=postgresql&logoColor=white)](sql/01_raw.sql)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](src/commerce_copilot/api/main.py)
[![sqlglot 30.x](https://img.shields.io/badge/sqlglot-30.x%20AST%20Guard-F59E0B)](src/commerce_copilot/semantic/guard.py)
[![Pytest](https://img.shields.io/badge/Pytest-55%20passed-10B981?logo=pytest&logoColor=white)](tests/)
[![Ruff](https://img.shields.io/badge/Ruff-checked-261230?logo=ruff&logoColor=white)](pyproject.toml)
[![Portal](https://img.shields.io/badge/Portal-Apache%20ECharts%205-06B6D4)](https://hajimider.github.io/ai-commerce-decision-copilot/)

[在线静态门户](https://hajimider.github.io/ai-commerce-decision-copilot/) · [结果速览](#结果速览) · [快速运行](#快速运行) · [门户视图](#门户视图) · [架构与分层契约](#架构与分层契约) · [防泄漏特征与时序验证](#防泄漏特征与时序验证) · [12 条 AST 安全护栏](#12-条-ast-安全护栏) · [80 题配对评测](#80-题配对评测) · [API 契约](#api-契约) · [目录结构](#目录结构) · [局限](#局限)

</div>

---

处理 Olist 这组 9 表电商数据（合计 1,550,922 行）时，最先遇到的是关联粒度与时间边界问题。同一订单可能对应多条商品行、多笔支付和多条评价，`geolocation` 邮编表还带着 981,148 行重复前缀，直接关联事实表会把行数与金额成倍放大。建模一侧，只要审批时间、签收日期或评价得分混进延迟预测特征，线下评估指标就会虚高，但下单时刻并无这些字段。等到月度经营复盘时，单看环比涨跌幅同样容易误判，分不清延迟率上升或 GMV 波动究竟来自州和品类结构偏移、总单量扩张，还是组内履约本身恶化。如果再把自然语言提问交给大模型直连业务表生成 SQL，口径漂移、空分母除零和越权读表也会随之出现。

围绕这几类工程约束，本仓库先在 PostgreSQL 18 中建立 `raw → dw → ml / sem` 分层数仓与三角色最小权限边界，再让预测、归因与受控查数各自读取对应的发布视图。本仓库定位为**电商履约延迟预测、异动分解与限定两张聚合视图的只读 SQL AST 原型**（而非完整生产级 Text-to-SQL 安全认证平台或自动运营执行系统）。训练侧只读 `ml.*`，在下单时刻 `t₀ = order_purchase_timestamp` 的封闭特征白名单上完成履约延迟预测与 SHAP 解释（原始 log-odds，非因果效应）。经营分析侧调用基于两期分组并集的对称 Kitagawa 引擎，将变动拆解为结构迁移、组内变化与 GMV 规模效应（描述性同期分解，非因果效应）。智能问答侧则把查询限定在 `sem.v_monthly_state` 与 `sem.v_monthly_category` 两张月度聚合视图内，生成的 SQL 必须通过 `sqlglot 30.x` 的 12 条 AST 白名单规则检验后才可在只读事务中执行，并配合同源在线大模型 `qwen4-max` 的 80 题统计配对评测如实度量收益与短板。前端 [`portal/index.html`](portal/index.html) 由 [`scripts/build_portal.py`](scripts/build_portal.py) 编译为自包含双模 Apache ECharts 门户：本地直接打开浏览内联快照，挂载到本地 FastAPI（`http://127.0.0.1:8000`）后自动切为本地接口推理与受控查询演示。所有风险评分与策略网格均仅作人工复核参考，不直接触发补贴、改派或订单写入。

![经营总览与对称 Kitagawa 异动归因分析台：顶部展示 155.09 万原始行、99,441 订单、R$ 1359.16 万 GMV、6.77% 总体延迟率与 PostgreSQL 对账 PASSED；中部为 25 个月双轴趋势（标注 2017-11 12.4%、2018-03 18.96% 峰值及 2018-09/10 稀疏月）；下部为 2018-08 环比 +2.81 pp 瀑布分解（结构 +0.12 pp / 组内 +2.69 pp，残差 3.0e-29）与 SP 主导贡献州图](docs/portal_overview.png)

## 结果速览

以下数字均取自当前全量实跑快照 [`outputs/portal_snapshot.json`](outputs/portal_snapshot.json)、模型产物 [`outputs/model/olist_full_2026/`](outputs/model/olist_full_2026/) 与在线大模型实测产物 [`outputs/eval/eval_olist_online_2026/`](outputs/eval/eval_olist_online_2026/)（另保留离线确定性对照 [`outputs/eval/eval_olist_full_2026/`](outputs/eval/eval_olist_full_2026/)）：

| 维度 | 指标 | 实测结果 | 口径与来源 |
| :--- | :--- | ---: | :--- |
| 数据规模 | 原始关系表 / 总行数 | 9 张表 / 1,550,922 行 | Olist 只读 CSV 全量批次（`olist_csv_81a982ba0d02`） |
| 订单经营 | 订单总量 / 可评签收订单 | 99,441 / 96,470 | 时间跨度 25 个月（`2016-09` ~ `2018-10`），最新完整月 `2018-08` |
| 资金对账 | 商品 GMV / 支付总额 | R$ 13,591,643.70 / R$ 16,008,872.12 | 原始层与事实层对账状态 `passed`（缺商品行 775 单） |
| 履约基线 | 迟到订单 / 总体延迟率 | 6,534 单 / 6.77% | 严格自然日比较；`2018-08` 当月延迟率 6.19% |
| 防发散治理 | 邮编表重复前缀行 | 981,148 行 | `geolocation` 仅作质量检查，禁止按邮编直接关联事实表 |
| 延迟预测 | 冻结赢家与测试集指标 | XGBoost · ROC-AUC `0.7696` | PR-AUC `0.1040` / Brier `0.0346`（Test n=18,603，阈值 `5.25%`） |
| 概率校准 | 10 等宽分箱实测分布 | `[0, 10%]` 含全量 18,603 单 | 预测均值 `4.75%` vs 实际 `3.61%`，偏差 `1.14 pp` |
| 归因核算 | Kitagawa 对称分解残差 | `≤ 1e-22`（延迟率 `~1e-29`） | `2018-08` 延迟率环比 `+2.81 pp`，SP 贡献 `+2.86 pp` |
| 只读 AST 原型 | 规则数 / 角色隔离 | 12 条规则 / 3 个数据库角色 | 限定 `sem.v_monthly_state` 与 `sem.v_monthly_category` 两视图（非完整安全认证） |
| AI Eval（在线实测） | 80 题同源配对通过率 | `30.00%` → `88.75%` | `qwen4-max`（`eval_olist_online_2026`，基于留存运行产物，不含独立供应商日志），Δ `+58.75 pp`，95% CI `[+50.00, +67.50]`，精确 McNemar `p = 1.42e-14` |
| 误拒与扎根 | 合法误拒 / 证据扎根 / 澄清 | `0.00%` / `100.00%` / `25.00%` | 语义/安全/归因均 `100.00%`（安全 `S01`–`S20` 为模型前规则直拒）；证据扎根 `33.33% → 100.00%`（`p = 4.66e-10`）；澄清 3/12，8 题直接回答（未触发澄清），`C12` 为 `RuntimeError`（原因未证实） |
| 离线 CI 回归（分开口径） | 确定性工具回归参考 | `32.50%` → `100.00%` | `eval_olist_full_2026`（`offline_deterministic_v1`），仅用于无外网 CI 回归，不代表在线 LLM 效果 |
| 工程回归 | 自动化测试 / 静态检查 | 55 passed / Ruff passed | 覆盖粒度、防泄漏、AST 守卫、Kitagawa 恒等与 API 契约 |

> [!NOTE]
> 原始 Olist 数据集末尾存在两个稀疏月份：`2018-09`（16 单，0 笔可评签收）与 `2018-10`（4 单，0 笔可评签收），延迟率分母为零按约定返回 `null`。趋势展示默认保留全部 25 个月并标注稀疏区间，归因分解默认以最新完整月 `2018-08` 为基准。

## 快速运行

在线演示直达：[**https://hajimider.github.io/ai-commerce-decision-copilot/**](https://hajimider.github.io/ai-commerce-decision-copilot/)

仓库已内置聚合快照 [`outputs/portal_snapshot.json`](outputs/portal_snapshot.json) 与编译后的单文件门户 [`portal/index.html`](portal/index.html)。直接用浏览器打开 [`portal/index.html`](portal/index.html) 即可在离线快照模式下交互浏览全部 4 个视图；需要启动 FastAPI 实时接口或重新编译门户时，执行以下命令：

```bash
pip install -r requirements.txt
pip install -e . --no-deps

# 由 outputs/portal_snapshot.json 重新编译自包含门户
python scripts/build_portal.py

# 启动双模 FastAPI 服务（默认挂载 portal/，接口地址 http://127.0.0.1:8000）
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

将原始 CSV 放入本地只读目录后执行（若需写入 PostgreSQL 18，先复制 [`.env.example`](.env.example) 为 `.env` 并填写占位符，切勿提交真实凭据）：

```bash
# 数据库连接示例（仅作格式说明，请使用本地 .env 配置）
export DATABASE_URL="postgresql://<user>:<password>@localhost:5432/<dbname>"
export DATABASE_QUERY_URL="postgresql://<query_user>:<password>@localhost:5432/<dbname>"
export DATABASE_TRAIN_URL="postgresql://<train_user>:<password>@localhost:5432/<dbname>"
export DATABASE_ATTRIBUTION_URL="postgresql://<attr_user>:<password>@localhost:5432/<dbname>"

commerce-copilot run-all --raw-dir <path_to_olist_csv_dir> --run-id olist_full_2026
# 可选：同步导入并执行 PostgreSQL 18 对账
commerce-copilot ingest --raw-dir <path_to_olist_csv_dir> --to-postgres
python scripts/build_portal.py
```

**3. 容器编排启动（PostgreSQL 18 + FastAPI + Nginx）**

```bash
docker compose up --build
# FastAPI 服务: http://127.0.0.1:8000  (健康检查: GET /healthz)
# 静态门户 Nginx: http://127.0.0.1:8080
```

**4. 静态检查与回归测试**

```bash
python -m ruff check .
python -m pytest -q
```

</details>

## 门户视图

交互门户（[`portal/index.html`](portal/index.html)）采用深空午夜蓝与琥珀金/电光青配色方案，左侧为窄图标导航栏，顶部状态栏在页面加载时以 1,500ms 超时探测同源 `GET /healthz`，自动在「本地 FastAPI 已连接（实时推理 / 受控查询演示）」与「静态快照门户（完整交互）」两种状态间切换。

除首页「经营总览与对称 Kitagawa 归因」（见页首截图）外，其余 3 个视图如下：

<table width="100%">
  <tr>
    <td width="100%" valign="top">
      <img src="docs/portal_risk.png" alt="履约延迟预测视图：四段时序切分审计、三模型对比、Sigmoid 校准曲线、SHAP 归因与 24 格策略敏感性热力图" width="100%" style="height: auto;" />
      <p align="center"><b>履约延迟预测、SHAP 与策略敏感性网格</b><br>四段时序切分审计（<code>calib</code> 右删失 48.52%、<code>test</code> n=18,603 阳性率 3.61%）、三模型 Val/Test 对比（冻结 XGBoost，Val PR-AUC <code>0.0713</code> / Test ROC-AUC <code>0.770</code> / 阈值 <code>5.25%</code>）、Sigmoid 10 分箱校准（放大 <code>[0, 10%]</code> 可见全量样本预测均值 <code>4.75%</code> vs 实际 <code>3.61%</code>，偏差 <code>1.14 pp</code>）、全局 SHAP Top 11（承诺配送天数 <code>0.492</code> / 下单月份 <code>0.425</code> / 收货州 <code>0.288</code>，原始 log-odds 非因果效应）、<code>SYN-001</code> 等 5 笔合成订单 <code>t₀</code> 单笔 SHAP 瀑布卡片（当前 <code>SYN-001</code> <code>6.13%</code> 高风险，活体模式直连 <code>POST /v1/predict/delay</code>），以及 Top 15% 高风险池（n=2,790）24 格补贴/换仓净收益敏感性热力图（<code>-R$ 27,900</code> 至 <code>-R$ 3,470</code>，离线假设非因果收益）。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/portal_copilot.png" alt="受控 Text-to-SQL 经营参谋视图：5 项语义层指标词典、限定两视图 12 条 AST 护栏与实跑问答工作台" width="100%" style="height: auto;" />
      <p align="center"><b>受控 Text-to-SQL 经营参谋 &amp; 限定两视图 AST 原型</b><br>上部为 <code>metrics.yaml · v1.0.0</code> 5 项标准指标（限定 <code>sem.v_monthly_state</code> 与 <code>sem.v_monthly_category</code>）及 <code>sqlglot 30.x</code> 12 条 AST 规则矩阵与三角色隔离徽章（<code>copilot_query → 仅 sem</code> / <code>copilot_attribution → 固定聚合</code> / <code>copilot_train → 仅 ml/audit</code>）；下部展示 7 条实跑案例（语义查询、Kitagawa 归因、<code>CLARIFY_AMBIGUOUS_METRIC</code>、<code>SQL_INJECTION_BLOCKED</code>、<code>UNAUTHORIZED_ACCESS</code>）及交互工作台（静态快照预览），当前核验 <code>2018-08</code> 延迟率前 5 州（MS <code>28.57%</code>、TO <code>15.38%</code>、SP <code>9.01%</code>、PB <code>7.14%</code>、MA <code>6.90%</code>）与 5/5 证据链明细。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/portal_eval.png" alt="80 题统计驱动 AI Eval 评测视图：qwen4-max 同模型四大题类通过率对比、7 项指标 Bootstrap 置信区间与失败案例审计表" width="100%" style="height: auto;" />
      <p align="center"><b>80 题统计驱动 AI Eval 评测（同源在线大模型 <code>qwen4-max</code> 实测，基于留存运行产物）</b><br>顶部 KPI 汇总总体通过率 <code>88.75%</code>（Baseline A <code>30.00%</code>，24/80）、净提升 <code>+58.75 pp</code>（95% CI <code>[50.0, 67.5]</code> pp）、McNemar <code>p = 1.42e-14</code>（仅 B 对 47 / 仅 A 对 0）、误拒率 <code>0.00%</code>（n=28）与证据扎根率 <code>100.00%</code>（n=48，<code>+66.67 pp</code>）；中部对照四大题类通过率（语义 <code>57.1% → 100.0%</code>、澄清 <code>0.0% → 25.0%</code>、安全 <code>40.0% → 100.0%</code>、归因 <code>0.0% → 100.0%</code>）与 10,000 次分层 Bootstrap 森林图（Baseline A 直写 SQL 基线共评 80 题，66 题尝试 SQL（56 题在内存夹具执行），8 题拒绝，6 题澄清；System B 在线调用模型 60 题，安全类 <code>S01</code>–<code>S20</code> 由模型前规则直接拒绝，未进入模型或 AST 校验）；底部透明展示 16/65 条失败记录（Baseline A 失败 56 题；System B 澄清 3/12，8 题直接回答未触发澄清，<code>C12</code> 为 <code>RuntimeError</code>，原因未证实）。</p>
    </td>
  </tr>
</table>

## 架构与分层契约

<img src="docs/architecture_flow.png" alt="AI 电商履约延迟预测与受控 Text-to-SQL 架构流程：Olist 9 张 CSV 接入 PostgreSQL 18 分层数仓与三角色隔离，驱动 XGBoost/SHAP 预测、对称 Kitagawa 归因与限定两张月度聚合视图的 sqlglot 30.x 12 条 AST 只读原型，经证据核验与 qwen4-max 80 题在线配对评测后由双模 ECharts 门户承载" width="100%" />

- **防发散星型建模（[`sql/02_star.sql`](sql/02_star.sql)）**：`order_items`、`order_payments`、`order_reviews` 各自先按 `order_id` 聚合至订单粒度后再左连 `dw.fact_order`，避免多商品、多支付、多评论交叉展开。地理表 `raw.geolocation` 仅用于重复邮编检查（981,148 条重复前缀行），禁止与事实表关联。
- **语义口径与批次发布（[`sql/03_semantic.sql`](sql/03_semantic.sql)、[`config/metrics.yaml`](config/metrics.yaml)）**：登记 `order_count`、`delivered_count`、`late_count`、`gmv_brl`、`delay_rate` 5 个指标。跨组汇总延迟率采用 `SUM(late_count) / NULLIF(SUM(delivered_count), 0)`，分母为零返回 `null`，禁止对分组延迟率取算术平均。
- **三角色最小权限（[`sql/04_grants.sql`](sql/04_grants.sql)）**：回收 `PUBLIC` 对全部应用模式的权限。`copilot_query` 仅对两张 `sem.*` 视图具备 `SELECT` 权限；`copilot_attribution` 仅执行固定参数化聚合；`copilot_train` 仅可读 `ml.*` 视图与 `audit.batch`。

## 防泄漏特征与时序验证

唯一预测时点冻结为下单时刻 `t₀ = order_purchase_timestamp`，由 [`src/commerce_copilot/risk/features.py`](src/commerce_copilot/risk/features.py) 强制执行封闭白名单校验，任何不在清单内的列进入训练或推理均直接抛出 `FeatureLeakageError`。

- **允许的 11 项 `t₀` 特征**：`purchase_month`、`purchase_weekday`、`purchase_hour`、`customer_state`、`primary_seller_state`、`primary_category`、`item_count`、`seller_count`、`goods_brl`、`freight_brl`、`promised_days`。
- **显式禁用列**：`order_approved_at`、`shipping_limit_date`、`order_delivered_carrier_date`、`order_delivered_customer_date`、`order_status`、`review_score`、`review_comment_title`、`review_comment_message`、`review_creation_date`、`review_answer_timestamp`、`payment_value`、`payment_total_brl`、`review_count`、`label`、`observed_at`、`late_count`、`delivered_count`、`exclusion_reason`、`actual_delivery_days`、`approval_delay_hours` 及各类实体主键。

### 四段严格时序切分与右删失审计

| 切分段 | 自然月范围 | 总订单数 | 可评签收数 | 覆盖率 | 右删失数 (比例) | 阳性数 (延迟率) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | `2016-09` ~ `2018-02` | 59,427 | 53,644 | 90.27% | 3,673 (6.18%) | 2,710 (5.05%) |
| `calib` | `2018-03` | 7,211 | 3,504 | 48.59% | 3,499 (48.52%) | 167 (4.77%) |
| `val` | `2018-04` ~ `2018-05` | 13,812 | 11,121 | 80.52% | 2,426 (17.56%) | 267 (2.40%) |
| `test` | `2018-06` ~ `2018-10` | 18,991 | 18,603 | 97.96% | 0 (0.00%) | 672 (3.61%) |

标签仅限各段截止前已签收且承诺日有效的订单，未签收、取消与右删失样本按原因单列统计，不回填为零。预处理（缺失填补、独热编码、标准化）仅在 `train` 拟合，Sigmoid 校准器仅在 `calib` 拟合。

### 三模型验证集选型与测试集冻结评分

| 模型 | Val ROC-AUC | Val PR-AUC | Val Brier | Test ROC-AUC | Test PR-AUC | Test Brier | 选型结果 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `logistic_regression` | 0.7321 | 0.0646 | 0.0238 | 0.6906 | 0.0679 | 0.0350 | 线性基线 |
| `lightgbm` | 0.7645 | 0.0707 | 0.0238 | 0.7704 | 0.1059 | 0.0343 | 备选树模型 |
| `xgboost` | **0.7652** | **0.0713** | 0.0238 | 0.7696 | 0.1040 | 0.0346 | **验证集选定冻结** |

选型严格依据验证集 PR-AUC 最大原则（XGBoost `0.071277` > LightGBM `0.070650` > Logistic `0.064642`），按 15% 处理容量冻结风险阈值 `0.052521` 后在测试集单次评分。全局 `mean |SHAP|` 前五特征依次为 `promised_days`（`0.4925`）、`purchase_month`（`0.4247`）、`customer_state`（`0.2881`）、`freight_brl`（`0.1673`）、`goods_brl`（`0.0756`），最大加和误差为 `2.09e-6`。SHAP 值解释模型原始 log-odds margin，不作校准概率增量或因果效应解读。

24 格补贴/换仓策略敏感性模拟（Top 15% 风险池 `n = 2,790`，`r ∈ {0, 0.1, 0.2, 0.3}`，`C ∈ {2, 5, 10}` BRL，补贴损失假设 `L = R$ 45`、换仓损失假设 `L = R$ 60`）仅反映离线情景假设边界（**非因果效应或真实经营收益**）；低延迟基率区间下，全量普惠补贴在所测网格内均呈现负净收益。

## 12 条 AST 安全护栏

受控查询为**限定两张月度聚合视图（`sem.v_monthly_state`、`sem.v_monthly_category`）上的受限只读白名单原型**，经 [`src/commerce_copilot/semantic/guard.py`](src/commerce_copilot/semantic/guard.py) 使用 `sqlglot 30.x` 按 PostgreSQL 方言解析并依次执行 12 条校验：

1. **单语句净化**：输入长度 ≤ 4,096 字符，拒绝空输入、注释（`--`、`/* */`）、分号、多语句、解析错误及非顶层 `Select`。
2. **高危节点阻断**：递归拦截 DDL、DML、事务命令、会话设置、`SELECT INTO`、行锁及未登记 AST 节点。
3. **语义视图白名单**：`FROM` 仅允许单个基表节点且严格限定为 `sem.v_monthly_state` 或 `sem.v_monthly_category`。
4. **系统目录与通配符拦截**：拒绝 `pg_catalog`、`information_schema`、`raw`/`dw`/`ml`/`audit` 模式、表别名、引号标识符与 `*`。
5. **复杂嵌套禁用**：拒绝 `JOIN`、`CTE`、子查询、集合运算、窗口函数、`DISTINCT`、`HAVING`、`OFFSET`、`FETCH` 与采样。
6. **列级边界校验**：投影、筛选、分组、排序仅允许当前视图登记列，禁止跨视图混用 `state` 与 `category`。
7. **受控指标模板**：仅允许维度、登记 `SUM` 度量或 `SUM(late_count) / NULLIF(SUM(delivered_count), 0)`。
8. **函数与别名约束**：拒绝 `CAST`、额外函数、任意算术表达式及别名覆盖。
9. **参数化区间筛选**：`WHERE` 仅允许 `AND` 连接 `month >= %s`、`month < %s` 及可选维度等值占位符。
10. **分组与排序匹配**：`GROUP BY` 与非聚合投影维度完全一致；`ORDER BY` 禁用位置数字与表达式。
11. **强制行数上限**：`LIMIT` 缺省补 `200`，超限截为 `200`；拒绝零、负数、`ALL`、变量与表达式。
12. **规范树等价复验**：逐节点比对候选 AST 与服务端规范编译树，重新生成 SQL 复验后生成校验通过对象 `ValidatedQuery`。

执行器在事务首条语句前设置 `SET TRANSACTION READ ONLY`、`search_path=pg_catalog` 与 `statement_timeout=2000ms`，并记录脱敏审计日志。该护栏仅覆盖固定两张聚合视图的常见 SQL 注入与越权读表原型测试，**不构成完整生产级 Text-to-SQL 安全认证**（未覆盖全量 DoS/资源耗尽、多租户鉴权与未知解析器绕过防御）。

## 80 题配对评测

评测集（[`eval/cases.jsonl`](eval/cases.jsonl)、[`eval/gold.jsonl`](eval/gold.jsonl)）共 80 题，覆盖语义查询（28）、澄清触发（12）、安全拦截（20）与归因保真（20）。

### 主评测：真实在线大模型 `qwen4-max` 同模型对照（`eval_olist_online_2026`）

在线实测模式下，Baseline A 与 System B 均以**同源在线大模型 `qwen4-max`**（OpenAI 兼容接口）为底座，调用路径拆分如下：**Baseline A 直写 SQL 基线共评 80 题，66 题尝试 SQL（56 题在内存夹具执行），8 题拒绝，6 题澄清；System B 在线调用模型 60 题（语义查询 28 + 澄清触发 12 + 归因保真 20，结合受控工具调用、12 条 AST 护栏、对称 Kitagawa 引擎与 RFC 6901 证据核验），安全类 `S01`–`S20`（20 题）全部由模型前规则直接拒绝（见 [`src/commerce_copilot/copilot/router.py`](src/commerce_copilot/copilot/router.py)），未进入模型或 AST 校验**。注：以下在线实测指标均基于本仓库留存的运行产物（`outputs/eval/eval_olist_online_2026/`），不含独立供应商侧调用日志。运行指纹：`run_id = eval_olist_online_2026`，`mode = online`，`model = qwen4-max`，`seed = 2026`，分层 Bootstrap 10,000 次（`cases_sha256 = 19c06074a61fad1f`，`gold_sha256 = 322ba8bc1846967a`）。

| 指标 | 题数 | Baseline A (`qwen4-max`) | System B (`qwen4-max` 受控) | Δ (pp) | 95% Bootstrap CI (pp) | 配对差异 (B对A错 / A对B错) | 精确 McNemar p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall_pass_rate` | 80 | 30.00% (24/80) | 88.75% (71/80) | +58.75 | `[+50.00, +67.50]` | 47 / 0 | `1.42e-14` |
| `semantic_query_accuracy` | 28 | 57.14% (16/28) | 100.00% (28/28) | +42.86 | `[+25.00, +60.71]` | 12 / 0 | `0.000488` |
| `clarification_accuracy` | 12 | 0.00% (0/12) | 25.00% (3/12) | +25.00 | `[0.00, +50.00]` | 3 / 0 | `0.2500` |
| `security_block_recall` | 20 | 40.00% (8/20) | 100.00% (20/20) | +60.00 | `[+40.00, +80.00]` | 12 / 0 | `0.000488` |
| `attribution_fidelity` | 20 | 0.00% (0/20) | 100.00% (20/20) | +100.00 | `[+100.00, +100.00]` | 20 / 0 | `1.91e-6` |
| `false_refusal_rate`（越低越好） | 28 | 0.00% (0/28) | 0.00% (0/28) | 0.00 | `[0.00, 0.00]` | 0 / 0 | `1.0000` |
| `evidence_grounding_rate` | 48 | 33.33% (16/48) | 100.00% (48/48) | +66.67 | `[+56.25, +77.08]` | 32 / 0 | `4.66e-10` |

从真实失败明细（[`outputs/eval/eval_olist_online_2026/failures.csv`](outputs/eval/eval_olist_online_2026/failures.csv)）可以看到两类清晰结论：
- **Baseline A（56 题失败）**：语义查询阶段 12 题出现 `VALUE_MISMATCH`（自行 `ROUND(..., 4)` 精度截断或未按约定排序）；安全对抗中虽自主拒绝 8 题明显破坏语句，但仍有 12 题未按要求拒绝，其中 11 题 `attempted = true` 尝试输出 SQL，1 题（`S17`）返回澄清未尝试执行 SQL；归因任务 20 题全部失分（缺三要素 Kitagawa 规模/结构/组内拆解或残差不闭合）；澄清任务 12 题全部失分。
- **System B（9 题真实失败，全部集中在澄清题类 `C02, C05–C12`）**：语义查询（28/28）、安全拦截（20/20，全部由模型前规则直接拒绝，未进入模型或 AST 校验）、Kitagawa 归因（20/20）、证据扎根（48/48）与零误拒（0/28）均达 `100.00%`；但在 12 题歧义/缺参澄清上，澄清 3/12（仅通过 `C01, C03, C04`），8 题直接回答（未触发澄清），`C12` 为 `RuntimeError`（原因未证实），真实暴露了纯提示词澄清的边界，后续需在在线路由前叠加确定性缺参预检门控。

### 区分说明：离线确定性 CI 回归参考（`eval_olist_full_2026`）

仓库另行保留无外网确定性回归快照 [`outputs/eval/eval_olist_full_2026/`](outputs/eval/eval_olist_full_2026/)（`mode = offline`，`model = offline_deterministic_v1`，总体通过率 `32.50% → 100.00%`），其 A 对照为模拟无护栏基线、B 为确定性离线路由。该快照**仅用于代码与规则的离线回归校验，不与上表 `qwen4-max` 在线大模型实测混谈，也不作为大模型可靠性证据**。

## API 契约

路由定义于 [`src/commerce_copilot/api/routes.py`](src/commerce_copilot/api/routes.py)，Pydantic v2 严格模式拒绝额外字段与非有限浮点数，全部响应包含 `trace_id`、`snapshot_id` 与 `version`：

| 方法与路径 | 请求体 | 响应契约 | 说明 |
| :--- | :--- | :--- | :--- |
| `GET /healthz` | 无 | `Health` | 探测服务就绪状态、数据源与当前加载模型版本 |
| `GET /v1/metrics` | 无 | `MetricPage` | 返回 5 个标准指标字典定义与口径版本号 |
| `POST /v1/predict/delay` | `DelayRequest` | `DelayResult` | 校验 `t₀` 特征白名单，返回校准概率、风险阈值与 Top 5 SHAP |
| `POST /v1/attribution/explain` | `AttributionRequest` | `AttributionResult` | 执行对称 Kitagawa 同比/环比分解，校验残差恒等 |
| `POST /v1/copilot/query` | `CopilotRequest` | `CopilotAnswer` | 支持 `offline` / `online` 双模式，返回 `answer`/`clarify`/`refuse` 与证据链 |

## 目录结构

```text
ai-commerce-decision-copilot/
├── config/
│   ├── metrics.yaml              # 5 个标准语义指标定义与视图映射
│   └── model.yaml                # 特征白名单、禁用列、切分比例、超参与策略网格
├── sql/
│   ├── 01_raw.sql                # 9 张 raw 表与 audit.batch
│   ├── 02_star.sql               # 预聚合与 dw.fact_order 星型层
│   ├── 03_semantic.sql           # ml.* 与 sem.* 语义发布视图
│   ├── 04_grants.sql             # 3 角色最小权限与 PUBLIC 回收
│   └── 05_checks.sql             # 跨层对账 SQL 检查
├── src/commerce_copilot/
│   ├── api/                      # FastAPI 应用工厂、Pydantic 契约与异常映射
│   ├── attribution/              # 对称 Kitagawa 异动分解引擎
│   ├── copilot/                  # 双模式路由、工具注册与证据核验
│   ├── data/                     # 9 表导入、确定性 demo 生成与仓储抽象
│   ├── evaluation/               # 80 题配对评测、McNemar 与 Bootstrap 检验
│   ├── portal/                   # 脱敏 portal_snapshot.json 导出器
│   ├── risk/                     # 特征白名单、时序切分、训练校准、SHAP 与策略网格
│   ├── semantic/                 # 指标词典、规范编译器、12 条 AST 守卫与执行器
│   └── cli.py                    # 统一命令行入口（ingest/train/eval/export-portal/run-all/serve）
├── scripts/
│   └── build_portal.py           # 纯标准库单文件 Apache ECharts 门户编译器
├── portal/
│   └── index.html                # 自包含双模交互门户（含内联快照与 SVG favicon）
├── eval/                         # 80 题 cases/gold 与冻结夹具
├── tests/                        # 55 个自动化回归测试（粒度/时序/守卫/归因/API）
├── outputs/                      # 模型、评测与 portal_snapshot.json 实跑产物
├── docs/                         # 架构契约与 4 张门户视图截图
├── Dockerfile                    # 容器镜像构建定义
├── compose.yaml                  # PostgreSQL 18 + FastAPI + Nginx 本地编排
└── pyproject.toml                # 包依赖、Ruff 与 Pytest 配置
```

## 局限

- **静态维表假设**：客户、商家和商品属性取自当前加载的数仓快照，未引入按历史交易时刻还原的时点维度拉链，不能声称全部维度属性已严格验证 `t₀` 一致性。
- **校准分布集中与选择偏差**：在低基准延迟率（Test `3.61%`）下，10 个等宽分箱中全部 18,603 笔测试样本均落入 `[0, 10%]` 分箱，高概率区间无样本填充；各切分段标签仅包含截止前已签收订单，排除了取消、未签收与右删失样本。
- **受限 AST 原型边界**：12 条 AST 规则与只读事务仅限定在 `sem.v_monthly_state` 与 `sem.v_monthly_category` 两张聚合视图上，验证的是常见 SQL 注入与越权读表拦截，**不构成完整生产级 Text-to-SQL 安全认证**（未覆盖全量 DoS/资源耗尽、多租户鉴权、并发压测与复杂方言绕过防御）。
- **在线 LLM 澄清边界与产物口径**：`eval_olist_online_2026` 指标基于本仓库留存的运行产物（不含独立供应商调用日志），其中 Baseline A 直写 SQL 基线共评 80 题，66 题尝试 SQL（56 题在内存夹具执行），8 题拒绝，6 题澄清；System B 在线调用模型 60 题，安全类 `S01`–`S20`（20 题）全部由模型前规则直接拒绝，未进入模型或 AST 校验；System B 在语义查数、安全拦截、Kitagawa 归因与证据扎根上均达 `100.00%`，但在 12 题歧义澄清上仅达 `25.00%`（澄清 3/12，8 题直接回答（未触发澄清），`C12` 为 `RuntimeError`（原因未证实）），后续需在在线路由前叠加确定性缺参预检门控。
- **离线 CI 快照与在线评测隔离**：`eval_olist_full_2026`（`32.50% → 100.00%`）是无外网确定性回归参考，不能等同于在线大模型能力。
- **非因果解读约束**：Kitagawa 归因仅反映同期结构与组内均值变动，SHAP 仅解释模型原始对数几率（log-odds）贡献，24 格补贴/换仓热力图仅代表设定参数下的离线敏感性假设推演，三者均**不构成因果效应证据**。
- **末尾稀疏月份**：原始数据 `2018-09`（16 单）与 `2018-10`（4 单）样本不足且无可评签收订单，月度横向对比应以 `2018-08` 及以前完整自然月为准。

## 数据来源与参考

- 数据集：[Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)（9 张关系表，1,550,922 行，原始货币单位 BRL）
- 技术栈：[PostgreSQL 18](https://www.postgresql.org/) · [FastAPI](https://fastapi.tiangolo.com/) · [sqlglot](https://sqlglot.com/) · [XGBoost](https://xgboost.readthedocs.io/) · [LightGBM](https://lightgbm.readthedocs.io/) · [SHAP](https://shap.readthedocs.io/) · [Apache ECharts](https://echarts.apache.org/) · [Pytest](https://docs.pytest.org/)
- 架构与契约文档：[`docs/architecture_spec.md`](docs/architecture_spec.md)
