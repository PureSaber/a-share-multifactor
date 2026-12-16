# A-Share Multifactor

## 四层风控与模拟成交

### 运行双账本研究

在一个新目录生成合成行情以及独立的 QExec ETF 模拟账本。示例中的 510300 只借用证券交易规则，价格与成分均为合成数据。ETF 在独立账户按预定日程交易。A 股账户只能读取当时已完成的估值与持仓，不会反向改写 ETF 历史。

~~~sh
python scripts/layered_demo.py paired-cache --simulate-etf
~~~

在 Quant Studio 的「A 股四类因子研究」选择「风控研究 · 配对回放」和 paired-cache。也可复制 configs/run_four_factors.yaml，替换其中的 layered_risk 段，按下方预检与回放命令运行。要复现示例，请用 weekly 调仓，输出目录指向空目录。

~~~yaml
layered_risk:
  mode: joint
  response: adaptive
  study: paired
  budget: covariance
  scenario_set: extended
  exit_policy: enabled
  exit_limits: {participation: 0.05, max_days: 3, spread_bps: 5, impact_bps: 30}
  recovery: {halt_drawdown: 0.12, resume_drawdown: 0.06, warning: 0.95, clear_sessions: 2, ramp_sessions: 3}
  limits: {max_single_weight: 0.45}
  account_limits: {max_single_weight: 0.60}
  study_industry_cap: 0.40
  study_factor_bounds: {size: [-0.50, 0.50]}
  market_drop: 0.10
  max_stress_loss: 0.08
~~~

配对实验使用同一评分面板、调仓日、手数与撮合规则。原始组保留市场执行规则，单独比较单股、行业、因子、退出容量，再比较三种损失预算和上下 20% 的预算变化。默认按时间先后取前 70% 和余下交易日，也可设置 holdout_start。该切分用于评价约束效果，不重新训练选股模型。费用来自账本，滑点在成交价格内。未成交比例按委托日归属，分母为委托股数。

检查 latest/risk-study.json 中的 source 对应到本次 risk-study 子目录。相同配置共用一次回放。每组保留每日净值、费用、委托、成交及组合快照。按当日及此前最多 20 个交易日的平均成交额限制持仓，退出成本为估计值。优化器保留未使用的现金，不主动增加原始信号的仓位。取整后再过风控，无法通过的目标不送单。收盘触发的委托要等下一根行情撮合，样本结束仍未成交的委托见 pending_orders。示例不向券商提交订单。

### 运行单账户样例

在已安装锁定依赖的环境里，用一个新目录生成十只合成股票、八个因子和一组 ETF 持仓。四类因子配置默认开启单策略检查。以下回放只读取本地缓存，执行前请把配置的 `outputs_dir` 指向本次实验目录。

~~~sh
python scripts/layered_demo.py demo-cache
python -m a_share_multifactor.preflight --config configs/run_four_factors.yaml --data-dir demo-cache
python -m a_share_multifactor.backtest --config configs/run_four_factors.yaml --data-dir demo-cache
~~~

将 `layered_risk.mode` 设为 `joint` 并选择周频调仓，可复现 Quant Studio 的联合示例。`single` 只检查 A 股账户，省略该段或设为 `"off"` 保留原有执行规则。示例上限仅用于流程验证。

| 检查 | 在回放中如何生效 |
|---|---|
| L1 组合计量 | 按收盘标记和账本权益计算权重、集中度及市场下跌情景损失 |
| L2 交易约束 | 结合当日成交量、证券状态和可买卖方向，禁止把无法成交的委托当作持仓变动 |
| L3 策略约束 | 按 `limits` 和可选 `factor_bounds` 检查 A 股目标与实际持仓 |
| L4 账户约束 | 用各组合当日权益合并敞口，穿透 ETF 后检查 `account_limits` 与压力损失预算 |

联合模式从缓存根目录读取 `layered_risk.json`，具体字段见 [生成脚本](scripts/layered_demo.py)。`sessions` 按交易日提供带时区的 `available_at`、其他组合的 `nav` 和 `weights`，可附分类、因子暴露与交易方向。收盘后才可得的记录不能参与当日决策。基金使用当时已披露的成分。动态预算按已完成的收盘收益计算，窗口不足时用固定份额。同一收盘的调仓复检不会增加观测数。其他组合只提供风险敞口，模拟订单仅来自 A 股策略。

目标超限时不提交该次调仓。QExec 在后续行情上撮合，每日成交入账后复核持仓。持仓超限时默认暂停余下交易并继续估值。查看 `latest/layered-risk.json` 的拦截次数、首次暂停日和告警，再用当次 `standard/v2/metrics.json` 的 `portfolio_risk_checks` 对照订单、成交和净值。调仓检查次数包括卖出后再次检查的买入目标。

## 按研究目的选择入口

安装并激活本仓环境后，建议从无需行情下载的合成样例开始。在仓库根目录运行以下命令，输出目录请选空目录。

~~~sh
python -m a_share_multifactor.ic_smoke --config configs/ic_smoke.yaml --output outputs/ic-smoke-demo
~~~

先看 manifest.yaml 的样本数和收益起点，再看 ic_summary.csv 与 ic_series。默认样例包含 240 行，收益从下一次开盘起算。这里只检查因子与相关性计算。

|目标|已有输入和命令|先看什么|
|---|---|---|
|分层回测|先完成下文只读预检，再按同一配置和缓存运行 asm-backtest|outputs/latest 的累计收益和报告|
|比较参数|价格缓存与配置交给 asm-grid-search|默认 outputs/grid_search.csv，比较分组数量及缩尾设置|
|生成日周模拟决策|按[决策工作流](docs/research-decision-workflow.md)准备数据，执行 asm-decision|默认 outputs/decisions/latest.json 指向本次结果|

**Quant Studio**　给 a-share-multifactor 配置独立 Python，在 a-share-four-factor 模板选缓存根目录（QUANT_ASHARE_DATA_ROOT）。该入口调用 preflight 和 backtest。参数扫描与模拟决策另用上表命令。缓存欠缺时先查历史成员、披露时间、基准和交易状态。

旧版分组回测按调仓时可见的分数确定持仓，不再先删除未来收益缺失的股票。
已形成组合的缺失收益或中途整期缺失会报错，不重新分配权重；尚未成熟的末端区间不计收益。
多空收益扣除多、空两条腿各自的换手费用；独立分组净收益列仍保留原含义。

高级因子风险已接入原始 PIT 历史、组合优化与目标检查；暴露流水线、加权行业约束回归、
多期风险估计及配置示例见[高级因子风险接入](docs/ADVANCED_FACTOR_RISK.md)。

研究可信度升级：接口、使用示例、验收及限制见 [11–20 使用说明](docs/RESEARCH_INTEGRITY_11_20.md)。

当前开发分支基于 `0.4.2`，修复研究时间泄漏、收益口径和执行成本接线，并新增真实公开数据到
日／周频模拟决策卡的入口。账户事实统一采用 `standard/v2@2.0.0`，不再输出另一份不同策略的 v1 账本。
该分支尚未发版，需联合安装修订后的 `quant-data-kit`、`quant-lab`；
使用方法、证据边界和旧配置迁移见 [研究与决策工作流](docs/research-decision-workflow.md)。

A 股多因子选股研究项目：从 AKShare 拉取行情，计算因子，做 IC 分析、分层回测与散户约束下的组合模拟。

**研究用途**：结果仅供学习研究，不构成投资建议。

## 本地数据只读预检

运行`python -m a_share_multifactor.preflight --config configs/run_four_factors.yaml --data-dir data --symbols-limit 50`
会沿分层研究实际使用的加载路径，检查缓存行情、历史股票池、基本面可得时点、因子可计算性、全收益基准和执行规则输入，
输出`asm.quantile-preflight/v1`JSON。请将配置路径替换为自己的已有配置。
它不下载缺失数据、不发布快照、不计算综合得分或回测、不创建结果目录。
缺少必需输入、未来基本面导致因子完全缺失、历史成员缺价或基准口径错误均明确失败。

执行规则检查复用回放的费用与仓位限制、未复权价格、证券主表映射和规则有效期校验。
配置可通过 `instrument_catalog` 指定证券规则 CSV；相对路径按 YAML 所在目录解析，预检和正式执行使用同一路径。
未指定时使用仓库内规则表。预检记录规则文件哈希，但这些声明的规则不代表交易所完整历史规则认证。

所需文件、`available_at`时点规则、历史成员覆盖和H00300基准字段见[缓存准备与字段约定](data/README.md)。

`--dry-run`仍会计算完整回测，仅跳过结果写出，不能替代上述只读预检。
预检保留输入哈希和实际观察区间，但不锁定输入，不证明完整历史市场状态、独立PIT版本或投资适用性；
正式执行仍重新校验。数据加载API的`read_only=True`也禁止刷新和快照创建。

## 配对反事实研究

`a_share_multifactor.paired_research.run_paired`在独立输出目录冻结配方、输入清单哈希与
单维干预计划，再逐项运行真实模拟账本。非现金定义可以声明`risk`和`risk_model`：
省略风险模型表示继承配方，显式`risk_model: null`表示移除模型，空字典属于无效模型。
被动基准因此可以明确移除模型，同风险基准和单维干预继续保留原模型。
每次执行前保存`execution-definition.json`，其哈希进入尝试回执；失败仍保留且令归因不可用。

等权分配可以保留因子与历史行业约束，目标是距离等权最近的可行组合；预算、单标的上限、
换手及被移除持仓的卖出共同受限，跟踪误差仍由原风险门禁检查。费用干预的
`cost_multiplier`同时作用于佣金、最低佣金、税费与成交滑点，不能解读为仅佣金效应。
这些结果是模型内反事实；剩余项包含未解释因素与交互，不能宣称因果识别或替换冻结前向参数。

现金与趋势可以分别以`cash_buffer`和`trend_filter`维度预登记。前者仅改变现金缓冲，
不修改持仓数量、单只上限或风险模型；后者仅在`etf_trend`与`rank`之间切换，保留
原排序分数和调仓日期。现金缓冲下降后，其他仓位上限仍可能限制投入；应检查实际
分配和账本，不能将配置值变化直接换算成现金机会成本。多个情景须使用独立研究ID，
在运行前固定，并保留所有结果而非按收益选取。

## 技术栈

Python · Pandas · Scikit-learn · [**quant-data-kit**](https://github.com/PureSaber/quant-data-kit) · AKShare · PyArrow · Matplotlib

## 四类因子（基本面 / 技术面 / 情感面 / 宏观面）

| 类别 | 因子 | 说明 |
|------|------|------|
| 基本面 | `pe_ratio`, `pb_ratio`, `market_cap`, `forecast_score` | 估值 + 业绩预告得分 |
| 技术面 | `momentum_20d`, `volatility_20d` | 动量、波动 |
| 情感面 | `northbound_chg_5d` | 北向持股 5 日变化（T+1 披露滞后） |
| 宏观面 | `industry_rs_20d` | 行业 20 日相对 HS300 强弱 |

```bash
# 安装审计过的运行时、开发和editable构建依赖；Notebook工具单独安装`.[notebook]`
python -m pip install --no-deps --requirement requirements.lock
python -m pip check
python -m pip install --no-deps --no-build-isolation --editable .
python -m pip check

# 本地开发已通过上面的no-deps、no-build-isolation方式安装editable项目。

# 拉取含另类数据
python -m a_share_multifactor.fetch_data --fetch-alt --symbols-limit 10 --verbose

# 四类因子 IC + 回测
python -m a_share_multifactor.backtest --config configs/run_four_factors.yaml --verbose
# 输出: outputs/four_factors/ic_summary.csv, report.html
```

离线 smoke test（无网络时）：

```bash
python scripts/seed_alt_smoke_data.py
python -m a_share_multifactor.backtest --config configs/run_four_factors.yaml --symbols-limit 5
```

## 功能概览

| 模块 | 说明 |
|------|------|
| 因子 | 市值、PE、PB、20 日动量、20 日波动率 |
| 合成 | 等权、IC 加权、滚动 IC、Ridge、OLS |
| 回测 | 分层回测、HS300 基准超额、换手成本 |
| 数据治理 | PIT可获得时间、历史股票池、不可变快照、质量摘要 |
| 验证 | expanding walk-forward、泄漏审计、FDR校正、折间稳定性 |
| 运行契约 | 标准returns/positions/orders/costs/exposures及哈希清单 |
| 散户模式 | 1 万元本金、100 股一手、最低佣金、印花税 |
| 调仓频率 | 日 / 周 / 月；最少持有天数；可选提前止盈 |
| 工具 | 多模型对比、81 组参数网格、指定日期买入清单 |

## 目录结构

```
a-share-multifactor/
├── configs/                  # YAML 配置
├── src/a_share_multifactor/  # 核心库
├── scripts/                  # 辅助脚本
├── notebooks/                # Jupyter 研究笔记
├── tests/                    # 单元测试
├── data/                     # Parquet 缓存（gitignore，见 data/README.md）
└── outputs/                  # 回测输出（gitignore）
```

## 环境要求

- Python **3.10+**
- 可访问 AKShare 数据源的网络环境
- 全量拉取 HS300 约 **15–20 分钟**（视网络与限流而定）

## 快速开始（复现）

```bash
# 1. 克隆并安装
git clone https://github.com/PureSaber/a-share-multifactor.git
cd a-share-multifactor
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check

# 2. （可选）复制环境变量模板
copy .env.example .env   # Windows
# cp .env.example .env   # macOS / Linux

# 3. 拉取并缓存数据
python -m a_share_multifactor.fetch_data --config configs/default.yaml
# 或: asm-fetch --config configs/default.yaml

# 调试时可限制股票数量
python -m a_share_multifactor.fetch_data --symbols-limit 10 --verbose

# 4. 运行 IC 分析 + 分层回测
python -m a_share_multifactor.backtest --config configs/default.yaml --verbose
# 或: asm-backtest --config configs/default.yaml --verbose

# 5. 查看 outputs/latest/ 下的 CSV 与 report.html

# 6. 运行测试
pytest -q
```

## CLI 命令

安装后可使用以下入口（等价于 `python -m ...`）：

| 命令 | 说明 |
|------|------|
| `asm-fetch` | 拉取 AKShare 数据到 Parquet |
| `asm-backtest` | IC 分析 + 分层回测 |
| `asm-grid-search` | 因子参数扫描 |
| `asm-compare` | 多合成方法对比（含散户模式） |
| `asm-retail-grid` | 散户 OLS 参数网格（81 组） |

## 配置文件

| 文件 | 用途 |
|------|------|
| `configs/default.yaml` | 默认研究配置（demo 区间） |
| `configs/run_2025_now.yaml` | 2025 至今多模型对比 |
| `configs/run_retail_10k.yaml` | 1 万散户、**月度**调仓 |
| `configs/run_retail_daily_10k.yaml` | 1 万散户、**日/周频**调仓 |
| `configs/run_report.yaml` | 生成 HTML 报告 |

回测前请将各配置中的 `end_date` 改为你需要的截止日期，然后重新 `asm-fetch`。

### 散户 1 万 · 2025 至今对比

```bash
asm-fetch --config configs/run_retail_10k.yaml
asm-compare --config configs/run_retail_10k.yaml
```

输出：`outputs/long_only_10k_retail_2025_now/`（资金曲线、交易流水、HTML 报告）

### 散户参数网格（OLS × 止盈 × 持有期 × 频率）

```bash
asm-fetch --config configs/run_retail_daily_10k.yaml
asm-retail-grid --config configs/run_retail_daily_10k.yaml
```

输出：`outputs/retail_param_grid/`（CSV、热力图、Top 20 排名）

### 指定日期买入清单

```bash
python scripts/compute_buy_list.py --trade-date 2026-07-17 \
  --config configs/run_retail_daily_10k.yaml
```

## 主要配置项

| 字段 | 说明 |
|------|------|
| `factor_directions` | 因子方向（+1 / -1） |
| `holding_period` | `rebalance` 或固定天数 |
| `filters.use_historical_universe` | 是否按历史 HS300 成分过滤 |
| `filters.pit_fundamentals` | 时点基本面（merge_asof） |
| `synthesis.method` | equal_weight / ic_weight / rolling_ic_weight / ridge / ols |
| `costs.retail_mode` | 散户模式（整手、最低佣金等） |
| `costs.trade_freq` | daily / weekly / monthly |
| `costs.min_holding_days` | 最少持有交易日 |
| `fetch.max_workers` | 并行拉取线程数（限流时可设为 1） |
| `validation.*` | OOS训练/测试/步长/embargo与FDR阈值 |

每次认证回测在`outputs/<run_id>/standard/v2/`写入不可变`backtest-ledger`契约，完整包含
returns、positions、portfolio_snapshots、exposures、orders、order_events、fills、costs、
cash_ledger和margin，并通过`load_and_validate_standard_run`回读验证；`standard/`根目录仍
双写历史v1以保持读取兼容。认证订单只能经过
`Strategy.on_event -> DeterministicRunEngine -> 撮合/成交 -> RuleBookRiskGate -> ExactAccountLedger`。
`trading_costs.py`和`trade_ledger.py`保留为legacy/research-only，不得用于认证产物。
fixture目录是版本化、显式、PIT的测试目录，其有效期是认证fixture窗口，不代表标的上市历史。
认证写出在任何文件落盘前检查Git工作树并对dirty状态fail closed；scored_panel使用与行列顺序无关的canonical SHA-256进入dataset snapshots和lineage，fixture catalog同样以`sha256:`标识，instrument master版本绑定catalog哈希前12位。
冻结的QExec`v0.5.1`对非期货费用只提供统一Fee及原始`maker`/`taker`分类；认证路径原样保留该分类，不在产物层拆分commission或stamp_duty。若需要显式费用分类，必须由项目负责人串行修订quant-execution并重新发布冻结tag。

## M6依赖和契约治理

本研究修复分支的`pyproject.toml`和`requirements.lock`固定到包含修复的不可变提交：
QDK `5b68af566ee1d47f62caa5449719912df6e17983`、QLab `938927e5bcad641d46e3bd733e6323719d44aa50`。
QFactors 固定 `0ee0bcd66a94d887dbcc6196dfb85b154550c196`，
QExec 固定 `67164347c0a1fbb3e4f7a1b49ab9b172d02e86db`，统一公司行动、试验登记与账户导入能力。
这是一组开发版本依赖，不使用浮动分支；旧发布标签不修改。默认安装和 CI 均包含此次修复，
不再依靠本地相邻仓库覆盖来通过测试。正式发布仍需完成对应仓库的发布流程。

锁文件由规范环境Windows+Python3.10和固定`pip-tools==7.6.2`重建，覆盖runtime、dev和editable-build依赖；Jupyter等仅用于交互研究的
Notebook工具不进入CI的dev闭包，需要时单独安装`.[notebook]`。并在Python3.10、3.11、3.12
中严格按锁安装验证。AKShare 1.18.88的Linux元数据会同时安装两个相互覆盖的MiniRacer实现；
本项目使用[可审计的metadata-only派生wheel](vendor/akshare/README.md)，包内全部运行代码、资源和
LICENSE与官方wheel逐字节一致，Windows和Linux统一只使用`mini-racer==0.14.1`。锁文件头与实际
重建命令统一为：

```bash
python tools/rebuild_lock.py
```

迁移只新增不可变`standard/v2`产物，不改写历史v1；回滚使用Git revert同时恢复
`pyproject.toml`、`requirements.lock`、CI和本文档，再按旧锁重装。旧tag不移动、不覆盖。

## 开发规范

```bash
# 代码检查与格式化
ruff check src tests scripts tools
ruff format src tests scripts tools

# 测试
pytest -q

# 提交前钩子（推荐）
pre-commit install
pre-commit run --all-files
```

CI（GitHub Actions）在Windows和Linux上分别运行Python3.10、3.11、3.12矩阵，先从固定官方wheel
双重重建并核验派生wheel哈希与payload；随后执行严格锁安装、双`pip check`、MiniRacer运行烟测、
Ruff、完整Pytest，并要求`run_contract.py`纯分支覆盖率不低于97%。Windows+Python3.10job还会
从零连续重建锁两次并与仓库版本比较；Linux只安装并验证这份规范锁，因为依赖元数据中的平台条件
（例如`colorama`）会让Linux上的重新解析得到不同但不具规范性的闭包。

## 常见问题

- **AKShare 限流**：调低 `fetch.max_workers` 或增大 `sleep_seconds`
- **数据目录为空**：必须先运行 `asm-fetch`，详见 [data/README.md](data/README.md)
- **HS300 历史成分**：基于 AKShare 成分调整记录，可能存在数据源误差
- **PE/市值缺失**：合并时 left join，IC 计算自动 dropna
- **Windows 下 scipy/sklearn DLL 报错**：尝试 `pip install --force-reinstall scipy scikit-learn`

## 许可证

[MIT](LICENSE)

## 学习目标

- 因子投资核心概念（IC、IR、分层回测）
- 使用 Python 量化库进行 A 股因子研究的方法论
# 日／周频决策开发入口

本地联合开发版本已增加真实公开数据到模拟决策卡的入口，详见
[研究可信度与决策工作流](docs/research-decision-workflow.md)。需要同时安装修订后的
`quant-data-kit` 与 `quant-lab`；冻结发布标签尚不包含这些变更。
# 披露证据接入

`asm-disclosures`支持带原文件摘要、单位和修订链的基本面导入，默认按实际采集时点准入。研究工作台会复核来源材料与派生历史；输入和真实性边界见[披露接入说明](docs/DISCLOSURE_IMPORT.md)。
# IC label conventions

New research runs use next-open forward labels and disclose cross-sectional sample
counts. See [IC labels and execution timing](docs/ic-label-basis.md) for horizon,
availability and historical close-to-close compatibility details.
