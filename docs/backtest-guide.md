# A 股选股与回放指南

[首次运行](../README.md) · [动量与低波动对照](momentum-low-volatility.md) · [研究工作台](research-workbench.md) · [模拟账户](research-decision-workflow.md)

**先选入口。** 有本地历史缓存时，先做只读预检。没有行情时，用合成样例检查回放。日常观察账户另走模拟决策入口，使用独立的状态目录。

## 本地数据只读预检

运行`python -m a_share_multifactor.preflight --config configs/run_four_factors.yaml --data-dir data --symbols-limit 50`
会沿分层研究实际使用的加载路径，检查缓存行情、历史股票池、基本面可得时点、因子可计算性、全收益基准和执行规则输入，
输出`asm.quantile-preflight/v1`JSON。请将配置路径替换为自己的已有配置。
它不下载缺失数据、不发布快照、不计算综合得分或回测、不创建结果目录。
缺少必需输入、未来基本面导致因子完全缺失、历史成员缺价或基准口径错误均明确失败。

执行规则检查复用回放的费用与仓位限制、未复权价格、证券主表映射和规则有效期校验。
配置可通过 `instrument_catalog` 指定证券规则 CSV；相对路径按 YAML 所在目录解析，预检和正式执行使用同一路径。
未指定时使用仓库内规则表。预检记录规则文件哈希，但这些声明的规则不代表交易所完整历史规则认证。

所需文件、`available_at`时点规则、历史成员覆盖和H00300基准字段见[缓存准备与字段约定](../data/README.md)。

`--dry-run`仍会计算完整回测，仅跳过结果写出，不能替代上述只读预检。
预检保留输入哈希和实际观察区间，但不锁定输入，不证明完整历史市场状态、独立PIT版本或投资适用性；
正式执行仍重新校验。数据加载API的`read_only=True`也禁止刷新和快照创建。

## 配对反事实研究

`a_share_multifactor.paired_research.run_paired`在独立输出目录冻结配方、输入清单哈希与
单维干预计划，再逐项运行独立模拟账本。非现金定义可以声明`risk`和`risk_model`：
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

## 从空目录验证单账户回放

安装依赖后，在仓库根目录运行以下 PowerShell 命令。使用新的工作目录，避免与已有数据和结果混用。合成样例含十只股票、八个因子及 ETF 持仓输入，默认只检查单策略。

~~~powershell
$repo = (Get-Location).Path
$demo = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
Push-Location $demo.FullName
try {
    $config = Join-Path $repo 'configs/run_four_factors.yaml'
    python "$repo/scripts/layered_demo.py" demo-cache
    if ($LASTEXITCODE) { throw "生成样例失败" }
    python -m a_share_multifactor.preflight --config $config --data-dir demo-cache
    if ($LASTEXITCODE) { throw "预检失败" }
    python -m a_share_multifactor.backtest --config $config --data-dir demo-cache
    if ($LASTEXITCODE) { throw "回测失败" }
    Get-ChildItem outputs/four_factors
    Write-Output $demo.FullName
} finally {
    Pop-Location
}
~~~

在输出的临时目录查看 `outputs/four_factors/report.html`、`ic_summary.csv` 和对应运行目录的 `standard/v2/`。预检中的 `software_preflight: pass` 表示输入通过软件检查，合成样例仍标为 `investable: false`。双账本研究见下节。

## 四层风控与模拟成交

### 运行双账本研究

在仓库根目录执行，使用尚不存在的 paired-cache 生成合成行情以及独立的 QExec ETF 模拟账本。示例中的 510300 只借用证券交易规则，价格与成分均为合成数据。ETF 在独立账户按预定日程交易。A 股账户只能读取当时已完成的估值与持仓，不会反向改写 ETF 历史。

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

将 `layered_risk.mode` 设为 `joint` 并选择周频调仓，可复现 Quant Studio 的联合示例。`single` 只检查 A 股账户，省略该段或设为 `"off"` 保留原有执行规则。示例上限仅用于流程验证。

| 检查 | 在回放中如何生效 |
|---|---|
| L1 组合计量 | 按收盘标记和账本权益计算权重、集中度及市场下跌情景损失 |
| L2 交易约束 | 结合当日成交量、证券状态和可买卖方向，禁止把无法成交的委托当作持仓变动 |
| L3 策略约束 | 按 `limits` 和可选 `factor_bounds` 检查 A 股目标与实际持仓 |
| L4 账户约束 | 用各组合当日权益合并敞口，穿透 ETF 后检查 `account_limits` 与压力损失预算 |

联合模式从缓存根目录读取 `layered_risk.json`，具体字段见 [生成脚本](../scripts/layered_demo.py)。`sessions` 按交易日提供带时区的 `available_at`、其他组合的 `nav` 和 `weights`，可附分类、因子暴露与交易方向。收盘后才可得的记录不能参与当日决策。基金使用当时已披露的成分。动态预算按已完成的收盘收益计算，窗口不足时用固定份额。同一收盘的调仓复检不会增加观测数。其他组合只提供风险敞口，模拟订单仅来自 A 股策略。

目标超限时不提交该次调仓。QExec 在后续行情上撮合，每日成交入账后复核持仓。持仓超限时默认暂停余下交易并继续估值。查看 `latest/layered-risk.json` 的拦截次数、首次暂停日和告警，再用当次 `standard/v2/metrics.json` 的 `portfolio_risk_checks` 对照订单、成交和净值。调仓检查次数包括卖出后再次检查的买入目标。

## 四类因子的输入

| 类别 | 因子 | 说明 |
|------|------|------|
| 基本面 | `pe_ratio`, `pb_ratio`, `market_cap`, `forecast_score` | 估值 + 业绩预告得分 |
| 技术面 | `momentum_20d`, `volatility_20d` | 动量、波动 |
| 情感面 | `northbound_chg_5d` | 北向持股 5 日变化（T+1 披露滞后） |
| 行业相对强弱 | `industry_rs_20d` | 行业 20 日相对 HS300 强弱 |

以下为可选的联网取数流程，在仓库根目录执行。会向 data 写入下载结果，请使用独立实验副本。已有缓存时直接预检。

```bash
# 拉取含另类数据
python -m a_share_multifactor.fetch_data --config configs/run_four_factors.yaml --fetch-alt --symbols-limit 10 --verbose

# 先检查缓存，十只股票的调试下载可能缺少必需输入。预检成功后再执行回测。
python -m a_share_multifactor.preflight --config configs/run_four_factors.yaml --data-dir data --symbols-limit 10
```

预检通过后再运行。

```bash
python -m a_share_multifactor.backtest --config configs/run_four_factors.yaml --symbols-limit 10 --verbose
# 输出: outputs/four_factors/ic_summary.csv, report.html
```

只有在已有 `cn_a/daily/prices.parquet` 的独立实验目录中，才适合使用 `scripts/seed_alt_smoke_data.py --data-dir <实验目录>`。它会写入合成的另类数据，不能补齐历史成分与财务披露证据。首次离线复现请用[单账户样例](#从空目录验证单账户回放)。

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

用配置副本固定研究截止日。已有数据先做只读预检，确有缺口时再单独采集。

### 一万元组合的多模型对比

下列 `asm-fetch` 命令会联网并写入行情缓存。请在独立实验目录使用，先核对配置中的日期和输出目录。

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

### 指定日期的模拟买入清单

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

每次认证回测在`<outputs_dir>/<run_id>/standard/v2/`写入不可变`backtest-ledger`契约，完整包含
returns、positions、portfolio_snapshots、exposures、orders、order_events、fills、costs、
cash_ledger和margin，并通过`load_and_validate_standard_run`回读验证。历史研究视图与 v2 账户收益分开读取。认证订单只能经过
`Strategy.on_event -> DeterministicRunEngine -> 撮合/成交 -> RuleBookRiskGate -> ExactAccountLedger`。
`trading_costs.py`和`trade_ledger.py`保留为legacy/research-only，不得用于认证产物。
fixture目录是版本化、显式、PIT的测试目录，其有效期是认证fixture窗口，不代表标的上市历史。
运行记录基准提交与实际加载的 Python 源文件指纹。scored_panel使用与行列顺序无关的canonical SHA-256进入dataset snapshots和lineage，fixture catalog同样以`sha256:`标识，instrument master版本绑定catalog哈希前12位。
分析费用时核对本次执行库与实际账本字段。统一 Fee 不能事后当作佣金或印花税的分项明细。

## M6依赖和契约治理

各内部仓库的固定版本见 [pyproject.toml](../pyproject.toml) 和 [requirements.lock](../requirements.lock)。联合开发时，记录实际导入路径和版本，在锁定环境复现后再比较结果。

锁文件由规范环境Windows+Python3.10和锁定的 pip-tools重建，覆盖runtime、dev和editable-build依赖；Jupyter等仅用于交互研究的
Notebook工具不进入CI的dev闭包，需要时单独安装`.[notebook]`。并在Python3.10、3.11、3.12
中严格按锁安装验证。AKShare 1.18.88的Linux元数据会同时安装两个相互覆盖的MiniRacer实现；
本项目使用[可审计的metadata-only派生wheel](../vendor/akshare/README.md)，包内全部运行代码、资源和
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

### 核对共享因子的输入

对照传统选股入口和因子库时，先记录两边实际加载的模块路径，核对 `requirements.lock` 中的提交。可运行 `python -m quant_factors.cli list --all --json` 查看各因子的输入字段和预热窗口。核心名称随版本变化，同一版本号下的两个提交也可能包含不同公式。

例如，对[共享因子测试](../tests/test_qf_parity.py)的 260 日样本，长期反转需要更长的价格历史，盈利波动率需要 1,260 期盈利数据。股息、销售增长、预期和行业动量还需要各自的源字段。出现 `no overlapping values` 时，先统计每列有效行数，补齐合成样本再逐项比对数值与缺失位置。

## 读回测结果

- 每次复核以带运行编号的目录为准。`latest/` 随后续运行更新，批量实验要分别设置 `outputs_dir`。
- [分层研究](../src/a_share_multifactor/quantile_backtest.py)按调仓时可见的得分选股。已形成持仓的缺失收益不能通过重新分配权重消除。尚未成熟的末端区间不计入收益。多空组分别计算两条腿的换手费用。
- [账户回放](../src/a_share_multifactor/run_contract.py)使用实际模拟成交。按 `standard/v2/` 的订单、成交、现金和持仓复核净值。名称带 `legacy_research_` 的旧版研究视图单独解读。
- [IC 标签](ic-label-basis.md)按收益起点和终点判断何时可用于训练。参数扫描输出见 `outputs/grid_search.csv`，单独保留参与比较的全部候选。
- 系统核对输入问题时，先看[行情缓存字段](../data/README.md)与[披露导入](DISCLOSURE_IMPORT.md)。`asm-disclosures` 可导入包含来源摘要、单位和修订记录的财务数据。
