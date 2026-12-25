# A 股多因子选股

从一个问题开始：**在动量评分中加入低波动，哪些股票会换出组合，扣费后还剩多少收益？** 本仓用当时可见的行情和财报给股票评分，按交易规则回放委托、成交和持仓。输出包括因子评价、账户净值和模拟决策记录。

[比较两组选股模型](docs/momentum-low-volatility.md) · [准备历史数据](data/README.md) · [回测与风控](docs/backtest-guide.md) · [跟踪模拟账户](docs/research-decision-workflow.md)

## 首次运行

在仓库根目录使用独立的 Python 环境，推荐 Python 3.12。安装需要访问依赖源和锁定的 Git 仓库。已按锁文件安装的环境可以直接运行离线样例。

~~~sh
python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
~~~

先用四只合成股票核对因子和收益的时间关系。命令会写入指定目录，请使用新的输出路径。

~~~sh
python -m a_share_multifactor.ic_smoke --config configs/ic_smoke.yaml --output outputs/ic-smoke-demo
~~~

打开 `outputs/ic-smoke-demo/manifest.yaml`，应看到 `rows: 240`、`return_basis: next_open` 和 `forward_return_days: 20`。`ic_summary.csv` 汇总各项因子的表现，`ic_series/` 保留逐期结果。合成数据用来检查计算，不能据此评价策略。

**下一步**　运行[动量与低波动对照实验](docs/momentum-low-volatility.md)。它会生成十只合成股票，分别回放动量单因子和动量加低波两个账户，列出第一次持仓名单差异，并比较扣费收益和最大回撤。

## 从因子到持仓

| 决定 | 在哪里设置 | 要核对什么 |
|---|---|---|
| 哪些股票可选 | [历史股票池与财务输入](data/README.md) | 历史成员、上市时间、ST 状态、财报披露和停牌 |
| 哪些指标参与评分 | [默认五因子](configs/default.yaml) 或 [四类八因子](configs/run_four_factors.yaml) | `factors` 选择指标，`factor_directions` 指定正负方向 |
| 怎样合成 | [预处理](src/a_share_multifactor/preprocess.py) 与 [评分](src/a_share_multifactor/synthesis.py) | 缩尾、中性化选项、标准化、等权或滚动模型 |
| 何时调仓、能买多少 | [交易规则与风控](docs/backtest-guide.md) | 调仓频率、资金、整手、订单限制、费用与未成交 |
| 怎样复核 | [收益时间口径](docs/ic-label-basis.md) 与 [配对研究](docs/research-workbench.md) | 同一股票池、同一交易日与费用下的持仓变化、基准和净值 |

**因子权重决定排名，持仓权重决定资金分配。** 传统回测的 `equal_weight` 对可用的标准化因子分数取平均。`ic_weight` 和 `rolling_ic_weight` 都走滚动 IC 加权，还可选 Ridge 或 OLS。研究工作台配方使用带方向的截面百分位，缺少任一所选因子的行不参与当期评分。比较模型时请记录使用的入口。

## 三类结果分别怎么看

- **因子检验**　新配置默认从下一交易日开盘开始计算未来收益。IC 衡量信号与未来收益的关系，不含成交费用。
- **账户回放**　`asm-backtest` 写入配置的 `outputs_dir`。用本次运行目录的 `standard/v2/` 核对订单、成交和净值。本例按五组排序， `backtest_stats.csv` 只列最高组账户 `Q5`。研究各层收益是否单调时，要另存完整分组序列。
- **模拟跟踪**　`asm-decision` 按观察日更新模拟账户，首次运行可联网取数，后续执行可能推进已有状态。先看[账户与重放说明](docs/research-decision-workflow.md)。

## 使用共享因子与 Studio

[quant-factors](https://github.com/PureSaber/quant-factors) 负责通用计算。传统配置通过 [factors.py](src/a_share_multifactor/factors.py) 读取已安装版本的核心表，并接入北向持仓变化和已有数据列。[量选锁定的因子版本](https://github.com/PureSaber/quant-factors/commit/f4e32e528ab1c46f14b249076e31c4782d52e224) 提供 37 个核心因子。切换版本后，可在量选环境中运行 `python -m quant_factors.cli list --json` 核对可用名称。扩展研究配方还要核对字段和财务披露时点。

Quant Studio 的 `a-share-four-factor` 模板先预检缓存，再运行回测。已有缓存时，以下命令只读检查行情、财报、历史成分、基准和执行规则。首次使用合成数据请按上方实验生成缓存。

~~~sh
python -m a_share_multifactor.preflight --config configs/run_four_factors.yaml --data-dir data
~~~

## 进一步使用

[命令、配置与双账本](docs/backtest-guide.md) · [披露数据](docs/DISCLOSURE_IMPORT.md) · [高级因子风险](docs/ADVANCED_FACTOR_RISK.md) · [研究验证](docs/RESEARCH_INTEGRITY_11_20.md) · [维护指引](AGENTS.md) · [MIT 许可证](LICENSE)
