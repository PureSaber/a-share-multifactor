# A 股选股实验｜动量评分里加上低波动，会换掉哪些持仓？

已有策略优先选择过去 20 个交易日涨幅较高的股票。加入负向波动率后，涨幅相近、波动较小的股票有机会排到前面。先检查评分改变了哪些股票的入选机会，再看风险约束和成交结果。

| 设定 | momentum | momentum_lowvol |
|---|---|---|
| 趋势 | `momentum_20d`，正向 | 同左 |
| 波动 | 不参与 | `volatility_20d`，负向 |
| 合成 | 标准化后的单项分数 | 两项标准化分数等权平均 |

两组共用合成行情、月度调仓、五分组、单策略风控和相同费用。检查预检报告里的 `factor_non_null_rows`。有效行数相同也可能覆盖不同股票，换用历史数据时要按日期和证券代码核对。

## 离线复现

在[本仓环境](../README.md)安装好依赖后，从仓库根目录运行下面的 Python 代码。也可以把代码保存到仓库外，从仓库根目录用 Python 执行该文件。脚本在系统临时目录新建实验文件夹，结束后保留配置和结果。它只用本仓生成的十只合成股票，不请求行情或更新模拟账户。

~~~python
from pathlib import Path
from tempfile import mkdtemp
import subprocess
import sys

import pandas as pd
import yaml

repo = Path.cwd()
source = repo / "configs/run_four_factors.yaml"
study = Path(mkdtemp(prefix="ashare-study-"))
print(study, flush=True)

def run(*args):
    subprocess.run([sys.executable, *args], cwd=study, check=True)

books = {}
run(repo / "scripts/layered_demo.py", "cache")
for name, directions in [
    ("momentum", {"momentum_20d": 1}),
    ("momentum_lowvol", {"momentum_20d": 1, "volatility_20d": -1}),
]:
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    cfg.update(factors=list(directions), factor_directions=directions,
               outputs_dir=name)
    config = study / f"{name}.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    args = ["--config", config, "--data-dir", "cache"]
    run("-m", "a_share_multifactor.preflight", *args)
    run("-m", "a_share_multifactor.backtest", *args)
    folder, = (study / name).glob("*/standard/v2")
    books[name] = folder
    print(name, folder)
    stats = pd.read_csv(folder.parents[1] / "backtest_stats.csv")
    print(stats[["portfolio", "total_return", "max_drawdown"]])

def holdings(folder):
    positions = pd.read_parquet(folder / "positions.parquet")
    snapshots = pd.read_parquet(folder / "portfolio_snapshots.parquet")
    times = snapshots["event_time"].drop_duplicates().sort_values()
    by_time = positions.loc[positions.quantity_units != 0].groupby("event_time")
    held = by_time["instrument_id"].agg(set).to_dict()
    return {t: held.get(t, set()) for t in times}

left, right = map(holdings, books.values())
assert left.keys() == right.keys()
for t in left:
    if left[t] != right[t]:
        print("首个持仓差异", t)
        print("仅动量组持有", sorted(left[t] - right[t]))
        print("仅双因子组持有", sorted(right[t] - left[t]))
        break
else:
    print("两组持仓名单一致，仍需比较持股数量。")
~~~

如果找不到 `configs/run_four_factors.yaml`，先检查工作目录。若导入依赖失败，核对执行脚本的 Python 和本仓安装环境。预检失败时，优先查输入路径、证券规则和因子可用行数。

## 如何核对

在打印的实验目录中，两个版本分别写入 `momentum/` 和 `momentum_lowvol/`。每个版本都应有自己的运行目录，其中包含以下内容。

| 先看哪里 | 回答什么问题 |
|---|---|
| `config.snapshot.yaml` 与 `run_meta.json` | 两次运行是否只改了候选评分和输出路径？ |
| `ic_summary.csv` 与 `ic_decay.csv` | 单个因子的方向和收益起点如何定义？低波列进入量选时已取负向 |
| `standard/v2/` 的持仓、委托与成交 | 同一天实际持有哪些股票？排名变化后，整手、停牌或风控是否阻止了交易？ |
| `backtest_stats.csv` 与 `report.html` | 两组扣费结果、回撤和风险暴露是否需要进一步复核？ |

`Q5` 是本例在五分组设置下回放的最高分组账户。`quantile_returns.csv` 在标准账本写出后保存这个账户的日收益。若研究五个分组的单调性，另用 [分层研究函数](../src/a_share_multifactor/quantile_backtest.py) 保存各组序列。仅凭已成交持仓无法还原所有候选股票的原始排名。

## 怎样换成历史研究

1. 用[数据说明](../data/README.md)核对每期股票池、财报披露时间、复权与交易限制。固定输入快照，两个版本用同一日期范围和收益起点。
2. 保存每日候选分数、入选和退出名单，分开记录未入选与入选后未成交。对齐换手、费用、行业、市值和市场敏感度。若低波组的市场暴露更低，再加一组用事前信息匹配风险的对照。
3. 在查看后续数据之前写下评价指标、基准和评审日期。记录负面结果。合成回放用于检查流程，真实研究需要独立的观察记录。

在 [quant-factors](https://github.com/PureSaber/quant-factors) 做的残差相关性检验回答“波动率还包含多少与未来收益相关的信息”。这里的两组账户回答“采用这个评分规则后，持仓和净值如何变化”。两步的收益定义见 [IC 标签说明](ic-label-basis.md)。20 日普通波动率与 252 日残差波动率是两个不同指标。
