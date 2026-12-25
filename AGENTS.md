# a-share-multifactor

## 从离线样例开始维护

使用 Python 3.10 及以上的独立环境。在仓库根目录按 CI 安装锁定依赖，确认解释器与 Studio 的 a-share-multifactor 配置相符。

~~~sh
python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -m pytest -q tests/test_ic_smoke.py tests/test_preflight.py tests/test_allocation_pool_exit.py tests/test_decision_workflow.py
~~~

- README 首个示例完全离线。未授权时不刷新外部行情或覆盖用户的缓存、决策与持仓记录。
- 按调仓当时已知数据选股，保留停牌、退池和未来收益尚未成熟的差异。多空换手分别计费，不将历史缺失收益重新分摊。
- backtest 的分层统计、grid_search 的参数比较和 decision_workflow 的模拟账户使用不同输出。涉及收益口径时同步核对 docs/ic-label-basis.md 和 docs/research-decision-workflow.md。

## 文档维护

联合工作区的写作约定见相邻仓库 `quant-research-notes/DOCUMENTATION.md`。本仓 README 负责首次使用，详细规则放入 docs/。调整默认值、数据要求或输出时，同步核对样例、相对链接和预期输出。研究记录区分模拟输入、历史复核和未来观察。
