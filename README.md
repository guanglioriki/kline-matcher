# K 线形态匹配系统

从一张 K 线截图或一只股票最近 60 个交易日的日线出发，查找历史上形态相近的区间，再对照各个案例之后的走势。

| 功能 | 输入 | 输出 |
| --- | --- | --- |
| 截图匹配 | K 线主图、本地历史日线、DeepSeek 图像识别 | 识别点、对应区间、后续走势与最大涨跌幅 |
| 一键选股 | 经核验的前复权日线，可选均线和行业条件 | 每只股票的历史案例、入榜依据与分组排名 |
| 前瞻复盘 | 已冻结的筛选结果与后来补齐的行情 | 已到期案例的表现和仍待观察的记录 |

历史相似度衡量图形接近程度，不能解释为未来上涨概率。项目用于研究与复盘，不提供下单功能。仓库不附带真实行情、私人截图、账号或服务凭据。

## 先在本机运行

推荐 macOS 或 Linux、Python 3.12。数据准备和采集模块使用 `fcntl` 文件锁。前端是静态页面，启动无需 Node.js。

```sh
git clone https://github.com/guanglioriki/kline-matcher.git
cd kline-matcher
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python server.py --port 8765
```

打开 [本机页面](http://127.0.0.1:8765/)。默认仅监听本机，没有用户认证。空库时可以调整筛选条件、预览图片，页面会提示缺少数据。截图匹配库与选股库各自准备，数据状态分别见 [截图匹配库](http://127.0.0.1:8765/api/status) 和 [一键选股库](http://127.0.0.1:8765/api/screening/status)。

**无需账号即可验证核心流程**。在项目目录另开终端，激活虚拟环境后运行以下命令。测试在临时目录构建合成样本，验证截图像素定位、历史区间检索、60 日匹配和入榜规则。

```sh
source .venv/bin/activate
python -m unittest -v test_dark_palette_match test_fast_screening test_screening_jobs
```

## 截图匹配

### 导入历史日线

把有权使用的 CSV 放到 `data/csv/`，再运行 `python collect_data.py`。也可用 `MARKET_CSV_DIR` 指向其他目录。导入器按照以下约定读取文件。

- 使用 GB18030 编码、英文逗号分隔。前两行分别是说明和列名，程序从第 3 行读数据。
- 依次放入股票代码、名称、日期、开盘、最高、最低、收盘、前收盘、成交量。第 8 列只占位。日期采用 `YYYY-MM-DD`，代码带 `sh`、`sz` 或 `bj` 前缀。
- 同一代码与日期重复时，按文件名及行顺序保留最后一条。请先核对单位和复权口径。只导入 CSV 时，行业和复权状态保持未知。

默认生成 `data/market.sqlite`。已有数据库时导入器会停止。若使用其他位置，给导入器和服务进程设置相同的 `MARKET_DB`。更新与回填脚本有各自的路径参数，运行前先看 `--help`。

### 识别与搜索

图片预览在本机完成。点击「使用示例」会读取库中代码排序第一只股票最近最多 45 根日线，至少需要 12 根，载入后会自动尝试识别。在线识别从服务端环境变量 `DEEPSEEK_API_KEY` 读取密钥，使用前需自行配置支持图像输入的服务权限。**识别和裁剪建议可能向 DeepSeek 发送完整截图并产生费用。请在选择图片前遮挡姓名、资金、账号和持仓信息。** 在页面上调整选区无法替代原图脱敏。

模型用于辨认主图、颜色和价格刻度。程序从像素测量实体、影线与时间位置。缺失的蜡烛保留空位，无法核对价格时只比较形态。若只能确认画面轮廓，界面会单独标注。知道原股票代码时，可填写代码排除本股。

## 一键选股

选股使用独立的前复权库。仅完成普通 CSV 导入时，选股按钮会保持禁用。此流程不需要 DeepSeek。

### 首次准备数据

[prepare_screening_inputs.py](prepare_screening_inputs.py) 读取本地保存的同花顺数据。将同一批次的资料放在同一个目录中，保留原始响应和采集时间。

| 文件 | 用途 |
| --- | --- |
| `market.duckdb` | 原始日线、除权事件和同步元数据 |
| `sync.stdout.json` | 与数据库版本对应的完整或增量同步成功响应 |
| `symbols-current.json` | 沪深北 A 股完整远端目录，未截断 |
| `remote-history/*.json` | 前复权日线响应，样本合计需覆盖现金分红、送转、配股。无历史记录的代码也要保存空响应 |

把 `AS_OF` 设为输入资料的实际最后交易日。先运行本地计划。确认路径和数据日期后，将最后一行的 `--plan` 换成 `--execute` 才会导出并校验。财务缓存允许缺失，缺失的财务状态保持未知。

```sh
# 先设置 AS_OF，格式为 YYYY-MM-DD
: "${AS_OF:?请设置数据的实际最后交易日}"
D="data/screening-source/${AS_OF}-hithink"
python prepare_screening_inputs.py \
  --source "$D/market.duckdb" --symbols "$D/symbols-current.json" \
  --as-of "$AS_OF" --output-dir "$D" \
  --finance-cache "data/screening-financials/$AS_OF/financial-cache.json" \
  --manifest data/screening/verified-inputs.json --plan
```

验证通过后在页面点「刷新」。若截图匹配库的行情日期更新，需要先把选股库同步到相应日期。用 `python -m unittest -v test_prepare_screening_inputs` 可在临时目录验证数据准备、缺项拦截与清单生成。

### 如何选择历史案例

1. 当前和历史窗口分别取连续 60 个市场交易日。历史窗口与其后 20 个交易日都必须早于当前窗口，并排除本股。
2. 按开、高、低、收展开 240 个价格点。轮廓相似度使用皮尔逊相关系数，默认下限 98%。通过后结合实体、影线和相邻收盘方向评分。每只历史股票最多保留一段，满 20 只才参与排名。
3. 以匹配结束后第 1 天开盘为基准。主榜要求第 2 天收盘至少 11 只上涨，且上涨案例中至少三分之二涨幅达到 3%。第 2 天上涨过半、到第 3 天才满足涨幅要求的另列一组。
4. 综合指数另计早涨、达到目标的速度和涨幅等。第 2 或第 3 天收盘上涨 6% 与考虑成本、价格档位的 20 天净收益目标分别计算。规则见 [screen_rank.py](screen_rank.py) 和 [参数文件](screen_rank_model.json)。

### 可选数据工具

- `update_daily.py` 读取腾讯行情，可通过已配置的 `hithink-finance` 补充证券目录。`--dry-run` 也会联网并保存查询报告。
- `daily_screening_update.py` 用于已有日线库和核验清单的后续更新。默认只读计划。`--execute` 会联网、写入新数据，并在系统有 `trash` 命令时清理符合条件的旧数据、旧备份和已结束任务的明细。使用前请单独备份。
- `financial_collector.py` 的可选 MX 数据源通过 `MX_DATA_PATH` 指定可信的本地 `mx_data.py`。可选东方财富接口的 `ut` 从 `EASTMONEY_UT` 读取。按需配置，遵守数据提供方的使用条款与额度。
- 历史 Parquet 回填另需 `pyarrow` 和 `pandas`，行业回填另需 `baostock`。历史脚本的日期和校验条件与特定数据批次有关，请先检查参数。
- `forward_track.py` 独立记录和复盘。一键选股不会自动执行复盘。

## 完整离线检查

```sh
python -m unittest discover -q
python test_daily_gap_replay.py
# 如已安装 Node.js 22 或更高版本
for f in test*.cjs; do node "$f" static/index.html || exit 1; done
```

测试目录仅含合成图形和模拟响应。一项历史回归需要特定的八股 SQLite 样本，未设置 `KLINE_TEST_DB` 时自动跳过。不要把测试用的模拟清单当作行情输入，也不要提交个人数据库、运行日志或截图。

## 许可证

[MIT + NO CLAUDE（MITNC-1.0）](LICENSE) · `LicenseRef-MITNC-1.0`。本项目公开源代码，许可证第 2 条包含针对 Anthropic 等特定主体的限制。使用和再分发请以许可证全文为准。
