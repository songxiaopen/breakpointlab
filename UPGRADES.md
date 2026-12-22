# Tennis Lab 课堂演示与复现指南

[在线应用](https://breakpointlab.streamlit.app/) · [项目首页](README.md) · [分析报告](报告.md) · [来源说明](NOTICE.md)

## 课堂演示路线

### 1. 从球员档案提出问题

在首页 TOP 10 中选择一名球员。先看单人雷达图，再选一位对手，观察发球、接发和场地适应的差距。点收藏后可在球员数据库中选择「只看收藏」。分享卡片链接时，网址可能包含收藏的球员编号。

### 2. 只改变场地

从侧栏进入 Match Lab，选择 Alexander Zverev 与 Jannik Sinner，固定长期模型中的双模融合，依次选择硬地、红土和草地。记录同一位球员的三次胜率。再切换盘分模拟，说明胜负分类与逐分模拟各自回答的问题。

### 3. 观察签表带来的变化

进入 Slam Lab，选择澳网、32 人、抽签种子 42 和关注球员，点击「抽签并模拟 10,000 次」。晋级树展示第一次模拟，概率表汇总全部模拟。点击对阵查看预测详情，再将种子改为 43，比较同一球员的夺冠概率。

切换奖金页，比较期望值与中位数。32 人签表以已进入 32 强为前提。若要估算从首轮参赛的奖金，选择 128 人。切换赛事时注意币种。

### 4. 带着签表提问

在同一标签页从侧栏进入 AI Coach，点「当前签表预期奖金多少？」。刷新会丢失会话中的签表。系统先进行本地计算。如启用外部模型解读，问题与相关统计会发送到所配置的服务。无需将密钥写入仓库。

#### 可选的 DeepSeek 解读

如果页面显示「共享 DeepSeek 已配置」，直接点击预设问题即可。使用共享额度时默认开启追加解读，提问前可关闭。仅打开页面不会调用模型。

应用维护者可在 Streamlit Cloud 的应用 Settings → Secrets 中配置顶层字段 `DEEPSEEK_API_KEY`。可选整数 `AI_DAILY_LIMIT` 和 `AI_SESSION_LIMIT` 分别控制全站和每个会话的每日共享次数，默认 20 与 3，设为 0 暂停共享。共享模型固定为 DeepSeek Flash，同一会话间隔至少 15 秒，单实例每分钟最多 5 次。请求发出前扣次，失败也占用次数。共享请求最多 5,000 个输入字符和 500 个输出 token。

计数器在单个应用实例的本地 SQLite 中记录随机会话编号、日期和请求时间，北京时间零点按新日期计数。新会话会重置会话次数，重建实例或清除运行盘可能重置全站计数。公开访客均可使用，不能据此保证严格的账户费用上限。配额不足时仍可使用本地分析和报告截图。

若改用个人额度，在侧栏「AI 设置（可选）」选择 DeepSeek，保留默认模型 `deepseek-flash`，输入该服务商的 API Key 后点「测试连接」。测试会发送一条简短请求，可能产生少量费用。成功后，在 AI Coach 打开「追加 AI 解读」并重新提问，或在 Match Lab 点击「生成 AI 战术解读」。HTTP 401 请检查密钥和服务商，402 请检查 API 余额，429 请检查调用频率与配额。参见 [DeepSeek 官方接入说明](https://api-docs.deepseek.com/zh-cn/)。

### 5. 展示验证结果

进入 Model & Backtest，展开「技术实验」。2026 年双模融合命中 1,938 场，CatBoost 命中 1,937 场，加入 Glicko-2 和打法的 CatBoost 命中 1,933 场。请同时展示 AUC 和 Brier 分数，说明为什么保留实验模型用于分析、默认采用双模融合。

## 复现和检查

先按 [README](README.md) 安装依赖，在仓库根目录激活虚拟环境。下列命令可以分别运行。

| 命令 | 结果 |
|---|---|
| `python Src/ensemble.py` | 在终端打印年度融合权重和指标，与 [current_metrics.csv](Outputs/current_metrics.csv) 核对。脚本不会自动覆盖该表 |
| `python Src/formlab.py` | 重建 Data 中的 glicko.csv、style_pairs.csv 和 style_backtest.csv |
| `python Src/evaluate_sets.py` | 重算独立盘分实验，覆盖 [score_validation.csv](Data/score_validation.csv) |
| `python -m streamlit run Src/app.py` | 启动本地应用 |

运行完整测试需要开发依赖。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check Src tests --select E9,F63,F7,F82
```

## 维护数据时的检查项

1. 用赛事编号和比赛序号排查重复记录，检查跨来源球员编号、赛事日期和缺失字段。
2. 重新生成近期清洗表与特征，重跑长期模型和两项实验。同步更新首页使用的指标文件及报告。
3. 分别核实排名、奖金、照片来源的日期和覆盖范围，保留各自来源说明。最后从新会话验证首页、预测和模拟页面。
