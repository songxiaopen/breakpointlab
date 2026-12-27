# Tennis Lab · 基于机器学习的网球赛事胜负预测与体育彩票购彩决策辅助平台

**作者 · nieyutong0304**

[打开在线应用](https://breakpointlab.streamlit.app/) · [阅读分析报告](报告.md) · [AI Coach 免密钥示例](报告.md#无需密钥的复现实例) · [选题调研](community.md) · [5 位用户的试用反馈](feedback.md) · [数据来源与许可](NOTICE.md)

我做 Tennis Lab 的初衷，是在购买体育彩票前，把自己对一场网球比赛的直觉和可查的数据放在一起比较。排名更高的球员换到红土后还占优势吗？两人最近的状态和交手记录是否支持我的判断？过去遇到类似的预测概率，模型实际猜对了多少场？

平台面向关注 ATP 男单赛事的成年购彩者和网球爱好者，提供赛前数据对比、胜负概率估计和历史复盘，帮助用户在购彩前形成自己的判断。

## 为什么选 Tennis Lab？

**如果排名更高的人换到红土后优势变小，我怎么判断这个变化值不值得重视？** Tennis Lab 把同一对球员的场地比较、预测依据和历史检验放在一起，让读者可以自己验证这个问题。

| 你想做的事 | 适合的入口 |
|---|---|
| 追踪正在进行的比赛，查看即时比分和赛程 | [Sofascore 网球](https://www.sofascore.com/tennis) |
| 深查球员统计、历史交手矩阵和 Elo 排名 | [Tennis Abstract](https://www.tennisabstract.com/) |
| 用相同球员切换场地，看预测变化，再查模型过去的判断表现 | Tennis Lab 的 [Match Lab](https://breakpointlab.streamlit.app/?app=1&page=Match%20Lab) 和 [Model & Backtest](https://breakpointlab.streamlit.app/?app=1&page=Model%20%26%20Backtest) |

Tennis Lab 的重点是让非专业用户也能用中文完成一次赛前判断和赛后复盘。先在 Match Lab 换场地，再看哪些指标影响预测，最后到 Practice 隐藏赛果做一次判断。模型代码、数据口径和回测结果都可以查看。平台功能按使用场景比较，下文准确率的对照对象仅为简单排名法。

在 2026 年可比较的 2,822 场比赛中，双模融合比排名法多判断对 **88 场**。[查看逐年对照与计算方法](报告.md#排名能解释多少胜负)。

## 赛前如何使用

1. **比较双方表现**。在 Players 和 Compare 查看直接交手、近况和分场地战绩，同时留意胜率背后的场次。
2. **查看概率与依据**。在 Match Lab 选择「智能预测 · 多模型融合」，切换场地并比较各模型的胜率。选择「情景实验室 · What-if 分析」，调整球员状态、比赛负荷等假设，观察胜率变化。用 AI Coach 了解哪些能力差异值得关注。
3. **理解赔率和不确定性**。Odds Board 将模型概率换算为理论公平赔率。Model & Backtest 展示不同预测信心下的历史命中率，Practice 让用户先做判断，再揭晓赛果。

**2026 年全场回测**中，逻辑回归与 CatBoost 等权融合，在 2,875 场比赛中命中 1,938 场，准确率为 **67.41%**。在模型更看好的一方胜率至少为 70% 的 1,188 场比赛中，该方实际赢了 947 场。详见[分组回测](报告.md#预测概率与实际赛果)。赔率页展示模型换算值，平台不接入实时体彩报价或资金交易。

## AI Coach 实测 · 为什么两位球员的综合分相差 11 分？

[直接查看真实问答截图](Assets/coach/ovr-demo.png) · [查看数据核对与解读局限](报告.md#ai-效果评估与局限)

无需 API Key 即可查阅这次回答。程序先计算六项能力差异，语言模型再解释分差。稳定性与接发对总分的影响几乎相同，这一点可以对照报告中的计算复核。

## 从一场比赛到一项赛事

| 页面 | 可以做什么 |
|---|---|
| [Players](https://breakpointlab.streamlit.app/?app=1&page=Players) | 查看球员照片、六维雷达图、Glicko-2 评分和打法。选定对手后叠加雷达图 |
| [Match Lab](https://breakpointlab.streamlit.app/?app=1&page=Match%20Lab) | 固定两位球员，切换硬地、红土和草地，对照胜率和盘分模拟 |
| [Slam Lab](https://breakpointlab.streamlit.app/?app=1&page=Slam%20Lab) | 生成 16 至 128 人虚拟签表，模拟 10,000 次，查看晋级树、夺冠概率与预期奖金 |
| AI Coach | 从侧栏进入，查询当前签表、历史误判、能力差异和奖金分布 |
| Compare 与 Landscape | 对比年度表现，查看球员地域分布、奖金集中度和洛伦兹曲线 |
| Model & Backtest | 查看年度指标、分组误差、Glicko-2 和打法聚类实验 |
| Practice 与 Odds Board | 挑战历史赛果，理解预测概率与理论公平赔率的关系 |

首次访问时云端可能需要唤醒并训练模型。本地查询无需 API 密钥。若 [AI Coach](https://breakpointlab.streamlit.app/?app=1&page=AI%20Coach) 显示共享 DeepSeek 已配置，可直接在共享限额内提问。要连续分析同一张签表，请在同一个标签页中使用侧栏切换页面。

## 为什么首页和模型页的场次不同？

| 数据范围 | 记录数 | 用途 |
|---|---:|---|
| 2024-01-01 至 2026-11-29 | 8,895 场，708 名球员 | 首页、档案与近期统计 |
| 2010 至 2026 年 | 48,390 场 | 长期模型的历史记录，已包含上述三个赛季 |
| 2026 年 | 2,875 场 | 逐场评估，包含退赛和赛前弃权记录 |

赛事日期按赛事起始日记录。资格赛与挑战赛单独用于构建历史特征。排名快照截至 2026-12-17，年度奖金榜报告日为 2026-12-13，三种数据的覆盖日期不同。

## 本地运行

在 macOS 或 Linux 下使用 Python 3.11，在终端执行以下命令。

```bash
git clone https://github.com/songxiaopen/breakpointlab.git
cd breakpointlab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run Src/app.py
```

打开 [本地首页](http://localhost:8501/)。运行 `python -m pytest -q` 可执行测试。

## 仓库导航

- [Src](Src/) 存放应用、模型和页面代码。[Data](Data/) 存放比赛记录及派生数据。
- [当前长期模型指标](Outputs/current_metrics.csv) 和 [打法实验指标](Data/style_backtest.csv) 是报告的主要依据。[原版模型指标](Outputs/model_metrics.csv) 与 [第二阶段结果](Outputs/stage2.csv) 用于对照。
- [探索性分析笔记本](Notebooks/01_data_exploration.ipynb) 和 Outputs 中的历史 PNG 保留了早期探索过程，部分图表的统计时间较短。
- [tests](tests/) 包含数据、模型、球员档案、签表与奖金计算测试。代码采用 [MIT 许可](LICENSE)，数据和图片的使用条件见 [NOTICE](NOTICE.md)。
