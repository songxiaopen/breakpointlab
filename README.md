# Tennis Lab · ATP 男子网球数据分析与胜负预测

[打开在线应用](https://breakpointlab.streamlit.app/) · [阅读分析报告](报告.md) · [AI Coach 免密钥示例](报告.md#无需密钥的复现实例) · [社区调研与 5 位用户反馈](community.md) · [课堂演示与复现](UPGRADES.md) · [数据来源与许可](NOTICE.md)

同一对球员换到红土，胜率会改变多少？单场胜率更高的球员，遇到不同签表时还有多大机会夺冠？Tennis Lab 用逐场比赛数据回答这两个问题，并用历史回测检验预测结果。

**2026 年全场回测**中，逻辑回归与 CatBoost 等权融合，在 2,875 场比赛中命中 1,938 场，准确率为 **67.41%**。比单独使用 CatBoost 多命中 1 场。两年数据均参与过方案比较，结果仅代表历史表现。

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

打开 [本地首页](http://localhost:8501/)。如需重新计算回测、运行测试或查看生成文件，请参阅[复现步骤](UPGRADES.md)。

## 仓库导航

- [Src](Src/) 存放应用、模型和页面代码。[Data](Data/) 存放比赛记录及派生数据。
- [当前长期模型指标](Outputs/current_metrics.csv) 和 [打法实验指标](Data/style_backtest.csv) 是报告的主要依据。[原版模型指标](Outputs/model_metrics.csv) 与 [第二阶段结果](Outputs/stage2.csv) 用于对照。
- [探索性分析笔记本](Notebooks/01_data_exploration.ipynb) 和 Outputs 中的历史 PNG 保留了早期探索过程，部分图表的统计时间较短。
- [tests](tests/) 包含数据、模型、球员档案、签表与奖金计算测试。代码采用 [MIT 许可](LICENSE)，数据和图片的使用条件见 [NOTICE](NOTICE.md)。
