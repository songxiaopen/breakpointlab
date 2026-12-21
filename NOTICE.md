# Tennis Lab 数据来源、覆盖范围与许可

[项目首页](README.md) · [分析报告](报告.md) · [复现指南](UPGRADES.md)

## 比赛数据

- **历史数据**来自 Jeff Sackmann 的 [tennis_atp](https://github.com/JeffSackmann/tennis_atp)，经 [Aneeshers 历史镜像](https://github.com/Aneeshers/tennis-sackmann-archive/tree/main/atp) 获取。相关数据采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可，需署名、非商业使用、相同方式共享。项目对数据进行了清洗、合并和特征计算。
- **2026 年主表**保留镜像截至法网的 1,449 场，另从 [TennisMyLife](https://stats.tennismylife.org/) 的 [2026 CSV](https://stats.tennismylife.org/data/2026.csv) 补入 6 月 8 日至 11 月 29 日共 1,426 场，合计 2,875 场。新增部分有 44 场缺少发球分统计，保留赛果。外部数据的使用条件以相应来源为准。
- **编号与日期**按赛事首日归组，250 和 500 级别统一编码为 A。见 [球员编号对应表](Data/tml_ids_2026.csv)。四名未匹配球员使用内部编号 9000001 至 9000004。
- **覆盖范围**为 [2010 至 2023 年历史表](Data/history/) 和 [2024 至 2026 年近期表](Data/raw/)。[资格赛与挑战赛](Data/development/) 单独提供历史特征，更新到 2026-06-01。近期表已计入长期表，不能重复相加。

## 排名、奖金与图像

| 来源 | 仓库文件及用途 |
|---|---|
| [ESPN ATP 排名](https://site.api.espn.com/apis/site/v2/sports/tennis/atp/rankings) | [2026-12-17 排名快照](Data/ranking_20261217.csv)，前 150 名中匹配 147 人。用于展示和虚拟签表选人，不回填到历史预测 |
| [ATP Prize Money Leaders](https://www.protennislive.com/posting/ramr/current_prize.pdf) | [2026-12-14 榜单快照](Data/prizes_20261214.csv)，报告日为 12 月 13 日。共 5,075 行美元金额，含单双打及合计，包含业余选手的职业等值奖金 |
| ESPN 与 Wikimedia Commons | [球员照片索引](Data/player_photos.csv) 共 254 条，包含图片网址与来源页。外部链接可能变化，署名和使用条件见各图片来源页 |

2026 年大满贯男单奖金来源为 [澳网（AUD）](https://ausopen.com/articles/news/australian-open-announces-record-1115-million-prize-pool) · [法网（EUR）](https://www.atptour.com/en/news/roland-garros-2026-prize-money) · [温网（GBP）](https://content.wimbledon.com/is/content/AELTC/aeltc/wimbledon/live-site/guest/pdfs/The%20Championships%202026_Prize%20Money.pdf) · [美网（USD）](https://www.usopen.org/en_US/visit/prize_money.html)。应用按各赛事原币展示税前金额，具体数值见 [奖金表与结算代码](Src/views/slams.py)。动态来源可能随时间更新，复现实验请使用仓库中的快照。

[封面图片](Assets/cover/) 与球员照片索引分开存放。仓库未记录封面逐图许可，转载前应另行核实。

## 代码与派生结果

项目代码采用 [MIT 许可](LICENSE)。第三方数据、照片和赛事资料各自适用其来源条款。项目用于课程作业与非商业研究。当前结果见 [年度回测](Outputs/current_metrics.csv)、[打法实验](Data/style_backtest.csv) 和 [盘分验证](Data/score_validation.csv)。历史静态图和探索性笔记本保留了不同阶段的分析。
