# 数据来源与许可

本项目使用的比赛数据来自 Jeff Sackmann 的 `tennis_atp` 数据集（ATP 男子巡回赛逐场记录），
经 GitHub 上的镜像仓库 [`Aneeshers/tennis-sackmann-archive`](https://github.com/Aneeshers/tennis-sackmann-archive) 获取。

- 数据许可：**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International（CC BY-NC-SA 4.0）**
- 要求：署名、非商业使用、相同方式共享
- 本项目仅用于课程作业与非商业研究；如再分发数据或衍生数据，请保留上述署名与许可

代码部分采用 MIT License，见 `LICENSE`。
## 2026 年数据更新

旧镜像的 2026 正赛保留至法网，共 1,449 场。新增 [TennisMyLife 2026 CSV](https://stats.tennismylife.org/data/2026.csv) 中 6 月 8 日至 11 月 29 日的 1,426 场，合计 2,875 场。来源说明见 [TennisMyLife](https://stats.tennismylife.org/)。按赛事首个比赛日归组，250/500 转为 A，编号对应表见 Data/tml_ids_2026.csv。四位未匹配球员使用项目内部 9000001–9000004 编号。资格赛与挑战赛源仍截至 6 月 1 日。新增正赛有 44 场缺少发球分统计，保留赛果。当前结果见网页及 Outputs/current_metrics.csv。早期说明、报告和静态 PNG 为更新前快照。

## 排名、奖金与头像

[ESPN ATP 排名](https://site.api.espn.com/apis/site/v2/sports/tennis/atp/rankings) 2026-12-17 快照仅用于显示及模拟签表选人，不回填历史特征。球员照片链接和来源页见 Data/player_photos.csv，照片由 ESPN 和 Wikimedia Commons 远程提供，各图署名和使用条件见对应来源页。

[ATP Prize Money Leaders](https://www.protennislive.com/posting/ramr/current_prize.pdf) 2026-12-14 榜单，数据报告日 12 月 13 日。Data/prizes_20261214.csv 仅保留 5,075 行单打、双打和合计金额（美元），包括业余选手的职业等值奖金。
