# 第一階段新 H 相關性：驗收用規格

本文件記錄使用者於 2026-12-21 確認的設計。驗收輸出僅供程式與數值核對；正式研究執行須另獲授權。驗收進度與限制以 `verification/phase1_acceptance/acceptance_report.md` 為準。

## 母體、層級與權重

輸入為 `../data/cases_M.parquet`；M 是原配置母體，M_J 是 `in_Mj` 子母體。四象限依序為 00、01、10、11，第一碼為被告、第二碼為原告。主要結果為各角色實際全勝；勝敗互見不視為任一方全勝。舊的至少部分勝訴結果保留於 legacy 輸出，與本分析分開。

條件依 D 的 cause、cause_amount、cause_proc、cell 四層級分開；每個條件先以 cause_group × amount_bin × procedure 分層。每層四象限 M_J 均須至少 30 件，且兩角色 00 分母皆有效；兩期固定方案在兩期取共同有效層。各期 omega 使用當期 M_J 層數，固定方案 omega 使用主期 M_J 層數。固定 omega 方案中對造代理率可用各期值，另列固定主期值的方案。主期 2017–2022，延伸期 2023–2025。

每層四方向為被告 10−00、11−01 及原告 01−00、11−10。各角色四方向均以該角色 00 全勝率剩餘空間標準化，再以 omega 加權；被告綜合 H 在層內以原告代理率加權，原告綜合 H 以被告代理率加權。零分母不得補零或加 epsilon；0.01 是獨立的層內探索性敏感度，不用於主估計。`h_metrics.py` 和 `h_cross_role.py` 是共同計算來源。

## 代理率與相關性

條件代理率 condMJ／condM 使用同一 H 方案的有效層及 omega，分別使用 M_J／M 的層內象限數；其四項分子及分母分別為 10/(00+10)、11/(01+11)、01/(00+01)、11/(10+11)。marg 是完整條件 M 的對應角色邊際代理率；any_M 是完整條件 M 中任一方有律師的比例。固定對造率方案只固定 H 內的對造邊際權重，條件代理率仍使用當期象限數及固定 omega。

D 對四項同角色方向，分別使用四類代理率，計算 Pearson 及 Spearman；等條件權重。all 為主分析；positive 僅保留共同層加權後原始 RD > 0，而非依 H 正負篩選；headroom5 以同角色共同層加權 00 基準全勝率 ≤ 0.95 篩選整個條件。headroom5 與 0.01 層內敏感度不同。

E 對 00 出發的四個角色方向，以 condMJ 計算 Spearman，並分別控制對方條件代理率、同時控制對方條件代理率及結果角色 00 基準，使用秩殘差偏相關。交叉方向直接使用對應角色的實際全勝率，不能以互補或負號替代。另保留兩方代理率對各角色自己聘律師 H 的交叉對照。父條件內僅比較不重疊的子條件；配對方向是描述性統計，不視配對或重疊標籤為獨立抽樣。

所有分析保留有效數、納入條件及排除原因。相關係數 CI 方法與重抽樣單位尚未確認，因此只輸出點估計；不計算一般 IID 相關 CI。H 的條件式 bootstrap 固定有效層、各象限件數、omega 與對造代理率，四象限內聯合重抽互斥結果；H_D、H_P、A_H、H 在同一重抽中計算。任一重抽分母無效時不提供該列 CI。

讀取歷史新舊方向對照 CSV 核對排序時，使用 `pandas.read_csv(..., float_precision='round_trip')`。一般浮點解析可能把原本相差約機器精度的數值讀為相同值，改變並列排序；本次以往返解析核對 16 個期間／權重／方向組別。

## 執行入口

以下輸出路徑必須是新的空目錄；正式研究不得使用驗收結果冒充。

```powershell
$py = 'C:\anaconda\envs\pytorch\python.exe'
& $py 'Group 6 期末報告\structural_analysis\code\phase1_h_inputs.py' --data 'Group 6 期末報告\data\cases_M.parquet' --out 'C:\path\to\empty-input-output'
& $py 'Group 6 期末報告\structural_analysis\code\phase1_correlations.py' --inputs 'C:\path\to\empty-input-output\phase1_condition_inputs.csv' --out 'C:\path\to\empty-correlation-output'
& $py 'Group 6 期末報告\structural_analysis\code\phase1_within_parent.py' --inputs 'C:\path\to\empty-input-output\phase1_condition_inputs.csv' --out 'C:\path\to\empty-parent-output'
& $py 'Group 6 期末報告\structural_analysis\code\phase1_h_ci.py' --data 'Group 6 期末報告\data\cases_M.parquet' --out 'C:\path\to\empty-ci-output' --seed 20261220 --n-resamples 1000
```

相關點估計與成員表的鍵包含層級、期間、權重方案、分析家族、方向、代理率、結果、控制變數、方法與 all／positive／headroom5 範圍；成員表另含條件。輸出使用小數，父子方向比較的 ties 門檻沿用代理率百分點與 H 差乘積的 1e-9。
