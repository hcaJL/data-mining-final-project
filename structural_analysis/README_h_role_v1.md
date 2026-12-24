# 角色標準化 H：目前實作與限制

此版本與 V2 規則探勘的版本編號無關。它與 A–F 的 legacy H 並存，不覆蓋歷史結果。完整任務尚未驗收，請先閱讀 `verification/v3_h_integration/status.md`。

## 定義與輸入

`code/h_counts.py` 從 `../data/cases_M.parquet` 篩選條件並建立 M、M_J、原告全勝、被告全勝及勝敗互見的四象限計數。`code/h_metrics.py` 使用案由 × 金額 × 程序共同層，四個象限的 M_J 均至少 30 件；兩角色均有效才納入共同 H。

每層分別以同角色 00 全勝率的剩餘空間為分母，計算被告 10−00、11−01 與原告 01−00、11−10。被告兩項以原告代理率 p 加權，原告兩項以被告代理率 d 加權，再以各層 M_J 件數權重 omega 合併。`H_D=sum(omega*g_D)`、`H_P=sum(omega*g_P)`、`A_H=H_D-H_P`、`H=(H_D+H_P)/2`。角色全勝率分別從實際結果計算，勝敗互見不視為任一方全勝。

方案包括各期各自合格層與權重、兩期共同層固定主期 omega（對造代理率仍使用各期值）、兩期共同層固定主期 omega 與對造代理率。零分母標記缺值並排除，不加 epsilon；0.01 是另行標記與排除敏感度的探索性門檻，主估計保留正分母。跨期固定方案在兩期均排除受敏感度門檻影響的共同層。

## 程式與輸出

- `code/run_h_role.py`：候選條件與原始分層計數、分層 H、標籤 H；每次指定空的輸出目錄，避免覆蓋。
- `code/mark_h_near_zero.py`、`code/run_h_sensitivity.py`：標記及重算探索性門檻；後者重新正規化保留層權重。
- `code/compare_h_legacy.py`：依條件、期間、權重方案與四個對應方向連接。舊版先加權後標準化，新版先逐層標準化；舊版第二及第四方向的分母也與新版不同。輸出沒有舊版整體 H。
- `code/h_cross_role.py`、`code/run_h_cross.py`：實際各角色全勝率的交叉方向及共同對造權重分析。
- `code/h_bootstrap.py`、`code/run_h_ci.py`：固定共同層、象限件數及權重的條件式百分位 bootstrap；各角色共用每次重抽樣，任一無效抽樣即不提供 CI。示範不等於所有條件均已完成 CI。
- `code/run_v3_h.py`：依 V3 凍結條件及 find/select/test 分段平行計算新 H；原有規則顯著性與 RD 判準不是 H 的顯著性判定。

`results_h_role_v1/all_candidates/` 中 `stratum_counts.csv` 是原始件數、`layer_h.csv` 是分層率及權重、`label_h.csv` 是彙總、`unavailable.csv` 是缺值狀態、`legacy_direction_comparison.csv` 是方向對照、`sensitivity_headroom_001.csv` 是探索性敏感度。條件、期間、version、fixed_opponent 是結果業務鍵；分層表另加 cause_group、amount_bin、procedure。數值使用小數，舊 H 百分比於對照時除以 100。`v3_plan_A/`、`v3_plan_B/` 是平行分段輸出，`ci_examples/` 與 `cross_examples/` 只涵蓋示範條件。

執行範例，請將輸出路徑改為不存在或空的資料夾：

```powershell
& 'C:\anaconda\envs\pytorch\python.exe' 'Group 6 期末報告\structural_analysis\code\run_h_role.py' --all-e2 --near-zero-threshold 0.01 --output-root 'C:\path\to\empty-output'
& 'C:\anaconda\envs\pytorch\python.exe' 'Group 6 期末報告\structural_analysis\verification\v3_h_integration\test_h_metrics.py'
& 'C:\anaconda\envs\pytorch\python.exe' 'Group 6 期末報告\structural_analysis\verification\v3_h_integration\test_h_sensitivity.py'
```

請勿將尚未驗收的輸出當作已完成的研究結論；限制、測試紀錄與 S4 重現性差異詳見驗證狀態文件。
