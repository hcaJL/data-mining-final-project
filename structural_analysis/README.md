# 結構與代理率補充程式（驗證中）

本目錄移植交接包 A–E，並依 A 的個別標籤共同層設計重建 F。這些程式及輸出目前仍在驗證，不能視為完成驗收的正式研究成果；既有分析、資料及書面報告不因本目錄而變更。

| 程式 | 來源 | 輸入及輸出目錄 |
|---|---|---|
| `code/01_structure.py`, `02_structure_supplement.py` | A `analyze.py`, `supplement.py` | 專案 cases_M、E2、local Simpson；`structure/` |
| `code/10_representation_common.py` | B `compute.py` | 專案 cases_M；`representation_common/` |
| `code/20_headroom.py` | C `compute.py` | B 產生的分層表；`headroom/` |
| `code/30_standardized_correlations.py` | D `compute.py` | C 產生的完整配對表；`standardized_correlations/` |
| `code/40_unilateral_directions.py` | E `compute.py` | D 產生的完整條件表；`unilateral_directions/` |
| `code/50_all_candidate_headroom.py` | F 歷史 CSV，依 A 計數與權重規則重建 | 專案 cases_M、E2、local Simpson；`all_candidate_headroom/` |

Python 需 pandas、NumPy、SciPy、PyArrow。這次使用 `C:\anaconda\envs\pytorch\python.exe`（Python 3.9.21、pandas 2.2.3、NumPy 1.26.4、SciPy 1.13.1、PyArrow 19.0.1）。

```powershell
& 'C:\anaconda\envs\pytorch\python.exe' 'Group 6 期末報告/structural_analysis/run_all.py' --output-root '<乾淨的輸出目錄>'
```

可重複使用 `--stage structure`、`--stage representation_common`、`--stage headroom`、`--stage standardized_correlations`、`--stage unilateral_directions`、`--stage all_candidate_headroom` 選階段。單獨執行下游階段時，必須先在指定的輸出目錄執行其上游。程式直接讀取專案資料，不讀取交接包歷史 CSV 作為正式計算輸入；`--data`、`--e2`、`--local` 可明確指定輸入。

四象限第一碼為被告、第二碼為原告。每個條件以 M_J 四象限各至少 30 件決定共同層；逐期使用當期 M_J 權重，fixed 使用兩期交集及主期 M_J 權重。RD 為百分點，B–E 的 H 為 RD 除以可提升空間、無量綱；F 的 H_% 為 100 倍的 H。無共同層時 F 的涵蓋率與比較欄位記為缺值。不同層級與兩種權重不可視為相同觀測。

A 的 `候選固定跨期基準核對.csv` 原始程式缺少歷史版兩個條件。依使用者確認，從重算完整候選表加入「案由=分割共有物 & 程序=簡易」及「案由=分割共有物 & 金額=10萬–50萬」，共保留歷史版 88 列。

原始 wrapper 擷取 global Simpson、E3、四象限配對主表，但 `analyze.py` 和 `supplement.py` 沒有讀取這三個檔案；原程式實際直接讀取 cases_M、E2、local Simpson。`verification/check_global.py` 另由個案獨立核對 global 的 16 個標準化差值及合格件數。

依使用者指示，四個歷史表保留為 reference-only，不由本流程產生：`主期共同基準_三類判決比例.csv`、`例外與邊界_核對表.csv`、`整合候選_四分量與涵蓋率.csv`、`案由對整體共同基準貢獻.csv`。不可將交接包的歷史表、JSON 或執行日誌當作本次重算結果。

`verification/reference_comparison.csv` 是現階段逐檔初步回歸：PARTIAL 表示按列比較相符但尚未完成業務鍵驗證；PASS 僅表示指定鍵的集合、缺值與數值比較通過，不表示完整研究驗收。`verification/check_examples.py` 從個案資料獨立檢查兩個 F 標籤的兩期、兩種權重、四組比較與兩種結果。兩次乾淨執行的 35 個輸出逐位元相同；更完整的邊界與全表鍵檢查仍待完成。
