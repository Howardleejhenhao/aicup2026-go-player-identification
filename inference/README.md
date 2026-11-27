# inference：從訓練好的模型／存檔組出上傳檔

| 檔案 | 內容 |
|---|---|
| `task1/assemble_submission.py` | 最後一步：HSL3 欄位 `hd_lz12` 以鎖定的 `w_abs` 晚期融合到 v13 第三階段前的分數，依題組大小除以 `tau`，軟互斥（g 1.5、eps 0.05），取前 5 名；pool-1 列與列順序照 lz12x 匯出檔。常數全在 `configs/task1_fusion.json`（`--from-lock TAG` 改用重新訓練後的鎖定值） |
| `task1/check_submission.py` | 上傳檔格式檢查與名次差異 |

逐位元組重現：`scripts/reproduce.sh`。
