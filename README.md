# ML Decision Playground — 機器學習互動決策實驗室

**Python · Flask · scikit-learn · Logistic Regression · KNN · SVM · Decision Tree · Random Forest · Gradient Boosting · PCA**

可選擇 Iris、Wine、Breast Cancer 三個 scikit-learn 內建資料集，使用六個分類演算法快速訓練並顯示 Accuracy、Macro Precision、Macro Recall、Macro F1、混淆矩陣，以及使用 PCA 的二維測試集投影圖。前端使用純 HTML/CSS/JavaScript + SVG，沒有外部圖表服務相依。

## 啟動（Python 3.11）

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

開啟 http://127.0.0.1:5002 。每次按「訓練並比較」會重新執行訓練，不會上傳資料至外部服務。

## 模型實驗設計

- `train_test_split(... stratify=y, random_state=42)`；測試集比例可切換 20/25/30%。
- 訓練集內 `Pipeline(StandardScaler, classifier)` 避免標準化資料洩漏。
- PCA **另開**一條投影用的 Pipeline，僅由訓練集擬合、用來顯示測試點；原分類模型仍使用全部特徵。PCA 圖**不是分類決策邊界**。
- 目前比較為固定分割的單次測試，尚未實作 K-fold、模型搜尋或資料集上傳。
- Breast Cancer 資料集屬教學用途，不能作為臨床診斷依據。

## 架構

- `ml_core.py`：資料集與演算法、訓練、評估、PCA 投影
- `app.py`：Flask API `/api/evaluate` (POST)
- `templates/index.html`：互動 UI 與無外部相依的 SVG 點圖
- `static/style.css`：響應式樣式
- `tests/test_core.py`：單元測試

測試：`python -m unittest discover -s tests -v`

## 求職延伸方向

可增加交叉驗證、K-Means 群集探索、SVM 超參數控制、特徵重要性，以及不同資料集的排行榜。請勿將目前 PCA 視覺化誤寫為實際模型決策邊界。
