# 617-wants-you-to-study

LSA 期末專案：MOLi 實驗室攝影機行為偵測系統。

鏡頭從高處往下拍實驗室，系統即時追蹤畫面中的每個人，偵測滑手機、趴睡、躺臥、拿遊戲搖桿、在電腦前沒在用電腦等行為，持續超過門檻就發 Telegram 警報。另外提供入口區進出計數、闖空門偵測，以及看即時畫面與事件紀錄的網頁。

完整規格見 [docs/spec.md](docs/spec.md)。

## 架構

```text
docs/      規格文件
pi/        樹莓派端：輸出鏡頭的 MJPEG 串流
server/    伺服器端：拉串流、偵測、追蹤、行為判定、事件紀錄、警報、網頁
  vision/
    sources/     影像來源：影片檔、webcam、Pi 串流
    detect/      姿態估計、物件偵測、搖桿偵測
    track/       人員追蹤與編號
    vlm/         多模態模型描述
    behaviors/   行為判定規則
    zones/       入口區、進出計數、闖空門偵測
    faces/       人臉自動歸人
    events/      事件紀錄與截圖
    alerts/      Telegram 通知
  api/           FastAPI
  frontend/      React + TypeScript + Vite + Tailwind
  tests/
```

兩端之間只透過串流網址 `http://<pi>:<port>/stream.mjpg` 連接。需要開門時，伺服器呼叫門禁的 HTTP API。

## 開發

伺服器端：

```bash
cd server
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config.example.yaml config.yaml
```

樹莓派端見 [pi/README.md](pi/README.md)。

## 不要 commit 的東西

測試影片、實驗室畫面與截圖、人臉資料、資料庫、模型權重、`config.yaml`、`.env`、任何 IP 位址、帳號與金鑰。`.gitignore` 已擋下大部分，commit 前仍請自己檢查。

## 授權

本專案使用 [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0），因此整個專案以 [AGPL-3.0](LICENSE) 授權。
