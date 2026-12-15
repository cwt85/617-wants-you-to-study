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

## 啟動流程

### 0. 事前準備

| 需要 | 版本 | 用途 |
|---|---|---|
| Python | 3.11 | 伺服器端 |
| Node.js | 20 以上 | 編譯前端（只有第一次與前端有修改時需要） |
| Git | 任意 | 下載專案 |

第一次執行會下載模型權重，約 300 MB，請確認網路正常。

### 1. 安裝伺服器端（只需做一次）

Linux / macOS：

```bash
cd server
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows（PowerShell）：

```powershell
cd server
py -3.11 -m venv .venv          # Windows 沒有 python3.11 指令，改用 py 啟動器指定版本
.venv\Scripts\Activate.ps1      # Windows 的 venv 在 Scripts\，不是 bin/
pip install -r requirements.txt
```

- `py -3.11` 找不到版本：先到 [python.org](https://www.python.org/downloads/) 安裝 3.11；有裝 [uv](https://docs.astral.sh/uv/) 的話，也可以用 `uv venv --python 3.11 .venv` 取代第二行，uv 會自動下載 3.11。
- `Activate.ps1` 出現「已停用指令碼執行」：先執行一次 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。
- 啟用成功後，命令列開頭會出現 `(.venv)`。
- 在沒有桌面環境的 Linux 伺服器上，`import cv2` 出現 `libGL.so.1` 錯誤時，換成 headless 版：`pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless`。

### 2. 編譯前端（第一次，以及前端程式有修改時）

```bash
cd server/frontend
npm install
npm run build        # 輸出到 dist/，之後由 FastAPI 直接提供網頁，不用另外開前端伺服器
```

沒有編譯前端也能啟動，只是打開網頁會看到「前端尚未編譯」的提示。

### 3. 建立設定檔（只需做一次）

在 `server/` 底下建立 `config.yaml`。`config.example.yaml` 是預設值，`config.yaml` 只需要寫想改的部分，沒寫的會自動用預設值。最少要指定影像來源，三選一：

```yaml
# (a) 本機影片檔：開發與測試最方便
source:
  type: video
  path: data/videos/lab.mp4     # 相對路徑以 server/ 為基準，也可以寫絕對路徑

# (b) 本機 webcam
source:
  type: webcam
  device: 0

# (c) 樹莓派串流（Pi 端要先啟動，見第 6 步）
source:
  type: mjpeg
  url: http://<pi 的 IP>:8081/stream.mjpg
```

把 `.env.example` 複製成 `.env`，至少填入網頁登入密碼（沒有設定的話伺服器不會啟動）：

```text
WEB_PASSWORD=<登入密碼>
```

要用多模態模型、Telegram 或門禁時，再在 `.env` 填入對應的金鑰，並在 `config.yaml` 打開對應的 `enabled`：

```yaml
vlm:
  enabled: true
  base_url: http://<模型主機>/v1
  model: <模型名稱>
alerts:
  telegram:
    enabled: true
```

注意：網頁設定頁存檔時會把完整設定寫回 `config.yaml`，原本的註解會消失。

### 4. 啟動

```bash
cd server
source .venv/bin/activate       # Windows：.venv\Scripts\Activate.ps1
python -m api
```

看到下面這行就是啟動成功：

```text
INFO:     Uvicorn running on http://127.0.0.1:8080 (Press CTRL+C to quit)
```

接著用瀏覽器打開 <http://127.0.0.1:8080>，輸入 `WEB_PASSWORD` 登入：

- **即時畫面**：幾秒後會出現標註好的畫面（人的框、`#編號`、行為與秒數）。右側「系統狀態」顯示「分析中」與每秒張數。
- **事件紀錄**：行為超過門檻後會出現在這裡，附截圖。
- **設定**：調門檻、畫入口區、換影像來源，存檔後立即生效。

第一次啟動會先下載模型（`yolo26n-pose.pt`、`yolo26n.pt`、`yoloe-26s-seg.pt`，以及 YOLOE 用的文字編碼器 `mobileclip2_b.ts` 約 240 MB），畫面要等下載完才會出現。這些檔案存在 `server/` 底下，已被 `.gitignore` 擋掉，之後啟動就不用再下載。

停止：在終端機按 `Ctrl+C`。

想讓 Tailscale 上的其他電腦連進來，在 `config.yaml` 把 `web.host` 設成這台的 Tailscale IP。

### 5. 之後每次啟動

第 1～3 步都不用重做，只要：

```bash
cd server
source .venv/bin/activate       # Windows：.venv\Scripts\Activate.ps1
python -m api
```

每開一個新的終端機視窗都要重新執行啟用 venv 那一行。

### 6. 接上樹莓派鏡頭

1. 在 Pi 上啟動串流（安裝成服務的方式見 [pi/README.md](pi/README.md)）：

   ```bash
   python3 stream.py --port 8081
   ```

2. 先在瀏覽器打開 `http://<pi 的 IP>:8081/snapshot.jpg`，確認看得到畫面。
3. 把 `config.yaml` 的 `source` 改成 `type: mjpeg`（見第 3 步的 (c)），或直接在網頁設定頁切換，存檔後會自動重新連線。串流斷線時，伺服器每 5 秒會自動重連。

Pi 的 IP 只寫在 `config.yaml`，不要寫進任何會 commit 的檔案。

### 7. 設定 Telegram 警報

1. **建立 bot**：在 Telegram 搜尋 `@BotFather` → 傳 `/newbot` → 依指示取顯示名稱與帳號（帳號必須以 `bot` 結尾）。完成後會拿到一串 token，長得像 `1234567890:AAH...`。
2. **填入 token**：把 `server/.env.example` 複製成 `server/.env`，填入：

   ```text
   TELEGRAM_BOT_TOKEN=1234567890:AAH...
   ```

3. **讓 bot 能傳訊息給你**：bot 不能主動找人，要先有人跟它說話。
   - 只有自己收：搜尋剛建立的 bot → 按「開始」（或傳 `/start`）。
   - 整組一起收：建一個群組 → 把 bot 加進群組 → 在群組裡隨便傳一句話。
4. **查 chat ID**：

   ```bash
   cd server
   python -m vision.alerts chats
   ```

   會列出聊天室與 ID（群組的 ID 是負數，例如 `-1001234567890`，負號也要複製），填進 `.env`：

   ```text
   TELEGRAM_CHAT_ID=-1001234567890
   ```

5. **送測試訊息**：

   ```bash
   python -m vision.alerts test
   ```

   Telegram 收到一張測試圖就代表設定成功。
6. **打開警報**：在網頁設定頁勾選「啟用 Telegram 通知」後存檔（立即生效）；或在 `config.yaml` 加上下面這段再重新啟動。打開後「即時畫面」右側的 Telegram 標籤會變綠色。

   ```yaml
   alerts:
     telegram:
       enabled: true
   ```

注意：
- token 等同 bot 的密碼，只能放在 `.env`（已被 `.gitignore` 擋掉），不要貼到群組、程式碼或截圖裡。外洩的話到 BotFather 用 `/revoke` 換一組新的。
- `.env` 只在伺服器啟動時讀取一次，改了 token 或 chat ID 要重新啟動伺服器（`Ctrl+C` 後再 `python -m api`）。
- 沒有打開 `enabled` 時，警報內容只會印在終端機上，方便開發時確認。
- 警報規則：行為超過門檻送一則（附截圖），沒停的話每 5 分鐘（`alerts.repeat_minutes`）再提醒一次，行為結束不另外通知。

| 測試時的錯誤訊息 | 處理 |
|---|---|
| `token 錯誤（401）` | token 沒複製完整，或已被 `/revoke` |
| `找不到任何聊天室` | 還沒對 bot 傳過訊息；群組的話，在群組裡傳一句話再試 |
| `chat not found` | chat ID 填錯（群組 ID 少了負號），或 bot 已被移出群組 |
| `bot was blocked by the user` | 你封鎖了 bot，到對話裡解除封鎖 |

### 常見問題

| 狀況 | 原因與處理 |
|---|---|
| 即時畫面一直黑的，系統狀態顯示「影像來源啟動失敗：找不到影片檔」 | `source.path` 寫錯，或檔案不存在 |
| 系統狀態顯示「已停止」 | 影片播完且 `source.loop: false`；或來源出錯，看終端機的錯誤訊息 |
| `error while attempting to bind on address` | 8080 埠被佔用，在 `config.yaml` 改 `web: {port: 8090}` |
| 第一次啟動很久都沒畫面 | 正在下載模型，看終端機的下載進度 |
| 每秒張數遠低於 5 | CPU 不夠快，可把 `models.object_every_n` 調大，或把 `analysis.fps` 調低；計時一律照實際時間算，不會少算 |
| Pi 串流連不上 | 確認 Pi 上 `rpicam-vid --list-cameras` 看得到鏡頭、`stream.py` 有在跑，且兩台在同一個內網或 Tailscale |

## 開發

### 前端開發模式

```bash
cd server/frontend
npm run dev          # http://localhost:5173，改程式碼會即時更新；/api 自動轉給 127.0.0.1:8080
```

後端（`python -m api`）要同時開著。

### 測試

```bash
cd server
pip install -r requirements-dev.txt
pytest               # 行為規則用合成骨架測，不需要影片或模型
```

### 正式部署（Docker）

```bash
cd server
mkdir config && cp config.example.yaml config/config.yaml   # 修改 source 等設定
cp .env.example .env                                         # 填入金鑰（不用的可以留空）
docker compose up -d --build
docker compose logs -f                                       # 看 log
```

映像建置時就把模型下載好了，容器啟動後不需要連外。資料（SQLite、截圖）存在 `server/data/`，設定在 `server/config/config.yaml`，網頁一樣是 `http://<伺服器>:8080`。

## 不要 commit 的東西

測試影片、實驗室畫面與截圖、人臉資料、資料庫、模型權重、`config.yaml`、`.env`、任何 IP 位址、帳號與金鑰。`.gitignore` 已擋下大部分，commit 前仍請自己檢查。

## 授權

本專案使用 [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0），因此整個專案以 [AGPL-3.0](LICENSE) 授權。
