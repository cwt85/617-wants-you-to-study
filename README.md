# 617-wants-you-to-study

LSA 期末專案：MOLi 實驗室攝影機行為偵測系統。

鏡頭從門口高處往下拍實驗室，系統即時追蹤畫面中的每個人，由多模態模型判斷每個人是不是在讀書、用電腦或走動，其餘行為（滑手機、睡覺、聊天、打遊戲等）持續超過門檻就發 Telegram 警報並附截圖。另外提供人臉自動歸人、入口區進出計數與場域人數、闖空門偵測，以及看即時畫面、事件紀錄、人員與設定的網頁。

完整規格見 [docs/spec-v2.md](docs/spec-v2.md)。

## 系統架構

![部署架構圖：瀏覽器與外部服務、伺服器虛擬機上的即時分析、樹莓派上的鏡頭與門禁](docs/architecture-deploy.svg)

- **樹莓派端**只負責輸出鏡頭串流（無人觀看時自動閒置），不做任何分析，也不改動現場門禁主機。
- **伺服器端**做所有分析，每秒約 5 張（畫面沒人也沒動靜時自動降到約 1 張，一有動靜立刻恢復）：
  1. YOLO26-pose 偵測人與骨架，ByteTrack 追蹤，給每人當日流水號（`#1`、`#2`…）。
  2. YuNet + ArcFace 收集清晰正面臉，自動歸成跨日的人員代號（`P001`…），可在網頁取名、合併。
  3. 畫面有人時，背景把標註編號的畫面送給多模態模型，判斷每人屬於白名單（讀書／用電腦、走動、看不清楚）或其他行為；其他行為累計到 `B0`，姿勢大幅改變時立刻停止計時並重新確認。
  4. 累計超過門檻送第一階段警報，同一人在冷卻時間內再犯會接續累計（只算真正在摸魚的秒數），滿第二階段門檻再升級提醒。
  5. 入口區多邊形統計進場、離場與場域人數；進場時間窗內沒有刷卡紀錄，就挑 2 張最清晰的截圖發闖空門警報，未刷卡離場則列入開門紀錄待確認；門禁查詢失敗時會暫緩判定，避免誤報。
  6. 背景定期自檢影像來源、分析迴圈、多模態模型、門禁、磁碟與 Telegram，異常時顯示在網頁並通知管理者。
- **網頁**由 FastAPI 直接提供編譯好的前端，除了登入相關與健康檢查 `/api/health`，其他 API 都要登入；服務只綁在 Tailscale IP 上。

### 目錄結構

```text
docs/            規格文件
pi/              樹莓派端：輸出鏡頭的 MJPEG 串流與 systemd 服務檔
server/          伺服器端
  vision/
    sources/     影像來源：影片檔、webcam、Pi 串流
    detect/      姿態估計與追蹤（物件、搖桿模型為選配）
    track/       每日流水號與跟丟容忍
    vlm/         多模態白名單判斷與證據畫面保存
    behaviors/   B0 白名單規則、B1～B6 選配規則、分階段與冷卻計時
    zones/       入口區、進出計數、刷卡來源、闖空門截圖挑選
    faces/       人臉自動歸人與樣本存放
    events/      SQLite 事件紀錄與截圖
    alerts/      Telegram 單圖與相簿通知
    door.py      門禁 API 用戶端（唯讀查詢刷卡紀錄）
    health.py    系統自檢與異常／恢復通知
    schedule.py  警報排程與休息時段
    pipeline.py  主分析迴圈
  api/           FastAPI 後端與登入驗證
  frontend/      網頁前端（MOLi monitor）
  tests/         自動化測試
```

## 技術棧

| 部分 | 技術 |
|---|---|
| 樹莓派端 | Raspberry Pi 3B + ov5647 鏡頭、`rpicam-vid`、Python 標準庫 HTTP 伺服器、systemd |
| 偵測與追蹤 | Ultralytics YOLO26-pose（`yolo26n-pose.pt`）、ByteTrack；選配 YOLO26 物件偵測與 YOLOE 搖桿偵測 |
| 人臉 | OpenCV YuNet（偵測）、ArcFace（特徵比對） |
| 行為判斷 | 實驗室自架多模態模型（OpenAI 相容 `/v1/chat/completions`）＋本地骨架與姿勢變化規則 |
| 後端 | Python 3.11、FastAPI、Uvicorn、SQLAlchemy + SQLite、PyYAML |
| 前端 | React 19、TypeScript、Vite、Tailwind CSS v4 |
| 通知 | Telegram Bot API（`sendPhoto`、`sendMediaGroup`） |
| 部署 | Docker Compose（linux/amd64、CPU）、Tailscale |
| 測試 | pytest、httpx |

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

- **即時畫面**：幾秒後會出現標註好的畫面（人的框、`#編號`、行為與秒數）。旁邊有系統狀態、場域人數與進出統計，以及畫面中每個人的動作與累計進度條。
- **事件紀錄**：行為事件、進出紀錄與開門紀錄三個分頁，點截圖可全螢幕檢視；判斷錯誤的行為事件與無刷卡紀錄可以標記誤報，開門紀錄可以確認或改正進出人數。
- **人員**：自動歸人的結果，可以取名、刪除單張樣本、合併被拆成兩人的同一人。
- **設定**：調門檻、冷卻與提醒間隔、畫入口區、換影像來源、設定警報排程與資料保留天數，存檔後立即生效。

第一次啟動會先下載模型：姿態模型 `yolo26n-pose.pt`，以及人臉用的 YuNet、ArcFace（存在 `server/models/`），畫面要等下載完才會出現。在設定裡打開 `models.objects` 或 `models.gamepad` 時，才會另外下載 `yolo26n.pt`、`yoloe-26s-seg.pt` 與 YOLOE 的文字編碼器（約 240 MB）。這些檔案都已被 `.gitignore` 擋掉，之後啟動就不用再下載。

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

7. **配對人員**：在群組輸入 `/bind`，點自己的名字，之後警報會直接 tag 本人；`/unbind` 解除。也可以在網頁「人員」頁填 `@帳號`。
8. **加入其他群組**：把 bot 加進群組，到網頁設定頁啟用；新群組預設只收文字，可另外打開「附照片」。

注意：
- token 等同 bot 的密碼，只能放在 `.env`（已被 `.gitignore` 擋掉），不要貼到群組、程式碼或截圖裡。外洩的話到 BotFather 用 `/revoke` 換一組新的。
- `.env` 只在伺服器啟動時讀取一次，改了 token 或 chat ID 要重新啟動伺服器（`Ctrl+C` 後再 `python -m api`）。
- 沒有打開 `enabled` 時，警報內容只會印在終端機上，方便開發時確認。
- 警報規則：
  1. 行為累計超過門檻送第一則（附送去多模態判斷當下的畫面）。
  2. 同一個人（認得臉就依人臉，否則依當日編號）在 `alerts.cooldown_seconds`（預設 60 秒）內短暫停下又再犯，會接續先前的累計，不重發第一則；中間安分的時間不計入。
  3. 累計滿 `alerts.stage2_seconds`（預設 60 秒，設 0 停用）送第二階段提醒。
  4. 之後仍沒停，每 `alerts.repeat_minutes`（預設 5 分鐘）再提醒一次。行為結束不另外通知。
  5. 闖空門警報一次送 2 張時間錯開、最清晰的進場截圖。

| 測試時的錯誤訊息 | 處理 |
|---|---|
| `token 錯誤（401）` | token 沒複製完整，或已被 `/revoke` |
| `找不到任何聊天室` | 還沒對 bot 傳過訊息；群組的話，在群組裡傳一句話再試 |
| `chat not found` | chat ID 填錯（群組 ID 少了負號），或 bot 已被移出群組 |
| `bot was blocked by the user` | 你封鎖了 bot，到對話裡解除封鎖 |

### 8. 其他選用功能

以下都寫在 `config.yaml`，沒寫就用預設值；警報排程與資料保留也可以直接在網頁設定頁調整。

**警報排程**：預設 24 小時都會偵測摸魚。打開後只在指定時段偵測，其餘時間與休息時段會暫停摸魚計時和多模態判斷，但進出計數、闖空門偵測與人臉歸人照常運作。

```yaml
schedule:
  enabled: true
  days: [1, 2, 3, 4, 5]    # 1 = 週一 ... 7 = 週日
  start: "09:00"
  end: "22:00"             # 必須晚於 start，不支援跨日
  breaks:                  # 休息時段，可以設多段
    - start: "12:00"
      end: "13:30"
```

**資料保留天數**：預設永久保留，開門紀錄的截圖例外，保留 7 天（`zones.passage_photo_days`）。設定後，啟動時與之後每天會自動清理一次。刪掉的資料無法復原，人臉樣本不受影響。

```yaml
retention:
  snapshot_days: 30        # 只刪過期截圖，事件紀錄仍保留
  event_days: 90           # 刪過期的行為事件與進出紀錄，連同截圖
```

**系統自檢通知**：自檢預設開啟，異常會顯示在「即時畫面」的系統狀態。想同時收到 Telegram 通知，要先完成第 7 步，再讓管理者對 bot 傳一句話、用 `python -m vision.alerts chats` 查出 ID，填進 `.env` 後重新啟動：

```text
TELEGRAM_ADMIN_CHAT_ID=<管理者的 chat ID>
```

沒填的話，系統異常只會寫進 log，不會送到一般警報群組。異常持續時每 60 分鐘提醒一次，恢復後再通知一次；間隔與各項門檻在 `health` 區段調整。Telegram 本身故障時無法用 Telegram 通知，只會顯示在網頁上。

外部監控工具可以查詢 `/api/health`（不用登入）：`pipeline_running` 是分析是否在跑，`degraded` 為 `true` 代表有元件異常。

### 常見問題

| 狀況 | 原因與處理 |
|---|---|
| 即時畫面一直黑的，系統狀態顯示「影像來源啟動失敗：找不到影片檔」 | `source.path` 寫錯，或檔案不存在 |
| 系統狀態顯示「已停止」 | 影片播完且 `source.loop: false`；或來源出錯，看終端機的錯誤訊息 |
| `error while attempting to bind on address` | 8080 埠被佔用，在 `config.yaml` 改 `web: {port: 8090}` |
| 第一次啟動很久都沒畫面 | 正在下載模型，看終端機的下載進度 |
| 每秒張數遠低於 5 | CPU 不夠快，確認 `models.objects`、`models.gamepad` 是 `null`，或把 `analysis.fps` 調低；計時一律照實際時間算，不會少算 |
| 畫面顯示 `[DARK PAUSED]` | 畫面幾乎全黑，暫停偵測；開燈後自動恢復 |
| 畫面顯示 `[DARK]` | 關燈後仍看得見（低於 `analysis.min_brightness`），只計算進出，不判斷摸魚與人臉 |
| 畫面顯示 `[IDLE]`，每秒張數變低 | 畫面沒人也沒動靜，自動降頻省 CPU，屬於正常現象；不想要就把 `analysis.idle_fps` 設為 0 |
| 畫面顯示 `[OFF-HOURS]` 或 `[BREAK]`，沒有摸魚警報 | 目前是非監控時段或休息時段，到設定頁調整排程 |
| 即時畫面出現「系統警示」 | 括號內是異常的元件：`source` 影像來源、`pipeline` 分析迴圈、`vlm` 多模態模型、`door_api` 門禁、`disk` 磁碟空間、`telegram` 通知 |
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

## 更新紀錄

### 第二版後續更新（2026-12-17）

- 系統自檢：定期檢查影像來源、分析迴圈、多模態模型、門禁、磁碟與 Telegram，異常顯示在網頁，並可另外通知管理者。
- 警報排程與休息時段：非監控時段暫停摸魚偵測，進出計數與闖空門偵測維持 24 小時。
- 誤報回報：行為事件可以標記誤報、填實際行為與備註，並依誤報篩選；無刷卡的進場紀錄也能標記誤報。
- 資料保留天數：可設定自動清理過期截圖與事件，預設仍永久保留。
- 省 CPU：沒人也沒動靜時自動降頻，Pi 串流只解碼實際用到的畫面。
- 多人追蹤與人臉歸人改為一對一配對，減少多人交錯時編號或身分互換。
- 多模態：平時改為每 12 秒送一次，新進來的人、姿勢改變或疑似摸魚時提早確認；送出的圖片先縮小；發呆放空改為計入 `B0`。
- 冷卻期間只累計真正在摸魚的秒數，延續的警報文案改為「累計已…」。
- 闖空門：支援多人同秒刷卡；門禁查詢失敗時暫緩判定並重試，無法確認的進場不發警報。

### 第二版

- 行為判斷改為多模態白名單排除法：讀書／用電腦、走動以外的行為都累計到 `B0`（沒在讀書），預設門檻 12 秒；B1～B6 改為選配，預設停用。
- 加入本地姿勢變化保護：位置或框高度大幅改變時立刻停止計時並提早重新確認。
- 物件與搖桿模型預設不載入，省下 CPU。
- 人臉自動歸人（YuNet + SFace），網頁新增人員頁：取名、刪除樣本、合併同一人。
- 警報加入同人冷卻、第二階段升級與較短的文案；證據圖改用送去多模態判斷當下的畫面。
- 闖空門警報改送 2 張時間錯開、最清晰的進場截圖。
- 依進出計數顯示場域人數；畫面太暗時暫停偵測。
- 網頁加入單一密碼登入（連續失敗 10 次鎖定）與手機版版面；事件紀錄分行為與進出兩個分頁，並支援全螢幕燈箱。
- 追蹤跟丟容忍與行為中斷容忍調整為 10 秒與 5 秒。

### 第一版

- 伺服器分析流程：影像來源（影片檔、webcam、Pi 串流）、YOLO26-pose 偵測與追蹤、B1～B6 骨架與物件規則、入口區進出計數與闖空門偵測、SQLite 事件紀錄、Telegram 警報。
- React 網頁：即時畫面、事件紀錄、設定頁。
- 樹莓派 MJPEG 串流程式與 systemd 服務檔。
- Docker 映像與 compose 部署，服務只綁在 Tailscale IP；移除手動開門端點。
- 行為規則、計時、追蹤、入口區與 API 的自動化測試。

## 不要 commit 的東西

測試影片、實驗室畫面與截圖、人臉資料、資料庫、模型權重、`config.yaml`、`.env`、任何 IP 位址、帳號與金鑰。`.gitignore` 已擋下大部分，commit 前仍請自己檢查。

## 授權

本專案使用 [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0），因此整個專案以 [AGPL-3.0](LICENSE) 授權。
