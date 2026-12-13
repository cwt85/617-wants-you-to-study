# 樹莓派端

把鏡頭畫面以 MJPEG 串流提供給伺服器。只使用 Python 標準函式庫與系統內建的 `rpicam-vid`，不安裝其他套件。

- 串流：`GET http://<pi>:<port>/stream.mjpg`
- 單張畫面：`GET http://<pi>:<port>/snapshot.jpg`
- 狀態：`GET http://<pi>:<port>/health`
- 解析度 1296x972，每秒 5 張（可用參數調整）
- 以 systemd 服務執行
- 有人連線才開鏡頭，沒有用戶端 10 秒後自動關閉，省下與門禁共用的 CPU 和記憶體

## 檔案

| 檔案 | 用途 |
|---|---|
| `stream.py` | 串流伺服器：啟動 `rpicam-vid --codec mjpeg -o -`，從 stdout 切出 JPEG，用 HTTP 提供 |
| `pi-camera-stream.service` | systemd 服務檔 |

## 先確認鏡頭

```bash
rpicam-vid --list-cameras     # 應該列出 ov5647
rpicam-still -o /tmp/test.jpg # 拍一張試試
```

出現 `No cameras available!`：

1. 關機後重新插緊 CSI 排線（Pi 3：金屬接點朝 HDMI 接頭、藍色面朝乙太網路孔）。
2. 仍然不行，在 `/boot/firmware/config.txt` 把 `camera_auto_detect=1` 改成 `camera_auto_detect=0`，並加上 `dtoverlay=ov5647`，重新開機。

## 手動執行

```bash
python3 stream.py --port 8081
# 其他參數：--width 1296 --height 972 --fps 5 --quality 80 --idle 10 --host 0.0.0.0
```

另一台電腦打開 `http://<pi>:8081/stream.mjpg` 就看得到畫面。

## 安裝成服務

```bash
sudo mkdir -p /opt/pi-camera-stream
sudo cp stream.py /opt/pi-camera-stream/
sudo cp pi-camera-stream.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pi-camera-stream
journalctl -u pi-camera-stream -f   # 看 log
```

服務檔限制了記憶體（150 MB）與 CPU，避免影響門禁。

## 伺服器端設定

在 `server/config.yaml`：

```yaml
source:
  type: mjpeg
  url: http://<pi>:8081/stream.mjpg
```

Pi 的實際 IP 只寫在 `config.yaml`（不進版控），不要寫進任何會 commit 的檔案。
