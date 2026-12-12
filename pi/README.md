# 樹莓派端

把鏡頭畫面以 MJPEG 串流提供給伺服器。只使用 Python 標準函式庫與系統內建的 `rpicam-vid`，不安裝其他套件。

- 串流網址：`http://<pi>:<port>/stream.mjpg`
- 解析度 1296x972，每秒 5 張
- 以 systemd 服務執行
