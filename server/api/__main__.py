"""python -m api：用 config.yaml 的 web.host / web.port 啟動伺服器。"""

import logging
import os

import uvicorn

from config import SERVER_DIR, Config

from .main import create_app


def main() -> None:
    # 固定在 server/ 執行：模型權重下載、相對路徑都以這裡為基準，不會散落到其他目錄
    os.chdir(SERVER_DIR)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.get("web.host", "127.0.0.1"), port=int(cfg.get("web.port", 8080)))


if __name__ == "__main__":
    main()
