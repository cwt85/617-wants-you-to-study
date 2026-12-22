# 正式環境映像（linux/amd64，無 GPU）。在 server/ 目錄建置：
#   docker compose build
# 第一階段：編譯前端
FROM node:24-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 第二階段：Python 執行環境
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# git 給 CLIP 套件安裝用
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# 先裝 CPU 版 torch，避免 pip 抓到好幾 GB 的 CUDA 版
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install -r requirements.txt
# ultralytics 會帶入需要 libGL 的 opencv-python，換成不需要圖形函式庫的 headless 版
RUN pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless
# 建置時就把模型權重下載好（含 YOLOE 的文字編碼器），容器啟動不必連外
RUN python -c "from ultralytics import YOLO, YOLOE; YOLO('yolo26n-pose.pt'); YOLO('yolo26n.pt'); m = YOLOE('yoloe-26s-seg.pt'); m.set_classes(['game controller'])"
COPY . .
# 人臉模型（YuNet、ArcFace）與手部骨架模型（Palm、HandPose）也在建置時下載
RUN python -c "from pathlib import Path; from vision.faces import FaceModels; from vision.gesture import HandModels; FaceModels(Path('models')); HandModels(Path('models'))"
COPY --from=frontend /frontend/dist ./frontend/dist
EXPOSE 8080
# 容器內要綁 0.0.0.0，對外只開在內網由 compose 的 ports 控制
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
