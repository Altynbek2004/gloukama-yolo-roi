FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source and web application
COPY config.py .
COPY src/ ./src/
COPY webapp/ ./webapp/
COPY outputs/runs/ ./outputs/runs/
COPY outputs/splits.csv ./outputs/splits.csv
COPY outputs/shap_background_12.npy ./outputs/shap_background_12.npy
COPY ["Computer Vision/runs/detect/yolov8s_640_pretrained/weights/best.pt", "./Computer Vision/runs/detect/yolov8s_640_pretrained/weights/best.pt"]

EXPOSE 8000

CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "8000"]

