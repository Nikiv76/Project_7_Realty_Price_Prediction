FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Ставим лёгкие библиотеки и CPU-версию xgboost без тяжелых пакетов nvidia-nccl
RUN pip install --no-cache-dir streamlit numpy pandas scikit-learn==1.5.2 joblib && \
    pip install --no-cache-dir xgboost --extra-index-url https://pytorch.org

COPY app.py .
COPY data/realty_price_pipeline.joblib ./data/realty_price_pipeline.joblib

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]