# Small CPU-only base: the baseline is scikit-learn, so no CUDA image is needed
FROM python:3.11-slim

# Print logs straight away and skip .pyc files inside the image
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies first so this layer is cached when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Project code
COPY . .

# Default run: train and score the baseline on synthetic sessions
CMD ["python", "main.py"]
