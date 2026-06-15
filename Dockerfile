
# Use a slim Python footprint for clean image compilation layers
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies needed for compiler compilation paths
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the application source matrices to the working directory
COPY source/ ./source/
COPY config.yaml .

# Expose FastAPI network port
EXPOSE 8000

CMD ["uvicorn", "source.app:app", "--host", "0.0.0.0", "--port", "8000"]