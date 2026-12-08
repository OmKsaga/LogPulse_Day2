FROM node:22-bookworm-slim AS web-build
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LOGPULSE_LLM_MODE=off
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY logpulse/ ./logpulse/
COPY --from=web-build /app/web/dist ./web/dist
RUN python -m pip install --no-cache-dir --no-deps -e .

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "logpulse.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
