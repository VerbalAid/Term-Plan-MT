# MedDRA lookup webapp — Render Docker runtime.
FROM python:3.12-slim-bookworm

WORKDIR /app
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
# PORT is set by Render. Do not bake a default here.

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash \
    && rm -rf /var/lib/apt/lists/*

COPY webapp/requirements.txt webapp/requirements-render.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-render.txt

COPY webapp ./webapp
COPY webapp/start.sh ./start.sh
RUN chmod +x start.sh

EXPOSE 8080
CMD ["bash", "start.sh"]
