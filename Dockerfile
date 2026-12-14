# CS675 web app: results dashboard, upcoming earnings with beat probabilities, news.
# Build:  docker build -t cs675-web .
# Run:    docker run -p 8000:8000 -v cs675-state:/app/state cs675-web
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ROOT=/app \
    LISTENER_DB=/app/state/market_listener.db \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

# extra root certificates (antivirus or company proxy that inspects HTTPS): any
# certs/*.crt is trusted by pip and by the app; the folder may hold none
COPY certs/ /usr/local/share/ca-certificates/extra/
RUN update-ca-certificates

WORKDIR /app
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

# only what the app reads: result files, past earnings dates, the listener, the app
COPY results/ results/
COPY data/earnings_dates.parquet data/
COPY market_listener.py .
COPY webapp/ webapp/

# the listener database lives on a volume so it survives restarts
RUN useradd --create-home app && mkdir -p state && chown app state
USER app
VOLUME ["/app/state"]

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["sh", "-c", "uvicorn webapp.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
