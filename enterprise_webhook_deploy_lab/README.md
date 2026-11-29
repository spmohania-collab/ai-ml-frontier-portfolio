# Enterprise Webhook Automation & Cloud VPS Deployment Studio

Self-contained n8n-style event-driven DAG engine (`FastAPI` + `SQLite` + `Plotly` + `Streamlit`) paired with a production Cloud VPS deployment generator (`Nginx` SSL/rate-limiting, `Dockerfile`, `docker-compose.yml`, `systemd`) and master portfolio sync.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py --server.port 8537 --server.headless true
```
