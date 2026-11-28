# AI/ML Frontier Portfolio (Modules 10–24)

An end-to-end portfolio spanning **Data Analytics & SQL Warehousing**, **Automated ETL & Anomaly Detection**, **Multi-Agent Executive Strategy**, **Deep Reinforcement Learning**, **LLM Inference Optimization**, **Computer-Use Visual Grounding**, **Model Context Protocol (MCP)**, and **Production MLOps**.

## System Architecture

```mermaid
flowchart LR
    A["Raw Feeds (JSON / CSV / SQLite)"] --> B["boss_level_etl_pipeline (:8508)"]
    B --> C["retail_warehouse.db (Star Schema)"]
    C --> D["ai_executive_boardroom (:8509)"]
    E["NSE Market Data (yfinance)"] --> F["rl_trading_gym (:8516)"]
    G["HuggingFace Models (distilgpt2)"] --> H["inference_opt_lab (:8526)"]
    I["UI Screenshots / OpenCV SoM"] --> J["computer_use_som_lab (:8527)"]
    K["ops_telemetry.db (MCP stdio)"] --> L["mcp_background_agent (:8528)"]
    M["Ollama Local + Gemini Cloud"] --> N["mlops_production_hub (:8529 / FastAPI :8000)"]
```

## Service & Port Index

| Port | Project Folder | Description | Core Stack |
| :--- | :--- | :--- | :--- |
| `8501` | `biz_sql_analytics_studio` | SQL Workbench, KPI Dashboard, A/B Test & Churn Lab | `sqlite3`, `pandas`, `scipy`, `scikit-learn`, `openpyxl` |
| `8508` | `boss_level_etl_pipeline` | Idempotent ETL, `ROW_NUMBER()` Dedup, Waterfall & `dbt`-style DQ Tests | `sqlite3`, `pandas`, `plotly`, `openpyxl` |
| `8509` | `ai_executive_boardroom` | 4-Role C-Suite Debate + CEO 30-60-90 Day Roadmap | `google-genai`, `pydantic`, `plotly`, `streamlit` |
| `8516` | `rl_trading_gym` | Custom Gymnasium `TradingEnv` + PyTorch Actor-Critic (NSE) | `gymnasium`, `torch`, `yfinance`, `plotly` |
| `8526` | `inference_opt_lab` | Dynamic INT8 Quantization, Speculative Decoding & KV-Cache Calculator | `torch`, `transformers`, `plotly`, `streamlit` |
| `8527` | `computer_use_som_lab` | OpenCV Set-of-Mark (SoM) Grounding + Multimodal Action Planner | `opencv-python-headless`, `google-genai`, `pydantic` |
| `8528` | `mcp_background_agent` | Official `mcp` SDK (`MCPServer` stdio) + 24/7 Trigger Daemon & Approval Gate | `mcp`, `google-genai`, `sqlite3`, `pydantic` |
| `8529` / `8000` | `mlops_production_hub` | Hybrid Ollama + Gemini Router, P50/P95 Telemetry, FastAPI & Docker | `fastapi`, `uvicorn`, `sqlite3`, `docker`, `plotly` |

## Quickstart

```bash
cd mlops_production_hub
pip install -r requirements.txt
uvicorn api_server:app --port 8000
streamlit run app.py --server.port 8529
```
