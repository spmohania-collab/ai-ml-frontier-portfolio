# AI/ML Frontier Portfolio — Complete Production Index (Ports 8501–8537)

An end-to-end engineering portfolio spanning **Data Analytics & BI**, **Automated ETL & Governance**, **Multi-Agent Orchestration**, **Reinforcement Learning & World Models**, **VLA Robotics**, **Recursive Self-Improvement**, **High-Throughput LLM Serving**, and **Enterprise Webhook Automation & VPS Deployment**.

## System Architecture

```mermaid
flowchart LR
    A["Raw Feeds & Webhooks"] --> B["boss_level_etl_pipeline (:8508)"]
    A --> W["enterprise_webhook_deploy_lab (:8537 / :8538)"]
    W --> N["Nginx SSL + Docker + Systemd"]
    C["LangGraph + Qdrant"] --> D["enterprise_agent_ops (:8531)"]
    E["CartPole Dynamics"] --> F["world_model_lab (:8532)"]
    G["2-Link Pick & Place"] --> H["vla_robotics_lab (:8533)"]
    I["AST Benchmark Harness"] --> J["recursive_self_improve_lab (:8534)"]
    K["Mock vLLM Continuous Batching"] --> L["high_throughput_serving_lab (:8535 / :8536)"]
```

## Complete Project & Port Index (Ports 8501–8537)

| Port | Project Folder | Pillar / Domain | Description | Core Stack |
| :--- | :--- | :--- | :--- | :--- |
| `8501` | `biz_sql_analytics_studio` | Analytics & BI | SQL Workbench, KPI Dashboard, A/B Test & Churn Lab | `sqlite3`, `pandas`, `scipy`, `scikit-learn` |
| `8502` | `ab_testing_studio` | Analytics & BI | Frequentist/Bayesian A/B Testing, Power & Simpson's Paradox | `scipy.stats`, `pandas`, `plotly`, `streamlit` |
| `8503` | `product_funnel_rfm_studio` | Analytics & BI | 5-Stage Product Funnel Drop-off & RFM Segmentation | `sqlite3`, `pandas`, `plotly`, `streamlit` |
| `8504` | `enterprise_analytics_capstone` | Analytics & BI | Star Schema Warehouse, Churn ROC-AUC & Holt-Winters Forecast | `sqlite3`, `scikit-learn`, `statsmodels` |
| `8505` | `ai_lead_extractor` | Applied AI | Structured Lead Extraction & CRM Enrichment Pipeline | `google-genai`, `pydantic`, `streamlit` |
| `8506` | `documind_rag_sprint` | Applied AI | Document Chunking, Vector Retrieval & Grounded Q&A | `google-genai`, `numpy`, `streamlit` |
| `8507` | `ai_agent_sprint` | Applied AI | Tool-Calling Autonomous Agent Loop & Memory | `google-genai`, `pydantic`, `streamlit` |
| `8508` | `boss_level_etl_pipeline` | Data Engineering | Idempotent ETL, ROW_NUMBER() Dedup & dbt-style DQ Tests | `sqlite3`, `pandas`, `plotly`, `openpyxl` |
| `8509` | `ai_executive_boardroom` | Multi-Agent | 4-Role C-Suite Debate + CEO 30-60-90 Day Roadmap | `google-genai`, `pydantic`, `plotly` |
| `8510` | `ai_ops_command_center` | Enterprise Ops | AIOps Incident Triage, SLA Monitor & Runbook Automation | `sqlite3`, `pandas`, `plotly`, `streamlit` |
| `8511` | `async_semantic_cache_lab` | LLM Systems | Async Semantic Embedding Cache & Hit-Rate Telemetry | `asyncio`, `numpy`, `plotly`, `streamlit` |
| `8512` | `evaluated_rag_lab` | LLM Systems | RAG Faithfulness, Context Recall & Citation Evaluator | `google-genai`, `pandas`, `plotly` |
| `8513` | `master_ai_router` | LLM Systems | Cost/Latency-Aware Multi-Model Prompt Router | `google-genai`, `pydantic`, `plotly` |
| `8514` | `mlops_cicd_lab` | MLOps | Model Registry, Drift Gate & CI/CD Promotion Pipeline | `scikit-learn`, `sqlite3`, `plotly` |
| `8515` | `pytorch_neural_lab` | Deep Learning | PyTorch Autograd, MLP/CNN Training & Loss Landscape | `torch`, `numpy`, `plotly`, `streamlit` |
| `8516` | `rl_trading_gym` | Reinforcement Learning | Custom Gymnasium TradingEnv + PyTorch Actor-Critic (NSE) | `gymnasium`, `torch`, `yfinance`, `plotly` |
| `8517` | `lora_finetune_lab` | Post-Training | LoRA Low-Rank Adapter Fine-Tuning & Memory Profiler | `torch`, `transformers`, `peft`, `plotly` |
| `8518` | `mini_gpt_lab` | Deep Learning | Decoder-Only Transformer from Scratch (Attention & BPE) | `torch`, `numpy`, `plotly`, `streamlit` |
| `8519` | `vision_ai_lab` | Computer Vision | CNN Feature Maps, Grad-CAM & Image Classification | `torch`, `torchvision`, `pillow`, `plotly` |
| `8520` | `enterprise_fpa_governance_studio` | Enterprise BI | PVM Variance Bridge, RLS Governance & Text-to-SQL | `sqlite3`, `pandas`, `plotly`, `streamlit` |
| `8521` | `freelance_client_audit_studio` | Consulting BI | Automated Data Health Audit, Outlier & Pareto Analyzer | `sqlite3`, `pandas`, `plotly`, `streamlit` |
| `8522` | `multimodal_vlm_lab` | Multimodal AI | Vision-Language Document & Chart Understanding | `google-genai`, `pillow`, `pydantic` |
| `8523` | `ai_eval_guardrails` | Alignment & Safety | PII Redaction, Prompt-Injection Guardrails & Eval Suite | `pydantic`, `regex`, `plotly`, `streamlit` |
| `8524` | `dpo_alignment_lab` | Post-Training | Direct Preference Optimization (DPO) Loss & Reward Margin | `torch`, `transformers`, `plotly` |
| `8525` | `frontier_ai_capstone` | Capstone | Autonomous Multi-Engine Research Swarm + Hybrid/Graph RAG | `google-genai`, `networkx`, `sqlite3`, `plotly` |
| `8526` | `inference_opt_lab` | LLM Systems | Dynamic INT8 Quantization, Speculative Decoding & KV-Cache | `torch`, `transformers`, `plotly` |
| `8527` | `computer_use_som_lab` | Agents | OpenCV Set-of-Mark (SoM) Visual Grounding & Action Planner | `opencv-python-headless`, `google-genai`, `pydantic` |
| `8528` | `mcp_background_agent` | Agents & MCP | Official MCP SDK (stdio) + 24/7 Trigger Daemon & Gate | `mcp`, `google-genai`, `sqlite3`, `pydantic` |
| `8529` | `mlops_production_hub` | MLOps | Hybrid Ollama + Gemini Router, P50/P95 Telemetry & FastAPI | `fastapi`, `uvicorn`, `sqlite3`, `docker` |
| `8530` | `supply_chain_inventory_studio` | Operations BI | ABC-XYZ Inventory, Safety Stock & Stockout Optimization | `sqlite3`, `scipy`, `plotly`, `streamlit` |
| `8531` | `enterprise_agent_ops` | Frontier Macro-Pillar | LangGraph Checkpoint Orchestrator, Vector DB & Span Gantt | `langgraph`, `qdrant-client`, `sqlite3`, `plotly` |
| `8532` | `world_model_lab` | Frontier Macro-Pillar | Learned Neural Dynamics Model + MPC Trajectory Rollouts | `torch`, `gymnasium`, `plotly`, `streamlit` |
| `8533` | `vla_robotics_lab` | Frontier Macro-Pillar | 2-Link Pick-and-Place Vision-Language-Action Policy (DAgger) | `torch`, `pillow`, `plotly`, `streamlit` |
| `8534` | `recursive_self_improve_lab` | Frontier Macro-Pillar | Autonomous Code-Patching Benchmark & Self-Improvement Loop | `ast`, `concurrent.futures`, `plotly` |
| `8535 / 8536` | `high_throughput_serving_lab` | Frontier Macro-Pillar | Async Continuous Batching Mock vLLM + Load-Test Studio | `fastapi`, `uvicorn`, `asyncio`, `plotly` |
| `8537 / 8538` | `enterprise_webhook_deploy_lab` | Enterprise Production | n8n-Style Webhook DAG Engine + Nginx/Docker VPS Generator | `fastapi`, `uvicorn`, `sqlite3`, `plotly`, `streamlit` |

## Quickstart (Enterprise Webhook & Deployment Studio)

```bash
cd enterprise_webhook_deploy_lab
pip install -r requirements.txt
streamlit run app.py --server.port 8537 --server.headless true
```
