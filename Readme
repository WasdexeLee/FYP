# Knowledge Graph-Propagated Sentiment for Multi-Horizon ETF Prediction: A Constraint Aware Pipeline Using Quantized Language Models and Forward-Only Preprocessing 

## Project Overview
This repository implements a full end‑to‑end pipeline for forecasting ETF prices using a combination of:

* **Data collection** – market data (Yahoo Finance), macro‑economic indicators (FRED), and financial news.
* **Pre‑processing** – alignment, winsorisation, LASSO feature selection, technical‑indicator generation, and sequence creation.
* **Knowledge‑graph construction** – Named‑entity recognition (spaCy), knowledge‑base management, relation extraction, and propagation (PageRank or hybrid).
* **LLM‑based sentiment analysis** – extraction of entity‑level sentiment from news using a quantised Llama‑style model.
* **Deep‑learning models** – baseline LSTM and Temporal‑Pattern‑Attention LSTM (TPA‑LSTM) with several enhanced variants that incorporate graph‑propagated sentiment.

All hyper‑parameters, data paths, and experiment settings are stored in the `config/` directory as YAML files, making the entire workflow reproducible and easily configurable.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/WasdexeLee/FYP
cd FYP

# 2. (Optional) Create a virtual environment
python -m venv venv
#   Windows
venv\Scripts\activate
#   macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install requests llama-cpp-python scikit-learn networkx tensorflow numpy pandas matplotlib jupyter yfinance fredapi joblib langdetect transformers==4.55.4 tf_keras rapidfuzz pyarrow spacy tqdm

# 4. Download the spaCy model used for NER
python -m spacy download en_core_web_md

# 5. Run a minimal end‑to‑end experiment (scrape → preprocess → KG → sentiment → train)

#    a) Data scraping (ETF, macro, news)
python src/data/scraping/main_scraper.py -c config/data_config.yaml --etf --macro --news

#    b) Preprocess the raw data
python src/data/preprocessing/main_preprocessor.py -c config/data_config.yaml

#    c) Build / update the knowledge graph (NER only)
python src/data/kg/kg_pipeline.py -c config/kg_config.yaml --ner

#    d) Run sentiment extraction
python src/data/sentiment/senti_pipeline.py -c config/senti_config.yaml 

#    e) Train a baseline LSTM model
python src/models/model_orchestrator.py -c config/model_config.yaml --model base_lstm
Optional flags (add to the corresponding commands as needed):

--holdings – scrape ETF holdings data.
--archival – archive raw and processed data.
--rel-extract – run relationship extraction after NER

```


# Prerequisites
- **Operating System:** Windows 11 with WSL.
- **Python:** 3.9 or newer.
- **Core libraries:**
  - `tensorflow` (Keras)
  - `pandas`
  - `numpy`
  - `scikit-learn`
  - `spacy` (plus the `en_core_web_md` model)
  - `networkx`
  - `tqdm`
  - `llama-cpp-python` (for sentiment LLM)
  - `yfinance`
  - `fredapi`
  - `requests`
  - `pyarrow` (for parquet handling)




# Usage
The main entry point is the **Model Orchestrator** script, which loads a YAML configuration, selects a model architecture, and runs the full training‑evaluation pipeline.

```bash
# Example: Train a baseline LSTM model
python src/models/model_orchestrator.py \
    --config config/model_config.yaml \
    --model base_lstm
```

Supported `--model` identifiers:
- `base_lstm`
- `base_tpa_lstm`
- `enhanced_pr_lstm`
- `enhanced_hyb_lstm`
- `enhanced_pr_tpa_lstm`
- `enhanced_hyb_tpa_lstm`

The script will:
1. Load configuration files from `config/`.
2. Prepare data from `data/` (raw, processed, final).
3. Train the selected model, saving checkpoints under `models/`.
4. Evaluate on the test set and write results to `results/`.

# Project Structure
```
.
├── config/                     # YAML configuration files
│   ├── data_config.yaml
│   ├── kg_config.yaml
│   ├── model_config.yaml
│   ├── prop_config.yaml
│   └── senti_config.yaml
├── data/                       # Dataset hierarchy
│   ├── raw/                    # Original data (ETF, macro, news, KB)
│   ├── processed/              # Feature files and KG artifacts
│   └── final/                  # Final input/output for model training
├── logs/                       # Log files 
├── models/                     # Saved model checkpoints
│   ├── base_lstm/
│   ├── base_tpa_lstm/
│   ├── e_pr_lstm/
│   ├── e_pr_tpa_lstm/
│   ├── e_hyb_lstm/
│   ├── e_hyb_tpa_lstm/
│   └── re_bert/
├── results/                    # Evaluation summaries
│   ├── all.txt
│   ├── baseline.txt
│   └── final.txt
├── src/                        # Source code
│   ├── data/                   # Scrapers, preprocessors, KG pipelines
│   ├── models/                 # LSTM, TPA‑LSTM trainers and orchestrator
└─  └── utils/                  # Helper utilities (logging, setup, etc.)
```
