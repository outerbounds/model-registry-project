# Crypto Anomaly Detection — Model Registry

Production ML systems need a way to train models, evaluate them against quality gates, promote the best to champion, and validate predictions against real outcomes. This project demonstrates that full lifecycle using live cryptocurrency data from CoinGecko — detecting anomalous price movements that may signal crashes.

The model registry patterns here (versioned assets, champion tracking, quality gates, outcome validation) apply to any domain where models are continuously retrained and promoted.

## Architecture

```
IngestMarketDataFlow (@schedule hourly)
  → fetches CoinGecko data, writes Parquet, registers market_snapshot DataAsset

BuildDatasetFlow (@schedule daily)
  → accumulates snapshots into temporal features, time-splits into train/holdout
  → registers training_dataset + eval_holdout DataAssets
  → publishes "dataset_ready" event

TrainDetectorFlow (@project_trigger "dataset_ready")
  → consumes training_dataset, trains Isolation Forest
  → registers anomaly_detector ModelAsset with metrics in annotations

EvaluateDetectorFlow (@trigger_on_finish TrainDetectorFlow)
  → loads candidate model + eval_holdout
  → applies quality gates (min anomaly rate, max contamination)
  → registers evaluation record, publishes "evaluation_passed"

PromoteModelFlow (manual)
  → promotes a model version to "champion" via run tags

ValidateOutcomesFlow (@schedule hourly)
  → loads predictions from ~24h ago, fetches current prices
  → checks if flagged anomalies actually crashed (>15% drop)
  → closes the feedback loop: crash_recall, anomaly_precision, false_alarm_rate
```

Dashboard in `deployments/dashboard/` visualizes model performance and market data.

## Platform features used

- **Data assets**: market_snapshot, training_dataset, eval_holdout — versioned with annotations (row counts, date ranges)
- **Model assets**: anomaly_detector — versioned with quality metrics in annotations
- **Events**: `dataset_ready` triggers training, `evaluation_passed` signals quality gate pass
- **@trigger_on_finish**: EvaluateFlow chains after TrainFlow automatically
- **@schedule**: Hourly ingest, daily dataset build, hourly outcome validation
- **Branch config**: `[branch_to_environment]` maps main→production, *→dev
- **[dev-assets]**: Feature branches read production data from main
- **Config**: Flow-level JSON configs for model, training, and evaluation parameters via `Config()` objects
- **Apps**: FastAPI dashboard in `deployments/dashboard/`

## Flows

| Flow | Trigger | Purpose |
|------|---------|---------|
| IngestMarketDataFlow | `@schedule(hourly)` | Fetch CoinGecko data, register market_snapshot |
| BuildDatasetFlow | `@schedule(daily)` | Accumulate snapshots, temporal features, time-split |
| TrainDetectorFlow | `@project_trigger("dataset_ready")` | Train Isolation Forest, register model asset |
| EvaluateDetectorFlow | `@trigger_on_finish(TrainDetectorFlow)` | Quality gates, register evaluation record |
| PromoteModelFlow | Manual | Tag model version as champion |
| ValidateOutcomesFlow | `@schedule(hourly)` | Compare predictions to actual outcomes |

## CI strategy

Deploy-only (no teardown or promote CI module). Pushes to main, develop, and feature/** trigger deploy. The project deploys flows with schedules and event sensors — teardown would require removing those on branch cleanup, which isn't configured yet. Consider adding teardown for feature branches.

Uses `--from-obproject-toml` for auth — reads platform, project, and perimeter from `obproject.toml` and branch-to-environment mapping.

## Run locally

```bash
export PYTHONPATH="$PWD"

# Quick: train on fresh data (no assets needed)
python flows/train/flow.py run

# Full pipeline: ingest → build → train → evaluate
python flows/ingest/flow.py run
python flows/build_dataset/flow.py run
python flows/train/flow.py run
python flows/evaluate/flow.py run

# Promote a model
python flows/promote/flow.py run --version latest

# Override config for experiments
python flows/train/flow.py --config model_config configs/model.json run
```

`PYTHONPATH` must include project root so `import src` resolves across all flows.

## Good to know

- **Config vs Parameters**: `Config()` objects (`model_config`, `training_config`, `eval_config`) are set at deployment time from JSON files in `configs/`. Parameters override config values at run time. This separation lets you deploy with environment-specific defaults while still allowing manual overrides.
- **Champion tracking** uses Metaflow run tags, not Asset API tags. Query with `Flow("TrainDetectorFlow").runs("champion")`.
- **New branches have no historical data**. `[dev-assets] branch = "main"` lets feature branches read production market snapshots while writing new assets to their own namespace.
- **Two asset registration patterns**: `register_data()` for Metaflow artifacts (snapshots), `register_external_data()` for Parquet blobs on cloud storage (training datasets). Choose based on whether the data is a Python object or a file.
- **BuildDatasetFlow** needs `min_snapshots_per_coin + 1` snapshots before it can produce a dataset. On a fresh deployment, you need multiple ingest runs first.
