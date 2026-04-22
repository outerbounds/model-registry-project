# Flagship End-to-End ML Pipeline Demo

## Summary

Transform this project into **the** flagship system-level example for Outerbounds, demonstrating a complete ML pipeline with:
- Real-time data ingestion (CoinGecko crypto market data)
- Automated dataset accumulation with temporal splits
- Model training with quality gates
- Champion/challenger promotion workflow
- Production validation with `@trigger_on_finish` chaining

## Current State

The project already has the core flows:
- `IngestMarketDataFlow` - fetches live crypto prices
- `BuildDatasetFlow` - accumulates snapshots into train/eval datasets
- `TrainDetectorFlow` - trains Isolation Forest model
- `EvaluateDetectorFlow` - runs quality gates
- `PromoteModelFlow` - promotes via run tags

## Proposed Enhancements

### 1. Automated Pipeline Orchestration

Connect flows using `@trigger_on_finish` for fully automated retraining:

```python
# flows/build_dataset/flow.py
@trigger_on_finish(flow="IngestMarketDataFlow")
class BuildDatasetFlow(FlowSpec):
    """Auto-triggers when new data is ingested."""
```

Pipeline chain:
```
IngestMarketDataFlow (hourly cron)
    └─► BuildDatasetFlow (@trigger_on_finish)
        └─► TrainDetectorFlow (@trigger_on_finish, conditional on data volume)
            └─► EvaluateDetectorFlow (@trigger_on_finish)
                └─► PromoteModelFlow (manual or auto-promote if gates pass)
```

### 2. Enhanced Dashboard

Expand `deployments/dashboard/` to show:
- Pipeline status (which flows have run, pending triggers)
- Model lineage visualization (which dataset trained which model)
- Champion history timeline
- Live anomaly predictions using champion model

### 3. Multi-Asset Support

Extend beyond single anomaly detector:
- Support multiple model types (IsolationForest, AutoEncoder, etc.)
- Track models per asset class (BTC detector, ETH detector, etc.)
- A/B testing between champion and challenger

### 4. Production Metrics

Add `ValidateOutcomesFlow` with:
- Prediction accuracy tracking (when ground truth available)
- Drift detection between training and production distributions
- Automated alerting when performance degrades

## Technical Notes

- Use `@schedule(cron="0 * * * *")` for hourly ingestion
- Champion management uses Metaflow run tags (`champion` tag on training runs)
- Branch isolation: `[dev-assets]` config enables reading prod data in dev

## Acceptance Criteria

- [ ] All flows connected via `@trigger_on_finish`
- [ ] Dashboard shows pipeline status and model lineage
- [ ] At least 2 model variants tracked (champion + challenger)
- [ ] Hourly scheduled runs working on Outerbounds
- [ ] Documentation with architecture diagram

## Labels

`enhancement`, `flagship`, `demo`
