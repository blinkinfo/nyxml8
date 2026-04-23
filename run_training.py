import sys
import site
# Add user site-packages so managed service can find ccxt/lightgbm etc.
sys.path.insert(0, site.getusersitepackages())
sys.path.insert(0, '/home/nebula/nyxml8')
from ml import data_fetcher, features as feat_eng, trainer, model_store

print('Fetching 9 months of MEXC data...')
data = data_fetcher.fetch_all(months=9)
print(f'5m: {len(data["df5"])}, funding: {len(data["funding"])}, cvd: {len(data["cvd"])}')

print('Building features...')
df_feat = feat_eng.build_features(data['df5'], data['funding'], data['cvd'])
print(f'Feature matrix: {df_feat.shape}')
assert all(col in df_feat.columns for col in feat_eng.FEATURE_COLS), f'Missing feature columns: {[c for c in feat_eng.FEATURE_COLS if c not in df_feat.columns]}'
assert list(df_feat[feat_eng.FEATURE_COLS].columns) == feat_eng.FEATURE_COLS, f'Feature order mismatch: {list(df_feat.columns)}'
print('Feature order OK')

print('Training model...')
result = trainer.train(df_feat, slot='candidate')
decision = result['decision']
print(f'Validation UP WR: {result["val_wr"]:.4f}')
print(f'Thresholds: up={result["thresholds"]["up"]:.3f}, down={result["thresholds"]["down"]:.3f}')
print(f'Rollout decision: action={decision["final_action"]}, mode={decision["rollout_mode"]}, promotion_eligible={decision["promotion_eligible"]}')
print(f'Enabled sides: {decision["enabled_live_sides"]}, disabled sides: {decision["disabled_live_sides"]}')
print(f'UP test WR: {result["test_metrics"]["wr"]:.4f}, trades: {result["test_metrics"]["trades"]}, ev/day: {result["test_metrics"]["ev_per_day"]:+.4f}')
print(f'DOWN test WR: {result["down_test_metrics"]["wr"]:.4f}, trades: {result["down_test_metrics"]["trades"]}, ev/day: {result["down_test_metrics"]["ev_per_day"]:+.4f}')
print(f'Effective live test metrics: {result["effective_test_metrics"]}')
print(f'Calibration: {result.get("calibration", {})}')
print(f'WF summary: {result["wf_results"]}')
print(f'Candidate saved: {model_store.has_model("candidate")}')
print(f'Current exists: {model_store.has_model("current")}')

model = result['model']
fi = dict(zip(feat_eng.FEATURE_COLS, model.feature_importance(importance_type='gain')))
top = sorted(fi.items(), key=lambda x: -x[1])[:10]
print('Top 10 features by gain:')
for name, score in top:
    print(f'  {name}: {score:.1f}')
print('TRAINING_COMPLETE')
