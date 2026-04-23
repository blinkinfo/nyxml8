"""Model store for candidate/current LightGBM models and metadata."""

from __future__ import annotations

import json
import logging
import os
import shutil
from copy import deepcopy
from datetime import datetime, timezone

import lightgbm as lgb

from ml.features import FEATURE_COLS

log = logging.getLogger(__name__)

_EXPECTED_NUM_FEATURES = len(FEATURE_COLS)
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def _validate_feature_count(model: lgb.Booster, slot: str, source: str) -> lgb.Booster | None:
    n = model.num_feature()
    if n != _EXPECTED_NUM_FEATURES:
        log.warning('%s: model slot=%s has %d features but current FEATURE_COLS expects %d - discarding stale model', source, slot, n, _EXPECTED_NUM_FEATURES)
        return None
    return model


def _ensure_dir():
    os.makedirs(MODEL_DIR, exist_ok=True)


def _model_path(slot: str) -> str:
    return os.path.join(MODEL_DIR, f'model_{slot}.lgb')


def _meta_path(slot: str) -> str:
    return os.path.join(MODEL_DIR, f'model_{slot}_meta.json')


def get_model_path(slot: str) -> str:
    return _model_path(slot)


def get_meta_path(slot: str) -> str:
    return _meta_path(slot)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _deep_merge(base: dict, updates: dict) -> dict:
    merged = deepcopy(base)
    for key, value in (updates or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _artifact_manifest(slot: str, payload: dict) -> dict:
    saved_at = payload.get('saved_at') or _now_utc_iso()
    report_generation = deepcopy(payload.get('report_generation') or {})
    artifact_cleanup = deepcopy(payload.get('artifact_cleanup') or {})
    lifecycle_state = deepcopy(payload.get('lifecycle_state') or {})
    return {
        'slot': slot,
        'slot_state': payload.get('slot', slot),
        'saved_at': saved_at,
        'model_path': get_model_path(slot),
        'metadata_path': get_meta_path(slot),
        'report': report_generation,
        'artifact_cleanup': artifact_cleanup,
        'lifecycle_state': lifecycle_state,
    }


def normalize_metadata(slot: str, metadata: dict | None = None, *, review_context: dict | None = None) -> dict:
    payload = deepcopy(metadata or load_metadata(slot) or {})
    saved_at = _now_utc_iso()
    payload.setdefault('slot', slot)
    payload['slot'] = slot
    payload.setdefault('promotion_state', 'candidate' if slot == 'candidate' else 'current')
    payload.setdefault('metadata_schema_version', payload.get('metadata_schema_version', 'trainer_metadata_v3'))
    payload.setdefault('artifact_schema_version', payload.get('artifact_schema_version', 'artifact_manifest_v2'))
    payload.setdefault('lifecycle_schema_version', payload.get('lifecycle_schema_version', 'model_lifecycle_v2'))
    payload['saved_at'] = saved_at

    legacy_report_path = payload.get('report_path')
    legacy_report_error = payload.get('report_error')
    report_generation = deepcopy(payload.get('report_generation') or {})
    report_generation.setdefault('schema_version', payload['artifact_schema_version'])
    report_generation.setdefault('attempted', bool(legacy_report_path or legacy_report_error or report_generation))
    report_generation.setdefault('succeeded', bool(report_generation.get('path') or legacy_report_path))
    if report_generation.get('path') is None and legacy_report_path:
        report_generation['path'] = legacy_report_path
    report_generation.setdefault('trade_rows', int(payload.get('report_trade_rows') or 0))
    report_generation.setdefault('hourly_rows', int(payload.get('report_hourly_rows') or 0))
    report_generation.setdefault('datasets', [])
    if report_generation.get('error') is None:
        report_generation['error'] = legacy_report_error
    payload['report_generation'] = report_generation

    artifact_cleanup = deepcopy(payload.get('artifact_cleanup') or {})
    artifact_cleanup.setdefault('report_removed', False)
    artifact_cleanup.setdefault('reason', None)
    artifact_cleanup.setdefault('preserved_generation_path', report_generation.get('path'))
    if legacy_report_path:
        artifact_cleanup['superseded_legacy_report_path'] = legacy_report_path
        if legacy_report_path != report_generation.get('path'):
            artifact_cleanup['report_removed'] = True
        artifact_cleanup['reason'] = artifact_cleanup.get('reason') or 'legacy_report_path_superseded_by_structured_artifact_state'
    payload['artifact_cleanup'] = artifact_cleanup

    lifecycle_state = deepcopy(payload.get('lifecycle_state') or {})
    lifecycle_state.setdefault('schema_version', payload['lifecycle_schema_version'])
    lifecycle_state.setdefault('slot_state', slot)
    lifecycle_state['slot_state'] = slot
    if slot == 'current':
        lifecycle_state.setdefault('review_state', 'active_current')
        lifecycle_state.setdefault('active_model', True)
        lifecycle_state.setdefault('retained_as_candidate', False)
        lifecycle_state.setdefault('retained_current', True)
        lifecycle_state.setdefault('promoted_to_current', payload.get('promoted_to_current', False))
    else:
        lifecycle_state.setdefault('review_state', 'candidate_ready_for_review')
        lifecycle_state.setdefault('active_model', False)
        lifecycle_state.setdefault('retained_as_candidate', True)
        lifecycle_state.setdefault('retained_current', False)
        lifecycle_state.setdefault('promoted_to_current', False)
    lifecycle_state['saved_at'] = saved_at

    if review_context and slot == 'current':
        reviewed_at = review_context.get('reviewed_at') or saved_at
        lifecycle_state['review_state'] = review_context.get('review_state', 'retained_current_after_candidate_review')
        lifecycle_state['reviewed_at'] = reviewed_at
        lifecycle_state['active_model'] = True
        lifecycle_state['retained_current'] = True
        lifecycle_state['promoted_to_current'] = bool(review_context.get('promoted_to_current', False))
        if review_context.get('reviewed_candidate_train_date') is not None:
            lifecycle_state['reviewed_candidate_train_date'] = review_context.get('reviewed_candidate_train_date')
        payload['candidate_review_decision'] = {
            'reviewed_at': reviewed_at,
            'decision': deepcopy(review_context.get('decision') or {}),
            'source_slot': review_context.get('source_slot', 'candidate'),
            'review_state': lifecycle_state['review_state'],
            'promoted_to_current': bool(review_context.get('promoted_to_current', False)),
            'decision_origin': review_context.get('decision_origin', 'policy_clean'),
            'forced_promotion': bool(review_context.get('forced_promotion', False)),
            'policy_decision_snapshot': deepcopy(review_context.get('policy_decision_snapshot') or review_context.get('decision') or {}),
            'operator_action': review_context.get('operator_action'),
            'promoted_via': review_context.get('promoted_via'),
        }
        if review_context.get('forced_reason_code') is not None:
            payload['candidate_review_decision']['forced_reason_code'] = review_context.get('forced_reason_code')

    payload['lifecycle_state'] = lifecycle_state
    payload['review_state'] = lifecycle_state.get('review_state')
    payload['active_model'] = lifecycle_state.get('active_model')
    payload['retained_current'] = lifecycle_state.get('retained_current')
    payload['retained_as_candidate'] = lifecycle_state.get('retained_as_candidate')
    payload['promoted_to_current'] = lifecycle_state.get('promoted_to_current')
    payload['artifact_state'] = _artifact_manifest(slot, payload)
    payload['metadata_completeness'] = {
        'artifact_state_present': True,
        'lifecycle_state_present': True,
        'report_generation_present': True,
        'artifact_cleanup_present': True,
        'normalized_under_current_schema': True,
    }
    return payload


def save_model(model: lgb.Booster, slot: str, metadata: dict) -> None:
    _ensure_dir()
    model_path = _model_path(slot)
    meta_path = _meta_path(slot)
    payload = deepcopy(metadata or {})
    saved_at = _now_utc_iso()
    payload.setdefault('slot', slot)
    payload.setdefault('saved_at', saved_at)
    payload.setdefault('promotion_state', 'candidate' if slot == 'candidate' else 'current')
    payload['saved_at'] = saved_at
    payload.setdefault('metadata_schema_version', payload.get('metadata_schema_version', 'trainer_metadata_v3'))
    payload.setdefault('artifact_schema_version', payload.get('artifact_schema_version', 'artifact_manifest_v2'))
    payload.setdefault('lifecycle_schema_version', payload.get('lifecycle_schema_version', 'model_lifecycle_v2'))
    lifecycle_state = deepcopy(payload.get('lifecycle_state') or {})
    lifecycle_state.setdefault('slot_state', slot)
    lifecycle_state.setdefault('saved_at', saved_at)
    lifecycle_state['saved_at'] = saved_at
    payload['lifecycle_state'] = lifecycle_state
    payload = normalize_metadata(slot, payload)
    model.save_model(model_path)
    with open(meta_path, 'w') as f:
        json.dump(payload, f, indent=2)
    log.info('save_model: saved slot=%s path=%s', slot, model_path)


def load_model(slot: str = 'current') -> lgb.Booster | None:
    path = _model_path(slot)
    if not os.path.exists(path):
        log.debug('load_model: no model file at %s', path)
        return None
    try:
        model = lgb.Booster(model_file=path)
        log.info('load_model: loaded slot=%s', slot)
        return _validate_feature_count(model, slot, 'load_model')
    except Exception as e:
        log.error('load_model: failed to load %s: %s', path, e)
        return None


def load_metadata(slot: str = 'current') -> dict | None:
    path = _meta_path(slot)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        log.error('load_metadata: failed to load %s: %s', path, e)
        return None


def has_model(slot: str = 'current') -> bool:
    return os.path.exists(_model_path(slot))


def delete_model(slot: str) -> None:
    for path in (_model_path(slot), _meta_path(slot)):
        try:
            os.remove(path)
            log.info('delete_model: removed %s', path)
        except FileNotFoundError:
            pass


def patch_metadata(slot: str, updates: dict) -> None:
    path = _meta_path(slot)
    if not os.path.exists(path):
        log.debug('patch_metadata: no metadata file for slot=%s, skipping', slot)
        return
    try:
        with open(path) as f:
            meta = json.load(f)
    except Exception as e:
        log.error('patch_metadata: failed to read %s: %s', path, e)
        return
    meta = _deep_merge(meta, updates)
    meta = normalize_metadata(slot, meta)
    try:
        with open(path, 'w') as f:
            json.dump(meta, f, indent=2)
        log.info('patch_metadata: patched slot=%s keys=%s', slot, list(updates.keys()))
    except Exception as e:
        log.error('patch_metadata: failed to write %s: %s', path, e)


def _build_promoted_metadata(
    candidate_meta: dict | None,
    current_meta: dict | None = None,
    *,
    promotion_kind: str = 'policy_clean',
    promotion_context: dict | None = None,
) -> dict:
    promoted_at = _now_utc_iso()
    payload = deepcopy(candidate_meta or {})
    previous_current = deepcopy(current_meta or {})
    promotion_context = deepcopy(promotion_context or {})
    source_candidate_train_date = payload.get('train_date')
    source_candidate_saved_at = payload.get('saved_at')
    base_decision = deepcopy(payload.get('deployment_gate', {}).get('final_decision') or {})
    if not base_decision:
        base_decision = {
            'final_action': 'promote_candidate_replace_current',
            'promotion_eligible': False,
            'promotion_blocked': True,
            'reason_code': 'missing_policy_decision',
            'reason': 'Promotion executed without a stored deployment gate decision.',
        }
    policy_decision_snapshot = deepcopy(promotion_context.get('policy_decision_snapshot') or base_decision)
    forced_promotion = bool(promotion_kind == 'forced_manual')
    forced_reason_code = promotion_context.get('forced_reason_code')
    if forced_promotion and not forced_reason_code:
        forced_reason_code = policy_decision_snapshot.get('reason_code') or 'manual_override_after_gate_block'
    promoted_decision = deepcopy(base_decision)
    promoted_decision['final_action'] = 'promote_candidate_replace_current'
    promoted_decision['promotion_eligible'] = bool(base_decision.get('promotion_eligible', not forced_promotion))
    promoted_decision['promotion_blocked'] = bool(base_decision.get('promotion_blocked', False))
    promoted_decision['decision_origin'] = promotion_kind
    promoted_decision['forced_promotion'] = forced_promotion
    if forced_reason_code is not None:
        promoted_decision['forced_reason_code'] = forced_reason_code
    payload['slot'] = 'current'
    payload['promotion_state'] = 'current'
    payload['promoted_from'] = 'candidate'
    payload['promoted_at'] = promoted_at
    payload['current_train_date'] = source_candidate_train_date
    payload['source_candidate_train_date'] = source_candidate_train_date
    payload['source_candidate_saved_at'] = source_candidate_saved_at
    previous_train_date = previous_current.get('train_date')
    payload['previous_current_train_date'] = previous_train_date
    payload['previous_current_promoted_at'] = previous_current.get('promoted_at')
    payload['final_action'] = 'promote_candidate_replace_current'
    payload['retained_current'] = True
    payload['retained_as_candidate'] = True
    payload['promoted_to_current'] = True
    payload['active_model'] = True
    payload['forced_promotion'] = forced_promotion
    if forced_reason_code is not None:
        payload['forced_reason_code'] = forced_reason_code
    lifecycle_state = deepcopy(payload.get('lifecycle_state') or {})
    lifecycle_state.update({
        'slot_state': 'current',
        'review_state': 'promoted_current',
        'active_model': True,
        'retained_as_candidate': True,
        'retained_current': True,
        'promoted_to_current': True,
        'reviewed_at': promoted_at,
        'promoted_at': promoted_at,
        'source_candidate_train_date': source_candidate_train_date,
        'source_candidate_saved_at': source_candidate_saved_at,
        'previous_current_train_date': previous_train_date,
    })
    payload['lifecycle_state'] = lifecycle_state
    payload['review_state'] = lifecycle_state['review_state']
    operator_action = promotion_context.get('operator_action') or ('force_promote_latest_candidate_replace_current' if forced_promotion else 'promote_latest_candidate_replace_current')
    promoted_via = promotion_context.get('promoted_via') or ('manual_override' if forced_promotion else 'policy_clean')
    decision_reason = promotion_context.get('decision_reason') or promoted_decision.get('reason')
    candidate_review_decision = {
        'reviewed_at': promoted_at,
        'decision': promoted_decision,
        'source_slot': 'candidate',
        'previous_current_train_date': previous_train_date,
        'decision_origin': promotion_kind,
        'forced_promotion': forced_promotion,
        'policy_decision_snapshot': policy_decision_snapshot,
        'operator_action': operator_action,
        'promoted_via': promoted_via,
    }
    if forced_reason_code is not None:
        candidate_review_decision['forced_reason_code'] = forced_reason_code
    if decision_reason is not None:
        candidate_review_decision['decision_reason'] = decision_reason
    payload['candidate_review_decision'] = candidate_review_decision
    promotion_event = {
        'from_slot': 'candidate',
        'to_slot': 'current',
        'promoted_at': promoted_at,
        'source_candidate_train_date': source_candidate_train_date,
        'source_candidate_saved_at': source_candidate_saved_at,
        'previous_current_train_date': previous_train_date,
        'decision': promoted_decision,
        'decision_origin': promotion_kind,
        'forced_promotion': forced_promotion,
        'policy_decision_snapshot': policy_decision_snapshot,
        'operator_action': operator_action,
        'promoted_via': promoted_via,
    }
    if forced_reason_code is not None:
        promotion_event['forced_reason_code'] = forced_reason_code
    if decision_reason is not None:
        promotion_event['decision_reason'] = decision_reason
    history = list(payload.get('promotion_history') or [])
    history.append(promotion_event)
    payload['promotion_history'] = history
    payload['promotion_event'] = promotion_event
    payload = normalize_metadata('current', payload, review_context={
        'reviewed_at': promoted_at,
        'review_state': 'promoted_current',
        'promoted_to_current': True,
        'reviewed_candidate_train_date': source_candidate_train_date,
        'decision': promoted_decision,
        'source_slot': 'candidate',
        'decision_origin': promotion_kind,
        'forced_promotion': forced_promotion,
        'forced_reason_code': forced_reason_code,
        'policy_decision_snapshot': policy_decision_snapshot,
        'operator_action': operator_action,
        'promoted_via': promoted_via,
    })
    return payload


def promote_candidate(*, promotion_kind: str = 'policy_clean', promotion_context: dict | None = None) -> dict:
    _ensure_dir()
    src_model = _model_path('candidate')
    dst_model = _model_path('current')
    dst_meta = _meta_path('current')
    if not os.path.exists(src_model):
        raise FileNotFoundError(f'Candidate model not found: {src_model}')
    candidate_meta = load_metadata('candidate') or {}
    current_meta = load_metadata('current') or {}
    if promotion_kind != 'forced_manual':
        final_decision = deepcopy(candidate_meta.get('deployment_gate', {}).get('final_decision') or {})
        if final_decision and not bool(final_decision.get('promotion_eligible')):
            raise ValueError('Candidate promotion is blocked by deployment policy; use the explicit forced promotion workflow to override.')
    promoted_meta = _build_promoted_metadata(candidate_meta, current_meta, promotion_kind=promotion_kind, promotion_context=promotion_context)
    shutil.copy2(src_model, dst_model)
    with open(dst_meta, 'w') as f:
        json.dump(promoted_meta, f, indent=2)
    log.info('promote_candidate: copied candidate to current with promotion metadata (kind=%s)', promotion_kind)
    return promoted_meta


async def save_model_to_db(model: lgb.Booster, slot: str, metadata: dict) -> None:
    import tempfile
    import aiosqlite
    import config as cfg
    with tempfile.NamedTemporaryFile(suffix='.lgb', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        model.save_model(tmp_path)
        with open(tmp_path, 'rb') as f:
            blob = f.read()
    finally:
        os.unlink(tmp_path)
    meta_json = json.dumps(dict(metadata or {}))
    async with aiosqlite.connect(cfg.DB_PATH) as db:
        await db.execute('''
            INSERT INTO model_blobs (slot, blob, metadata)
            VALUES (?, ?, ?)
            ON CONFLICT(slot) DO UPDATE SET
                blob=excluded.blob,
                metadata=excluded.metadata,
                updated_at=CURRENT_TIMESTAMP
        ''', (slot, blob, meta_json))
        await db.commit()
    log.info('save_model_to_db: saved slot=%s (%d bytes)', slot, len(blob))


async def promote_candidate_in_db(*, promotion_kind: str = 'policy_clean', promotion_context: dict | None = None) -> dict:
    import aiosqlite
    import config as cfg
    async with aiosqlite.connect(cfg.DB_PATH) as db:
        cursor = await db.execute('SELECT blob, metadata FROM model_blobs WHERE slot = ?', ('candidate',))
        row = await cursor.fetchone()
        cursor = await db.execute('SELECT metadata FROM model_blobs WHERE slot = ?', ('current',))
        current_row = await cursor.fetchone()
    if not row:
        raise KeyError('No candidate model found in DB - cannot promote to current')
    blob, meta_json = row
    candidate_meta = json.loads(meta_json) if meta_json else {}
    current_meta = json.loads(current_row[0]) if current_row and current_row[0] else {}
    if promotion_kind != 'forced_manual':
        final_decision = deepcopy(candidate_meta.get('deployment_gate', {}).get('final_decision') or {})
        if final_decision and not bool(final_decision.get('promotion_eligible')):
            raise ValueError('Candidate promotion is blocked by deployment policy; use the explicit forced promotion workflow to override.')
    promoted_meta = _build_promoted_metadata(candidate_meta, current_meta, promotion_kind=promotion_kind, promotion_context=promotion_context)
    async with aiosqlite.connect(cfg.DB_PATH) as db:
        await db.execute('''
            INSERT INTO model_blobs (slot, blob, metadata)
            VALUES (?, ?, ?)
            ON CONFLICT(slot) DO UPDATE SET
                blob=excluded.blob,
                metadata=excluded.metadata,
                updated_at=CURRENT_TIMESTAMP
        ''', ('current', blob, json.dumps(promoted_meta)))
        await db.commit()
    log.info('promote_candidate_in_db: candidate promoted to current in DB (%d bytes, kind=%s)', len(blob), promotion_kind)
    return promoted_meta


async def load_model_from_db(slot: str = 'current') -> lgb.Booster | None:
    import tempfile
    import aiosqlite
    import config as cfg
    async with aiosqlite.connect(cfg.DB_PATH) as db:
        cursor = await db.execute('SELECT blob FROM model_blobs WHERE slot = ?', (slot,))
        row = await cursor.fetchone()
    if not row:
        log.info('load_model_from_db: no blob found for slot=%s', slot)
        return None
    blob = row[0]
    with tempfile.NamedTemporaryFile(suffix='.lgb', delete=False) as tmp:
        tmp.write(blob)
        tmp_path = tmp.name
    try:
        model = lgb.Booster(model_file=tmp_path)
        log.info('load_model_from_db: loaded slot=%s (%d bytes)', slot, len(blob))
        return _validate_feature_count(model, slot, 'load_model_from_db')
    except Exception as e:
        log.error('load_model_from_db: failed to load slot=%s: %s', slot, e)
        return None
    finally:
        os.unlink(tmp_path)
