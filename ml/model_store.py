"""Model store for candidate/current LightGBM models and metadata."""

from __future__ import annotations

import json
import logging
import os
import shutil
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


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_model(model: lgb.Booster, slot: str, metadata: dict) -> None:
    _ensure_dir()
    model_path = _model_path(slot)
    meta_path = _meta_path(slot)
    payload = dict(metadata or {})
    payload.setdefault('slot', slot)
    payload.setdefault('saved_at', _now_utc_iso())
    payload.setdefault('promotion_state', 'candidate' if slot == 'candidate' else 'current')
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
    meta.update(updates)
    try:
        with open(path, 'w') as f:
            json.dump(meta, f, indent=2)
        log.info('patch_metadata: patched slot=%s keys=%s', slot, list(updates.keys()))
    except Exception as e:
        log.error('patch_metadata: failed to write %s: %s', path, e)


def _build_promoted_metadata(candidate_meta: dict | None, current_meta: dict | None = None) -> dict:
    promoted_at = _now_utc_iso()
    payload = dict(candidate_meta or {})
    payload['slot'] = 'current'
    payload['promotion_state'] = 'current'
    payload['promoted_from'] = 'candidate'
    payload['promoted_at'] = promoted_at
    if current_meta:
        payload['previous_current_train_date'] = current_meta.get('train_date')
        payload['previous_current_promoted_at'] = current_meta.get('promoted_at')
    history = list(payload.get('promotion_history') or [])
    history.append({'from_slot': 'candidate', 'to_slot': 'current', 'promoted_at': promoted_at})
    payload['promotion_history'] = history
    return payload


def promote_candidate() -> dict:
    _ensure_dir()
    src_model = _model_path('candidate')
    src_meta = _meta_path('candidate')
    dst_model = _model_path('current')
    dst_meta = _meta_path('current')
    if not os.path.exists(src_model):
        raise FileNotFoundError(f'Candidate model not found: {src_model}')
    candidate_meta = load_metadata('candidate') or {}
    current_meta = load_metadata('current') or {}
    promoted_meta = _build_promoted_metadata(candidate_meta, current_meta)
    shutil.copy2(src_model, dst_model)
    with open(dst_meta, 'w') as f:
        json.dump(promoted_meta, f, indent=2)
    log.info('promote_candidate: copied candidate to current with promotion metadata')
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


async def promote_candidate_in_db() -> dict:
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
    promoted_meta = _build_promoted_metadata(candidate_meta, current_meta)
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
    log.info('promote_candidate_in_db: candidate promoted to current in DB (%d bytes)', len(blob))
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
