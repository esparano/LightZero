"""Multi-anchor fixed-Elo Bradley-Terry solver and benchmark-pool loader for async_split.

Prevents +/-100 Elo vertical anchor drift across independent training runs by locking
pre-calibrated anchor bot ratings (e.g., from a ruleset-matched ``benchmark_pool.json``
or ``galcon-bot-arena`` ladder JSON) while fitting candidate and promoted checkpoint
ratings jointly via damped Newton-Raphson MLE.
"""

from __future__ import annotations

import json
import math
import os
import types
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from lzero.worker.elo_rating import (
    EloEstimate,
    EloLadder,
    fit_bradley_terry_elo_fixed_anchors,
)

DEFAULT_BENCHMARK_POOL_DIR = Path('/home/evan/minizero_runs/benchmark_pool')


def galcon_ruleset_slug(env_cfg: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Return the canonical Galcon ruleset slug (e.g. ``'6p_8x8_noredir_t100'``), or None."""
    if not isinstance(env_cfg, Mapping):
        return None
    env_id = str(env_cfg.get('env_id', '') or '').strip().lower()
    env_type = str(env_cfg.get('type', '') or '').strip().lower()
    if env_id and 'galcon' not in env_id:
        return None
    if env_type and 'galcon' not in env_type:
        return None
    is_galcon = (
        'galcon' in env_id
        or 'galcon' in env_type
        or ('num_planets' in env_cfg and ('grid_max_x' in env_cfg or 'grid_square_size' in env_cfg))
    )
    if not is_galcon:
        return None

    num_planets = int(env_cfg.get('num_planets', 8))
    max_x = float(env_cfg.get('grid_max_x', 200.0))
    max_y = float(env_cfg.get('grid_max_y', 125.0))
    sq = float(env_cfg.get('grid_square_size', 25.0))
    if sq <= 0.0:
        return None
    grid_w = int(math.ceil((2.0 * max_x) / sq))
    grid_h = int(math.ceil((2.0 * max_y) / sq))
    redir = 'redir' if bool(env_cfg.get('enable_fleet_redirection', False)) else 'noredir'
    max_steps = int(env_cfg.get('max_episode_steps', 200))

    slug = f'{num_planets}p_{grid_w}x{grid_h}_{redir}_t{max_steps}'
    sr = round(float(env_cfg.get('send_ratio', 0.5)), 4)
    if abs(sr - 0.5) > 1e-4:
        slug += f'_sr{int(round(sr * 100))}'
    map_seed = env_cfg.get('map_seed', None)
    if map_seed is not None and int(map_seed) >= 0:
        slug += f'_seed{int(map_seed)}'
    return slug


def load_bot_elos_from_json(path: os.PathLike | str) -> Dict[str, float]:
    """Load calibrated ``bot:<name> -> elo`` ratings from a benchmark pool or ladder JSON.

    Supports:
    - Frozen benchmark pool JSON (``{"rungs": [{"rung_id": "bot:...", "kind": "bot", "elo": ...}]}``)
    - ``galcon-bot-arena`` / LightZero ladder JSON (``{"estimates": {"bot:...": {"elo": ...}}}``
      or ``{"ladder": {"estimates": ...}}``)
    - Plain flat mapping (``{"bot:random": 0.0, "bot:waffleopt": 742.0}`` or ``{"random": 0.0, ...}``)
    """
    p = Path(path)
    data = json.loads(p.read_text(encoding='utf-8'))
    out: Dict[str, float] = {}

    if isinstance(data, dict) and isinstance(data.get('rungs'), list):
        for rung in data['rungs']:
            if not isinstance(rung, dict):
                continue
            if rung.get('kind') != 'bot':
                continue
            rid = str(rung.get('rung_id', '')).strip()
            elo = rung.get('elo')
            if rid and elo is not None and math.isfinite(float(elo)):
                key = rid if rid.startswith('bot:') else f'bot:{rid}'
                out[key] = float(elo)
        return out

    est_map = None
    if isinstance(data, dict):
        if isinstance(data.get('estimates'), dict):
            est_map = data['estimates']
        elif isinstance(data.get('ladder'), dict) and isinstance(data['ladder'].get('estimates'), dict):
            est_map = data['ladder']['estimates']

    if isinstance(est_map, dict):
        for pid, info in est_map.items():
            if not str(pid).startswith('bot:'):
                continue
            if isinstance(info, dict):
                elo = info.get('elo', info.get('rating'))
            else:
                elo = info
            if elo is not None and math.isfinite(float(elo)):
                out[str(pid)] = float(elo)
        return out

    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                key = str(k) if str(k).startswith('bot:') else f'bot:{k}'
                out[key] = float(v)
    return out


def _is_galcon_env_cfg(env_cfg: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(env_cfg, Mapping):
        return False
    env_id = str(env_cfg.get('env_id', '') or '').strip().lower()
    env_type = str(env_cfg.get('type', '') or '').strip().lower()
    if env_id and 'galcon' not in env_id:
        return False
    if env_type and 'galcon' not in env_type:
        return False
    return (
        'galcon' in env_id
        or 'galcon' in env_type
        or ('num_planets' in env_cfg and ('grid_max_x' in env_cfg or 'grid_square_size' in env_cfg))
    )


def resolve_canonical_arena_ladder(env_cfg: Optional[Mapping[str, Any]] = None) -> Optional[Any]:
    """Return the ruleset-matched canonical ``galcon_bot_arena.ladders.CanonicalLadder``, or None.

    Returns None for fixed single-map configs (``map_seed >= 0``) so random-map arena
    calibrations are never silently locked onto a single-map experiment; ``'auto'`` mode
    will instead fall back to any seed-specific ``benchmark_pool.json`` or standard
    ``bot:random = 0.0`` fitting.
    """
    if not _is_galcon_env_cfg(env_cfg):
        return None
    assert env_cfg is not None
    map_seed = env_cfg.get('map_seed', None)
    if map_seed is not None and int(map_seed) >= 0:
        return None
    try:
        from galcon_bot_arena.ladders import (
            find_ladder_for_config,
            load_canonical_ladder,
            sim_config_from_lightzero_env_cfg,
        )
    except Exception:
        return None
    sim_cfg = sim_config_from_lightzero_env_cfg(env_cfg)
    matched = find_ladder_for_config(sim_cfg)
    if matched is None:
        return None
    return load_canonical_ladder(matched)


def resolve_fixed_anchor_elos(
    benchmark_pool: Optional[str],
    env_cfg: Optional[Mapping[str, Any]] = None,
    fixed_anchor_elos: Optional[Mapping[str, float]] = None,
) -> Tuple[Dict[str, float], Optional[str]]:
    """Resolve calibrated fixed anchor ratings from explicit map, file path, or ``'auto'``.

    In ``'auto'`` mode, ``galcon-bot-arena/ladders/`` is ALWAYS the primary, non-overridable
    source of truth for Galcon environments; ``GALCON_BENCHMARK_POOL_DIR`` is only consulted
    as a fallback when no ruleset-matched canonical arena ladder exists.
    """
    if fixed_anchor_elos:
        cleaned = {
            (str(k) if ':' in str(k) else f'bot:{k}'): float(v)
            for k, v in fixed_anchor_elos.items()
            if v is not None and math.isfinite(float(v))
        }
        return cleaned, 'explicit'

    if benchmark_pool is None:
        return {}, None
    spec = str(benchmark_pool).strip()
    if not spec or spec.lower() in ('none', 'off', 'false', '0'):
        return {}, None

    if spec.lower() == 'auto':
        canon = resolve_canonical_arena_ladder(env_cfg)
        if canon is not None:
            return canon.fixed_elos(), str(canon.path)
        slug = galcon_ruleset_slug(env_cfg)
        if not slug:
            return {}, None
        pool_root = Path(os.environ.get('GALCON_BENCHMARK_POOL_DIR', str(DEFAULT_BENCHMARK_POOL_DIR)))
        candidate = pool_root / slug / 'benchmark_pool.json'
        if not candidate.is_file():
            return {}, None
        return load_bot_elos_from_json(candidate), str(candidate)

    pool_path = Path(spec)
    if not pool_path.is_file():
        raise FileNotFoundError(f'Calibrated Elo benchmark pool JSON not found: {pool_path}')
    return load_bot_elos_from_json(pool_path), str(pool_path)


def apply_fixed_anchors_to_ladder(ladder: EloLadder, fixed_elos: Mapping[str, float]) -> Dict[str, float]:
    """Bind multi-anchor fixed-Elo fitting onto an ``EloLadder`` instance and refit immediately."""
    cleaned: Dict[str, float] = {
        (str(k) if ':' in str(k) else f'bot:{k}'): float(v)
        for k, v in fixed_elos.items()
        if v is not None and math.isfinite(float(v))
    }
    ladder.fixed_anchor_elos = cleaned  # type: ignore[attr-defined]
    if not cleaned:
        return {}

    def _fit_ratings_fixed(self_lad: EloLadder) -> Dict[str, EloEstimate]:
        self_lad.estimates = fit_bradley_terry_elo_fixed_anchors(
            player_ids=list(self_lad.players.keys()),
            matches=self_lad.matches,
            fixed_elos=cleaned,
            anchor_id=self_lad.anchor_id,
            anchor_elo=self_lad.anchor_elo,
            prior_draws=self_lad.prior_draws,
            l2_reg=self_lad.l2_reg,
        )
        if self_lad.best_player_id is not None and self_lad.best_player_id in self_lad.estimates:
            self_lad.best_elo = float(self_lad.estimates[self_lad.best_player_id].elo)
        return self_lad.estimates

    ladder.fit_ratings = types.MethodType(_fit_ratings_fixed, ladder)  # type: ignore[method-assign]
    ladder.fit_ratings()
    return cleaned
