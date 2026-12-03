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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from lzero.worker.elo_rating import (
    ELO_SCALE,
    INV_ELO_SCALE,
    EloEstimate,
    EloLadder,
    MatchRecord,
    fit_bradley_terry_elo,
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


def resolve_fixed_anchor_elos(
    benchmark_pool: Optional[str],
    env_cfg: Optional[Mapping[str, Any]] = None,
    fixed_anchor_elos: Optional[Mapping[str, float]] = None,
) -> Tuple[Dict[str, float], Optional[str]]:
    """Resolve calibrated fixed anchor bot ratings from explicit map, file path, or ``'auto'``."""
    if fixed_anchor_elos:
        cleaned = {
            (k if str(k).startswith('bot:') else f'bot:{k}'): float(v)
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


def fit_bradley_terry_elo_fixed_anchors(
    player_ids: Sequence[str],
    matches: Sequence[MatchRecord],
    fixed_elos: Mapping[str, float],
    anchor_id: str,
    anchor_elo: float = 0.0,
    prior_draws: float = 0.1,
    l2_reg: float = 1e-4,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> Dict[str, EloEstimate]:
    """Fit joint Bradley-Terry MLE ratings while locking all players in ``fixed_elos``.

    When ``fixed_elos`` contains at most the single origin ``anchor_id``, delegates directly
    to ``fit_bradley_terry_elo`` for exact bit-for-bit parity.
    """
    unique_ids: List[str] = []
    seen: Set[str] = set()
    for pid in player_ids:
        if pid not in seen:
            unique_ids.append(pid)
            seen.add(pid)
    for m in matches:
        for pid in (m.player_a, m.player_b):
            if pid not in seen:
                unique_ids.append(pid)
                seen.add(pid)
    if anchor_id not in seen:
        unique_ids.insert(0, anchor_id)
        seen.add(anchor_id)

    effective_fixed: Dict[str, float] = {
        pid: float(val)
        for pid, val in fixed_elos.items()
        if pid in seen and val is not None and math.isfinite(float(val))
    }
    if anchor_id not in effective_fixed:
        effective_fixed[anchor_id] = float(anchor_elo)

    if len(effective_fixed) <= 1:
        return fit_bradley_terry_elo(
            player_ids=unique_ids,
            matches=matches,
            anchor_id=anchor_id,
            anchor_elo=effective_fixed[anchor_id],
            prior_draws=prior_draws,
            l2_reg=l2_reg,
            max_iter=max_iter,
            tol=tol,
        )

    n_players = len(unique_ids)
    idx_of = {pid: idx for idx, pid in enumerate(unique_ids)}
    base_elo = effective_fixed[anchor_id]

    wins = np.zeros(n_players, dtype=np.int64)
    draws = np.zeros(n_players, dtype=np.int64)
    losses = np.zeros(n_players, dtype=np.int64)
    pair_totals: Dict[Tuple[int, int], List[float]] = {}

    for m in matches:
        if m.wins_a < 0 or m.draws < 0 or m.losses_a < 0:
            raise ValueError(
                f'MatchRecord counts must be non-negative, got ({m.wins_a}, {m.draws}, {m.losses_a})'
            )
        if m.total_games <= 0 or m.player_a == m.player_b:
            continue
        ia = idx_of[m.player_a]
        ib = idx_of[m.player_b]
        wins[ia] += int(m.wins_a)
        draws[ia] += int(m.draws)
        losses[ia] += int(m.losses_a)
        wins[ib] += int(m.losses_a)
        draws[ib] += int(m.draws)
        losses[ib] += int(m.wins_a)

        if ia < ib:
            key = (ia, ib)
            sa, sb = m.score_a, m.score_b
        else:
            key = (ib, ia)
            sa, sb = m.score_b, m.score_a

        entry = pair_totals.get(key)
        if entry is None:
            pair_totals[key] = [sa, sb, float(m.total_games)]
        else:
            entry[0] += sa
            entry[1] += sb
            entry[2] += float(m.total_games)

    edges_i = np.array([k[0] for k in pair_totals], dtype=np.int64)
    edges_j = np.array([k[1] for k in pair_totals], dtype=np.int64)
    half_prior = 0.5 * max(0.0, float(prior_draws))
    eff_s_ij = np.array([v[0] + half_prior for v in pair_totals.values()], dtype=np.float64)
    eff_s_ji = np.array([v[1] + half_prior for v in pair_totals.values()], dtype=np.float64)
    eff_n_ij = eff_s_ij + eff_s_ji

    fixed_idx_set = {idx_of[pid] for pid in effective_fixed}
    reg = max(0.0, float(l2_reg))
    free_indices = np.array([i for i in range(n_players) if i not in fixed_idx_set], dtype=np.int64)

    gamma = np.zeros(n_players, dtype=np.float64)
    for pid, fixed_val in effective_fixed.items():
        gamma[idx_of[pid]] = (fixed_val - base_elo) * INV_ELO_SCALE

    def _objective(g: np.ndarray) -> float:
        val = 0.5 * reg * float(np.dot(g[free_indices], g[free_indices]))
        if edges_i.size > 0:
            diff = g[edges_i] - g[edges_j]
            val += float(
                np.sum(eff_s_ij * np.logaddexp(0.0, -diff) + eff_s_ji * np.logaddexp(0.0, diff))
            )
        return val

    def _grad_and_hess(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        grad = np.zeros(n_players, dtype=np.float64)
        hess = np.zeros((n_players, n_players), dtype=np.float64)
        grad[free_indices] += reg * g[free_indices]
        hess[free_indices, free_indices] += reg

        if edges_i.size > 0:
            diff = g[edges_i] - g[edges_j]
            pos = diff >= 0.0
            p_ij = np.empty_like(diff)
            p_ij[pos] = 1.0 / (1.0 + np.exp(-diff[pos]))
            exp_neg = np.exp(diff[~pos])
            p_ij[~pos] = exp_neg / (1.0 + exp_neg)

            residual = eff_n_ij * p_ij - eff_s_ij
            weight = eff_n_ij * p_ij * (1.0 - p_ij)

            np.add.at(grad, edges_i, residual)
            np.add.at(grad, edges_j, -residual)
            np.add.at(hess, (edges_i, edges_i), weight)
            np.add.at(hess, (edges_j, edges_j), weight)
            np.add.at(hess, (edges_i, edges_j), -weight)
            np.add.at(hess, (edges_j, edges_i), -weight)

        return grad[free_indices], hess[np.ix_(free_indices, free_indices)]

    stds = np.full(n_players, float('inf'), dtype=np.float64)
    for fi in fixed_idx_set:
        stds[fi] = 0.0

    if free_indices.size > 0:
        cur_obj = _objective(gamma)
        for _ in range(max_iter):
            grad_free, hess_free = _grad_and_hess(gamma)
            if float(np.max(np.abs(grad_free))) < tol:
                break
            try:
                step = np.linalg.solve(hess_free, -grad_free)
            except np.linalg.LinAlgError:
                damped = hess_free + 1e-8 * np.eye(len(free_indices), dtype=np.float64)
                step = np.linalg.solve(damped, -grad_free)

            slope = float(np.dot(grad_free, step))
            if not np.all(np.isfinite(step)) or not math.isfinite(slope) or slope >= 0.0:
                step = -grad_free
                slope = float(np.dot(grad_free, step))

            alpha = 1.0
            accepted = False
            for _ls in range(30):
                cand = gamma.copy()
                cand[free_indices] += alpha * step
                cand_obj = _objective(cand)
                if math.isfinite(cand_obj) and cand_obj <= cur_obj + 1e-4 * alpha * slope:
                    gamma = cand
                    cur_obj = cand_obj
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        _, hess_free = _grad_and_hess(gamma)
        try:
            cov_free = np.linalg.inv(hess_free)
            diag_var = np.maximum(0.0, np.diag(cov_free))
            stds[free_indices] = ELO_SCALE * np.sqrt(diag_var)
        except np.linalg.LinAlgError:
            nz_mask = np.diag(hess_free) > 1e-12
            if np.any(nz_mask):
                sub_hess = hess_free[np.ix_(nz_mask, nz_mask)]
                try:
                    sub_cov = np.linalg.inv(sub_hess)
                    sub_var = np.maximum(0.0, np.diag(sub_cov))
                    stds[free_indices[nz_mask]] = ELO_SCALE * np.sqrt(sub_var)
                except np.linalg.LinAlgError:
                    pass

    elos = base_elo + ELO_SCALE * gamma

    estimates: Dict[str, EloEstimate] = {}
    for idx, pid in enumerate(unique_ids):
        g_count = int(wins[idx] + draws[idx] + losses[idx])
        estimates[pid] = EloEstimate(
            player_id=pid,
            elo=float(elos[idx]),
            elo_std=float(stds[idx]),
            games=g_count,
            wins=int(wins[idx]),
            draws=int(draws[idx]),
            losses=int(losses[idx]),
        )
    return estimates


def apply_fixed_anchors_to_ladder(ladder: EloLadder, fixed_elos: Mapping[str, float]) -> Dict[str, float]:
    """Bind multi-anchor fixed-Elo fitting onto an ``EloLadder`` instance and refit immediately."""
    cleaned: Dict[str, float] = {
        (k if str(k).startswith('bot:') else f'bot:{k}'): float(v)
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
