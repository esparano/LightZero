"""Unified CLI for the decoupled actor-learner-evaluator split (no Ray).

Usage examples:
    python3 -m lzero.entry.async_split learner --config zoo/board_games/galcon/config/galcon_sez_sp_mode_config_SIMPLE.py --run-dir data_sez/galcon_async_run1
    python3 -m lzero.entry.async_split actor --config ... --run-dir data_sez/galcon_async_run1 --actor-id actor_0 --device cpu
    python3 -m lzero.entry.async_split evaluator --config ... --run-dir data_sez/galcon_async_run1 --device cpu --n-episode 20
    python3 -m lzero.entry.async_split evaluator --config ... --run-dir data_sez/galcon_async_run1 --eval-mode elo_ladder --elo-games-per-opponent 10
    python3 -m lzero.entry.async_split launch --config ... --run-dir data_sez/galcon_async_run1 --num-actors 2 --eval-mode elo_ladder
    python3 -m lzero.entry.async_split tournament --config ... --ckpt-dir data_sez/galcon_async_run1/ckpt --games-per-pair 10
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ditk import logging

from .actor import SelfPlayActor
from .evaluator import AsyncEvaluator
from .io_utils import (
    AsyncSplitDirs,
    detect_existing_run_artifacts,
    find_latest_checkpoint,
    load_config_from_py,
)
from .learner import AsyncLearner
from .tournament import (
    CheckpointSpec,
    OfflineTournament,
    discover_checkpoints_in_dir,
    parse_checkpoint_spec,
)

DEFAULT_GALCON_CONFIG = 'zoo/board_games/galcon/config/galcon_sez_sp_mode_config_SIMPLE.py'
_THREAD_ENV_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


def _resolve_run_dir(run_dir: Optional[str], cfg) -> str:
    return run_dir if run_dir else str(cfg.exp_name)


def _compute_default_worker_threads(
    num_actors: int,
    include_evaluator: bool = True,
    cpu_count: Optional[int] = None,
) -> int:
    """Choose a conservative per-worker BLAS/OpenMP thread cap so multi-actor runs
    do not oversubscribe CPU cores when OMP_NUM_THREADS is unset.
    """
    cpus = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    total_workers = max(1, max(0, int(num_actors)) + (1 if include_evaluator else 0) + 1)
    return max(1, min(4, cpus // total_workers))


def _build_worker_env(
    num_actors: int,
    include_evaluator: bool = True,
    worker_threads: Optional[int] = None,
    base_env: Optional[Mapping[str, str]] = None,
    cpu_count: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict[str, str]:
    """Build subprocess env with sensible default OpenMP/BLAS thread caps and CUDA isolation.

    - If ``worker_threads`` is explicitly provided (> 0), it overrides all thread vars.
    - Otherwise, any variable already present in ``base_env`` is preserved, and missing
      ones default to ``_compute_default_worker_threads(...)``.
    - If ``device == 'cpu'``, sets ``CUDA_VISIBLE_DEVICES=''`` so CPU-only worker processes
      never lazily initialize a CUDA context or consume GPU VRAM.
    """
    env = dict(os.environ if base_env is None else base_env)
    if worker_threads is not None:
        if int(worker_threads) <= 0:
            raise ValueError(f'worker_threads must be >= 1, got {worker_threads}')
        val = str(int(worker_threads))
        for var in _THREAD_ENV_VARS:
            env[var] = val
    else:
        default_val = str(
            _compute_default_worker_threads(
                num_actors=num_actors,
                include_evaluator=include_evaluator,
                cpu_count=cpu_count,
            )
        )
        for var in _THREAD_ENV_VARS:
            env.setdefault(var, default_val)
    if device is not None and str(device).strip().lower() == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
    return env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m lzero.entry.async_split',
        description='Lightweight decoupled actor-learner-evaluator split for LightZero (no Ray).',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    # --- actor ---
    p_actor = sub.add_parser('actor', help='Run a standalone self-play actor worker.')
    p_actor.add_argument('--config', default=DEFAULT_GALCON_CONFIG, help='Path to LightZero Python config.')
    p_actor.add_argument('--run-dir', default=None, help='Shared run directory (defaults to cfg.exp_name).')
    p_actor.add_argument('--actor-id', default='actor_0', help='Unique actor identifier.')
    p_actor.add_argument('--seed', type=int, default=0, help='Random seed for this actor.')
    p_actor.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'auto'], help='Inference device.')
    p_actor.add_argument('--env-num', type=int, default=None, help='Override collector_env_num.')
    p_actor.add_argument('--n-episode', type=int, default=None, help='Override episodes per collect batch.')
    p_actor.add_argument('--num-simulations', type=int, default=None, help='Override MCTS num_simulations.')
    p_actor.add_argument('--env-manager', default=None, choices=['base', 'subprocess'], help='Override env_manager type.')
    p_actor.add_argument('--weight-sync-interval', type=int, default=1, help='Sync weights every N batches.')
    p_actor.add_argument('--wait-for-initial-weights', action='store_true', help='Wait for learner weights before collecting.')
    p_actor.add_argument('--poll-interval', type=float, default=0.5, help='Polling interval (seconds) when waiting.')
    p_actor.add_argument('--max-batches', type=int, default=None, help='Stop after N collect batches.')
    p_actor.add_argument('--max-episodes', type=int, default=None, help='Stop after N completed episodes.')
    p_actor.add_argument('--enable-tb', action='store_true', help='Enable per-actor TensorBoard logging.')

    # --- learner ---
    p_learner = sub.add_parser('learner', help='Run the standalone replay-buffer + training learner worker.')
    p_learner.add_argument('--config', default=DEFAULT_GALCON_CONFIG, help='Path to LightZero Python config.')
    p_learner.add_argument('--run-dir', default=None, help='Shared run directory (defaults to cfg.exp_name).')
    p_learner.add_argument('--seed', type=int, default=0, help='Random seed.')
    p_learner.add_argument('--device', default='auto', choices=['cpu', 'cuda', 'auto'], help='Training device.')
    p_learner.add_argument('--model-path', default=None, help='Optional pretrained checkpoint path (or specific checkpoint to resume from with --resume).')
    p_learner.add_argument(
        '--resume',
        action='store_true',
        help='Resume an existing run in --run-dir, restoring checkpoint, counters, and saved replay buffer.',
    )
    p_learner.add_argument(
        '--overwrite',
        action='store_true',
        help='Allow starting a fresh run inside a --run-dir that already contains checkpoints/logs.',
    )
    p_learner.add_argument(
        '--no-persist-buffer',
        action='store_true',
        help='Disable saving/restoring replay_buffer.pkl on graceful shutdown and --resume.',
    )
    p_learner.add_argument('--publish-every', type=int, default=25, help='Publish latest_weights.pt every N updates.')
    p_learner.add_argument('--save-ckpt-every', type=int, default=1000, help='Save iteration checkpoint every N updates (0 disables).')
    p_learner.add_argument(
        '--max-replay-ratio',
        type=float,
        default=0.5,
        help='Max gradient updates per raw ingested transition (<= 0 disables throttling).',
    )
    p_learner.add_argument('--min-transitions', type=int, default=None, help='Minimum sampleable transitions before training.')
    p_learner.add_argument('--poll-interval', type=float, default=0.25, help='Polling interval (seconds) when idle.')
    p_learner.add_argument('--max-train-iter', type=int, default=int(1e10), help='Stop after N learner updates.')
    p_learner.add_argument('--max-env-step', type=int, default=int(1e10), help='Stop after N ingested env steps.')
    p_learner.add_argument('--max-idle-seconds', type=float, default=None, help='Optional idle timeout before exiting.')
    p_learner.add_argument('--archive-segments', action='store_true', help='Move consumed segments to segments/processed/ instead of deleting.')
    p_learner.add_argument('--no-bg-reader', action='store_true', help='Disable background disk reader thread.')
    p_learner.add_argument(
        '--prefetch-workers',
        type=int,
        default=0,
        help='Number of background replay-buffer batch prefetch worker threads (0 disables).',
    )
    p_learner.add_argument(
        '--prefetch-queue-size',
        type=int,
        default=None,
        help='Max queued prefetched batches (defaults to max(2, prefetch_workers * 2)).',
    )
    p_learner.add_argument(
        '--compile-mode',
        default='reduce-overhead',
        choices=['none', 'default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'],
        help=(
            'torch.compile mode for the discrete learn forward+loss step on CUDA '
            "(default: 'reduce-overhead' for Inductor + CUDA Graphs; pass 'none' to run eager)."
        ),
    )

    # --- evaluator ---
    p_eval = sub.add_parser('evaluator', help='Run the standalone async evaluator worker.')
    p_eval.add_argument('--config', default=DEFAULT_GALCON_CONFIG, help='Path to LightZero Python config.')
    p_eval.add_argument('--run-dir', default=None, help='Shared run directory (defaults to cfg.exp_name).')
    p_eval.add_argument('--seed', type=int, default=0, help='Random seed.')
    p_eval.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'auto'], help='Evaluation device.')
    p_eval.add_argument('--env-num', type=int, default=None, help='Override evaluator_env_num.')
    p_eval.add_argument('--n-episode', type=int, default=None, help='Override n_evaluator_episode (e.g. 20).')
    p_eval.add_argument(
        '--bot-action-type',
        default=None,
        help='Override opponent bot type (e.g. random, pass, fixed, mcts).',
    )
    p_eval.add_argument('--num-simulations', type=int, default=None, help='Override MCTS num_simulations.')
    p_eval.add_argument('--env-manager', default=None, choices=['base', 'subprocess'], help='Override env_manager type.')
    p_eval.add_argument('--min-iter-gap', type=int, default=0, help='Minimum learner iterations between evaluations.')
    p_eval.add_argument('--poll-interval', type=float, default=2.0, help='Polling interval (seconds) for new weights.')
    p_eval.add_argument('--max-evals', type=int, default=None, help='Stop after N evaluations.')
    p_eval.add_argument('--max-idle-seconds', type=float, default=None, help='Optional idle timeout before exiting.')
    p_eval.add_argument(
        '--resume',
        action='store_true',
        help='Resume evaluator state (best return, Elo ladder, and last evaluated iteration) from --run-dir.',
    )
    p_eval.add_argument(
        '--eval-mode',
        default='bot',
        choices=['bot', 'elo_ladder', 'both'],
        help="Evaluation mode: 'bot' (standard bot eval), 'elo_ladder' (Bradley-Terry checkpoint ladder), or 'both'.",
    )
    p_eval.add_argument(
        '--elo-games-per-opponent',
        type=int,
        default=10,
        help='Paired games per ladder opponent in elo_ladder/both mode (even number recommended).',
    )
    p_eval.add_argument(
        '--elo-opponents-per-eval',
        type=int,
        default=4,
        help='Max active ladder rungs played per evaluated checkpoint.',
    )
    p_eval.add_argument(
        '--elo-max-ladder-size',
        type=int,
        default=10,
        help='Max active checkpoint rungs retained in the ladder before pruning crowded middle rungs.',
    )
    p_eval.add_argument(
        '--elo-promotion-win-rate',
        type=float,
        default=0.55,
        help='Head-to-head score threshold vs current champion to promote a checkpoint to the ladder.',
    )
    p_eval.add_argument(
        '--elo-promotion-margin',
        type=float,
        default=50.0,
        help='Fitted Elo gain over current champion that also triggers ladder promotion.',
    )
    p_eval.add_argument(
        '--elo-periodic-promote-every',
        type=int,
        default=0,
        help='Optional periodic promotion fallback every N evals (0 disables; strength-gated only).',
    )
    p_eval.add_argument(
        '--elo-anchor-bots',
        default='auto',
        help=(
            "Comma-separated anchor bots, 'auto' (calibrated playable bot roster from the "
            "ruleset-matched galcon-bot-arena/ladders/ canonical ladder, falling back to "
            "registered galcon_bot_arena bots), or 'all' (all registered galcon_bot_arena "
            "bots except 'pass'; first is pinned to 0.0 Elo)."
        ),
    )
    p_eval.add_argument(
        '--elo-prior-draws',
        type=float,
        default=0.1,
        help='Per-pair virtual draw prior for Bradley-Terry MLE (keeps 100%/0% sweeps finite).',
    )
    p_eval.add_argument(
        '--elo-benchmark-pool',
        default='auto',
        help=(
            "Calibrated fixed-anchor ladder/pool JSON path, 'auto' (auto-load ruleset-matched "
            "galcon-bot-arena/ladders/ canonical ladder, falling back to benchmark_pool.json "
            "to prevent anchor Elo drift), or 'none' (pin only bot:random=0.0)."
        ),
    )

    # --- tournament ---
    p_tourn = sub.add_parser(
        'tournament',
        help='Run a standalone offline Bradley-Terry Elo tournament over saved checkpoints.',
    )
    p_tourn.add_argument('--config', default=DEFAULT_GALCON_CONFIG, help='Default LightZero Python config.')
    p_tourn.add_argument(
        '--ckpt-dir',
        action='append',
        default=[],
        help='Checkpoint directory containing iteration_<N>.pth.tar files (repeatable).',
    )
    p_tourn.add_argument(
        '--checkpoints',
        nargs='*',
        default=[],
        help='Explicit checkpoint specs: path, label=path, or label=path@config.py (globs supported).',
    )
    p_tourn.add_argument(
        '--every-n',
        type=int,
        default=1,
        help='When scanning --ckpt-dir, take every Nth checkpoint (always keeps first and last).',
    )
    p_tourn.add_argument(
        '--max-checkpoints',
        type=int,
        default=None,
        help='When scanning --ckpt-dir, cap to at most K evenly spaced checkpoints.',
    )
    p_tourn.add_argument(
        '--anchor-bots',
        default='auto',
        help=(
            "Comma-separated anchor bots, 'auto' (calibrated playable bot roster from the "
            "ruleset-matched galcon-bot-arena/ladders/ canonical ladder, falling back to "
            "registered galcon_bot_arena bots), or 'all' (all registered galcon_bot_arena "
            "bots except 'pass'; first is pinned to 0.0 Elo)."
        ),
    )
    p_tourn.add_argument(
        '--mode',
        default='ladder',
        choices=['ladder', 'round_robin'],
        help="Tournament schedule: 'ladder' (chronological chain + Swiss rounds) or 'round_robin'.",
    )
    p_tourn.add_argument(
        '--num-rounds',
        type=int,
        default=6,
        help='Total rounds for ladder/Swiss mode (Round 1 = chronological chain, Rounds 2+ = nearest-Elo Swiss).',
    )
    p_tourn.add_argument(
        '--games-per-pair',
        type=int,
        default=10,
        help='Paired games per head-to-head match (even number recommended).',
    )
    p_tourn.add_argument(
        '--output-dir',
        default=None,
        help='Directory to write tournament_state.json (and optional TensorBoard curve).',
    )
    p_tourn.add_argument('--seed', type=int, default=0, help='Base random seed.')
    p_tourn.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'auto'], help='Inference device.')
    p_tourn.add_argument('--env-num', type=int, default=None, help='Parallel environments for batched MCTS.')
    p_tourn.add_argument('--num-simulations', type=int, default=None, help='Override MCTS num_simulations.')
    p_tourn.add_argument('--prior-draws', type=float, default=0.1, help='Bradley-Terry per-pair virtual draw prior.')
    p_tourn.add_argument(
        '--benchmark-pool',
        default='auto',
        help=(
            "Calibrated fixed-anchor ladder/pool JSON path, 'auto' (auto-load ruleset-matched "
            "galcon-bot-arena/ladders/ canonical ladder, falling back to benchmark_pool.json), "
            "or 'none' (pin only bot:random=0.0)."
        ),
    )
    p_tourn.add_argument(
        '--resume',
        action='store_true',
        help='Resume an existing tournament in --output-dir without replaying finished pairs.',
    )
    p_tourn.add_argument(
        '--write-tb',
        action='store_true',
        help='Write checkpoint Elo vs train_iter curve to <output-dir>/tb.',
    )

    # --- launch ---
    p_launch = sub.add_parser('launch', help='Launch local learner + N actors + evaluator as OS subprocesses.')
    p_launch.add_argument('--config', default=DEFAULT_GALCON_CONFIG, help='Path to LightZero Python config.')
    p_launch.add_argument('--run-dir', default=None, help='Shared run directory (defaults to cfg.exp_name).')
    p_launch.add_argument('--seed', type=int, default=0, help='Base seed (actors use seed + 100 + i).')
    p_launch.add_argument('--num-actors', type=int, default=2, help='Number of self-play actor processes.')
    p_launch.add_argument('--actor-device', default='cpu', choices=['cpu', 'cuda', 'auto'])
    p_launch.add_argument(
        '--actor-env-num',
        type=int,
        default=32,
        help='Override collector_env_num for self-play actors (default: 32).',
    )
    p_launch.add_argument(
        '--actor-n-episode',
        type=int,
        default=None,
        help='Override n_episode for self-play actors (defaults to --actor-env-num when omitted).',
    )
    p_launch.add_argument(
        '--num-gpu-actors',
        type=int,
        default=0,
        help='Number of additional CUDA self-play actor processes for hybrid CPU+GPU actor setups.',
    )
    p_launch.add_argument(
        '--gpu-actor-env-num',
        type=int,
        default=None,
        help='Override collector_env_num for --num-gpu-actors (e.g. 64; falls back to --actor-env-num, default 32).',
    )
    p_launch.add_argument(
        '--gpu-actor-n-episode',
        type=int,
        default=None,
        help='Override n_episode for --num-gpu-actors (defaults to --gpu-actor-env-num when set, else --actor-n-episode).',
    )
    p_launch.add_argument('--learner-device', default='auto', choices=['cpu', 'cuda', 'auto'])
    p_launch.add_argument('--model-path', default=None)
    p_launch.add_argument(
        '--resume',
        action='store_true',
        help='Resume an existing run in --run-dir (restores latest checkpoint, counters, evaluator state, and saved replay buffer).',
    )
    p_launch.add_argument(
        '--overwrite',
        action='store_true',
        help='Allow launching a fresh run inside a --run-dir that already contains checkpoints/logs.',
    )
    p_launch.add_argument(
        '--no-persist-buffer',
        action='store_true',
        help='Disable saving/restoring replay_buffer.pkl on learner graceful shutdown and --resume.',
    )
    p_launch.add_argument('--publish-every', type=int, default=25)
    p_launch.add_argument('--save-ckpt-every', type=int, default=1000)
    p_launch.add_argument('--max-replay-ratio', type=float, default=0.5)
    p_launch.add_argument('--min-transitions', type=int, default=None)
    p_launch.add_argument('--max-train-iter', type=int, default=int(1e10))
    p_launch.add_argument('--eval-device', default='cpu', choices=['cpu', 'cuda', 'auto'])
    p_launch.add_argument('--eval-env-num', type=int, default=None)
    p_launch.add_argument('--eval-n-episode', type=int, default=None)
    p_launch.add_argument('--eval-bot', default=None)
    p_launch.add_argument('--eval-mode', default='bot', choices=['bot', 'elo_ladder', 'both'])
    p_launch.add_argument('--elo-games-per-opponent', type=int, default=10)
    p_launch.add_argument('--elo-opponents-per-eval', type=int, default=4)
    p_launch.add_argument('--elo-max-ladder-size', type=int, default=10)
    p_launch.add_argument('--elo-promotion-win-rate', type=float, default=0.55)
    p_launch.add_argument('--elo-promotion-margin', type=float, default=50.0)
    p_launch.add_argument('--elo-periodic-promote-every', type=int, default=0)
    p_launch.add_argument('--elo-anchor-bots', default='auto')
    p_launch.add_argument('--elo-prior-draws', type=float, default=0.1)
    p_launch.add_argument('--elo-benchmark-pool', default='auto')
    p_launch.add_argument('--eval-min-iter-gap', type=int, default=500)
    p_launch.add_argument('--no-evaluator', action='store_true')
    p_launch.add_argument('--env-manager', default=None, choices=['base', 'subprocess'])
    p_launch.add_argument(
        '--prefetch-workers',
        type=int,
        default=0,
        help='Number of background replay-buffer batch prefetch worker threads on learner (0 disables).',
    )
    p_launch.add_argument(
        '--prefetch-queue-size',
        type=int,
        default=None,
        help='Max queued prefetched batches on learner (defaults to max(2, prefetch_workers * 2)).',
    )
    p_launch.add_argument(
        '--compile-mode',
        default='reduce-overhead',
        choices=['none', 'default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'],
        help=(
            'torch.compile mode for the learner discrete forward+loss step on CUDA '
            "(default: 'reduce-overhead' for Inductor + CUDA Graphs; pass 'none' to run eager)."
        ),
    )
    p_launch.add_argument(
        '--worker-threads',
        type=int,
        default=None,
        help=(
            'Per-worker OMP/MKL/OPENBLAS thread cap. When omitted, respects existing '
            'OMP/MKL/OPENBLAS env vars and defaults unset ones to min(4, max(1, cpus // total_workers)).'
        ),
    )

    return parser


def _stat_signature(path: Path) -> Optional[Tuple[int, int, int]]:
    """Return ``(st_ino, st_mtime_ns, st_size)`` for ``path``, or ``None`` if absent."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))


def _wait_for_learner_weights_refresh(
    weights_path: Path,
    prev_sig: Optional[Tuple[int, int, int]],
    learner_proc: subprocess.Popen,
    stop_check: Callable[[], bool],
    timeout_sec: float = 120.0,
    poll_interval: float = 0.1,
) -> Tuple[bool, Optional[int]]:
    """Wait until the learner publishes a fresh ``latest_weights.pt`` after startup/resume.

    Prevents actors and evaluator from racing against a stale pre-restart weights file
    or pre-rollback ``evaluator_state.json``. Returns ``(ready, learner_exit_code)``.
    """
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while not stop_check():
        rc = learner_proc.poll()
        if rc is not None:
            return False, rc
        cur_sig = _stat_signature(weights_path)
        if cur_sig is not None and cur_sig != prev_sig:
            return True, None
        if time.monotonic() >= deadline:
            logging.warning(
                f'[Launcher] Timed out after {timeout_sec:.0f}s waiting for learner to refresh '
                f'{weights_path}; proceeding to start workers.'
            )
            return True, None
        time.sleep(poll_interval)
    return False, 0


def _run_launch(args: argparse.Namespace) -> int:
    main_cfg, _ = load_config_from_py(args.config)
    run_dir = _resolve_run_dir(args.run_dir, main_cfg)
    dirs = AsyncSplitDirs.from_root(run_dir)

    if args.resume:
        if args.model_path:
            if not Path(args.model_path).is_file():
                raise FileNotFoundError(
                    f'Cannot --resume: specified checkpoint does not exist: {args.model_path}'
                )
        else:
            latest_ckpt = find_latest_checkpoint(dirs.ckpt_dir)
            if latest_ckpt is None:
                raise FileNotFoundError(
                    f"Cannot --resume: no 'iteration_<N>.pth.tar' checkpoint found in '{dirs.ckpt_dir}'."
                )
    elif not args.overwrite:
        existing_artifacts = detect_existing_run_artifacts(dirs)
        if existing_artifacts:
            summary = ', '.join(existing_artifacts)
            raise FileExistsError(
                f"Run directory '{dirs.root_dir}' already contains existing run artifacts "
                f'({summary}). Pass --resume to continue this run, choose a new --run-dir, '
                'or pass --overwrite to start fresh in this directory.'
            )

    dirs.ensure_exists()
    proc_log_dir = dirs.log_dir / 'procs'
    proc_log_dir.mkdir(parents=True, exist_ok=True)

    num_std_actors = max(0, int(args.num_actors))
    num_gpu_actors = max(0, int(getattr(args, 'num_gpu_actors', 0) or 0))
    worker_env = _build_worker_env(
        num_actors=num_std_actors + num_gpu_actors,
        include_evaluator=not bool(args.no_evaluator),
        worker_threads=args.worker_threads,
    )
    logging.info(
        f'[Launcher] Worker thread env: '
        f'OMP_NUM_THREADS={worker_env["OMP_NUM_THREADS"]}, '
        f'MKL_NUM_THREADS={worker_env["MKL_NUM_THREADS"]}, '
        f'OPENBLAS_NUM_THREADS={worker_env["OPENBLAS_NUM_THREADS"]}'
    )

    base_cmd = [sys.executable, '-m', 'lzero.entry.async_split']
    procs: List[Tuple[str, subprocess.Popen, object]] = []

    def _spawn(name: str, cmd: List[str], device: Optional[str] = None) -> subprocess.Popen:
        log_mode = 'a' if args.resume else 'w'
        log_file = open(proc_log_dir / f'{name}.log', log_mode, encoding='utf-8')
        if args.resume:
            ts = time.strftime('%Y-%m-%d %H:%M:%S')
            log_file.write(f'\n=== [Launcher] Resumed {name} at {ts} ===\n')
            log_file.flush()
        proc_env = dict(worker_env)
        if device is not None and str(device).strip().lower() == 'cpu':
            proc_env['CUDA_VISIBLE_DEVICES'] = ''
        logging.info(f'[Launcher] Starting {name}: {" ".join(cmd)}')
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=proc_env)
        procs.append((name, proc, log_file))
        return proc

    learner_cmd = base_cmd + [
        'learner',
        '--config', args.config,
        '--run-dir', str(dirs.root_dir),
        '--seed', str(args.seed),
        '--device', args.learner_device,
        '--publish-every', str(args.publish_every),
        '--save-ckpt-every', str(args.save_ckpt_every),
        '--max-replay-ratio', str(args.max_replay_ratio),
        '--max-train-iter', str(args.max_train_iter),
    ]
    if args.model_path:
        learner_cmd += ['--model-path', args.model_path]
    if args.resume:
        learner_cmd += ['--resume']
    if args.overwrite:
        learner_cmd += ['--overwrite']
    if args.no_persist_buffer:
        learner_cmd += ['--no-persist-buffer']
    if args.min_transitions is not None:
        learner_cmd += ['--min-transitions', str(args.min_transitions)]
    if args.prefetch_workers and int(args.prefetch_workers) > 0:
        learner_cmd += ['--prefetch-workers', str(args.prefetch_workers)]
    if args.prefetch_queue_size is not None:
        learner_cmd += ['--prefetch-queue-size', str(args.prefetch_queue_size)]
    if getattr(args, 'compile_mode', None):
        learner_cmd += ['--compile-mode', str(args.compile_mode)]

    stop_requested = False

    def _handle_signal(*_a):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    exit_code = 0
    try:
        prev_weights_sig = _stat_signature(dirs.latest_weights_path)
        learner_proc = _spawn('learner', learner_cmd, device=args.learner_device)

        # When resuming (or overwriting a directory that already has latest_weights.pt),
        # wait for the learner to validate checkpoints, reconcile TensorBoard/evaluator
        # state, and publish fresh weights before starting actors and evaluator.
        if args.resume or prev_weights_sig is not None:
            logging.info(
                f'[Launcher] Waiting for learner to publish reconciled weights to {dirs.latest_weights_path}...'
            )
            ready, early_rc = _wait_for_learner_weights_refresh(
                weights_path=dirs.latest_weights_path,
                prev_sig=prev_weights_sig,
                learner_proc=learner_proc,
                stop_check=lambda: stop_requested,
            )
            if not ready:
                if early_rc is not None and early_rc != 0:
                    logging.error(
                        f'[Launcher] Learner exited early with code {early_rc} during startup; '
                        f'see {proc_log_dir / "learner.log"} for details.'
                    )
                exit_code = int(early_rc or 0)
                return exit_code

        std_n_episode = (
            args.actor_n_episode
            if args.actor_n_episode is not None
            else args.actor_env_num
        )
        for i in range(num_std_actors):
            actor_cmd = base_cmd + [
                'actor',
                '--config', args.config,
                '--run-dir', str(dirs.root_dir),
                '--actor-id', f'actor_{i}',
                '--seed', str(args.seed + 100 + i),
                '--device', args.actor_device,
                '--wait-for-initial-weights',
            ]
            if args.actor_env_num is not None:
                actor_cmd += ['--env-num', str(args.actor_env_num)]
            if std_n_episode is not None:
                actor_cmd += ['--n-episode', str(std_n_episode)]
            if args.env_manager is not None:
                actor_cmd += ['--env-manager', args.env_manager]
            _spawn(f'actor_{i}', actor_cmd, device=args.actor_device)

        gpu_env_num = (
            args.gpu_actor_env_num
            if getattr(args, 'gpu_actor_env_num', None) is not None
            else args.actor_env_num
        )
        gpu_n_episode = (
            args.gpu_actor_n_episode
            if getattr(args, 'gpu_actor_n_episode', None) is not None
            else (
                args.gpu_actor_env_num
                if getattr(args, 'gpu_actor_env_num', None) is not None
                else std_n_episode
            )
        )
        for j in range(num_gpu_actors):
            gpu_actor_cmd = base_cmd + [
                'actor',
                '--config', args.config,
                '--run-dir', str(dirs.root_dir),
                '--actor-id', f'gpu_actor_{j}',
                '--seed', str(args.seed + 500 + j),
                '--device', 'cuda',
                '--wait-for-initial-weights',
            ]
            if gpu_env_num is not None:
                gpu_actor_cmd += ['--env-num', str(gpu_env_num)]
            if gpu_n_episode is not None:
                gpu_actor_cmd += ['--n-episode', str(gpu_n_episode)]
            if args.env_manager is not None:
                gpu_actor_cmd += ['--env-manager', args.env_manager]
            _spawn(f'gpu_actor_{j}', gpu_actor_cmd, device='cuda')

        if not args.no_evaluator:
            eval_cmd = base_cmd + [
                'evaluator',
                '--config', args.config,
                '--run-dir', str(dirs.root_dir),
                '--seed', str(args.seed + 1000),
                '--device', args.eval_device,
                '--min-iter-gap', str(args.eval_min_iter_gap),
            ]
            if args.resume:
                eval_cmd += ['--resume']
            if args.eval_env_num is not None:
                eval_cmd += ['--env-num', str(args.eval_env_num)]
            if args.eval_n_episode is not None:
                eval_cmd += ['--n-episode', str(args.eval_n_episode)]
            if args.eval_bot is not None:
                eval_cmd += ['--bot-action-type', args.eval_bot]
            if args.eval_mode != 'bot':
                eval_cmd += [
                    '--eval-mode', args.eval_mode,
                    '--elo-games-per-opponent', str(args.elo_games_per_opponent),
                    '--elo-opponents-per-eval', str(args.elo_opponents_per_eval),
                    '--elo-max-ladder-size', str(args.elo_max_ladder_size),
                    '--elo-promotion-win-rate', str(args.elo_promotion_win_rate),
                    '--elo-promotion-margin', str(args.elo_promotion_margin),
                    '--elo-periodic-promote-every', str(args.elo_periodic_promote_every),
                    '--elo-anchor-bots', str(args.elo_anchor_bots),
                    '--elo-prior-draws', str(args.elo_prior_draws),
                    '--elo-benchmark-pool', str(args.elo_benchmark_pool),
                ]
            if args.env_manager is not None:
                eval_cmd += ['--env-manager', args.env_manager]
            _spawn('evaluator', eval_cmd, device=args.eval_device)

        while not stop_requested:
            rc = learner_proc.poll()
            if rc is not None:
                exit_code = rc
                logging.info(f'[Launcher] Learner exited with code {rc}; shutting down workers.')
                break
            time.sleep(0.5)
    finally:
        for name, proc, _ in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        deadline = time.time() + 30.0
        for name, proc, log_file in procs:
            remaining = max(0.0, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                logging.warning(f'[Launcher] Killing unresponsive worker {name}')
                proc.kill()
            finally:
                log_file.close()

    return exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == 'launch':
        return _run_launch(args)

    main_cfg, create_cfg = load_config_from_py(args.config)
    run_dir = _resolve_run_dir(getattr(args, 'run_dir', None), main_cfg)

    if args.command == 'actor':
        actor = SelfPlayActor(
            input_cfg=(main_cfg, create_cfg),
            run_dir=run_dir,
            actor_id=args.actor_id,
            seed=args.seed,
            device=args.device,
            collector_env_num=args.env_num,
            n_episode=args.n_episode,
            num_simulations=args.num_simulations,
            env_manager_type=args.env_manager,
            weight_sync_interval=args.weight_sync_interval,
            wait_for_initial_weights=args.wait_for_initial_weights,
            poll_interval=args.poll_interval,
            enable_tb=args.enable_tb,
        )
        actor.run(max_batches=args.max_batches, max_episodes=args.max_episodes)
        return 0

    if args.command == 'learner':
        max_rr = args.max_replay_ratio if args.max_replay_ratio and args.max_replay_ratio > 0 else None
        learner = AsyncLearner(
            input_cfg=(main_cfg, create_cfg),
            run_dir=run_dir,
            seed=args.seed,
            device=args.device,
            model_path=args.model_path,
            resume=args.resume,
            overwrite=args.overwrite,
            persist_replay_buffer=not args.no_persist_buffer,
            publish_every_n_updates=args.publish_every,
            save_ckpt_every_n_updates=args.save_ckpt_every,
            max_replay_ratio=max_rr,
            min_transitions=args.min_transitions,
            poll_interval=args.poll_interval,
            archive_segments=args.archive_segments,
            use_bg_reader=not args.no_bg_reader,
            prefetch_workers=args.prefetch_workers,
            prefetch_queue_size=args.prefetch_queue_size,
            compile_mode=args.compile_mode,
        )
        learner.run(
            max_train_iter=args.max_train_iter,
            max_env_step=args.max_env_step,
            max_idle_seconds=args.max_idle_seconds,
        )
        return 0

    if args.command == 'evaluator':
        evaluator = AsyncEvaluator(
            input_cfg=(main_cfg, create_cfg),
            run_dir=run_dir,
            seed=args.seed,
            device=args.device,
            evaluator_env_num=args.env_num,
            n_evaluator_episode=args.n_episode,
            bot_action_type=args.bot_action_type,
            num_simulations=args.num_simulations,
            env_manager_type=args.env_manager,
            min_iter_gap=args.min_iter_gap,
            poll_interval=args.poll_interval,
            resume=args.resume,
            eval_mode=args.eval_mode,
            elo_games_per_opponent=args.elo_games_per_opponent,
            elo_opponents_per_eval=args.elo_opponents_per_eval,
            elo_max_ladder_size=args.elo_max_ladder_size,
            elo_promotion_win_rate=args.elo_promotion_win_rate,
            elo_promotion_margin=args.elo_promotion_margin,
            elo_periodic_promote_every=args.elo_periodic_promote_every,
            elo_anchor_bots=args.elo_anchor_bots,
            elo_prior_draws=args.elo_prior_draws,
            elo_benchmark_pool=args.elo_benchmark_pool,
        )
        evaluator.run(max_evals=args.max_evals, max_idle_seconds=args.max_idle_seconds)
        return 0

    if args.command == 'tournament':
        specs: List[CheckpointSpec] = []
        multi_dir = len(args.ckpt_dir) > 1
        for ckpt_dir in args.ckpt_dir:
            dir_path = Path(ckpt_dir).resolve()
            prefix = dir_path.parent.name if (multi_dir and dir_path.name == 'ckpt') else (
                dir_path.name if multi_dir else None
            )
            specs.extend(
                discover_checkpoints_in_dir(
                    ckpt_dir=dir_path,
                    prefix=prefix,
                    every_n=args.every_n,
                    max_checkpoints=args.max_checkpoints,
                )
            )
        for raw_spec in args.checkpoints:
            specs.extend(parse_checkpoint_spec(raw_spec))

        out_dir = args.output_dir
        if not out_dir:
            if args.ckpt_dir:
                out_dir = str(Path(args.ckpt_dir[0]).resolve().parent / 'elo_tournament')
            else:
                out_dir = str(Path(str(main_cfg.exp_name)) / 'elo_tournament')

        if not specs:
            if not args.resume or not (Path(out_dir).resolve() / 'tournament_state.json').is_file():
                parser.error(
                    'tournament requires at least one checkpoint via --ckpt-dir or --checkpoints '
                    '(or --resume pointing at an --output-dir with an existing tournament_state.json).'
                )

        tournament = OfflineTournament(
            default_input_cfg=(main_cfg, create_cfg),
            checkpoints=specs,
            output_dir=out_dir,
            anchor_bots=args.anchor_bots,
            games_per_pair=args.games_per_pair,
            mode=args.mode,
            num_rounds=args.num_rounds,
            seed=args.seed,
            device=args.device,
            env_num=args.env_num,
            num_simulations=args.num_simulations,
            prior_draws=args.prior_draws,
            benchmark_pool=args.benchmark_pool,
            resume=args.resume,
            write_tb=args.write_tb,
        )
        result = tournament.run()
        print(result['leaderboard_text'])
        return 0

    parser.error(f'Unknown command: {args.command}')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
