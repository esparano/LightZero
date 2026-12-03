import random
import numpy as np


class GalconPassBot:
    """
    Fixed policy bot for Galcon which always passes
    """

    def __init__(self, env) -> None:
        self.env = env

    def get_action(self) -> int:
        return int(self.env.pass_action)


class GalconRandomBot:
    """
    Random policy bot for Galcon. Takes a random non-pass action.
    Uses a fast native C++ picker on GalconEnv's live SimState when available.
    """

    def __init__(self, env) -> None:
        self.env = env

    def get_action(self) -> int:
        picker = getattr(self.env, '_pick_cpp_bot_action', None)
        if picker is not None:
            act = picker(1, random.getrandbits(63))
            if act >= 0:
                return act
        non_pass_actions = [action for action in self.env.legal_actions if action != self.env.pass_action]
        if len(non_pass_actions) > 0:
            return int(np.random.choice(non_pass_actions))
        return int(self.env.pass_action)


class GalconFixedPolicyBot:
    """
    Deterministic fixed policy bot for Galcon.

    Phase 2 behavior:
        Return the first legal non-pass action if available; otherwise pass.
    Uses a fast native C++ picker on GalconEnv's live SimState when available.
    """

    def __init__(self, env) -> None:
        self.env = env

    def get_action(self) -> int:
        picker = getattr(self.env, '_pick_cpp_bot_action', None)
        if picker is not None:
            act = picker(0)
            if act >= 0:
                return act
        for action in self.env.legal_actions:
            if action != self.env.pass_action:
                return int(action)
        return int(self.env.pass_action)


from zoo.board_games.galcon.envs.cpp_bots import (  # noqa: E402, F401
    CPP_BOT_KINDS,
    CPP_BOT_TYPES,
    GalconCppBot,
    HAS_CPP_BOTS,
)
from zoo.board_games.galcon.envs.mcts_bot import GalconMCTSBot, GalconMCTSSearch  # noqa: E402, F401


# Strength-ordered anchor ladder preferences drawn dynamically from galcon_bot_arena.bots.list_bots().
_PREFERRED_ARENA_ANCHORS = ('random', 'expand', 'sparky', 'waffleopt', 'wafflenn', 'hivemind')


def default_galcon_anchor_bots(include_all: bool = False, env_cfg=None):
    """Return default Galcon anchor bots dynamically from ``galcon_bot_arena``.

    Always puts ``'random'`` first so ``bot:random`` remains the 0.0 Elo origin.
    When ``env_cfg`` matches a canonical ladder in ``galcon-bot-arena/ladders/`` and
    ``include_all=False``, inherits the curated playable bot roster from that canonical
    ladder (``canon.playable_bot_names(curate=True)``) so LightZero stays synced with
    ``galcon-bot-arena``'s deduplicated ladder by default. When ``include_all=True`` (or
    no ladder matches), returns all registered bots in ``galcon_bot_arena.bots.list_bots()``
    except ``'pass'``.
    """
    map_seed = env_cfg.get('map_seed', None) if isinstance(env_cfg, dict) else getattr(env_cfg, 'map_seed', None)
    has_fixed_map_seed = map_seed is not None and int(map_seed) >= 0
    if env_cfg is not None and not include_all and not has_fixed_map_seed:
        try:
            from galcon_bot_arena.ladders import (
                find_ladder_for_config,
                load_canonical_ladder,
                sim_config_from_lightzero_env_cfg,
            )

            matched = find_ladder_for_config(sim_config_from_lightzero_env_cfg(env_cfg))
            if matched is not None:
                canon = load_canonical_ladder(matched)
                bots = canon.playable_bot_names(include_pass=False, include_mcts=True)
                if bots:
                    return bots
        except Exception:
            pass

    try:
        from galcon_bot_arena.bots import list_bots as _arena_list_bots
        avail = [str(b).strip().lower() for b in _arena_list_bots()]
    except Exception:
        avail = []

    if avail:
        avail_set = set(avail)
        ordered = [b for b in _PREFERRED_ARENA_ANCHORS if b in avail_set]
        seen = set(ordered)
        if 'random' in avail_set and 'random' not in seen:
            ordered.insert(0, 'random')
            seen.add('random')
        for b in avail:
            if b not in ('pass', 'random') and b not in seen:
                ordered.append(b)
                seen.add(b)
        if ordered:
            return ordered

    if HAS_CPP_BOTS:
        return ['random', 'expand', 'sparky', 'waffleopt']
    return ['random', 'mcts:16']


class GalconArenaBot:
    """Generic ``GalconEnv`` adapter for any simultaneous-tick ``galcon_bot_arena`` bot.

    Delegates directly to ``galcon_bot_arena.bots.make_bot(bot_type)`` (supporting
    ``wafflenn``, ``wafflenn_main``, ``hivemind``, and any future arena bots) and maps
    the strongest legal ``SendOrder``/``RedirOrder`` back into a LightZero action ID.
    """

    def __init__(self, env, bot_type: str) -> None:
        from galcon_bot_arena.bots import make_bot as _arena_make_bot

        self.env = env
        self.bot_type = str(bot_type).strip().lower()
        self._make_bot = _arena_make_bot
        # Validate eagerly at construction so invalid bot names raise ValueError immediately.
        self._bots = {1: _arena_make_bot(self.bot_type)}
        self._last_step = {}

    def _get_bot(self, player: int, step_count: int):
        bot = self._bots.get(player)
        if bot is None:
            bot = self._make_bot(self.bot_type)
            self._bots[player] = bot
            self._last_step[player] = step_count
            return bot
        prev = self._last_step.get(player, -1)
        if step_count <= prev and hasattr(bot, 'reset'):
            bot.reset()
        self._last_step[player] = step_count
        return bot

    def reset(self) -> None:
        for bot in self._bots.values():
            if hasattr(bot, 'reset'):
                bot.reset()
        self._last_step.clear()

    def get_action(self) -> int:
        from galcon_bot_arena.sim.sim import (
            Fleet as ArenaFleet,
            GalconSim,
            Planet as ArenaPlanet,
            RedirOrder,
            SendOrder,
        )

        env = self.env
        player = int(env.current_player)
        max_x = float(env.grid_max_x)
        max_y = float(env.grid_max_y)

        planet_by_id = {int(p.id): p for p in env.planets}
        fleet_by_id = {int(f.id): f for f in env.fleets}

        arena_planets = [
            ArenaPlanet(
                id=int(p.id),
                owner=int(p.owner),
                ships=float(p.ships),
                x=float(p.x) + max_x,
                y=float(p.y) + max_y,
                production=float(p.production),
                radius=float(p.radius),
            )
            for p in env.planets
        ]
        arena_fleets = [
            ArenaFleet(
                id=int(f.id),
                owner=int(f.owner),
                ships=float(f.ships),
                x=float(f.x) + max_x,
                y=float(f.y) + max_y,
                source=int(f.source),
                target=int(f.target),
                radius=float(f.radius),
            )
            for f in env.fleets
        ]
        step_count = int(getattr(env, '_step_count', 0))
        sim = GalconSim(
            arena_planets,
            arena_fleets,
            width=2.0 * max_x,
            height=2.0 * max_y,
            fleet_speed=float(env.fleet_speed),
            tick_dt=float(env.tick_seconds),
            max_ticks=int(env.max_episode_steps),
            tick=step_count,
            allow_redirect=bool(env.enable_fleet_redirection),
            use_cpp=False,
        )
        bot = self._get_bot(player, step_count)
        orders = bot.act(sim, player)
        if not orders:
            return int(env.pass_action)

        best_action = None
        best_weight = -1.0
        for order in orders:
            if isinstance(order, SendOrder):
                src_p = planet_by_id.get(int(order.src_id))
                dst_p = planet_by_id.get(int(order.dst_id))
                if src_p is None or dst_p is None or src_p.id == dst_p.id:
                    continue
                if int(src_p.owner) != player or not env._can_send_from_planet(src_p):
                    continue
                sx, sy = env._world_to_grid(src_p.x, src_p.y)
                tx, ty = env._world_to_grid(dst_p.x, dst_p.y)
                cell_src = env._planet_at_cell(sx, sy, owner=player)
                cell_dst = env._planet_at_cell(tx, ty)
                if cell_src is None or cell_dst is None or cell_src.id == cell_dst.id:
                    continue
                act = int(env.encode_action(sx, sy, tx, ty, is_redirect=False))
                pct = max(1.0, min(100.0, float(getattr(order, 'percent', 50))))
                weight = float(src_p.ships) * (pct / 100.0)
                if weight > best_weight:
                    best_weight = weight
                    best_action = act
            elif isinstance(order, RedirOrder) and env.enable_fleet_redirection:
                fl = fleet_by_id.get(int(order.fleet_id))
                dst_p = planet_by_id.get(int(order.dst_id))
                if fl is None or dst_p is None or int(fl.owner) != player or int(fl.target) == int(dst_p.id):
                    continue
                sx, sy = env._world_to_grid(fl.x, fl.y)
                tx, ty = env._world_to_grid(dst_p.x, dst_p.y)
                if env._planet_at_cell(tx, ty) is None:
                    continue
                act = int(env.encode_action(sx, sy, tx, ty, is_redirect=True))
                weight = float(fl.ships)
                if weight > best_weight:
                    best_weight = weight
                    best_action = act

        return best_action if best_action is not None else int(env.pass_action)


def build_galcon_bot(env, bot_type: str):
    """Instantiate any built-in or ``galcon_bot_arena`` Galcon bot bound to ``env``.

    Supports:
    - Rule / search bots: ``'random'``, ``'fixed'``, ``'pass'``, ``'mcts'``, ``'mcts:<sims>'``
    - Custom C++ bot ports: ``'waffle'``, ``'waffleopt'``, ``'sparky'``, ``'sparkyn'``,
      ``'greedy'``, ``'expand'``, ``'pressure'``, ``'arcade'``, ``'counter'``
    - Any registered ``galcon_bot_arena`` bot via ``make_bot()`` (e.g. ``'wafflenn'``,
      ``'wafflenn_main'``, ``'hivemind'``)
    """
    key = str(bot_type).strip().lower()
    if key == 'random':
        return GalconRandomBot(env)
    if key == 'fixed':
        return GalconFixedPolicyBot(env)
    if key == 'pass':
        return GalconPassBot(env)
    if key == 'mcts':
        return GalconMCTSBot(env)
    if key.startswith('mcts:') or (key.startswith('mcts') and key[4:].isdigit()):
        sims_str = key.split(':', 1)[1] if ':' in key else key[4:]
        if not sims_str.isdigit() or int(sims_str) < 1:
            raise ValueError(f'Invalid Galcon MCTS bot_type: {bot_type!r} (expected mcts or mcts:<sims>)')
        return GalconMCTSBot(env, num_simulations=int(sims_str))
    if key in CPP_BOT_KINDS:
        return GalconCppBot(env, bot_type=key)
    try:
        return GalconArenaBot(env, bot_type=key)
    except Exception as exc:
        raise ValueError(f'Unsupported Galcon bot_action_type: {bot_type!r}') from exc
