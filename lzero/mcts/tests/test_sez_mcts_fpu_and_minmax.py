"""Targeted regression tests for BUG-4 (two-player minimax FPU sign inversion)
and BUG-5 (two-player backprop min_max_stats perspective & root exclusion)
across both CTree and PTree SampledEfficientZero MCTS.
"""

import numpy as np
import pytest
import torch
from easydict import EasyDict

from lzero.mcts.ctree.ctree_sampled_efficientzero import ezs_tree as tree_sez_c
from lzero.mcts.ptree import MinMaxStatsList as PtreeMinMaxStatsList
from lzero.mcts.ptree import ptree_sez as tree_sez_p
from lzero.mcts.tree_search.mcts_ctree_sampled import SampledEfficientZeroMCTSCtree
from lzero.mcts.tree_search.mcts_ptree_sampled import SampledEfficientZeroMCTSPtree


def _make_mcts_cfg(num_simulations: int, action_space_size: int = 3, K: int = 3, discount_factor: float = 0.99):
    return EasyDict(
        dict(
            num_simulations=num_simulations,
            discount_factor=discount_factor,
            pb_c_base=19652,
            pb_c_init=1.25,
            root_dirichlet_alpha=0.3,
            root_noise_weight=0.0,
            lstm_horizon_len=5,
            device='cpu',
            env_type='board_games',
            model=dict(
                action_space_size=action_space_size,
                num_of_sampled_actions=K,
                continuous_action_space=False,
                categorical_distribution=False,
                value_support_range=(-1.0, 2.0, 1.0),
                reward_support_range=(-1.0, 2.0, 1.0),
            ),
        )
    )


class _ConstantChildValueModel:
    """Deterministic stub model that tags the root action in latent_state[:, 0, 0, 0]
    and alternates value sign with tree depth (latent_state[:, 0, 0, 1]) so every subtree
    has a consistent zero-sum value equal to ``root_action_q[a_root]`` from root's perspective.
    """

    def __init__(self, root_action_q, logits):
        self.root_action_q = root_action_q
        self.logits = np.asarray(logits, dtype=np.float32)

    def eval(self):
        return self

    def recurrent_inference(self, latent_state, reward_hidden_state, action):
        B = action.shape[0]
        next_latent = latent_state.clone()
        vals = np.zeros(B, dtype=np.float32)
        for i in range(B):
            depth = int(round(float(latent_state[i, 0, 0, 1].item())))
            if depth == 0:
                root_a = int(action[i].item())
                next_latent[i, 0, 0, 0] = float(root_a)
            else:
                root_a = int(round(float(latent_state[i, 0, 0, 0].item())))
            next_depth = depth + 1
            next_latent[i, 0, 0, 1] = float(next_depth)
            q_root = float(self.root_action_q[root_a])
            # Odd depth is opponent's turn (-q_root); even depth is root's turn (+q_root).
            vals[i] = -q_root if (next_depth % 2 == 1) else q_root
        val_t = torch.from_numpy(vals).reshape(B, 1)
        vp_t = torch.zeros(B, 1, dtype=torch.float32)
        pol_t = torch.from_numpy(np.tile(self.logits, (B, 1)))
        return EasyDict(
            latent_state=next_latent,
            value_prefix=vp_t,
            reward_hidden_state=reward_hidden_state,
            value=val_t,
            policy_logits=pol_t,
        )


@pytest.mark.unittest
@pytest.mark.parametrize('backend', ['ctree', 'ptree'])
def test_bug4_and_bug5_two_player_fpu_and_minmax_winning_exploration(backend):
    """In a winning 2-player position where action 0 is good (opp value=-0.4 -> parent Q=+0.4)
    and action 1 is even better (opp value=-0.9 -> parent Q=+0.9), fixing BUG-4 ensures
    unvisited action 1 receives positive parent-perspective FPU (~+0.4) rather than inverted
    negative FPU (-0.4), allowing MCTS to discover and prefer action 1.
    """
    cfg = _make_mcts_cfg(num_simulations=40, action_space_size=3, K=3, discount_factor=1.0)
    # Strong prior on action 0, moderate prior on action 1, tiny on action 2
    logits = [1.5, 0.3, -2.0]
    # Root-perspective Q values: action 0 -> +0.4, action 1 -> +0.9 (best!), action 2 -> -0.5
    model = _ConstantChildValueModel({0: 0.4, 1: 0.9, 2: -0.5}, logits=logits)

    latent_roots = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
    rh_roots = (torch.zeros(1, 1, 4, dtype=torch.float32), torch.zeros(1, 1, 4, dtype=torch.float32))
    legal_actions = [[0, 1, 2]]
    to_play = [1]

    if backend == 'ctree':
        roots = SampledEfficientZeroMCTSCtree.roots(1, legal_actions, 3, 3, False)
        roots.prepare_no_noise([0.0], [logits], to_play)
        mcts = SampledEfficientZeroMCTSCtree(cfg)
        mcts.search(roots, model, latent_roots, rh_roots, to_play)
        sampled = [int(np.asarray(a).reshape(-1)[0]) for a in roots.get_sampled_actions()[0]]
    else:
        roots = SampledEfficientZeroMCTSPtree.roots(1, legal_actions, 3, 3, False)
        roots.prepare_no_noise([0.0], [logits], to_play)
        mcts = SampledEfficientZeroMCTSPtree(cfg)
        mcts.search(roots, model, latent_roots, rh_roots, to_play)
        sampled = [int(np.asarray(a.value).reshape(-1)[0]) for a in roots.get_sampled_actions()[0]]

    visits = dict(zip(sampled, roots.get_distributions()[0]))
    assert visits[1] > visits[0], f'{backend}: expected best action 1 to beat action 0, got {visits}'


@pytest.mark.unittest
@pytest.mark.parametrize('backend', ['ctree', 'ptree'])
def test_bug5_backpropagate_records_parent_perspective_and_skips_root(backend):
    """In 2-player backprop, min_max_stats must record parent-perspective edge Q (-child.value)
    only for non-root edges (i >= 1), never raw child.value or root value.
    """
    discount = 1.0
    if backend == 'ctree':
        roots = tree_sez_c.Roots(1, [[0, 1]], 2, 2, False)
        roots.prepare_no_noise([0.0], [[1.0, 0.0]], [1])
        mm_lst = tree_sez_c.MinMaxStatsList(1)
        mm_lst.set_delta(0.0)
        res = tree_sez_c.ResultsWrapper(1)
        # Traverse 1 step from root -> child (to_play flips 1 -> 2)
        tree_sez_c.batch_traverse(roots, 19652, 1.25, discount, mm_lst, res, [1], False)
        # Child has opponent-perspective value = +0.8 (so parent Q = -0.8, root value = -0.8)
        tree_sez_c.batch_backpropagate(
            1, discount, [0.0], [0.8], [[0.0, 0.0]], mm_lst, res, [0], [2]
        )
        # Root starts at visit_count=0 (ctree expand), after 1 backprop visit_count=1 or 2
        assert roots.get_values()[0] < -0.3, f'expected negative root value, got {roots.get_values()[0]}'
    else:
        roots = tree_sez_p.Roots(1, [[0, 1]], 2, 2, False)
        roots.prepare_no_noise([0.0], [[1.0, 0.0]], [1])
        mm_lst = PtreeMinMaxStatsList(1)
        mm_lst.set_delta(0.0)
        res = tree_sez_p.SearchResults(1)
        tree_sez_p.batch_traverse(roots, 19652, 1.25, discount, mm_lst, res, [1], False)
        tree_sez_p.batch_backpropagate(
            1, discount, [0.0], [0.8], [[0.0, 0.0]], mm_lst, res, [0], [2]
        )
        # Only child edge Q = -0.8 should be in min_max_stats (NOT +0.8 from raw child value or root!)
        mm = mm_lst.stats_lst[0]
        assert np.isclose(mm.minimum, -0.8, atol=1e-5)
        assert np.isclose(mm.maximum, -0.8, atol=1e-5)


@pytest.mark.unittest
def test_bug4_ptree_compute_mean_q_negates_2p_and_preserves_1p():
    """Node.compute_mean_q negates child.value in 2-player mode (to_play in {1, 2})
    and preserves child.value in 1-player mode (to_play == -1).
    """
    for to_play, expected_mean_q in [(1, -0.8), (2, -0.8), (-1, 0.8)]:
        roots = tree_sez_p.Roots(1, [[0, 1]], 2, 2, False)
        roots.prepare_no_noise([0.0], [[1.0, 0.0]], [to_play])
        root = roots.roots[0]
        first_child = root.get_child(root.legal_actions[0])
        first_child.visit_count = 1
        first_child.value_sum = 0.8
        first_child.value_prefix = 0.0
        mean_q = root.compute_mean_q(is_root=1, parent_q=0.0, discount_factor=1.0)
        assert np.isclose(mean_q, expected_mean_q, atol=1e-6), (
            f'to_play={to_play}: got {mean_q}, expected {expected_mean_q}'
        )
