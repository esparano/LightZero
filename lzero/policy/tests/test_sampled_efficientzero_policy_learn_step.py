import numpy as np
import pytest
import torch
from easydict import EasyDict

from lzero.mcts.buffer.game_buffer_sampled_efficientzero import SampledEfficientZeroGameBuffer
from lzero.mcts.buffer.game_segment import GameSegment
from lzero.policy.sampled_efficientzero import SampledEfficientZeroPolicy


def _make_test_policy_and_buffer_cfg(grid_h=4, grid_w=4, channels=8, num_sampled_actions=4):
    action_space_size = grid_h * grid_w * grid_h * grid_w + 1
    cfg = SampledEfficientZeroPolicy.default_config()

    custom_cfg = dict(
        model=dict(
            model_type='conv',
            observation_shape=(channels, grid_h, grid_w),
            image_channel=channels,
            frame_stack_num=1,
            action_space_size=action_space_size,
            continuous_action_space=False,
            num_of_sampled_actions=num_sampled_actions,
            downsample=False,
            self_supervised_learning_loss=True,
            num_res_blocks=1,
            num_channels=8,
            lstm_hidden_size=16,
            reward_head_channels=4,
            value_head_channels=4,
            policy_head_channels=4,
            reward_head_hidden_channels=[16],
            value_head_hidden_channels=[16],
            policy_head_hidden_channels=[16],
            categorical_distribution=True,
            reward_support_range=(-1.0, 2.0, 1.0),
            value_support_range=(-1.0, 2.0, 1.0),
            discrete_action_encoding_type='one_hot',
            norm_type='BN',
            embed_actions=True,
            embedded_action_dim=8,
        ),
        cuda=False,
        device='cpu',
        env_type='board_games',
        action_type='varied_action_space',
        battle_mode='self_play_mode',
        mcts_ctree=False,
        use_augmentation=False,
        update_per_collect=1,
        batch_size=2,
        optim_type='AdamW',
        learning_rate=0.001,
        weight_decay=1e-4,
        momentum=0.9,
        grad_clip_value=10,
        piecewise_decay_lr_scheduler=False,
        num_unroll_steps=2,
        td_steps=2,
        discount_factor=0.99,
        reanalyze_ratio=0.0,
        replay_buffer_size=100,
        priority_prob_alpha=0.6,
        priority_prob_beta=0.4,
        use_priority=False,
        game_segment_length=10,
        policy_entropy_weight=0.001,
        ssl_loss_weight=1.0,
        reanalyze_outdated=True,
        use_root_value=False,
        mini_infer_size=128,
        sample_type='transition',
        target_model_update_freq=100,
    )
    cfg.update(custom_cfg)
    return cfg


def _make_dummy_segment(cfg, num_steps=6):
    grid_h, grid_w = cfg.model.observation_shape[1], cfg.model.observation_shape[2]
    channels = cfg.model.observation_shape[0]
    K = cfg.model.num_of_sampled_actions
    action_space_size = cfg.model.action_space_size

    segment_cfg = EasyDict(dict(
        num_unroll_steps=cfg.num_unroll_steps,
        td_steps=cfg.td_steps,
        discount_factor=cfg.discount_factor,
        gray_scale=False,
        transform2string=False,
        sampled_algo=True,
        gumbel_algo=False,
        use_ture_chance_label_in_chance_encoder=False,
        model=dict(
            frame_stack_num=1,
            observation_shape=cfg.model.observation_shape,
            image_channel=channels,
            action_space_size=action_space_size,
            continuous_action_space=False,
            num_of_sampled_actions=K,
        ),
    ))
    segment = GameSegment(action_space=None, game_segment_length=cfg.game_segment_length, config=segment_cfg)

    for i in range(num_steps):
        obs = np.random.randn(channels, grid_h, grid_w).astype(np.float32)
        segment.obs_segment.append(obs)

        action = (i + 1) % action_space_size
        segment.action_segment.append(action)

        action_mask = np.ones(action_space_size, dtype=np.int8)
        segment.action_mask_segment.append(action_mask)

        sampled_actions = np.array([action if j == 0 else (j % action_space_size) for j in range(K)])
        segment.root_sampled_actions.append(sampled_actions)

        # Child visits distribution over K sampled actions
        visits = [10 if j == 0 else 2 for j in range(K)]
        segment.child_visit_segment.append(visits)

        segment.root_value_segment.append(0.1 * i)
        segment.reward_segment.append(0.0 if i < num_steps - 1 else 1.0)
        segment.to_play_segment.append(1 if i % 2 == 0 else 2)

    # Valid transition count metadata
    segment.valid_transition_count = num_steps
    return segment


@pytest.mark.unittest
class TestSampledEfficientZeroPolicyLearn:

    def test_forward_learn_single_step(self):
        cfg = _make_test_policy_and_buffer_cfg()
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        buffer = SampledEfficientZeroGameBuffer(cfg)

        seg1 = _make_dummy_segment(cfg, num_steps=6)
        seg2 = _make_dummy_segment(cfg, num_steps=6)

        meta1 = {'done': True, 'unroll_plus_td_steps': 4, 'priorities': np.ones(6)}
        meta2 = {'done': True, 'unroll_plus_td_steps': 4, 'priorities': np.ones(6)}

        buffer.push_game_segments(([seg1, seg2], [meta1, meta2]))

        # Sample batch from buffer
        train_data = buffer.sample(batch_size=2, policy=policy)

        # Execute learning step
        log_vars = policy._forward_learn(train_data)

        assert isinstance(log_vars, dict)
        assert 'total_loss' in log_vars
        assert 'policy_loss' in log_vars
        assert 'value_loss' in log_vars
        assert 'consistency_loss' in log_vars

        # Ensure no NaN / Inf values in any loss
        for key in ['total_loss', 'policy_loss', 'value_loss', 'consistency_loss']:
            val = float(log_vars[key])
            assert not np.isnan(val), f"{key} is NaN!"
            assert not np.isinf(val), f"{key} is Inf!"

        # Action-0 (Pass in Galcon) TensorBoard diagnostics
        monitor_vars = policy._monitor_vars_learn()
        for key in ['action0_taken_rate', 'policy_action0_prob']:
            assert key in log_vars
            assert key in monitor_vars
            assert 0.0 <= float(log_vars[key]) <= 1.0

    def test_calculate_policy_loss_disc_handles_2d_and_3d_ctree_sampled_actions(self):
        """ptree produces (B, U, K) sampled actions while ctree produces (B, U, K, 1).
        Verify _calculate_policy_loss_disc handles both identically, including -1 dummy padding.
        """
        cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        B, U, K = 2, 2, 4
        A = cfg.model.action_space_size
        torch.manual_seed(0)
        policy_logits = torch.randn(B, A)
        target_policy = torch.tensor(
            [[[0.5, 0.3, 0.2, 0.0], [0.4, 0.4, 0.2, 0.0]],
             [[0.7, 0.2, 0.1, 0.0], [0.6, 0.3, 0.1, 0.0]]],
            dtype=torch.float32,
        )
        mask_batch = torch.ones(B, U, dtype=torch.float32)

        # Include -1 dummy padding in the last slot to also exercise dummy-action masking
        actions_2d = torch.tensor(
            [[[0, 1, 2, -1], [3, 4, 5, -1]],
             [[1, 2, 3, -1], [0, 2, 4, -1]]],
            dtype=torch.long,
        )
        actions_3d = actions_2d.unsqueeze(-1)  # (B, U, K, 1), as produced by ctree

        loss_2d, *_ = policy._calculate_policy_loss_disc(
            torch.zeros(B), policy_logits, target_policy, mask_batch, actions_2d, unroll_step=0
        )
        loss_3d, *_ = policy._calculate_policy_loss_disc(
            torch.zeros(B), policy_logits, target_policy, mask_batch, actions_3d, unroll_step=0
        )

        assert loss_3d.shape == (B,)
        assert torch.isfinite(loss_3d).all()
        assert torch.allclose(loss_2d, loss_3d, atol=1e-6)

    def test_forward_eval_maps_minus_one_to_play_for_self_play_board_games(self):
        """In self_play_mode board games, eval envs may emit to_play=-1.
        Verify _forward_eval remaps -1 -> 1 so MCTS keeps two-player minimax negation,
        while play_with_bot_mode leaves to_play=-1 untouched.
        """
        for battle_mode, expected_to_play in [('self_play_mode', [1]), ('play_with_bot_mode', [-1])]:
            cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
            cfg.battle_mode = battle_mode
            cfg.num_simulations = 2
            policy = SampledEfficientZeroPolicy(cfg)
            policy._init_eval()

            recorded_to_play = []
            orig_search = policy._mcts_eval.search

            def _spy_search(roots, model, latent_state_roots, reward_hidden_state_roots, to_play):
                recorded_to_play.append(list(to_play))
                return orig_search(roots, model, latent_state_roots, reward_hidden_state_roots, to_play)

            policy._mcts_eval.search = _spy_search

            obs = torch.zeros((1, 4, 2, 2), dtype=torch.float32)
            action_mask = [np.ones(cfg.model.action_space_size, dtype=np.int8)]
            out = policy._forward_eval(obs, action_mask=action_mask, to_play=[-1])

            assert 0 in out and 'action' in out[0]
            assert recorded_to_play == [expected_to_play], (
                f"battle_mode={battle_mode}: expected to_play={expected_to_play}, got {recorded_to_play}"
            )

    def test_forward_learn_monitor_statistics_matches_exact_mean_and_disabled_flag(self):
        """Verify on-device monitor_extra_statistics accumulation matches exact per-step
        means and produces bit-identical weights/losses whether enabled or disabled.
        """
        import copy

        torch.manual_seed(42)
        np.random.seed(42)
        cfg_on = _make_test_policy_and_buffer_cfg()
        cfg_on.monitor_extra_statistics = True
        policy_on = SampledEfficientZeroPolicy(cfg_on)
        policy_on._init_learn()

        cfg_off = copy.deepcopy(cfg_on)
        cfg_off.monitor_extra_statistics = False
        policy_off = SampledEfficientZeroPolicy(cfg_off)
        policy_off._init_learn()
        policy_off._learn_model.load_state_dict(copy.deepcopy(policy_on._learn_model.state_dict()))
        policy_off._target_model.load_state_dict(copy.deepcopy(policy_on._target_model.state_dict()))

        buffer = SampledEfficientZeroGameBuffer(cfg_on)
        seg1 = _make_dummy_segment(cfg_on, num_steps=6)
        seg2 = _make_dummy_segment(cfg_on, num_steps=6)
        meta1 = {'done': True, 'unroll_plus_td_steps': 4, 'priorities': np.ones(6)}
        meta2 = {'done': True, 'unroll_plus_td_steps': 4, 'priorities': np.ones(6)}
        buffer.push_game_segments(([seg1, seg2], [meta1, meta2]))
        train_data = buffer.sample(batch_size=2, policy=policy_on)

        # Spy on value/reward inverse scalar transform handles to collect exact per-step tensors
        recorded_vals = []
        recorded_vprefixes = []
        orig_value_handle = policy_on.value_inverse_scalar_transform_handle
        orig_reward_handle = policy_on.reward_inverse_scalar_transform_handle

        def _spy_value_handle(tensor):
            out = orig_value_handle(tensor)
            recorded_vals.append(out.detach().clone())
            return out

        def _spy_reward_handle(tensor):
            out = orig_reward_handle(tensor)
            recorded_vprefixes.append(out.detach().clone())
            return out

        policy_on.value_inverse_scalar_transform_handle = _spy_value_handle
        policy_on.reward_inverse_scalar_transform_handle = _spy_reward_handle

        out_on = policy_on._forward_learn(train_data)
        out_off = policy_off._forward_learn(train_data)

        # Calls: root value + U unroll values via value handle; U unroll value_prefixes via reward handle
        U = cfg_on.num_unroll_steps
        assert len(recorded_vals) == 1 + U
        assert len(recorded_vprefixes) == U
        expected_vals = torch.cat(recorded_vals, dim=0)
        expected_vprefixes = torch.cat(recorded_vprefixes, dim=0)

        assert np.isclose(out_on['predicted_values'], expected_vals.mean().item(), atol=1e-6)
        assert np.isclose(out_on['predicted_value_prefixs'], expected_vprefixes.mean().item(), atol=1e-6)
        assert out_off['predicted_values'] == 0.0
        assert out_off['predicted_value_prefixs'] == 0.0

        for key in ['total_loss', 'policy_loss', 'value_loss', 'value_prefix_loss', 'consistency_loss']:
            assert np.isclose(out_on[key], out_off[key], atol=1e-6)
        for p1, p2 in zip(policy_on._learn_model.parameters(), policy_off._learn_model.parameters()):
            assert torch.allclose(p1, p2, atol=1e-6)

    @pytest.mark.parametrize("policy_loss_type", ["cross_entropy", "KL"])
    def test_vectorized_policy_loss_disc_matches_reference_loop_and_handles_all_zero_mask(self, policy_loss_type):
        """Verify vectorized _calculate_policy_loss_disc matches the scalar loop reference
        for loss, gradients, and target_policy_entropy (including partial & all-zero masks and -1 dummy slots).
        """
        cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        cfg.policy_loss_type = policy_loss_type
        cfg.normalize_prob_of_sampled_actions = False
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        B, U, K = 4, 2, 4
        A = cfg.model.action_space_size
        torch.manual_seed(7)
        logits_vec = torch.randn(B, A, requires_grad=True)
        logits_ref = logits_vec.detach().clone().requires_grad_(True)

        target_policy = torch.tensor(
            [[[0.5, 0.3, 0.2, 0.0], [0.25, 0.25, 0.25, 0.25]],
             [[0.8, 0.2, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0]],
             [[0.4, 0.4, 0.1, 0.1], [0.7, 0.2, 0.1, 0.0]],
             [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]]],
            dtype=torch.float32,
        )
        mask_batch = torch.tensor(
            [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float32
        )
        actions_3d = torch.tensor(
            [[[0, 3, 5, -1], [1, 2, 3, 4]],
             [[2, 4, -1, -1], [0, 1, -1, -1]],
             [[1, 2, 6, 7], [3, 4, 5, -1]],
             [[0, -1, -1, -1], [2, 5, -1, -1]]],
            dtype=torch.long,
        ).unsqueeze(-1)

        # Unroll step 0: partial mask [1, 0, 1, 1]
        loss_vec, pe_vec, pel_vec, tpe_vec, _ = policy._calculate_policy_loss_disc(
            torch.zeros(B), logits_vec, target_policy, mask_batch, actions_3d, unroll_step=0
        )

        # Reference scalar-loop calculation in exact log_softmax space (0 * log(0) = 0, dummy slots masked)
        log_prob_ref = torch.log_softmax(logits_ref, dim=-1)
        tnvc = target_policy[:, 0]
        tsa = actions_3d[:, 0]
        valid_ref = (tsa.reshape(B, K) >= 0).float()
        tp_ref = tnvc.clamp_min(0.0) * valid_ref
        pos_ref = tp_ref > 0
        tlp_ref = torch.where(pos_ref, torch.log(tp_ref.clamp_min(1e-12)), torch.zeros_like(tp_ref))
        tnvc_masked_rows = torch.nonzero(mask_batch[:, 0]).squeeze(-1)
        tpe_ref = -(tp_ref[tnvc_masked_rows] * tlp_ref[tnvc_masked_rows]).sum(-1).mean()
        log_probs_ref = []
        for k in range(K):
            ai = tsa[:, k].reshape(-1).long()
            iv = (ai >= 0).float()
            si = torch.where(ai < 0, torch.zeros_like(ai), ai)
            lp = log_prob_ref.gather(-1, si.unsqueeze(-1)).squeeze(-1)
            log_probs_ref.append(lp * iv)
        log_probs_ref = torch.stack(log_probs_ref, dim=-1)
        if policy_loss_type == "KL":
            loss_ref = (tp_ref.detach() * (tlp_ref.detach() - log_probs_ref)).sum(-1) * mask_batch[:, 0]
        else:
            loss_ref = -torch.sum(tp_ref.detach() * log_probs_ref, 1) * mask_batch[:, 0]

        assert torch.allclose(loss_vec, loss_ref, atol=1e-6)
        assert torch.allclose(tpe_vec, tpe_ref, atol=1e-6)

        loss_vec.sum().backward()
        loss_ref.sum().backward()
        assert torch.allclose(logits_vec.grad, logits_ref.grad, atol=1e-6)

        # Unroll step 1: all-zero mask -> finite 0.0 loss and 0.0 target_policy_entropy (no NaN)
        loss_zero, _, _, tpe_zero, _ = policy._calculate_policy_loss_disc(
            torch.zeros(B), logits_vec.detach(), target_policy, mask_batch, actions_3d, unroll_step=1
        )
        assert torch.allclose(loss_zero, torch.zeros(B))
        assert float(tpe_zero) == 0.0

    def test_batched_no_grad_ssl_skips_target_prediction_and_matches_reference_in_eval(self):
        """Verify SSL consistency target projections run in a single batched no_grad
        _representation() call (without invoking _prediction() on target observations)
        and match per-step initial_inference projections identically when BN is frozen.
        """
        torch.manual_seed(11)
        np.random.seed(11)
        cfg = _make_test_policy_and_buffer_cfg()
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        buffer = SampledEfficientZeroGameBuffer(cfg)
        seg1 = _make_dummy_segment(cfg, num_steps=6)
        seg2 = _make_dummy_segment(cfg, num_steps=6)
        meta1 = {'done': True, 'unroll_plus_td_steps': 4, 'priorities': np.ones(6)}
        meta2 = {'done': True, 'unroll_plus_td_steps': 4, 'priorities': np.ones(6)}
        buffer.push_game_segments(([seg1, seg2], [meta1, meta2]))
        train_data = buffer.sample(batch_size=2, policy=policy)

        B = cfg.batch_size
        U = cfg.num_unroll_steps

        # 1. Verify call counts & no_grad during _forward_learn
        repr_calls = []
        pred_calls = []
        orig_repr = policy._learn_model._representation
        orig_pred = policy._learn_model._prediction

        def _spy_repr(obs):
            repr_calls.append((obs.size(0), torch.is_grad_enabled()))
            return orig_repr(obs)

        def _spy_pred(latent):
            pred_calls.append(latent.size(0))
            return orig_pred(latent)

        policy._learn_model._representation = _spy_repr
        policy._learn_model._prediction = _spy_pred

        log_vars = policy._forward_learn(train_data)

        # Root representation (B, grad=True) + 1 batched SSL representation (U*B, grad=False)
        assert repr_calls == [(B, True), (U * B, False)]
        # Prediction called only for root + U recurrent steps (never for the U SSL target obs)
        assert pred_calls == [B] * (1 + U)
        assert np.isfinite(float(log_vars['consistency_loss']))

        # 2. With BN frozen (eval mode), batched target projections match per-step initial_inference exactly
        policy._learn_model._representation = orig_repr
        policy._learn_model._prediction = orig_pred
        policy._learn_model.eval()

        from lzero.policy import prepare_obs
        obs_batch_ori = train_data[0][0]
        _, obs_target_batch = prepare_obs(obs_batch_ori, policy._cfg)

        slices = [
            obs_target_batch[:, beg:end]
            for beg, end in (policy._get_target_obs_index_in_step_k(k) for k in range(U))
        ]
        with torch.no_grad():
            batched = policy._learn_model.project(
                policy._learn_model._representation(torch.cat(slices, dim=0)), with_grad=False
            ).chunk(U, dim=0)
            per_step = [
                policy._learn_model.project(
                    policy._learn_model.initial_inference(s).latent_state, with_grad=False
                )
                for s in slices
            ]

        for b_proj, p_proj in zip(batched, per_step):
            assert torch.allclose(b_proj, p_proj, atol=1e-6)

    def test_policy_loss_disc_entropy_finite_for_extreme_negative_logits(self):
        """Regression test: illegal logits below ~-89 in fp32 underflow softmax(logits)
        to exact 0.0, which previously caused 0.0 * log(0.0) = NaN in policy entropy.
        Verify log_softmax entropy and its backward gradients remain finite even at -1000.
        """
        cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        B, U, K = 2, 1, 4
        A = cfg.model.action_space_size
        logits = torch.full((B, A), -200.0, dtype=torch.float32)
        logits[:, 0] = 2.0
        logits[:, 1] = 1.0
        logits[:, 2] = -1000.0
        logits.requires_grad_(True)

        target_policy = torch.tensor(
            [[[0.6, 0.4, 0.0, 0.0]], [[0.5, 0.5, 0.0, 0.0]]],
            dtype=torch.float32,
        )
        mask_batch = torch.ones(B, U, dtype=torch.float32)
        actions = torch.tensor(
            [[[0, 1, -1, -1]], [[0, 1, -1, -1]]],
            dtype=torch.long,
        ).unsqueeze(-1)

        loss, policy_entropy, policy_entropy_loss, _, _ = policy._calculate_policy_loss_disc(
            torch.zeros(B), logits, target_policy, mask_batch, actions, unroll_step=0
        )

        assert torch.isfinite(loss).all()
        assert torch.isfinite(policy_entropy)
        assert torch.isfinite(policy_entropy_loss).all()

        total = loss.mean() + 0.001 * policy_entropy_loss.mean()
        total.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_configure_optimizers_nanogpt_fused_selection(self):
        """configure_optimizers_nanogpt should enable fused AdamW on CUDA models
        and safely keep fused=False on CPU models (even if device_type='cuda').
        """
        from lzero.policy.utils import configure_optimizers_nanogpt

        cpu_model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
        opt_cpu = configure_optimizers_nanogpt(
            model=cpu_model, weight_decay=1e-4, learning_rate=1e-3, betas=(0.9, 0.95), device_type='cpu'
        )
        assert all(not g.get('fused', False) for g in opt_cpu.param_groups)

        # CPU params with device_type='cuda' must NOT crash or enable fused=True
        opt_cpu_guard = configure_optimizers_nanogpt(
            model=cpu_model, weight_decay=1e-4, learning_rate=1e-3, betas=(0.9, 0.95), device_type='cuda'
        )
        assert all(not g.get('fused', False) for g in opt_cpu_guard.param_groups)

        if torch.cuda.is_available():
            cuda_model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4)).cuda()
            opt_cuda = configure_optimizers_nanogpt(
                model=cuda_model, weight_decay=1e-4, learning_rate=1e-3, betas=(0.9, 0.95), device_type='cuda'
            )
            assert all(g.get('fused', False) is True for g in opt_cuda.param_groups)

    def test_load_state_dict_preserves_optimizer_fused_mode(self):
        """Resuming across unfused <-> fused AdamW checkpoints must preserve the live
        optimizer's fused mode and keep optimizer step tensors on the matching device.
        """
        import copy

        cfg_cpu = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        cfg_cpu.optim_type = 'AdamW'
        policy_cpu = SampledEfficientZeroPolicy(cfg_cpu)
        policy_cpu._collect_mcts_temperature = 1.0

        buf = SampledEfficientZeroGameBuffer(cfg_cpu)
        seg = _make_dummy_segment(cfg_cpu, num_steps=8)
        meta = {
            'done': True,
            'priorities': np.ones(8, dtype=np.float32),
            'unroll_plus_td_steps': cfg_cpu.num_unroll_steps + cfg_cpu.td_steps,
        }
        buf.push_game_segments(([seg], [meta]))
        batch = buf.sample(batch_size=cfg_cpu.batch_size, policy=policy_cpu)
        policy_cpu._forward_learn(copy.deepcopy(batch))
        cpu_ckpt = copy.deepcopy(policy_cpu.learn_mode.state_dict())

        # Simulate loading a fused-flagged checkpoint onto a CPU policy
        fake_fused_ckpt = copy.deepcopy(cpu_ckpt)
        for g in fake_fused_ckpt['optimizer']['param_groups']:
            g['fused'] = True
        policy_cpu.learn_mode.load_state_dict(fake_fused_ckpt)
        assert all(not g.get('fused', False) for g in policy_cpu._optimizer.param_groups)
        out_cpu = policy_cpu._forward_learn(copy.deepcopy(batch))
        assert np.isfinite(float(out_cpu['weighted_total_loss']))

        if torch.cuda.is_available():
            cfg_cuda = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
            cfg_cuda.optim_type = 'AdamW'
            cfg_cuda.cuda = True
            cfg_cuda.device = 'cuda'
            policy_cuda = SampledEfficientZeroPolicy(cfg_cuda)
            policy_cuda._collect_mcts_temperature = 1.0
            assert all(g.get('fused', False) is True for g in policy_cuda._optimizer.param_groups)

            # Loading an unfused checkpoint into a fused CUDA policy must stay fused=True
            policy_cuda.learn_mode.load_state_dict(copy.deepcopy(cpu_ckpt))
            assert all(g.get('fused', False) is True for g in policy_cuda._optimizer.param_groups)
            for st in policy_cuda._optimizer.state.values():
                if 'step' in st and isinstance(st['step'], torch.Tensor):
                    assert st['step'].is_cuda
            out_cuda = policy_cuda._forward_learn(copy.deepcopy(batch))
            assert np.isfinite(float(out_cuda['weighted_total_loss']))

            # Loading a real fused CUDA checkpoint back into a CPU policy must reset fused=False & step->cpu
            cuda_ckpt = copy.deepcopy(policy_cuda.learn_mode.state_dict())
            policy_cpu.learn_mode.load_state_dict(cuda_ckpt)
            assert all(not g.get('fused', False) for g in policy_cpu._optimizer.param_groups)
            for st in policy_cpu._optimizer.state.values():
                if 'step' in st and isinstance(st['step'], torch.Tensor):
                    assert st['step'].device.type == 'cpu'
            out_cpu2 = policy_cpu._forward_learn(copy.deepcopy(batch))
            assert np.isfinite(float(out_cpu2['weighted_total_loss']))

    @pytest.mark.parametrize('norm_type', ['BN', 'GN'])
    def test_compile_mode_reduce_overhead_parity_and_state_dict(self, norm_type):
        """Opt-in compile_mode='reduce-overhead' must leave state_dict keys unchanged,
        fall back cleanly on CPU, and match eager forward+loss numerically on CUDA.
        """
        import copy

        # CPU fallback: compile_mode ignored cleanly
        cfg_cpu = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        cfg_cpu.model.norm_type = norm_type
        cfg_cpu.compile_mode = 'reduce-overhead'
        pol_cpu = SampledEfficientZeroPolicy(cfg_cpu)
        assert pol_cpu._compiled_learn_loss_disc is None

        if not torch.cuda.is_available():
            pytest.skip('CUDA required for torch.compile reduce-overhead parity check')

        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
        prev_det = torch.backends.cudnn.deterministic
        prev_bench = torch.backends.cudnn.benchmark
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            cfg_eager = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
            cfg_eager.batch_size = 16
            cfg_eager.model.norm_type = norm_type
            cfg_eager.optim_type = 'AdamW'
            cfg_eager.cuda = True
            cfg_eager.device = 'cuda'
            cfg_eager.compile_mode = None

            cfg_comp = copy.deepcopy(cfg_eager)
            cfg_comp.compile_mode = 'reduce-overhead'

            torch.manual_seed(77)
            pol_eager = SampledEfficientZeroPolicy(cfg_eager)
            pol_eager._collect_mcts_temperature = 1.0

            torch.manual_seed(77)
            pol_comp = SampledEfficientZeroPolicy(cfg_comp)
            pol_comp._collect_mcts_temperature = 1.0
            pol_comp._learn_model.load_state_dict(copy.deepcopy(pol_eager._learn_model.state_dict()))
            pol_comp._target_model.load_state_dict(copy.deepcopy(pol_eager._target_model.state_dict()))

            assert pol_eager._compiled_learn_loss_disc is None
            assert pol_comp._compiled_learn_loss_disc is not None
            assert list(pol_comp._learn_model.state_dict().keys()) == list(pol_eager._learn_model.state_dict().keys())

            buf = SampledEfficientZeroGameBuffer(cfg_eager)
            np.random.seed(101)
            segs = [_make_dummy_segment(cfg_eager, num_steps=10) for _ in range(4)]
            metas = [
                {
                    'done': True,
                    'priorities': np.ones(10, dtype=np.float32),
                    'unroll_plus_td_steps': cfg_eager.num_unroll_steps + cfg_eager.td_steps,
                }
                for _ in range(4)
            ]
            buf.push_game_segments((segs, metas))

            np.random.seed(2026)
            batches = [buf.sample(batch_size=cfg_eager.batch_size, policy=pol_eager) for _ in range(3)]

            for batch in batches:
                out_e = pol_eager._forward_learn(copy.deepcopy(batch))
                out_c = pol_comp._forward_learn(copy.deepcopy(batch))
                assert out_c['weighted_total_loss'] == pytest.approx(out_e['weighted_total_loss'], rel=1e-4, abs=1e-4)
                assert out_c['total_grad_norm_before_clip'] == pytest.approx(
                    out_e['total_grad_norm_before_clip'], rel=1e-4, abs=1e-4
                )

            sd_e = pol_eager._learn_model.state_dict()
            sd_c = pol_comp._learn_model.state_dict()
            assert list(sd_c.keys()) == list(sd_e.keys())
            for k in sd_e:
                if not sd_e[k].is_floating_point():
                    continue
                if k.endswith('.bias') or 'running_' in k:
                    continue
                if k.startswith(('projection.', 'prediction_head.')):
                    # AdamW can flip sign on individual near-zero SSL entries by ~lr; check tight mean diff
                    mean_diff = (sd_c[k] - sd_e[k]).abs().mean().item()
                    assert mean_diff < 1e-5, f'SSL weight mean_diff={mean_diff:.3e} on {norm_type} {k}'
                else:
                    assert torch.allclose(sd_c[k], sd_e[k], rtol=1e-4, atol=1e-4), f'weight mismatch on {norm_type} {k}'

            # Full eval-mode inference parity after 3 training steps
            pol_eager._learn_model.eval()
            pol_comp._learn_model.eval()
            test_obs = torch.randn(4, 4, 2, 2, device='cuda')
            test_act = torch.tensor([0, 1, 2, 3], device='cuda', dtype=torch.long)
            with torch.no_grad():
                init_e = pol_eager._learn_model.initial_inference(test_obs)
                init_c = pol_comp._learn_model.initial_inference(test_obs)
                assert torch.allclose(init_c.value, init_e.value, atol=1e-4, rtol=1e-4)
                assert torch.allclose(init_c.policy_logits, init_e.policy_logits, atol=1e-4, rtol=1e-4)
                assert torch.allclose(init_c.latent_state, init_e.latent_state, atol=1e-4, rtol=1e-4)

                rec_e = pol_eager._learn_model.recurrent_inference(
                    init_e.latent_state, init_e.reward_hidden_state, test_act
                )
                rec_c = pol_comp._learn_model.recurrent_inference(
                    init_c.latent_state, init_c.reward_hidden_state, test_act
                )
                assert torch.allclose(rec_c.value, rec_e.value, atol=1e-4, rtol=1e-4)
                assert torch.allclose(rec_c.value_prefix, rec_e.value_prefix, atol=1e-4, rtol=1e-4)
                assert torch.allclose(rec_c.policy_logits, rec_e.policy_logits, atol=1e-4, rtol=1e-4)
                assert torch.allclose(rec_c.latent_state, rec_e.latent_state, atol=1e-4, rtol=1e-4)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
            torch.backends.cudnn.deterministic = prev_det
            torch.backends.cudnn.benchmark = prev_bench

    def test_bug2_policy_entropy_loss_accumulates_masked_across_all_unroll_steps(self):
        """Regression test for BUG-2:
        1. Masked policy_entropy_loss accumulates across u=0..num_unroll_steps (including root u=0).
        2. Logged policy_entropy and target_policy_entropy equal the exact valid-step mean
           (not step-last / (num_unroll_steps + 1)).
        """
        cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        cfg.num_unroll_steps = 3
        cfg.batch_size = 2
        cfg.ssl_loss_weight = 0.0
        cfg.policy_loss_weight = 0.0
        cfg.value_loss_weight = 0.0
        cfg.reward_loss_weight = 0.0
        cfg.policy_entropy_weight = 1.0
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        B, U = 2, 4  # num_unroll_steps + 1
        K = 4
        obs = torch.randn(B, 4 * U, 2, 2)
        actions = torch.zeros(B, 3, dtype=torch.long)
        sampled_actions = torch.tensor(
            [[[0, 1, 2, 3]] * U, [[0, 1, 2, 3]] * U], dtype=torch.long
        ).unsqueeze(-1)
        # Row 0 valid for u=0,1,2,3; row 1 valid ONLY for u=0,1 (masked at u=2,3!)
        custom_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
        target_policy = torch.full((B, U, K), 0.25, dtype=torch.float32)
        target_vp = torch.zeros(B, U)
        target_v = torch.zeros(B, U)
        weights = torch.ones(B)

        # Compute exact expected masked entropy sum and mean with deterministic forward pass
        policy._learn_model.eval()
        obs_root = obs[:, :4]
        with torch.no_grad():
            out = policy._learn_model.initial_inference(obs_root)
            latent, rh = out.latent_state, out.reward_hidden_state
            step_entropies = []
            lsm = torch.log_softmax(out.policy_logits, dim=-1)
            step_entropies.append(-(lsm.exp() * lsm).sum(-1))
            for k in range(3):
                out = policy._learn_model.recurrent_inference(latent, rh, actions[:, k])
                latent, rh = out.latent_state, out.reward_hidden_state
                lsm = torch.log_softmax(out.policy_logits, dim=-1)
                step_entropies.append(-(lsm.exp() * lsm).sum(-1))

        # Run _compute_learn_loss_disc directly in eval mode for exact deterministic check
        res = policy._compute_learn_loss_disc(
            obs_root, obs[:, 4:], actions, custom_mask, target_vp, target_v, target_policy, weights, sampled_actions
        )
        weighted_total_loss, total_loss, _, logged_ent, logged_tpe = res[:5]

        # Expected per-row loss = -sum_{u=0..3} H(p_u) * mask[b, u]
        expected_row_loss = torch.zeros(B)
        valid_ents = []
        for u in range(U):
            expected_row_loss = expected_row_loss - step_entropies[u] * custom_mask[:, u]
            for b in range(B):
                if custom_mask[b, u] > 0:
                    valid_ents.append(step_entropies[u][b].item())

        assert np.isclose(total_loss.item(), expected_row_loss.mean().item(), atol=1e-5)
        assert np.isclose(weighted_total_loss.item(), expected_row_loss.mean().item(), atol=1e-5)
        assert np.isclose(logged_ent.item(), float(np.mean(valid_ents)), atol=1e-5)
        # Note: BUG-2 logged ~1/4 of true entropy (~0.7 instead of ~2.83)!
        assert logged_ent.item() > 1.5

    @pytest.mark.parametrize("policy_loss_type", ["cross_entropy", "KL"])
    def test_bug3_policy_loss_disc_preserves_gradient_at_extreme_negative_logits(self, policy_loss_type):
        """Regression test for BUG-3:
        1. Under large logit gaps (e.g. -20 or -100), exact log_softmax preserves 100% of the
           analytical gradient (-target_p * (1 - q)) without log(p + 1e-6) vanishing.
        2. Zero-target actions and -1 dummy slots contribute exact 0.0 gradient and 0.0 bias.
        """
        cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        cfg.policy_loss_type = policy_loss_type
        cfg.normalize_prob_of_sampled_actions = False
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        B, A = 2, cfg.model.action_space_size
        logits = torch.zeros(B, A, dtype=torch.float32)
        logits[0, 0] = 0.0
        logits[0, 1] = -20.0   # p ≈ 2e-9 << 1e-6
        logits[0, 2] = -10.0   # zero-target sampled action
        logits[1, 0] = 0.0
        logits[1, 1] = -100.0  # p underflows to 0.0 in fp32
        logits.requires_grad_(True)

        target_policy = torch.tensor(
            [[[0.0, 1.0, 0.0, 0.0]], [[0.2, 0.8, 0.0, 0.0]]],
            dtype=torch.float32,
        )
        mask_batch = torch.ones(B, 1, dtype=torch.float32)
        actions = torch.tensor([[[0, 1, 2, -1]], [[0, 1, -1, -1]]], dtype=torch.long).unsqueeze(-1)

        loss, _, _, tpe, _ = policy._calculate_policy_loss_disc(
            torch.zeros(B), logits, target_policy, mask_batch, actions, unroll_step=0
        )
        assert torch.isfinite(loss).all()
        loss.sum().backward()

        probs = torch.softmax(logits.detach(), dim=-1)
        assert np.isclose(logits.grad[0, 1].item(), -(1.0 - probs[0, 1].item()), atol=1e-5)
        assert np.isclose(logits.grad[0, 2].item(), probs[0, 2].item(), atol=1e-7)
        assert np.isclose(logits.grad[1, 1].item(), -0.8, atol=1e-5)
        expected_tpe = 0.5 * (0.0 + (-(0.2 * np.log(0.2) + 0.8 * np.log(0.8))))
        assert np.isclose(tpe.item(), expected_tpe, atol=1e-5)

    def test_bug3_normalize_prob_of_sampled_actions_in_log_space(self):
        """Verify normalize_prob_of_sampled_actions=True stays finite in log-space at logits <= -100."""
        cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        cfg.policy_loss_type = "cross_entropy"
        cfg.normalize_prob_of_sampled_actions = True
        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()

        B, A = 1, cfg.model.action_space_size
        logits = torch.zeros(B, A, dtype=torch.float32)
        logits[0, 0] = 0.0
        logits[0, 1] = -100.0
        logits[0, 2] = -102.0
        logits.requires_grad_(True)

        target_policy = torch.tensor([[[0.25, 0.75, 0.0, 0.0]]], dtype=torch.float32)
        mask_batch = torch.ones(B, 1, dtype=torch.float32)
        actions = torch.tensor([[[1, 2, -1, -1]]], dtype=torch.long).unsqueeze(-1)

        loss, _, _, _, _ = policy._calculate_policy_loss_disc(
            torch.zeros(B), logits, target_policy, mask_batch, actions, unroll_step=0
        )
        assert torch.isfinite(loss).all()
        loss.sum().backward()
        assert torch.isfinite(logits.grad).all()
        assert logits.grad[0, 1].item() < -0.24
        assert logits.grad[0, 2].item() < -0.74


from lzero.model.sampled_efficientzero_model import SampledEfficientZeroModel


class TestScalarValueTanhMode:
    """Tests for scalar [-1, 1] tanh value/reward mode (categorical_distribution=False)."""

    @pytest.mark.parametrize("value_head_type", ["flatten", "pooled_mlp"])
    def test_scalar_tanh_model_bounds_and_identity_inverse_transform(self, value_head_type):
        from lzero.policy import DiscreteSupport, InverseScalarTransform, inverse_scalar_transform

        torch.manual_seed(0)
        model = SampledEfficientZeroModel(
            observation_shape=(4, 4, 4),
            action_space_size=257,
            num_res_blocks=1,
            num_channels=8,
            reward_head_channels=4,
            value_head_channels=4,
            policy_head_channels=4,
            reward_head_hidden_channels=[16],
            value_head_hidden_channels=[16],
            policy_head_hidden_channels=[16],
            categorical_distribution=False,
            scalar_value_tanh=True,
            value_support_range=(-1.0, 2.0, 1.0),
            reward_support_range=(-1.0, 2.0, 1.0),
            discrete_action_encoding_type='spatial_planes',
            reward_head_type='pooled_mlp',
            value_head_type=value_head_type,
            norm_type='GN',
            downsample=False,
            self_supervised_learning_loss=False,
            last_linear_layer_init_zero=True,
        )
        assert model.value_support_size == 1
        assert model.reward_support_size == 1
        assert model.scalar_output_tanh is True

        obs = torch.randn(3, 4, 4, 4)
        init_out = model.initial_inference(obs)
        assert init_out.value.shape == (3, 1)
        # Zero-initialized last layer -> tanh(0) == 0.0
        assert torch.allclose(init_out.value, torch.zeros_like(init_out.value), atol=1e-6)

        # Push large weights through value & reward heads and verify strict (-1, 1) tanh bounds
        with torch.no_grad():
            for p in model.prediction_network.fc_value_head.parameters():
                p.fill_(5.0)
            for p in model.dynamics_network.fc_reward_head.parameters():
                p.fill_(-5.0)

        init_out_big = model.initial_inference(obs)
        rec_out_big = model.recurrent_inference(
            init_out_big.latent_state,
            init_out_big.reward_hidden_state,
            torch.zeros(3, dtype=torch.long),
        )
        assert rec_out_big.value.shape == (3, 1)
        assert rec_out_big.value_prefix.shape == (3, 1)
        assert (init_out_big.value.abs() <= 1.0).all()
        assert (rec_out_big.value.abs() <= 1.0).all()
        assert (rec_out_big.value_prefix.abs() <= 1.0).all()
        assert init_out_big.value.max().item() > 0.99
        assert rec_out_big.value_prefix.min().item() < -0.99

        # InverseScalarTransform with use_scalar_transform=False must be exact identity
        # (must NOT apply Atari h^-1 which maps 1.0 -> ~3.0).
        support = DiscreteSupport(-1.0, 2.0, 1.0)
        handle = InverseScalarTransform(support, categorical_distribution=False, use_scalar_transform=False)
        sample_vals = torch.tensor([[-0.95], [0.0], [0.95]], dtype=torch.float32)
        assert torch.allclose(handle(sample_vals), sample_vals, atol=1e-6)
        assert torch.allclose(
            inverse_scalar_transform(sample_vals, support, categorical_distribution=False, use_scalar_transform=False),
            sample_vals,
            atol=1e-6,
        )

    @pytest.mark.parametrize("value_head_type", ["flatten", "pooled_mlp"])
    def test_scalar_tanh_learn_step_exact_mse_and_gradients(self, value_head_type):
        torch.manual_seed(123)
        np.random.seed(123)
        cfg = _make_test_policy_and_buffer_cfg(grid_h=4, grid_w=4, channels=8, num_sampled_actions=6)
        cfg.cuda = False
        cfg.device = 'cpu'
        cfg.compile_mode = None
        cfg.model.categorical_distribution = False
        cfg.model.scalar_value_tanh = True
        cfg.model.norm_type = 'GN'
        cfg.model.discrete_action_encoding_type = 'spatial_planes'
        cfg.model.reward_head_type = 'pooled_mlp'
        cfg.model.value_head_type = value_head_type
        cfg.model.self_supervised_learning_loss = False
        # Deliberately keep 3-atom ranges in config to verify _init_scalar_transforms ignores them
        cfg.model.value_support_range = (-1.0, 2.0, 1.0)
        cfg.model.reward_support_range = (-1.0, 2.0, 1.0)
        cfg.batch_size = 4
        cfg.num_unroll_steps = 2

        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()
        assert policy._use_scalar_transform() is False
        assert policy.value_inverse_scalar_transform_handle.use_scalar_transform is False
        assert policy.reward_inverse_scalar_transform_handle.use_scalar_transform is False

        B, U, C, H, W = cfg.batch_size, cfg.num_unroll_steps, 8, 4, 4
        A = cfg.model.action_space_size
        M = cfg.model.num_of_sampled_actions
        obs = np.random.randn(B, (U + 1) * C, H, W).astype(np.float32)
        actions = np.random.randint(0, A, size=(B, U)).astype(np.int64)
        rsa = np.random.randint(0, A, size=(B, U + 1, M, 1)).astype(np.int64)
        mask = np.ones((B, U + 1), dtype=np.float32)
        indices = np.arange(B, dtype=np.int64)
        weights = np.ones((B,), dtype=np.float32)
        make_time = np.zeros((B,), dtype=np.float32)
        target_vp = np.array([[0.0, 1.0], [0.0, -1.0], [0.5, 0.5], [-0.5, 0.0]], dtype=np.float32)
        target_v = np.array([[1.0, 0.99, 0.98], [-1.0, -0.99, -0.98], [0.5, 0.4, 0.3], [-0.2, 0.0, 0.2]], dtype=np.float32)
        target_p = np.full((B, U + 1, M), 1.0 / M, dtype=np.float32)
        data = ((obs, actions, rsa, mask, indices, weights, make_time), (target_vp, target_v, target_p))

        # At init, tanh(0) == 0.0 for all value & value_prefix outputs, so exact MSE sum is known analytically:
        expected_v_mse = float(np.mean(np.sum(target_v ** 2, axis=1)))
        expected_vp_mse = float(np.mean(np.sum(target_vp ** 2, axis=1)))

        info = policy._forward_learn(data)

        assert np.isclose(info['value_loss'], expected_v_mse, atol=1e-5), (
            f"Expected direct [-1,1] MSE {expected_v_mse}, got {info['value_loss']}"
        )
        assert np.isclose(info['value_prefix_loss'], expected_vp_mse, atol=1e-5), (
            f"Expected direct [-1,1] reward MSE {expected_vp_mse}, got {info['value_prefix_loss']}"
        )
        assert np.isfinite(info['total_loss'])

        # Verify non-zero gradients flowed into both value and reward heads
        val_grad_norm = sum(
            p.grad.abs().sum().item()
            for p in policy._learn_model.prediction_network.fc_value_head.parameters()
            if p.grad is not None
        )
        rew_grad_norm = sum(
            p.grad.abs().sum().item()
            for p in policy._learn_model.dynamics_network.fc_reward_head.parameters()
            if p.grad is not None
        )
        assert val_grad_norm > 0.0
        assert rew_grad_norm > 0.0

    def test_scalar_unbounded_mse_uses_scalar_transform(self):
        from lzero.policy import scalar_transform

        torch.manual_seed(7)
        cfg = _make_test_policy_and_buffer_cfg(grid_h=4, grid_w=4, channels=8, num_sampled_actions=6)
        cfg.cuda = False
        cfg.device = 'cpu'
        cfg.compile_mode = None
        cfg.model.categorical_distribution = False
        cfg.model.scalar_value_tanh = False
        cfg.model.norm_type = 'GN'
        cfg.model.discrete_action_encoding_type = 'spatial_planes'
        cfg.model.reward_head_type = 'pooled_mlp'
        cfg.model.self_supervised_learning_loss = False
        cfg.batch_size = 2
        cfg.num_unroll_steps = 1

        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_learn()
        assert policy._use_scalar_transform() is True
        assert policy._learn_model.scalar_output_tanh is False
        assert policy.value_inverse_scalar_transform_handle.use_scalar_transform is True

        B, U, C, H, W = 2, 1, 8, 4, 4
        A = cfg.model.action_space_size
        M = cfg.model.num_of_sampled_actions
        obs = np.random.randn(B, (U + 1) * C, H, W).astype(np.float32)
        actions = np.zeros((B, U), dtype=np.int64)
        rsa = np.zeros((B, U + 1, M, 1), dtype=np.int64)
        mask = np.ones((B, U + 1), dtype=np.float32)
        target_vp = np.array([[4.0], [-4.0]], dtype=np.float32)
        target_v = np.array([[9.0, 4.0], [-9.0, -4.0]], dtype=np.float32)
        target_p = np.full((B, U + 1, M), 1.0 / M, dtype=np.float32)
        data = (
            (obs, actions, rsa, mask, np.arange(B), np.ones(B, dtype=np.float32), np.zeros(B, dtype=np.float32)),
            (target_vp, target_v, target_p),
        )
        info = policy._forward_learn(data)
        expected_v_mse = float(
            (scalar_transform(torch.from_numpy(target_v)) ** 2).sum(dim=1).mean().item()
        )
        assert np.isclose(info['value_loss'], expected_v_mse, atol=1e-5)

    @pytest.mark.parametrize("mcts_ctree", [True, False])
    def test_scalar_tanh_collect_and_eval_mcts(self, mcts_ctree):
        torch.manual_seed(0)
        np.random.seed(0)
        cfg = _make_test_policy_and_buffer_cfg(grid_h=2, grid_w=2, channels=4, num_sampled_actions=4)
        cfg.cuda = False
        cfg.device = 'cpu'
        cfg.mcts_ctree = mcts_ctree
        cfg.num_simulations = 4
        cfg.model.categorical_distribution = False
        cfg.model.scalar_value_tanh = True
        cfg.model.norm_type = 'GN'
        cfg.model.discrete_action_encoding_type = 'spatial_planes'
        cfg.model.reward_head_type = 'pooled_mlp'
        cfg.model.value_head_type = 'pooled_mlp'
        cfg.model.self_supervised_learning_loss = False

        policy = SampledEfficientZeroPolicy(cfg)
        policy._init_collect()
        policy._init_eval()

        obs = torch.randn(2, 4, 2, 2)
        masks = [np.ones(cfg.model.action_space_size, dtype=np.int8) for _ in range(2)]

        col_out = policy._forward_collect(obs, action_mask=masks, temperature=1.0, to_play=[1, 2])
        eval_out = policy._forward_eval(obs, action_mask=masks, to_play=[1, 2])
        for env_id in (0, 1):
            assert 0 <= int(col_out[env_id]['action']) < cfg.model.action_space_size
            assert 0 <= int(eval_out[env_id]['action']) < cfg.model.action_space_size
            assert -1.0 <= float(col_out[env_id]['searched_value']) <= 1.0
            assert -1.0 <= float(np.asarray(col_out[env_id]['predicted_value']).reshape(-1)[0]) <= 1.0
            assert -1.0 <= float(eval_out[env_id]['searched_value']) <= 1.0
            assert -1.0 <= float(np.asarray(eval_out[env_id]['predicted_value']).reshape(-1)[0]) <= 1.0
