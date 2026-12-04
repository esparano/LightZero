# -*- coding: utf-8 -*-
"""Unit tests for ``GalconEnv.validate_config``."""

import copy
import importlib

import pytest
from easydict import EasyDict

from zoo.board_games.galcon.envs.galcon_env import GalconEnv


def _make_cfg(max_episode_steps=100, td_steps=100, game_segment_length=100, allow_mismatch=False):
    return EasyDict(
        dict(
            env=dict(max_episode_steps=max_episode_steps),
            policy=dict(
                td_steps=td_steps,
                game_segment_length=game_segment_length,
                allow_episode_horizon_mismatch=allow_mismatch,
            ),
        )
    )


@pytest.mark.unittest
class TestGalconConfigValidation:

    def test_matching_horizon_passes(self):
        GalconEnv.validate_config(_make_cfg(100, 100, 100))

    def test_td_steps_mismatch_raises(self):
        cfg = _make_cfg(max_episode_steps=200, td_steps=100, game_segment_length=200)
        with pytest.raises(ValueError, match=r'policy\.td_steps=100 != env\.max_episode_steps=200'):
            GalconEnv.validate_config(cfg)

    def test_game_segment_length_mismatch_raises(self):
        cfg = _make_cfg(max_episode_steps=200, td_steps=200, game_segment_length=100)
        with pytest.raises(ValueError, match=r'policy\.game_segment_length=100 != env\.max_episode_steps=200'):
            GalconEnv.validate_config(cfg)

    def test_both_mismatch_raises_with_opt_out_hint(self):
        cfg = _make_cfg(max_episode_steps=200, td_steps=100, game_segment_length=100)
        with pytest.raises(ValueError, match=r'allow_episode_horizon_mismatch=True'):
            GalconEnv.validate_config(cfg)

    def test_explicit_opt_out_allows_mismatch(self):
        cfg = _make_cfg(
            max_episode_steps=500, td_steps=25, game_segment_length=100, allow_mismatch=True
        )
        GalconEnv.validate_config(cfg)

    @pytest.mark.parametrize(
        'module_path',
        [
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE_1map',
            'zoo.board_games.galcon.config.galcon_sez_bot_mode_config',
        ],
    )
    def test_all_galcon_configs_pass_validation_and_catch_override(self, module_path):
        mod = importlib.import_module(module_path)
        cfg = copy.deepcopy(mod.main_config)

        # Unmodified config must pass
        GalconEnv.validate_config(cfg)

        # Mutating only env.max_episode_steps must be caught
        cfg.env.max_episode_steps = int(cfg.env.max_episode_steps) + 50
        with pytest.raises(ValueError, match=r'Galcon episode-horizon mismatch'):
            GalconEnv.validate_config(cfg)

    @pytest.mark.parametrize(
        'module_path',
        [
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE_1map',
            'zoo.board_games.galcon.config.galcon_sez_bot_mode_config',
        ],
    )
    def test_all_galcon_configs_default_zero_policy_entropy_weight(self, module_path):
        mod = importlib.import_module(module_path)
        assert float(mod.main_config.policy.policy_entropy_weight) == 0.0

    @pytest.mark.parametrize(
        'module_path',
        [
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE_1map',
            'zoo.board_games.galcon.config.galcon_sez_bot_mode_config',
        ],
    )
    def test_all_galcon_configs_match_7bucket_56ch_observation(self, module_path):
        mod = importlib.import_module(module_path)
        cfg = mod.main_config
        assert len(GalconEnv.LANDING_BUCKETS) == 7
        expected_c = (
            GalconEnv.PLANET_CHANNEL_COUNT
            + 2 * (int(cfg.env.fleet_top_k) + 1) * GalconEnv.FLEET_FEATURE_COUNT
            + len(GalconEnv.LANDING_BUCKETS) * GalconEnv.LANDING_FEATURE_COUNT_PER_BUCKET
        )
        assert expected_c == 56
        assert int(cfg.policy.model.image_channel) == expected_c
        assert int(cfg.policy.model.observation_shape[0]) == expected_c

    @pytest.mark.parametrize(
        'module_path',
        [
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE_1map',
            'zoo.board_games.galcon.config.galcon_sez_bot_mode_config',
        ],
    )
    def test_all_galcon_configs_default_no_ssl(self, module_path):
        mod = importlib.import_module(module_path)
        assert mod.main_config.policy.model.self_supervised_learning_loss is False

    @pytest.mark.parametrize(
        'module_path',
        [
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE',
            'zoo.board_games.galcon.config.galcon_sez_sp_mode_config_SIMPLE_1map',
            'zoo.board_games.galcon.config.galcon_sez_bot_mode_config',
        ],
    )
    def test_all_galcon_configs_default_pooled_value_and_scalar_tanh(self, module_path):
        mod = importlib.import_module(module_path)
        model_cfg = mod.main_config.policy.model
        assert model_cfg.value_head_type == 'pooled_mlp'
        assert model_cfg.categorical_distribution is False
        assert model_cfg.scalar_value_tanh is True
