import copy
from typing import List, Dict, Any, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from ding.model import model_wrap
from ding.torch_utils import to_tensor
from ding.utils import POLICY_REGISTRY
from ditk import logging
from torch.distributions import Categorical, Independent, Normal
from torch.nn import L1Loss

from lzero.mcts import SampledEfficientZeroMCTSCtree as MCTSCtree
from lzero.mcts import SampledEfficientZeroMCTSPtree as MCTSPtree
from lzero.model import ImageTransforms
from lzero.policy import scalar_transform, InverseScalarTransform, cross_entropy_loss, phi_transform, \
    DiscreteSupport, to_torch_float_tensor, ez_network_output_unpack, select_action, negative_cosine_similarity, \
    prepare_obs, \
    configure_optimizers
from lzero.policy.muzero import MuZeroPolicy
from .utils import configure_optimizers_nanogpt


def compute_completed_q_policy(
        visit_counts: Union[List, np.ndarray],
        child_q_values: Union[List, np.ndarray],
        sampled_actions: np.ndarray,
        policy_logits: Union[List, np.ndarray],
        raw_value: float,
        c_visit: float = 50.0,
        c_scale: float = 1.0,
) -> List[float]:
    """
    Overview:
        Compute the Gumbel-style completed-Q improved policy distribution over the K sampled root actions:
            pi_improved(a) = softmax(prior_logit(a) + sigma(completed_Q(a)))
        Unvisited unique children are completed with the root mixed value v_mix (zero advantage),
        and any trailing duplicate padding slots beyond ``len(child_q_values)`` receive probability 0.0.
    """
    total_len = len(visit_counts)
    num_unique = min(len(child_q_values), total_len)
    if num_unique == 0:
        return [float(v) for v in visit_counts]

    visits = np.asarray(visit_counts[:num_unique], dtype=np.float64)
    q_vals = np.asarray(child_q_values[:num_unique], dtype=np.float64)
    logits_arr = np.asarray(policy_logits, dtype=np.float64)

    act_indices = np.asarray(sampled_actions[:num_unique]).reshape(-1).astype(np.int64)
    prior_logits = logits_arr[act_indices]

    shifted = prior_logits - np.max(prior_logits)
    exp_prior = np.exp(shifted)
    prior_probs = exp_prior / (np.sum(exp_prior) + 1e-12)

    visited_mask = visits > 0
    sum_visits = float(np.sum(visits))
    max_visit = float(np.max(visits))

    if sum_visits > 0 and np.any(visited_mask):
        visited_prior_sum = float(np.sum(prior_probs[visited_mask]))
        if visited_prior_sum > 1e-12:
            weighted_q = float(np.sum(prior_probs[visited_mask] * q_vals[visited_mask])) / visited_prior_sum
        else:
            weighted_q = float(np.sum(visits[visited_mask] * q_vals[visited_mask])) / sum_visits
        v_mix = (float(raw_value) + sum_visits * weighted_q) / (1.0 + sum_visits)
    else:
        v_mix = float(raw_value)

    completed_q = np.where(visited_mask, q_vals, v_mix)

    # Scale down only if Q-range exceeds 1.0 (unbounded-reward envs); never amplify tiny noise in [-1, 1].
    q_span = float(np.max(completed_q) - np.min(completed_q))
    value_scale = max(1.0, q_span)
    sigma_q = (float(c_visit) + max_visit) * float(c_scale) * (completed_q - v_mix) / value_scale

    improved_logits = prior_logits + sigma_q
    improved_logits = improved_logits - np.max(improved_logits)
    improved_exp = np.exp(improved_logits)
    improved_probs = improved_exp / (np.sum(improved_exp) + 1e-12)

    out = [float(p) for p in improved_probs]
    if total_len > num_unique:
        out.extend([0.0] * (total_len - num_unique))
    return out


@POLICY_REGISTRY.register('sampled_efficientzero')
class SampledEfficientZeroPolicy(MuZeroPolicy):
    """
    Overview:
        The policy class for Sampled EfficientZero proposed in the paper https://arxiv.org/abs/2104.06303.
    """

    # The default_config for Sampled EfficientZero policy.
    config = dict(
        model=dict(
            # (str) The model type. For 1-dimensional vector obs, we use mlp model. For 3-dimensional image obs, we use conv model.
            model_type='conv',  # options={'mlp', 'conv'}
            # (bool) If True, the action space of the environment is continuous, otherwise discrete.
            continuous_action_space=False,
            # (tuple) the stacked obs shape.
            # observation_shape=(1, 96, 96),  # if frame_stack_num=1
            observation_shape=(4, 96, 96),  # if frame_stack_num=4
            # (bool) Whether to use the self-supervised learning loss.
            self_supervised_learning_loss=True,
            # (int) The size of action space. For discrete action space, it is the number of actions.
            # For continuous action space, it is the dimension of action.
            action_space_size=6,
            # (bool) Whether to use discrete support to represent categorical distribution for value/reward/value_prefix.
            categorical_distribution=True,
            # (bool) When ``categorical_distribution=False``, apply ``tanh`` to scalar value/reward heads and train
            # directly in [-1, 1] with MSE (bypassing Atari ``scalar_transform``). Default False preserves unbounded scalar h/h^-1.
            scalar_value_tanh=False,
            # (int) the image channel in image observation.
            image_channel=1,
            # (int) The number of frames to stack together.
            frame_stack_num=1,
            # (tuple) The range of supports used in categorical distribution.
            # These variables are only effective when ``model.categorical_distribution=True``.
            reward_support_range=(-300., 301., 1.),
            value_support_range=(-300., 301., 1.),
            # (int) The number of res blocks in Sampled EfficientZero model.
            num_res_blocks=1,
            # (int) The hidden size in LSTM.
            lstm_hidden_size=512,
            # (str) The type of sigma. options={'conditioned', 'fixed'}
            sigma_type='conditioned',
            # (float) The fixed sigma value. Only effective when ``sigma_type='fixed'``.
            fixed_sigma_value=0.3,
            # (bool) whether to learn bias in the last linear layer in value and policy head.
            bias=True,
            # (str) The type of action encoding. Options are ['one_hot', 'not_one_hot', 'spatial_planes']. Default to 'one_hot'.
            discrete_action_encoding_type='one_hot',
            # (str) Dynamics reward-prefix head architecture. Options are ['lstm', 'pooled_mlp']. Default to 'lstm'.
            reward_head_type='lstm',
            # (str) Prediction value head architecture. Options are ['flatten', 'pooled_mlp']. Default to 'flatten'.
            value_head_type='flatten',
            # (bool) whether to use res connection in dynamics.
            res_connection_in_dynamics=True,
            # (str) The type of normalization in MuZero model. Options are ['BN', 'LN']. Default to 'LN'.
            norm_type='LN',
            # (bool) Whether to renormalize latent states to [0, 1] after representation and dynamics steps.
            state_norm=True,
            # (str) The policy head architecture for discrete conv models. Options are ['flat', 'factored_spatial'].
            policy_head_type='flat',
            # (int) Per-cell source/target embedding dimension used when ``policy_head_type='factored_spatial'``.
            policy_head_embed_dim=32,
            # (Optional[Sequence[int]]) Optional hidden widths for the PASS MLP in ``factored_spatial`` mode.
            # When None, derives a compact width from ``policy_head_hidden_channels`` capped at max(2 * C_p, 64).
            policy_head_pass_hidden_channels=None,
        ),
        # ****** common ******
        # (bool) Whether to use multi-gpu training.
        multi_gpu=False,
        # (bool) ``sampled_algo=True`` means the policy is sampled-based algorithm (e.g. Sampled EfficientZero), which is used in ``collector``.
        sampled_algo=True,
        # (bool) Whether to enable the gumbel-based algorithm (e.g. Gumbel Muzero)
        gumbel_algo=False,
        # (bool) Whether to use C++ MCTS in policy. If False, use Python implementation.
        mcts_ctree=True,
        # (bool) Whether to use cuda in policy.
        cuda=True,
        # (int) The number of environments used in collecting data.
        collector_env_num=8,
        # (int) The number of environments used in evaluating policy.
        evaluator_env_num=3,
        # (str) The type of environment. The options are ['not_board_games', 'board_games'].
        env_type='not_board_games',
        # (str) The type of action space. Options are ['fixed_action_space', 'varied_action_space'].
        action_type='fixed_action_space',
        # (str) The type of battle mode. The options are ['play_with_bot_mode', 'self_play_mode'].
        battle_mode='play_with_bot_mode',
        # (bool) Whether to monitor extra statistics in tensorboard.
        monitor_extra_statistics=True,
        # (int) The transition number of one ``GameSegment``.
        game_segment_length=200,
        # (bool): Indicates whether to perform an offline evaluation of the checkpoint (ckpt).
        # If set to True, the checkpoint will be evaluated after the training process is complete.
        # IMPORTANT: Setting eval_offline to True requires configuring the saving of checkpoints to align with the evaluation frequency.
        # This is done by setting the parameter learn.learner.hook.save_ckpt_after_iter to the same value as eval_freq in the train_muzero.py automatically.
        eval_offline=False,

        # ****** observation ******
        # (bool) Whether to transform image to string to save memory.
        transform2string=False,
        # (bool) Whether to use gray scale image.
        gray_scale=False,
        # (bool) Whether to use data augmentation.
        use_augmentation=False,
        # (list) The style of augmentation.
        augmentation=['shift', 'intensity'],

        # ****** learn ******
        # (bool) Whether to ignore the done flag in the training data. Typically, this value is set to False.
        # However, for some environments with a fixed episode length, to ensure the accuracy of Q-value calculations,
        # we should set it to True to avoid the influence of the done flag.
        ignore_done=False,
        # (int) How many updates(iterations) to train after collector's one collection.
        # Bigger "update_per_collect" means bigger off-policy.
        # collect data -> update policy-> collect data -> ...
        # For different env, we have different episode_length,
        # we usually set update_per_collect = collector_env_num * episode_length / batch_size * reuse_factor.
        # If we set update_per_collect=None, we will set update_per_collect = collected_transitions_num * cfg.policy.replay_ratio automatically.
        update_per_collect=None,
        # (float) The ratio of the collected data used for training. Only effective when ``update_per_collect`` is not None.
        replay_ratio=0.25,
        # (int) Minibatch size for one gradient descent.
        batch_size=256,
        # (str) Optimizer for training policy network. ['SGD', 'Adam', 'AdamW']
        optim_type='AdamW',
        learning_rate=1e-4,  # init lr for manually decay schedule
        # (float) Weight uniform initialization range in the last output layer
        init_w=3e-3,
        normalize_prob_of_sampled_actions=False,
        policy_loss_type='cross_entropy',  # options={'cross_entropy', 'KL'}
        # (str) MCTS root policy improvement target:
        #   - 'visit_count': standard normalized root visit counts (default).
        #   - 'completed_q': Gumbel-style softmax(prior_logits + sigma(completed_Q)) over unique sampled actions.
        policy_target_type='visit_count',  # options={'visit_count', 'completed_q'}
        # (float) c_visit hyperparameter for completed_q sigma(q) = (c_visit + max_visit) * c_scale * (q - v_mix).
        completed_q_c_visit=50.0,
        # (float) c_scale hyperparameter for completed_q sigma(q).
        completed_q_c_scale=1.0,
        # (int) Frequency of target network update.
        target_update_freq=100,
        weight_decay=1e-4,
        momentum=0.9,
        grad_clip_value=10,
        # (Optional[str]) torch.compile mode for the discrete forward+loss step on CUDA
        # ('reduce-overhead' by default for Inductor + CUDA Graphs; set None or 'none' to run eager).
        compile_mode='reduce-overhead',
        # You can use either "n_sample" or "n_episode" in collector.collect.
        # Get "n_episode" episodes per collect.
        n_episode=8,
        # (float) the number of simulations in MCTS.
        num_simulations=50,
        # (float) Discount factor (gamma) for returns.
        discount_factor=0.997,
        # (int) The number of step for calculating target q_value.
        td_steps=5,
        # (int) The number of unroll steps in dynamics network.
        num_unroll_steps=5,
        # (int) reset the hidden states in LSTM every ``lstm_horizon_len`` horizon steps.
        lstm_horizon_len=5,
        # (float) The weight of reward loss.
        reward_loss_weight=1,
        # (float) The weight of value loss.
        value_loss_weight=0.25,
        # (float) The weight of policy loss.
        policy_loss_weight=1,
        # (float) The weight of policy entropy loss.
        policy_entropy_weight=5e-3,
        # (float) The weight of ssl (self-supervised learning) loss.
        ssl_loss_weight=2,
        # (bool) Whether to use the cosine learning rate decay.
        cos_lr_scheduler=False,
        # (bool) Whether to use piecewise constant learning rate decay.
        # i.e. lr: 0.2 -> 0.02 -> 0.002
        piecewise_decay_lr_scheduler=False,
        # (int) The number of final training iterations to control lr decay, which is only used for manually decay.
        threshold_training_steps_for_final_lr=int(5e4),
        # (int) The number of final training iterations to control temperature, which is only used for manually decay.
        threshold_training_steps_for_final_temperature=int(1e5),
        # (bool) Whether to use manually decayed temperature.
        # i.e. temperature: 1 -> 0.5 -> 0.25
        manual_temperature_decay=False,
        # (float) The fixed temperature value for MCTS action selection, which is used to control the exploration.
        # The larger the value, the more exploration. This value is only used when manual_temperature_decay=False.
        fixed_temperature_value=0.25,
        # (bool) Whether to use the true chance in MCTS in some environments with stochastic dynamics, such as 2048.
        use_ture_chance_label_in_chance_encoder=False,
        # (bool) Whether to add noise to roots during reanalyze process.
        reanalyze_noise=True,

        # ****** Priority ******
        # (bool) Whether to use priority when sampling training data from the buffer.
        use_priority=True,
        # (float) The degree of prioritization to use. A value of 0 means no prioritization,
        # while a value of 1 means full prioritization.
        priority_prob_alpha=0.6,
        # (float) The degree of correction to use. A value of 0 means no correction,
        # while a value of 1 means full correction.
        priority_prob_beta=0.4,

        # ****** UCB ******
        # (float) The alpha value used in the Dirichlet distribution for exploration at the root node of the search tree.
        root_dirichlet_alpha=0.3,
        # (float) The noise weight at the root node of the search tree.
        root_noise_weight=0.25,

        # ****** Explore by random collect ******
        # (int) The number of episodes to collect data randomly before training.
        random_collect_episode_num=0,

        # ****** Explore by eps greedy ******
        eps=dict(
            # (bool) Whether to use eps greedy exploration in collecting data.
            eps_greedy_exploration_in_collect=False,
            # (str) The type of decaying epsilon. Options are 'linear', 'exp'.
            type='linear',
            # (float) The start value of eps.
            start=1.,
            # (float) The end value of eps.
            end=0.05,
            # (int) The decay steps from start to end eps.
            decay=int(1e5),
        ),
    )

    def default_model(self) -> Tuple[str, List[str]]:
        """
        Overview:
            Return this algorithm default model setting.
        Returns:
            - model_info (:obj:`Tuple[str, List[str]]`): model name and model import_names.
                - model_type (:obj:`str`): The model type used in this algorithm, which is registered in ModelRegistry.
                - import_names (:obj:`List[str]`): The model class path list used in this algorithm.

        .. note::
            The user can define and use customized network model but must obey the same interface definition indicated \
            by import_names path. For Sampled EfficientZero, ``lzero.model.sampled_efficientzero_model.SampledEfficientZeroModel``
        """
        if self._cfg.model.model_type == "conv":
            return 'SampledEfficientZeroModel', ['lzero.model.sampled_efficientzero_model']
        elif self._cfg.model.model_type == "mlp":
            return 'SampledEfficientZeroModelMLP', ['lzero.model.sampled_efficientzero_model_mlp']
        else:
            raise ValueError("model type {} is not supported".format(self._cfg.model.model_type))

    def _use_scalar_transform(self) -> bool:
        """Whether value/reward targets & predictions use MuZero's Atari h/h^-1 scalar transform."""
        return bool(
            self._cfg.model.categorical_distribution
            or not self._cfg.model.get('scalar_value_tanh', False)
        )

    def _init_scalar_transforms(self) -> None:
        """
        Overview:
            Initialize discrete value/reward supports and inverse scalar transform handles.
            Called by ``_init_learn``, ``_init_collect``, and ``_init_eval`` so collect-only
            and eval-only policies do not require ``learn`` in ``enable_field``.
        """
        if (
            hasattr(self, 'value_support')
            and hasattr(self, 'reward_support')
            and hasattr(self, 'value_inverse_scalar_transform_handle')
            and hasattr(self, 'reward_inverse_scalar_transform_handle')
        ):
            return
        self.value_support = DiscreteSupport(*self._cfg.model.value_support_range, self._cfg.device)
        self.reward_support = DiscreteSupport(*self._cfg.model.reward_support_range, self._cfg.device)
        if self._cfg.model.categorical_distribution:
            assert self.value_support.size == self._model.value_support_size      # if these assertions fail, somebody introduced...
            assert self.reward_support.size == self._model.reward_support_size    # ...incoherence between policy and model
        else:
            assert self._model.value_support_size == 1, f'Expected value_support_size==1, got {self._model.value_support_size}'
            assert self._model.reward_support_size == 1, f'Expected reward_support_size==1, got {self._model.reward_support_size}'
        use_scalar_transform = self._use_scalar_transform()
        self.value_inverse_scalar_transform_handle = InverseScalarTransform(
            self.value_support,
            self._cfg.model.categorical_distribution,
            use_scalar_transform=use_scalar_transform,
        )
        self.reward_inverse_scalar_transform_handle = InverseScalarTransform(
            self.reward_support,
            self._cfg.model.categorical_distribution,
            use_scalar_transform=use_scalar_transform,
        )

    def _init_learn(self) -> None:
        """
        Overview:
            Learn mode init method. Called by ``self.__init__``. Initialize the learn model, optimizer and MCTS utils.
        """
        assert self._cfg.optim_type in ['SGD', 'Adam', 'AdamW'], self._cfg.optim_type
        if self._cfg.model.continuous_action_space:
            # Weight Init for the last output layer of gaussian policy head in prediction network.
            init_w = self._cfg.init_w
            self._model.prediction_network.fc_policy_head.mu.weight.data.uniform_(-init_w, init_w)
            self._model.prediction_network.fc_policy_head.mu.bias.data.uniform_(-init_w, init_w)
            try:
                self._model.prediction_network.fc_policy_head.log_sigma_layer.weight.data.uniform_(-init_w, init_w)
                self._model.prediction_network.fc_policy_head.log_sigma_layer.bias.data.uniform_(-init_w, init_w)
            except Exception as exception:
                logging.warning(exception)

        if self._cfg.optim_type == 'SGD':
            self._optimizer = optim.SGD(
                self._model.parameters(),
                lr=self._cfg.learning_rate,
                momentum=self._cfg.momentum,
                weight_decay=self._cfg.weight_decay,
            )

        elif self._cfg.optim_type == 'Adam':
            self._optimizer = optim.Adam(
                self._model.parameters(), lr=self._cfg.learning_rate, weight_decay=self._cfg.weight_decay
            )
        elif self._cfg.optim_type == 'AdamW':
            # NOTE: nanoGPT optimizer
            self._optimizer = configure_optimizers_nanogpt(
                model=self._model,
                learning_rate=self._cfg.learning_rate,
                weight_decay=self._cfg.weight_decay,
                device_type=self._cfg.device,
                betas=(0.9, 0.95),
            )

        if self._cfg.cos_lr_scheduler is True:
            from torch.optim.lr_scheduler import CosineAnnealingLR
            self.lr_scheduler = CosineAnnealingLR(self._optimizer, 1e6, eta_min=0, last_epoch=-1)

        if self._cfg.piecewise_decay_lr_scheduler:
            from torch.optim.lr_scheduler import LambdaLR
            max_step = self._cfg.threshold_training_steps_for_final_lr
            # NOTE: the 1, 0.1, 0.01 is the decay rate, not the lr.
            lr_lambda = lambda step: 1 if step < max_step * 0.5 else (0.1 if step < max_step else 0.01)  # noqa
            self.lr_scheduler = LambdaLR(self._optimizer, lr_lambda=lr_lambda)

        # use model_wrapper for specialized demands of different modes
        self._target_model = copy.deepcopy(self._model)
        self._target_model = model_wrap(
            self._target_model,
            wrapper_name='target',
            update_type='assign',
            update_kwargs={'freq': self._cfg.target_update_freq}
        )
        self._learn_model = self._model

        if self._cfg.use_augmentation:
            self.image_transforms = ImageTransforms(
                self._cfg.augmentation,
                image_shape=(self._cfg.model.observation_shape[1], self._cfg.model.observation_shape[2])
            )
        self._init_scalar_transforms()

        self._compiled_learn_loss_disc = None
        compile_mode = getattr(self._cfg, 'compile_mode', None)
        if isinstance(compile_mode, str) and compile_mode.strip().lower() in ('', 'none'):
            compile_mode = None
            self._cfg.compile_mode = None
        if compile_mode:
            if (
                not self._cfg.model.continuous_action_space
                and str(self._cfg.device).startswith('cuda')
                and torch.cuda.is_available()
                and hasattr(torch, 'compile')
            ):
                self._compiled_learn_loss_disc = torch.compile(
                    self._compute_learn_loss_disc, mode=compile_mode
                )
                logging.info(
                    f'[SampledEfficientZeroPolicy] Enabled torch.compile(mode={compile_mode!r}) '
                    'for discrete learn forward+loss (model state_dict keys unchanged).'
                )
            elif str(self._cfg.device).startswith('cuda'):
                logging.warning(
                    f'[SampledEfficientZeroPolicy] Ignoring compile_mode={compile_mode!r} '
                    '(requires discrete action space, CUDA device, and torch.compile).'
                )

    def _compute_learn_loss_disc(
        self,
        obs_batch: torch.Tensor,
        obs_target_batch: torch.Tensor,
        action_batch: torch.Tensor,
        mask_batch: torch.Tensor,
        target_value_prefix: torch.Tensor,
        target_value: torch.Tensor,
        target_policy: torch.Tensor,
        weights: torch.Tensor,
        child_sampled_actions_batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Pure-tensor discrete-action forward + unroll + loss computation.

        Factored out of ``_forward_learn`` so it can be wrapped in ``torch.compile``
        without wrapping ``self._learn_model`` (preserving ``state_dict`` keys).
        """
        target_value_prefix = target_value_prefix.view(self._cfg.batch_size, -1)
        target_value = target_value.view(self._cfg.batch_size, -1)

        if self._use_scalar_transform():
            transformed_target_value_prefix = scalar_transform(target_value_prefix)
            transformed_target_value = scalar_transform(target_value)
        else:
            transformed_target_value_prefix = target_value_prefix
            transformed_target_value = target_value

        if self._cfg.model.categorical_distribution:
            target_value_prefix_categorical = phi_transform(self.reward_support, transformed_target_value_prefix)
            target_value_categorical = phi_transform(self.value_support, transformed_target_value)

        network_output = self._learn_model.initial_inference(obs_batch)
        latent_state, value_prefix, reward_hidden_state, value, policy_logits = ez_network_output_unpack(
            network_output
        )

        # Detach value before InverseScalarTransform (which uses in-place mul_ and is only
        # used for priority/logging metrics, never backpropagated).
        original_value = self.value_inverse_scalar_transform_handle(value.detach())

        device = obs_batch.device
        if self._cfg.monitor_extra_statistics:
            predicted_values_sum = original_value.detach().mean()
            predicted_value_prefixs_sum = torch.zeros((), device=device, dtype=original_value.dtype)
        else:
            predicted_values_sum = torch.zeros((), device=device, dtype=torch.float32)
            predicted_value_prefixs_sum = torch.zeros((), device=device, dtype=torch.float32)

        value_priority_tensor = L1Loss(reduction='none')(original_value.squeeze(-1), target_value[:, 0]).detach() + 1e-6

        if self._cfg.model.categorical_distribution:
            value_loss = cross_entropy_loss(value, target_value_categorical[:, 0])
        else:
            value_loss = F.mse_loss(value.squeeze(-1), transformed_target_value[:, 0], reduction='none')
        policy_loss = torch.zeros(self._cfg.batch_size, device=device)
        policy_entropy_loss = torch.zeros(self._cfg.batch_size, device=device)
        policy_entropy_sum = torch.zeros((), device=device)
        target_policy_entropy_sum = torch.zeros((), device=device)
        valid_policy_step_count = torch.zeros((), device=device)

        root_policy_action0_prob = torch.softmax(policy_logits.detach(), dim=-1)[:, 0].mean()
        policy_loss, step_policy_entropy, step_policy_entropy_loss, step_target_policy_entropy, target_sampled_actions = (
            self._calculate_policy_loss_disc(
                policy_loss, policy_logits, target_policy, mask_batch, child_sampled_actions_batch, unroll_step=0
            )
        )
        step_valid_count = (mask_batch[:, 0] != 0).to(policy_loss.dtype).sum()
        policy_entropy_loss = policy_entropy_loss + step_policy_entropy_loss
        policy_entropy_sum = policy_entropy_sum + step_policy_entropy.detach() * step_valid_count
        target_policy_entropy_sum = target_policy_entropy_sum + step_target_policy_entropy.detach() * step_valid_count
        valid_policy_step_count = valid_policy_step_count + step_valid_count

        value_prefix_loss = torch.zeros(self._cfg.batch_size, device=device)
        consistency_loss = torch.zeros(self._cfg.batch_size, device=device)

        ssl_obs_projs = None
        if (
            self._cfg.model.self_supervised_learning_loss
            and self._cfg.ssl_loss_weight > 0
            and self._cfg.num_unroll_steps > 0
        ):
            target_obs_slices = [
                obs_target_batch[:, beg:end]
                for beg, end in (
                    self._get_target_obs_index_in_step_k(k) for k in range(self._cfg.num_unroll_steps)
                )
            ]
            batched_target_obs = torch.cat(target_obs_slices, dim=0)
            with torch.no_grad():
                if hasattr(self._learn_model, '_representation'):
                    batched_repr_states = self._learn_model._representation(batched_target_obs)
                else:
                    batched_repr_states = self._learn_model.initial_inference(batched_target_obs).latent_state
                batched_obs_proj = self._learn_model.project(batched_repr_states, with_grad=False)
            ssl_obs_projs = batched_obs_proj.chunk(self._cfg.num_unroll_steps, dim=0)

        for step_k in range(self._cfg.num_unroll_steps):
            network_output = self._learn_model.recurrent_inference(
                latent_state, reward_hidden_state, action_batch[:, step_k]
            )
            latent_state, value_prefix, reward_hidden_state, value, policy_logits = ez_network_output_unpack(
                network_output
            )

            if ssl_obs_projs is not None:
                dynamic_proj = self._learn_model.project(latent_state, with_grad=True)
                observation_proj = ssl_obs_projs[step_k]
                temp_loss = negative_cosine_similarity(dynamic_proj, observation_proj) * mask_batch[:, step_k]
                consistency_loss = consistency_loss + temp_loss

            policy_loss, step_policy_entropy, step_policy_entropy_loss, step_target_policy_entropy, target_sampled_actions = (
                self._calculate_policy_loss_disc(
                    policy_loss,
                    policy_logits,
                    target_policy,
                    mask_batch,
                    child_sampled_actions_batch,
                    unroll_step=step_k + 1,
                )
            )
            step_valid_count = (mask_batch[:, step_k + 1] != 0).to(policy_loss.dtype).sum()
            policy_entropy_loss = policy_entropy_loss + step_policy_entropy_loss
            policy_entropy_sum = policy_entropy_sum + step_policy_entropy.detach() * step_valid_count
            target_policy_entropy_sum = target_policy_entropy_sum + step_target_policy_entropy.detach() * step_valid_count
            valid_policy_step_count = valid_policy_step_count + step_valid_count

            if self._cfg.model.categorical_distribution:
                value_loss = value_loss + cross_entropy_loss(value, target_value_categorical[:, step_k + 1])
                value_prefix_loss = value_prefix_loss + cross_entropy_loss(
                    value_prefix, target_value_prefix_categorical[:, step_k]
                )
            else:
                value_loss = value_loss + F.mse_loss(
                    value.squeeze(-1), transformed_target_value[:, step_k + 1], reduction='none'
                )
                value_prefix_loss = value_prefix_loss + F.mse_loss(
                    value_prefix.squeeze(-1), transformed_target_value_prefix[:, step_k], reduction='none'
                )

            if (step_k + 1) % self._cfg.lstm_horizon_len == 0:
                reward_hidden_state = (
                    torch.zeros(1, self._cfg.batch_size, self._cfg.model.lstm_hidden_size, device=device),
                    torch.zeros(1, self._cfg.batch_size, self._cfg.model.lstm_hidden_size, device=device),
                )

            if self._cfg.monitor_extra_statistics:
                with torch.no_grad():
                    predicted_value_prefixs_sum = predicted_value_prefixs_sum + self.reward_inverse_scalar_transform_handle(
                        value_prefix.detach()
                    ).mean()
                    predicted_values_sum = predicted_values_sum + self.value_inverse_scalar_transform_handle(
                        value.detach()
                    ).mean()

        policy_entropy = policy_entropy_sum / valid_policy_step_count.clamp_min(1.0)
        target_policy_entropy = target_policy_entropy_sum / valid_policy_step_count.clamp_min(1.0)
        loss = (
            self._cfg.ssl_loss_weight * consistency_loss
            + self._cfg.policy_loss_weight * policy_loss
            + self._cfg.value_loss_weight * value_loss
            + self._cfg.reward_loss_weight * value_prefix_loss
            + self._cfg.policy_entropy_weight * policy_entropy_loss
        )
        weighted_total_loss = (weights * loss).mean()
        return (
            weighted_total_loss,
            loss.detach().mean().float(),
            policy_loss.detach().mean().float(),
            policy_entropy.detach().float(),
            target_policy_entropy.detach().float(),
            value_prefix_loss.detach().mean().float(),
            value_loss.detach().mean().float(),
            consistency_loss.detach().mean().float(),
            target_value_prefix.detach().mean().float(),
            target_value.detach().mean().float(),
            transformed_target_value_prefix.detach().mean().float(),
            transformed_target_value.detach().mean().float(),
            predicted_value_prefixs_sum.detach().float(),
            predicted_values_sum.detach().float(),
            target_sampled_actions.detach().float(),
            root_policy_action0_prob.detach().float(),
            value_priority_tensor,
        )

    def _forward_learn(self, data: torch.Tensor) -> Dict[str, Union[float, int]]:
        # torch.autograd.set_detect_anomaly(True)
        """
        Overview:
            The forward function for learning policy in learn mode, which is the core of the learning process.
            The data is sampled from replay buffer.
            The loss is calculated by the loss function and the loss is backpropagated to update the model.
        Arguments:
            - data (:obj:`Tuple[torch.Tensor]`): The data sampled from replay buffer, which is a tuple of tensors.
                The first tensor is the current_batch, the second tensor is the target_batch.
        Returns:
            - info_dict (:obj:`Dict[str, Union[float, int]]`): The information dict to be logged, which contains \
                current learning loss and learning statistics.
        """
        self._learn_model.train()
        self._target_model.train()

        current_batch, target_batch = data
        # ==============================================================
        # sampled related core code
        # ==============================================================
        obs_batch_ori, action_batch, child_sampled_actions_batch, mask_batch, indices, weights, make_time = current_batch
        target_value_prefix, target_value, target_policy = target_batch

        obs_batch, obs_target_batch = prepare_obs(obs_batch_ori, self._cfg)

        # do augmentations
        if self._cfg.use_augmentation:
            obs_batch = self.image_transforms.transform(obs_batch)
            if self._cfg.model.self_supervised_learning_loss:
                obs_target_batch = self.image_transforms.transform(obs_target_batch)

        # shape: (batch_size, num_unroll_steps, action_dim)
        # NOTE: .float() in continuous action space.
        if isinstance(action_batch, torch.Tensor):
            action_batch = action_batch.to(self._cfg.device, non_blocking=action_batch.is_pinned())
        else:
            action_batch = torch.from_numpy(action_batch).to(self._cfg.device)
        data_list = [
            mask_batch,
            target_value_prefix,
            target_value, target_policy, weights
        ]
        [mask_batch, target_value_prefix, target_value, target_policy,
         weights] = to_torch_float_tensor(data_list, self._cfg.device)
        # ==============================================================
        # sampled related core code
        # ==============================================================
        # shape: (batch_size, num_unroll_steps+1, num_of_sampled_actions, action_dim), e.g. (4, 6, 5, 1)
        if isinstance(child_sampled_actions_batch, torch.Tensor):
            child_sampled_actions_batch = child_sampled_actions_batch.to(
                self._cfg.device, non_blocking=child_sampled_actions_batch.is_pinned()
            )
        else:
            child_sampled_actions_batch = torch.from_numpy(child_sampled_actions_batch).to(self._cfg.device)

        target_value_prefix = target_value_prefix.view(self._cfg.batch_size, -1)
        target_value = target_value.view(self._cfg.batch_size, -1)

        assert obs_batch.size(0) == self._cfg.batch_size == target_value_prefix.size(0)

        if not self._cfg.model.continuous_action_space:
            compute_fn = (
                self._compiled_learn_loss_disc
                if self._compiled_learn_loss_disc is not None
                else self._compute_learn_loss_disc
            )
            if (
                self._compiled_learn_loss_disc is not None
                and getattr(self._cfg, 'compile_mode', None) == 'reduce-overhead'
                and hasattr(torch, 'compiler')
                and hasattr(torch.compiler, 'cudagraph_mark_step_begin')
            ):
                torch.compiler.cudagraph_mark_step_begin()
            (
                weighted_total_loss,
                loss_mean_s,
                policy_loss_mean_s,
                policy_entropy_s,
                target_policy_entropy_s,
                value_prefix_loss_mean_s,
                value_loss_mean_s,
                consistency_loss_mean_s,
                target_value_prefix_mean_s,
                target_value_mean_s,
                transformed_target_value_prefix_mean_s,
                transformed_target_value_mean_s,
                predicted_value_prefixs_sum,
                predicted_values_sum,
                target_sampled_actions,
                root_policy_action0_prob,
                value_priority_tensor,
            ) = compute_fn(
                obs_batch,
                obs_target_batch,
                action_batch,
                mask_batch,
                target_value_prefix,
                target_value,
                target_policy,
                weights,
                child_sampled_actions_batch,
            )

            gradient_scale = 1 / self._cfg.num_unroll_steps
            self._optimizer.zero_grad()
            (weighted_total_loss * gradient_scale).backward()
            if self._cfg.multi_gpu:
                self.sync_gradients(self._learn_model)
            total_grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(
                self._learn_model.parameters(), self._cfg.grad_clip_value
            )
            self._optimizer.step()
            if self._cfg.cos_lr_scheduler or self._cfg.piecewise_decay_lr_scheduler:
                self.lr_scheduler.step()

            self._target_model.update(self._learn_model.state_dict())

            with torch.no_grad():
                device = weighted_total_loss.device
                zero_scalar = torch.zeros((), device=device, dtype=torch.float32)
                grad_norm_scalar = (
                    total_grad_norm_before_clip.detach().float()
                    if isinstance(total_grad_norm_before_clip, torch.Tensor)
                    else torch.tensor(float(total_grad_norm_before_clip), device=device, dtype=torch.float32)
                )
                pred_vp_scalar = (
                    (predicted_value_prefixs_sum / self._cfg.num_unroll_steps).detach().float()
                    if (self._cfg.monitor_extra_statistics and self._cfg.num_unroll_steps > 0)
                    else zero_scalar
                )
                pred_v_scalar = (
                    (predicted_values_sum / (self._cfg.num_unroll_steps + 1)).detach().float()
                    if self._cfg.monitor_extra_statistics
                    else zero_scalar
                )
                tsa_f = target_sampled_actions.detach().float()
                stat_tensors = [
                    weighted_total_loss.detach().float(),
                    loss_mean_s,
                    policy_loss_mean_s,
                    policy_entropy_s,
                    target_policy_entropy_s,
                    value_prefix_loss_mean_s,
                    value_loss_mean_s,
                    consistency_loss_mean_s,
                    target_value_prefix_mean_s,
                    target_value_mean_s,
                    transformed_target_value_prefix_mean_s,
                    transformed_target_value_mean_s,
                    pred_vp_scalar,
                    pred_v_scalar,
                    grad_norm_scalar,
                    tsa_f.max(),
                    tsa_f.min(),
                    tsa_f.mean(),
                    (action_batch[:, 0] == 0).float().mean(),
                    root_policy_action0_prob.detach().float(),
                ]
                stats_cpu = torch.stack(stat_tensors).cpu().tolist()

            value_priority = value_priority_tensor.cpu().numpy()
            (
                weighted_total_loss_v,
                total_loss_v,
                policy_loss_v,
                policy_entropy_v,
                target_policy_entropy_v,
                value_prefix_loss_v,
                value_loss_v,
                consistency_loss_v,
                target_value_prefix_v,
                target_value_v,
                transformed_target_value_prefix_v,
                transformed_target_value_v,
                predicted_value_prefixs_mean,
                predicted_values_mean,
                total_grad_norm_v,
                tsa_max,
                tsa_min,
                tsa_mean,
                action0_rate,
                action0_prob,
            ) = stats_cpu

            return {
                'cur_lr': self._optimizer.param_groups[0]['lr'],
                'collect_mcts_temperature': self._collect_mcts_temperature,
                'weighted_total_loss': weighted_total_loss_v,
                'total_loss': total_loss_v,
                'policy_loss': policy_loss_v,
                'policy_entropy': policy_entropy_v,
                'target_policy_entropy': target_policy_entropy_v,
                'value_prefix_loss': value_prefix_loss_v,
                'value_loss': value_loss_v,
                'consistency_loss': consistency_loss_v / self._cfg.num_unroll_steps,
                'value_priority': float(value_priority.mean()),
                'value_priority_orig': value_priority,
                'target_value_prefix': target_value_prefix_v,
                'target_value': target_value_v,
                'transformed_target_value_prefix': transformed_target_value_prefix_v,
                'transformed_target_value': transformed_target_value_v,
                'predicted_value_prefixs': predicted_value_prefixs_mean,
                'predicted_values': predicted_values_mean,
                'target_sampled_actions_max': tsa_max,
                'target_sampled_actions_min': tsa_min,
                'target_sampled_actions_mean': tsa_mean,
                'total_grad_norm_before_clip': total_grad_norm_v,
                'action0_taken_rate': action0_rate,
                'policy_action0_prob': action0_prob,
            }

        if self._use_scalar_transform():
            # ``scalar_transform`` to transform the original value to the scaled value,
            # i.e. h(.) function in paper https://arxiv.org/pdf/1805.11593.pdf.
            transformed_target_value_prefix = scalar_transform(target_value_prefix)
            transformed_target_value = scalar_transform(target_value)
        else:
            transformed_target_value_prefix = target_value_prefix
            transformed_target_value = target_value

        if self._cfg.model.categorical_distribution:
            # transform a scalar to its categorical_distribution. After this transformation, each scalar is
            # represented as the linear combination of its two adjacent supports.
            target_value_prefix_categorical = phi_transform(self.reward_support, transformed_target_value_prefix)
            target_value_categorical = phi_transform(self.value_support, transformed_target_value)

        # ==============================================================
        # the core initial_inference in SampledEfficientZero policy.
        # ==============================================================
        network_output = self._learn_model.initial_inference(obs_batch)
        # value_prefix shape: (batch_size, 10), the ``value_prefix`` at the first step is zero padding.
        latent_state, value_prefix, reward_hidden_state, value, policy_logits = ez_network_output_unpack(network_output)

        # transform the scaled value or its categorical representation to its original value,
        # i.e. h^(-1)(.) function in paper https://arxiv.org/pdf/1805.11593.pdf.
        original_value = self.value_inverse_scalar_transform_handle(value.detach())

        # Note: The following accumulators stay on-device to avoid mid-loop GPU->CPU syncs.
        if self._cfg.monitor_extra_statistics:
            predicted_values_sum = original_value.detach().mean()
            predicted_value_prefixs_sum = torch.zeros((), device=self._cfg.device, dtype=original_value.dtype)

        # calculate the new priorities for each transition (defer .cpu().numpy() until end of step).
        value_priority_tensor = L1Loss(reduction='none')(original_value.squeeze(-1), target_value[:, 0]).detach() + 1e-6

        # ==============================================================
        # calculate policy and value loss for the first step.
        # ==============================================================
        if self._cfg.model.categorical_distribution:
            value_loss = cross_entropy_loss(value, target_value_categorical[:, 0])
        else:
            value_loss = F.mse_loss(value.squeeze(-1), transformed_target_value[:, 0], reduction='none')

        policy_loss = torch.zeros(self._cfg.batch_size, device=self._cfg.device)
        policy_entropy_loss = torch.zeros(self._cfg.batch_size, device=self._cfg.device)
        policy_entropy_sum = torch.zeros((), device=self._cfg.device)
        target_policy_entropy_sum = torch.zeros((), device=self._cfg.device)
        valid_policy_step_count = torch.zeros((), device=self._cfg.device)
        # ==============================================================
        # sampled related core code: calculate policy loss, typically cross_entropy_loss
        # ==============================================================
        if self._cfg.model.continuous_action_space:
            """continuous action space"""
            policy_loss, step_policy_entropy, step_policy_entropy_loss, step_target_policy_entropy, target_sampled_actions, mu, sigma = self._calculate_policy_loss_cont(
                policy_loss, policy_logits, target_policy, mask_batch, child_sampled_actions_batch, unroll_step=0
            )
        else:
            """discrete action space"""
            root_policy_action0_prob = torch.softmax(policy_logits.detach(), dim=-1)[:, 0].mean()
            policy_loss, step_policy_entropy, step_policy_entropy_loss, step_target_policy_entropy, target_sampled_actions = self._calculate_policy_loss_disc(
                policy_loss, policy_logits, target_policy, mask_batch, child_sampled_actions_batch, unroll_step=0
            )
        step_valid_count = (mask_batch[:, 0] != 0).to(policy_loss.dtype).sum()
        policy_entropy_loss = policy_entropy_loss + step_policy_entropy_loss
        policy_entropy_sum = policy_entropy_sum + step_policy_entropy.detach() * step_valid_count
        target_policy_entropy_sum = target_policy_entropy_sum + torch.as_tensor(
            step_target_policy_entropy, device=self._cfg.device, dtype=policy_loss.dtype
        ).detach() * step_valid_count
        valid_policy_step_count = valid_policy_step_count + step_valid_count

        value_prefix_loss = torch.zeros(self._cfg.batch_size, device=self._cfg.device)
        consistency_loss = torch.zeros(self._cfg.batch_size, device=self._cfg.device)

        # Precompute stop-grad SSL target projections in a single batched no_grad pass,
        # skipping unused prediction heads and autograd graphs on target observations.
        ssl_obs_projs = None
        if (
            self._cfg.model.self_supervised_learning_loss
            and self._cfg.ssl_loss_weight > 0
            and self._cfg.num_unroll_steps > 0
        ):
            target_obs_slices = [
                obs_target_batch[:, beg:end]
                for beg, end in (
                    self._get_target_obs_index_in_step_k(k) for k in range(self._cfg.num_unroll_steps)
                )
            ]
            batched_target_obs = torch.cat(target_obs_slices, dim=0)
            with torch.no_grad():
                if hasattr(self._learn_model, '_representation'):
                    batched_repr_states = self._learn_model._representation(batched_target_obs)
                else:
                    batched_repr_states = self._learn_model.initial_inference(batched_target_obs).latent_state
                batched_obs_proj = self._learn_model.project(to_tensor(batched_repr_states), with_grad=False)
            ssl_obs_projs = batched_obs_proj.chunk(self._cfg.num_unroll_steps, dim=0)

        # ==============================================================
        # the core recurrent_inference in SampledEfficientZero policy.
        # ==============================================================
        for step_k in range(self._cfg.num_unroll_steps):
            # unroll with the dynamics function: predict the next ``latent_state``, ``reward_hidden_state``,
            # `` value_prefix`` given current ``latent_state`` ``reward_hidden_state`` and ``action``.
            # And then predict policy_logits and value  with the prediction function.
            network_output = self._learn_model.recurrent_inference(
                latent_state, reward_hidden_state, action_batch[:, step_k]
            )
            latent_state, value_prefix, reward_hidden_state, value, policy_logits = ez_network_output_unpack(
                network_output
            )

            if ssl_obs_projs is not None:
                # ==============================================================
                # calculate consistency loss for the next ``num_unroll_steps`` unroll steps.
                # ==============================================================
                latent_state = to_tensor(latent_state)
                # NOTE: no grad for the representation_state branch (precomputed above).
                dynamic_proj = self._learn_model.project(latent_state, with_grad=True)
                observation_proj = ssl_obs_projs[step_k]
                temp_loss = negative_cosine_similarity(dynamic_proj, observation_proj) * mask_batch[:, step_k]

                consistency_loss += temp_loss

            # NOTE: the target policy, target_value_categorical, target_value_prefix_categorical is calculated in
            # game buffer now.
            # ==============================================================
            # sampled related core code:
            # calculate policy loss for the next ``num_unroll_steps`` unroll steps.
            # NOTE: the += in policy loss.
            # ==============================================================
            if self._cfg.model.continuous_action_space:
                """continuous action space"""
                policy_loss, step_policy_entropy, step_policy_entropy_loss, step_target_policy_entropy, target_sampled_actions, mu, sigma = self._calculate_policy_loss_cont(
                    policy_loss,
                    policy_logits,
                    target_policy,
                    mask_batch,
                    child_sampled_actions_batch,
                    unroll_step=step_k + 1
                )
            else:
                """discrete action space"""
                policy_loss, step_policy_entropy, step_policy_entropy_loss, step_target_policy_entropy, target_sampled_actions = self._calculate_policy_loss_disc(
                    policy_loss,
                    policy_logits,
                    target_policy,
                    mask_batch,
                    child_sampled_actions_batch,
                    unroll_step=step_k + 1
                )
            step_valid_count = (mask_batch[:, step_k + 1] != 0).to(policy_loss.dtype).sum()
            policy_entropy_loss = policy_entropy_loss + step_policy_entropy_loss
            policy_entropy_sum = policy_entropy_sum + step_policy_entropy.detach() * step_valid_count
            target_policy_entropy_sum = target_policy_entropy_sum + torch.as_tensor(
                step_target_policy_entropy, device=self._cfg.device, dtype=policy_loss.dtype
            ).detach() * step_valid_count
            valid_policy_step_count = valid_policy_step_count + step_valid_count

            if self._cfg.model.categorical_distribution:
                value_loss += cross_entropy_loss(value, target_value_categorical[:, step_k + 1])
                value_prefix_loss += cross_entropy_loss(value_prefix, target_value_prefix_categorical[:, step_k])
            else:
                value_loss += F.mse_loss(value.squeeze(-1), transformed_target_value[:, step_k + 1], reduction='none')
                value_prefix_loss += F.mse_loss(
                    value_prefix.squeeze(-1), transformed_target_value_prefix[:, step_k], reduction='none'
                )

            # reset hidden states every ``lstm_horizon_len`` unroll steps.
            if (step_k + 1) % self._cfg.lstm_horizon_len == 0:
                reward_hidden_state = (
                    torch.zeros(1, self._cfg.batch_size, self._cfg.model.lstm_hidden_size, device=self._cfg.device),
                    torch.zeros(1, self._cfg.batch_size, self._cfg.model.lstm_hidden_size, device=self._cfg.device),
                )

            if self._cfg.monitor_extra_statistics:
                with torch.no_grad():
                    predicted_value_prefixs_sum = predicted_value_prefixs_sum + self.reward_inverse_scalar_transform_handle(
                        value_prefix.detach()
                    ).mean()
                    predicted_values_sum = predicted_values_sum + self.value_inverse_scalar_transform_handle(
                        value.detach()
                    ).mean()

        # ==============================================================
        # the core learn model update step.
        # ==============================================================
        # weighted loss with masks (some invalid states which are out of trajectory.)
        policy_entropy = policy_entropy_sum / valid_policy_step_count.clamp_min(1.0)
        target_policy_entropy = target_policy_entropy_sum / valid_policy_step_count.clamp_min(1.0)
        loss = (
                self._cfg.ssl_loss_weight * consistency_loss + self._cfg.policy_loss_weight * policy_loss +
                self._cfg.value_loss_weight * value_loss + self._cfg.reward_loss_weight * value_prefix_loss +
                self._cfg.policy_entropy_weight * policy_entropy_loss
        )
        weighted_total_loss = (weights * loss).mean()

        gradient_scale = 1 / self._cfg.num_unroll_steps
        weighted_total_loss.register_hook(lambda grad: grad * gradient_scale)
        self._optimizer.zero_grad()
        weighted_total_loss.backward()
        if self._cfg.multi_gpu:
            self.sync_gradients(self._learn_model)
        total_grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(
            self._learn_model.parameters(), self._cfg.grad_clip_value
        )
        self._optimizer.step()
        if self._cfg.cos_lr_scheduler or self._cfg.piecewise_decay_lr_scheduler:
            self.lr_scheduler.step()

        # ==============================================================
        # the core target model update step.
        # ==============================================================
        self._target_model.update(self._learn_model.state_dict())

        # Batch all scalar logging reductions into a single device-to-host transfer
        # instead of ~20 sequential .item() stream-synchronizing round trips.
        with torch.no_grad():
            device = weighted_total_loss.device
            zero_scalar = torch.zeros((), device=device, dtype=torch.float32)
            tpe_scalar = (
                target_policy_entropy.detach().float()
                if isinstance(target_policy_entropy, torch.Tensor)
                else torch.tensor(float(target_policy_entropy), device=device, dtype=torch.float32)
            )
            grad_norm_scalar = (
                total_grad_norm_before_clip.detach().float()
                if isinstance(total_grad_norm_before_clip, torch.Tensor)
                else torch.tensor(float(total_grad_norm_before_clip), device=device, dtype=torch.float32)
            )
            pred_vp_scalar = (
                (predicted_value_prefixs_sum / self._cfg.num_unroll_steps).detach().float()
                if (self._cfg.monitor_extra_statistics and self._cfg.num_unroll_steps > 0)
                else zero_scalar
            )
            pred_v_scalar = (
                (predicted_values_sum / (self._cfg.num_unroll_steps + 1)).detach().float()
                if self._cfg.monitor_extra_statistics
                else zero_scalar
            )
            stat_tensors = [
                weighted_total_loss.detach().float(),
                loss.detach().mean().float(),
                policy_loss.detach().mean().float(),
                policy_entropy.detach().float(),
                tpe_scalar,
                value_prefix_loss.detach().mean().float(),
                value_loss.detach().mean().float(),
                consistency_loss.detach().mean().float(),
                target_value_prefix.detach().mean().float(),
                target_value.detach().mean().float(),
                transformed_target_value_prefix.detach().mean().float(),
                transformed_target_value.detach().mean().float(),
                pred_vp_scalar,
                pred_v_scalar,
                grad_norm_scalar,
            ]
            if self._cfg.model.continuous_action_space:
                mu0 = mu[:, 0].detach().float()
                sig = sigma.detach().float()
                tsa0 = target_sampled_actions[:, :, 0].detach().float()
                stat_tensors.extend([
                    mu0.max(), mu0.min(), mu0.mean(),
                    sig.max(), sig.min(), sig.mean(),
                    tsa0.max(), tsa0.min(), tsa0.mean(),
                ])
            else:
                tsa_f = target_sampled_actions.detach().float()
                stat_tensors.extend([
                    tsa_f.max(), tsa_f.min(), tsa_f.mean(),
                    (action_batch[:, 0] == 0).float().mean(),
                    root_policy_action0_prob.detach().float(),
                ])
            stats_cpu = torch.stack(stat_tensors).cpu().tolist()

        value_priority = value_priority_tensor.cpu().numpy()

        (
            weighted_total_loss_v,
            total_loss_v,
            policy_loss_v,
            policy_entropy_v,
            target_policy_entropy_v,
            value_prefix_loss_v,
            value_loss_v,
            consistency_loss_v,
            target_value_prefix_v,
            target_value_v,
            transformed_target_value_prefix_v,
            transformed_target_value_v,
            predicted_value_prefixs_mean,
            predicted_values_mean,
            total_grad_norm_v,
        ) = stats_cpu[:15]

        return_data = {
            'cur_lr': self._optimizer.param_groups[0]['lr'],
            'collect_mcts_temperature': self._collect_mcts_temperature,
            'weighted_total_loss': weighted_total_loss_v,
            'total_loss': total_loss_v,
            'policy_loss': policy_loss_v,
            'policy_entropy': policy_entropy_v,
            'target_policy_entropy': target_policy_entropy_v,
            'value_prefix_loss': value_prefix_loss_v,
            'value_loss': value_loss_v,
            'consistency_loss': consistency_loss_v / self._cfg.num_unroll_steps,

            # ==============================================================
            # priority related
            # ==============================================================
            'value_priority': float(value_priority.mean()),
            'value_priority_orig': value_priority,
            'target_value_prefix': target_value_prefix_v,
            'target_value': target_value_v,
            'transformed_target_value_prefix': transformed_target_value_prefix_v,
            'transformed_target_value': transformed_target_value_v,
            'predicted_value_prefixs': predicted_value_prefixs_mean,
            'predicted_values': predicted_values_mean
        }

        if self._cfg.model.continuous_action_space:
            (
                mu_max, mu_min, mu_mean,
                sigma_max, sigma_min, sigma_mean,
                tsa_max, tsa_min, tsa_mean,
            ) = stats_cpu[15:]
            return_data.update({
                # ==============================================================
                # sampled related core code
                # ==============================================================
                'policy_mu_max': mu_max,
                'policy_mu_min': mu_min,
                'policy_mu_mean': mu_mean,
                'policy_sigma_max': sigma_max,
                'policy_sigma_min': sigma_min,
                'policy_sigma_mean': sigma_mean,
                # take the fist dim in action space
                'target_sampled_actions_max': tsa_max,
                'target_sampled_actions_min': tsa_min,
                'target_sampled_actions_mean': tsa_mean,
                'total_grad_norm_before_clip': total_grad_norm_v
            })
        else:
            tsa_max, tsa_min, tsa_mean, action0_rate, action0_prob = stats_cpu[15:]
            return_data.update({
                # ==============================================================
                # sampled related core code
                # ==============================================================
                # take the fist dim in action space
                'target_sampled_actions_max': tsa_max,
                'target_sampled_actions_min': tsa_min,
                'target_sampled_actions_mean': tsa_mean,
                'action0_taken_rate': action0_rate,
                'policy_action0_prob': action0_prob,
                'total_grad_norm_before_clip': total_grad_norm_v
            })

        return return_data

    def _calculate_policy_loss_cont(
            self, policy_loss: torch.Tensor, policy_logits: torch.Tensor, target_policy: torch.Tensor,
            mask_batch: torch.Tensor, child_sampled_actions_batch: torch.Tensor, unroll_step: int
    ) -> Tuple[torch.Tensor]:
        """
        Overview:
            Calculate the policy loss for continuous action space.
        Arguments:
            - policy_loss (:obj:`torch.Tensor`): The policy loss tensor.
            - policy_logits (:obj:`torch.Tensor`): The policy logits tensor.
            - target_policy (:obj:`torch.Tensor`): The target policy tensor.
            - mask_batch (:obj:`torch.Tensor`): The mask tensor.
            - child_sampled_actions_batch (:obj:`torch.Tensor`): The child sampled actions tensor.
            - unroll_step (:obj:`int`): The unroll step.
        Returns:
            - policy_loss (:obj:`torch.Tensor`): The policy loss tensor.
            - policy_entropy (:obj:`torch.Tensor`): The policy entropy tensor.
            - policy_entropy_loss (:obj:`torch.Tensor`): The policy entropy loss tensor.
            - target_policy_entropy (:obj:`torch.Tensor`): The target policy entropy tensor.
            - target_sampled_actions (:obj:`torch.Tensor`): The target sampled actions tensor.
            - mu (:obj:`torch.Tensor`): The mu tensor.
            - sigma (:obj:`torch.Tensor`): The sigma tensor.
        """
        (mu, sigma
         ) = policy_logits[:, :self._cfg.model.action_space_size], policy_logits[:, -self._cfg.model.action_space_size:]

        dist = Independent(Normal(mu, sigma), 1)

        # take the init hypothetical step k=unroll_step
        target_normalized_visit_count = target_policy[:, unroll_step]

        # ******* NOTE: target_policy_entropy is only for debug.  ******
        non_masked_indices = torch.nonzero(mask_batch[:, unroll_step]).squeeze(-1)
        # Check if there are any unmasked rows
        if len(non_masked_indices) > 0:
            target_normalized_visit_count_masked = torch.index_select(
                target_normalized_visit_count, 0, non_masked_indices
            )
            target_dist = Categorical(target_normalized_visit_count_masked)
            target_policy_entropy = target_dist.entropy().mean()
        else:
            # Set target_policy_entropy to 0 if all rows are masked
            target_policy_entropy = 0

        # shape: (batch_size, num_unroll_steps, num_of_sampled_actions, action_dim) -> (batch_size,
        # num_of_sampled_actions, action_dim) e.g. (4, 6, 20, 2) ->  (4, 20, 2)
        target_sampled_actions = child_sampled_actions_batch[:, unroll_step]

        step_mask = (mask_batch[:, unroll_step] != 0).to(policy_loss.dtype)
        valid_count = step_mask.sum()
        entropy = dist.entropy()
        policy_entropy = torch.where(
            valid_count > 0,
            (entropy * step_mask).sum() / valid_count.clamp_min(1.0),
            torch.zeros((), device=entropy.device, dtype=entropy.dtype),
        )
        policy_entropy_loss = -entropy * mask_batch[:, unroll_step]

        # Project the sampled-based improved policy back onto the space of representable policies. calculate KL
        # loss (batch_size, num_of_sampled_actions) -> (4,20) target_normalized_visit_count is
        # categorical distribution, the range of target_log_prob_sampled_actions is (-inf, 0), add 1e-6 for
        # numerical stability.
        target_log_prob_sampled_actions = torch.log(target_normalized_visit_count + 1e-6)
        log_prob_sampled_actions = []
        for k in range(self._cfg.model.num_of_sampled_actions):
            # target_sampled_actions[:,i,:].shape: batch_size, action_dim -> 4,2
            # dist.log_prob(target_sampled_actions[:,i,:]).shape: batch_size -> 4
            # dist is normal distribution, the range of log_prob_sampled_actions is (-inf, inf)

            # way 1:
            # log_prob = dist.log_prob(target_sampled_actions[:, k, :])

            # way 2: SAC-like
            y = 1 - target_sampled_actions[:, k, :].pow(2)

            # NOTE: for numerical stability.
            min_val = torch.tensor(-1 + 1e-6).to(target_sampled_actions.device)
            max_val = torch.tensor(1 - 1e-6).to(target_sampled_actions.device)
            target_sampled_actions_clamped = torch.clamp(target_sampled_actions[:, k, :], min_val, max_val)
            target_sampled_actions_before_tanh = torch.arctanh(target_sampled_actions_clamped)

            # keep dimension for loss computation (usually for action space is 1 env. e.g. pendulum)
            log_prob = dist.log_prob(target_sampled_actions_before_tanh).unsqueeze(-1)
            log_prob = log_prob - torch.log(y + 1e-6).sum(-1, keepdim=True)
            log_prob = log_prob.squeeze(-1)

            log_prob_sampled_actions.append(log_prob)

        # shape: (batch_size, num_of_sampled_actions) e.g. (4,20)
        log_prob_sampled_actions = torch.stack(log_prob_sampled_actions, dim=-1)

        if self._cfg.normalize_prob_of_sampled_actions:
            # normalize the prob of sampled actions
            prob_sampled_actions_norm = torch.exp(log_prob_sampled_actions) / torch.exp(log_prob_sampled_actions).sum(
                -1
            ).unsqueeze(-1).repeat(1, log_prob_sampled_actions.shape[-1]).detach()
            # the above line is equal to the following line.
            # prob_sampled_actions_norm = F.normalize(torch.exp(log_prob_sampled_actions), p=1., dim=-1, eps=1e-6)
            log_prob_sampled_actions = torch.log(prob_sampled_actions_norm + 1e-6)

        # NOTE: the +=.
        if self._cfg.policy_loss_type == 'KL':
            # KL divergence loss: sum( p* log(p/q) ) = sum( p*log(p) - p*log(q) )= sum( p*log(p)) - sum( p*log(q) )
            policy_loss += (
                                   torch.exp(target_log_prob_sampled_actions.detach()) *
                                   (target_log_prob_sampled_actions.detach() - log_prob_sampled_actions)
                           ).sum(-1) * mask_batch[:, unroll_step]
        elif self._cfg.policy_loss_type == 'cross_entropy':
            # cross_entropy loss: - sum(p * log (q) )
            policy_loss += -torch.sum(
                torch.exp(target_log_prob_sampled_actions.detach()) * log_prob_sampled_actions, 1
            ) * mask_batch[:, unroll_step]

        return policy_loss, policy_entropy, policy_entropy_loss, target_policy_entropy, target_sampled_actions, mu, sigma

    def _calculate_policy_loss_disc(
            self, policy_loss: torch.Tensor, policy_logits: torch.Tensor, target_policy: torch.Tensor,
            mask_batch: torch.Tensor, child_sampled_actions_batch: torch.Tensor, unroll_step: int
    ) -> Tuple[torch.Tensor]:
        """
        Overview:
            Calculate the policy loss for discrete action space.
        Arguments:
            - policy_loss (:obj:`torch.Tensor`): The policy loss tensor.
            - policy_logits (:obj:`torch.Tensor`): The policy logits tensor.
            - target_policy (:obj:`torch.Tensor`): The target policy tensor.
            - mask_batch (:obj:`torch.Tensor`): The mask tensor.
            - child_sampled_actions_batch (:obj:`torch.Tensor`): The child sampled actions tensor.
            - unroll_step (:obj:`int`): The unroll step.
        Returns:
            - policy_loss (:obj:`torch.Tensor`): The policy loss tensor.
            - policy_entropy (:obj:`torch.Tensor`): The policy entropy tensor.
            - policy_entropy_loss (:obj:`torch.Tensor`): The policy entropy loss tensor.
            - target_policy_entropy (:obj:`torch.Tensor`): The target policy entropy tensor.
            - target_sampled_actions (:obj:`torch.Tensor`): The target sampled actions tensor.
        """
        # Use log_softmax so extreme negative logits (< -89 in fp32) cannot underflow
        # prob to 0.0 and produce 0.0 * log(0.0) = NaN in the entropy term.
        log_prob_all = torch.log_softmax(policy_logits, dim=-1)
        prob = log_prob_all.exp()

        # take the init hypothetical step k=unroll_step
        target_normalized_visit_count = target_policy[:, unroll_step]

        # shape: (batch_size, num_unroll_steps, num_of_sampled_actions, action_dim) -> (batch_size,
        # num_of_sampled_actions, action_dim) e.g. (4, 6, 20, 2) ->  (4, 20, 2)
        target_sampled_actions = child_sampled_actions_batch[:, unroll_step]

        # Vectorized gather over all K sampled actions:
        # ptree produces (batch_size, K) while ctree produces (batch_size, K, 1).
        action_indices = target_sampled_actions.reshape(policy_logits.size(0), -1).long()
        valid_bool = action_indices >= 0
        is_valid = valid_bool.to(prob.dtype)
        # Redirect dummy actions (-1) to index 0 to avoid CUDA index-out-of-bounds.
        safe_indices = action_indices.clamp_min(0)

        # Mask out dummy (-1) slots and clamp to >=0 so zero-visit / dummy slots never leak weight.
        target_probs = target_normalized_visit_count.detach().clamp_min(0.0) * is_valid
        positive_target = target_probs > 0
        safe_target_log_probs = torch.where(
            positive_target,
            torch.log(target_probs.clamp_min(1e-12)),
            torch.zeros_like(target_probs),
        )

        # Note: The target_policy_entropy is just for debugging.
        # Compute masked mean without torch.nonzero() to avoid mid-unroll GPU->CPU syncs.
        step_mask = (mask_batch[:, unroll_step] != 0).to(target_normalized_visit_count.dtype)
        row_target_entropy = -(target_probs * safe_target_log_probs).sum(-1)
        valid_count = step_mask.sum()
        target_policy_entropy = torch.where(
            valid_count > 0,
            (row_target_entropy * step_mask).sum() / valid_count.clamp_min(1.0),
            torch.zeros((), device=target_normalized_visit_count.device, dtype=target_normalized_visit_count.dtype),
        )

        entropy = -(prob * log_prob_all).sum(-1)
        policy_entropy = torch.where(
            valid_count > 0,
            (entropy * step_mask).sum() / valid_count.clamp_min(1.0),
            torch.zeros((), device=entropy.device, dtype=entropy.dtype),
        )
        policy_entropy_loss = -entropy * mask_batch[:, unroll_step]

        # Gather directly from log_softmax (full unmasked action space) so low-probability
        # sampled actions keep exact gradients without log(p + 1e-6) vanishing/saturation.
        log_prob_sampled_actions = log_prob_all.gather(-1, safe_indices) * is_valid

        if self._cfg.normalize_prob_of_sampled_actions:
            # Normalize over valid sampled actions in log-space to avoid exp() underflow.
            masked_log_probs = log_prob_sampled_actions.masked_fill(~valid_bool, float('-inf'))
            has_valid = valid_bool.any(dim=-1, keepdim=True)
            safe_masked_log_probs = torch.where(has_valid, masked_log_probs, torch.zeros_like(masked_log_probs))
            log_denom = torch.where(
                has_valid,
                torch.logsumexp(safe_masked_log_probs, dim=-1, keepdim=True),
                torch.zeros_like(masked_log_probs[:, :1]),
            ).detach()
            log_prob_sampled_actions = (log_prob_sampled_actions - log_denom) * is_valid

        # NOTE: the +=.
        if self._cfg.policy_loss_type == 'KL':
            # KL divergence loss: sum( p * (log(p) - log(q)) ) with 0 * log(0) = 0
            policy_loss += (
                target_probs * (safe_target_log_probs - log_prob_sampled_actions)
            ).sum(-1) * mask_batch[:, unroll_step]
        elif self._cfg.policy_loss_type == 'cross_entropy':
            # cross_entropy loss: - sum( p * log(q) )
            policy_loss += -(target_probs * log_prob_sampled_actions).sum(-1) * mask_batch[:, unroll_step]

        return policy_loss, policy_entropy, policy_entropy_loss, target_policy_entropy, target_sampled_actions

    def _validate_policy_target_type(self) -> None:
        target_type = self._cfg.get('policy_target_type', 'visit_count')
        if target_type not in ('visit_count', 'completed_q'):
            raise ValueError(
                f"Unsupported policy_target_type={target_type!r}; expected 'visit_count' or 'completed_q'."
            )
        if target_type == 'completed_q' and self._cfg.model.continuous_action_space:
            raise NotImplementedError(
                "policy_target_type='completed_q' is currently only supported for discrete action spaces."
            )

    def _init_collect(self) -> None:
        """
          Overview:
              Collect mode init method. Called by ``self.__init__``. Initialize the collect model and MCTS utils.
          """
        self._validate_policy_target_type()
        self._init_scalar_transforms()
        self._collect_model = self._model
        if self._cfg.mcts_ctree:
            self._mcts_collect = MCTSCtree(self._cfg)
        else:
            self._mcts_collect = MCTSPtree(self._cfg)
        self._collect_mcts_temperature = 1

    def _forward_collect(
            self,
            data: torch.Tensor,
            action_mask: list = None,
            temperature: float = 1,
            to_play: List = [-1],
            epsilon: float = 0.25,
            ready_env_id: np.array = None,
            **kwargs,
    ):
        """
        Overview:
            The forward function for collecting data in collect mode. Use model to execute MCTS search.
            Choosing the action through sampling during the collect mode.
        Arguments:
            - data (:obj:`torch.Tensor`): The input data, i.e. the observation.
            - action_mask (:obj:`list`): The action mask, i.e. the action that cannot be selected.
            - temperature (:obj:`float`): The temperature of the policy.
            - to_play (:obj:`int`): The player to play.
            - ready_env_id (:obj:`list`): The id of the env that is ready to collect.
        Shape:
            - data (:obj:`torch.Tensor`):
                - For Atari, :math:`(N, C*S, H, W)`, where N is the number of collect_env, C is the number of channels, \
                    S is the number of stacked frames, H is the height of the image, W is the width of the image.
                - For lunarlander, :math:`(N, O)`, where N is the number of collect_env, O is the observation space size.
            - action_mask: :math:`(N, action_space_size)`, where N is the number of collect_env.
            - temperature: :math:`(1, )`.
            - to_play: :math:`(N, 1)`, where N is the number of collect_env.
            - ready_env_id: None
        Returns:
            - output (:obj:`Dict[int, Any]`): Dict type data, the keys including ``action``, ``distributions``, \
                ``visit_count_distribution_entropy``, ``value``, ``pred_value``, ``policy_logits``.
        """
        self._collect_model.eval()
        self._collect_mcts_temperature = temperature
        active_collect_env_num = data.shape[0]
        if ready_env_id is None:
            ready_env_id = np.arange(active_collect_env_num)
        output = {i: None for i in ready_env_id}
        with torch.no_grad():
            # data shape [B, S x C, W, H], e.g. {Tensor:(B, 12, 96, 96)}
            network_output = self._collect_model.initial_inference(data)
            latent_state_roots, value_prefix_roots, reward_hidden_state_roots, pred_values, policy_logits = ez_network_output_unpack(
                network_output
            )

            pred_values = self.value_inverse_scalar_transform_handle(pred_values).detach().cpu().numpy()
            if self._cfg.mcts_ctree:
                # Keep root latent and LSTM hidden states on device for device-resident CTree MCTS pool.
                latent_state_roots = latent_state_roots.detach()
                reward_hidden_state_roots = (
                    reward_hidden_state_roots[0].detach(),
                    reward_hidden_state_roots[1].detach(),
                )
            else:
                latent_state_roots = latent_state_roots.detach().cpu().numpy()
                reward_hidden_state_roots = (
                    reward_hidden_state_roots[0].detach().cpu().numpy(),
                    reward_hidden_state_roots[1].detach().cpu().numpy()
                )
            policy_logits = policy_logits.detach().cpu().numpy().tolist()

            if self._cfg.model.continuous_action_space is True:
                # when the action space of the environment is continuous, action_mask[:] is None.
                # NOTE: in continuous action space env: we set all legal_actions as -1
                legal_actions = [
                    [-1 for _ in range(self._cfg.model.num_of_sampled_actions)] for _ in range(active_collect_env_num)
                ]
            else:
                legal_actions = [
                    np.flatnonzero(action_mask[j] == 1).tolist()
                    if isinstance(action_mask[j], np.ndarray)
                    else [i for i, x in enumerate(action_mask[j]) if x == 1]
                    for j in range(active_collect_env_num)
                ]

            if self._cfg.mcts_ctree:
                # cpp mcts_tree
                roots = MCTSCtree.roots(
                    active_collect_env_num, legal_actions, self._cfg.model.action_space_size,
                    self._cfg.model.num_of_sampled_actions, self._cfg.model.continuous_action_space
                )
            else:
                # python mcts_tree
                roots = MCTSPtree.roots(
                    active_collect_env_num, legal_actions, self._cfg.model.action_space_size,
                    self._cfg.model.num_of_sampled_actions, self._cfg.model.continuous_action_space
                )

            # the only difference between collect and eval is the dirichlet noise
            noises = [
                np.random.dirichlet([self._cfg.root_dirichlet_alpha] * int(self._cfg.model.num_of_sampled_actions)
                                    ).astype(np.float32).tolist() for j in range(active_collect_env_num)
            ]

            roots.prepare(self._cfg.root_noise_weight, noises, value_prefix_roots, policy_logits, to_play)
            self._mcts_collect.search(
                roots, self._collect_model, latent_state_roots, reward_hidden_state_roots, to_play
            )

            # list of list, shape: ``{list: batch_size} -> {list: action_space_size}``
            roots_visit_count_distributions = roots.get_distributions()
            roots_values = roots.get_values()  # shape: {list: batch_size}
            roots_sampled_actions = roots.get_sampled_actions()  # {list: 1}->{list:6}
            use_completed_q = self._cfg.get('policy_target_type', 'visit_count') == 'completed_q'
            roots_child_q_values = (
                roots.get_children_q_values(float(self._cfg.discount_factor)) if use_completed_q else None
            )

            for i, env_id in enumerate(ready_env_id):
                distributions, value = roots_visit_count_distributions[i], roots_values[i]
                if self._cfg.mcts_ctree:
                    # In ctree, the method roots.get_sampled_actions() returns a list object.
                    root_sampled_actions = np.array([action for action in roots_sampled_actions[i]])
                else:
                    # In ptree, the same method roots.get_sampled_actions() returns an Action object.
                    root_sampled_actions = np.array([action.value for action in roots_sampled_actions[i]])

                if use_completed_q:
                    distributions = compute_completed_q_policy(
                        visit_counts=distributions,
                        child_q_values=roots_child_q_values[i],
                        sampled_actions=root_sampled_actions,
                        policy_logits=policy_logits[i],
                        raw_value=float(np.asarray(pred_values[i]).reshape(-1)[0]),
                        c_visit=float(self._cfg.get('completed_q_c_visit', 50.0)),
                        c_scale=float(self._cfg.get('completed_q_c_scale', 1.0)),
                    )

                # NOTE: Only legal actions possess visit counts, so the ``action_index_in_legal_action_set`` represents
                # the index within the legal action set, rather than the index in the entire action set.
                action, visit_count_distribution_entropy = select_action(
                    distributions, temperature=self._collect_mcts_temperature, deterministic=False
                )

                if self._cfg.mcts_ctree:
                    # In ctree, the method roots.get_sampled_actions() returns a list object.
                    action = np.array(roots_sampled_actions[i][action])
                else:
                    # In ptree, the same method roots.get_sampled_actions() returns an Action object.
                    action = roots_sampled_actions[i][action].value

                if not self._cfg.model.continuous_action_space:
                    # Check if it's a NumPy array/Tensor with a shape
                    if hasattr(action, 'shape'):
                        if len(action.shape) == 0:
                            action = int(action)
                        elif len(action.shape) == 1:
                            action = int(action[0])
                    else:
                        # It's already a pure Python int (or float), just cast to be safe
                        action = int(action)

                output[env_id] = {
                    'action': action,
                    'visit_count_distributions': distributions,
                    'root_sampled_actions': root_sampled_actions,
                    'visit_count_distribution_entropy': visit_count_distribution_entropy,
                    'searched_value': value,
                    'predicted_value': pred_values[i],
                    'predicted_policy_logits': policy_logits[i],
                }

        return output

    def _init_eval(self) -> None:
        """
         Overview:
             Evaluate mode init method. Called by ``self.__init__``. Initialize the eval model and MCTS utils.
         """
        self._validate_policy_target_type()
        self._init_scalar_transforms()
        self._eval_model = self._model
        if self._cfg.mcts_ctree:
            self._mcts_eval = MCTSCtree(self._cfg)
        else:
            self._mcts_eval = MCTSPtree(self._cfg)

    def _forward_eval(self, data: torch.Tensor, action_mask: list, to_play: List = [-1], ready_env_id: np.array = None, **kwargs):
        """
         Overview:
             The forward function for evaluating the current policy in eval mode. Use model to execute MCTS search.
             Choosing the action with the highest value (argmax) rather than sampling during the eval mode.
         Arguments:
             - data (:obj:`torch.Tensor`): The input data, i.e. the observation.
             - action_mask (:obj:`list`): The action mask, i.e. the action that cannot be selected.
             - to_play (:obj:`int`): The player to play.
             - ready_env_id (:obj:`list`): The id of the env that is ready to collect.
         Shape:
             - data (:obj:`torch.Tensor`):
                 - For Atari, :math:`(N, C*S, H, W)`, where N is the number of collect_env, C is the number of channels, \
                     S is the number of stacked frames, H is the height of the image, W is the width of the image.
                 - For lunarlander, :math:`(N, O)`, where N is the number of collect_env, O is the observation space size.
             - action_mask: :math:`(N, action_space_size)`, where N is the number of collect_env.
             - to_play: :math:`(N, 1)`, where N is the number of collect_env.
             - ready_env_id: None
         Returns:
             - output (:obj:`Dict[int, Any]`): Dict type data, the keys including ``action``, ``distributions``, \
                 ``visit_count_distribution_entropy``, ``value``, ``pred_value``, ``policy_logits``.
         """
        self._eval_model.eval()
        active_eval_env_num = data.shape[0]
        if ready_env_id is None:
            ready_env_id = np.arange(active_eval_env_num)
        output = {i: None for i in ready_env_id}
        with torch.no_grad():
            # data shape [B, S x C, W, H], e.g. {Tensor:(B, 12, 96, 96)}
            network_output = self._eval_model.initial_inference(data)
            latent_state_roots, value_prefix_roots, reward_hidden_state_roots, pred_values, policy_logits = ez_network_output_unpack(
                network_output
            )

            if not self._eval_model.training:
                # if not in training, obtain the scalars of the value/reward
                pred_values = self.value_inverse_scalar_transform_handle(pred_values).detach().cpu().numpy()  # shape（B, 1）
                if self._cfg.mcts_ctree:
                    # Keep root latent and LSTM hidden states on device for device-resident CTree MCTS pool.
                    latent_state_roots = latent_state_roots.detach()
                    reward_hidden_state_roots = (
                        reward_hidden_state_roots[0].detach(),
                        reward_hidden_state_roots[1].detach(),
                    )
                else:
                    latent_state_roots = latent_state_roots.detach().cpu().numpy()
                    # Intentionally all zeros at root (depth 0): the value-prefix LSTM has no unrolled steps yet
                    # and is populated during recurrent_inference (resetting every lstm_horizon_len steps).
                    reward_hidden_state_roots = (
                        reward_hidden_state_roots[0].detach().cpu().numpy(),
                        reward_hidden_state_roots[1].detach().cpu().numpy()
                    )
                policy_logits = policy_logits.detach().cpu().numpy().tolist()  # list shape（B, A）

            if self._cfg.model.continuous_action_space is True:
                # when the action space of the environment is continuous, action_mask[:] is None.
                # NOTE: in continuous action space env: we set all legal_actions as -1
                legal_actions = [
                    [-1 for _ in range(self._cfg.model.num_of_sampled_actions)] for _ in range(active_eval_env_num)
                ]
            else:
                legal_actions = [
                    np.flatnonzero(action_mask[j] == 1).tolist()
                    if isinstance(action_mask[j], np.ndarray)
                    else [i for i, x in enumerate(action_mask[j]) if x == 1]
                    for j in range(active_eval_env_num)
                ]

            # cpp mcts_tree
            if self._cfg.mcts_ctree:
                roots = MCTSCtree.roots(
                    active_eval_env_num, legal_actions, self._cfg.model.action_space_size,
                    self._cfg.model.num_of_sampled_actions, self._cfg.model.continuous_action_space
                )
            else:
                # python mcts_tree
                roots = MCTSPtree.roots(
                    active_eval_env_num, legal_actions, self._cfg.model.action_space_size,
                    self._cfg.model.num_of_sampled_actions, self._cfg.model.continuous_action_space
                )

            # In self_play_mode board games, the dynamics/value model is trained on alternating
            # two-player perspectives. Some board-game envs (e.g. TicTacToe in eval_mode) emit
            # to_play=-1, which would disable minimax negation in MCTS during evaluation.
            if self._cfg.env_type == 'board_games' and self._cfg.battle_mode == 'self_play_mode':
                to_play = [1 if int(tp) == -1 else int(tp) for tp in to_play]

            roots.prepare_no_noise(value_prefix_roots, policy_logits, to_play)
            self._mcts_eval.search(roots, self._eval_model, latent_state_roots, reward_hidden_state_roots, to_play)

            # list of list, shape: ``{list: batch_size} -> {list: action_space_size}``
            roots_visit_count_distributions = roots.get_distributions()
            roots_values = roots.get_values()  # shape: {list: batch_size}
            # ==============================================================
            # sampled related core code
            # ==============================================================
            roots_sampled_actions = roots.get_sampled_actions(
            )  # shape: ``{list: batch_size} ->{list: action_space_size}``
            use_completed_q = self._cfg.get('policy_target_type', 'visit_count') == 'completed_q'
            roots_child_q_values = (
                roots.get_children_q_values(float(self._cfg.discount_factor)) if use_completed_q else None
            )

            for i, env_id in enumerate(ready_env_id):
                distributions, value = roots_visit_count_distributions[i], roots_values[i]
                try:
                    root_sampled_actions = np.array([action.value for action in roots_sampled_actions[i]])
                except Exception:
                    # logging.warning('ctree_sampled_efficientzero roots.get_sampled_actions() return list')
                    root_sampled_actions = np.array([action for action in roots_sampled_actions[i]])

                if use_completed_q:
                    distributions = compute_completed_q_policy(
                        visit_counts=distributions,
                        child_q_values=roots_child_q_values[i],
                        sampled_actions=root_sampled_actions,
                        policy_logits=policy_logits[i],
                        raw_value=float(np.asarray(pred_values[i]).reshape(-1)[0]),
                        c_visit=float(self._cfg.get('completed_q_c_visit', 50.0)),
                        c_scale=float(self._cfg.get('completed_q_c_scale', 1.0)),
                    )
                # NOTE: Only legal actions possess visit counts, so the ``action_index_in_legal_action_set`` represents
                # the index within the legal action set, rather than the index in the entire action set.
                # Setting deterministic=True implies choosing the action with the highest value (argmax) rather than sampling during the evaluation phase.
                action, visit_count_distribution_entropy = select_action(
                    distributions, temperature=1, deterministic=True
                )
                # ==============================================================
                # sampled related core code
                # ==============================================================

                try:
                    action = roots_sampled_actions[i][action].value
                    # logging.warning('ptree_sampled_efficientzero roots.get_sampled_actions() return array')
                except Exception:
                    # logging.warning('ctree_sampled_efficientzero roots.get_sampled_actions() return list')
                    action = np.array(roots_sampled_actions[i][action])

                if not self._cfg.model.continuous_action_space:
                    # Check if it's a NumPy array/Tensor with a shape
                    if hasattr(action, 'shape'):
                        if len(action.shape) == 0:
                            action = int(action)
                        elif len(action.shape) == 1:
                            action = int(action[0])
                    else:
                        # It's already a pure Python int (or float), just cast to be safe
                        action = int(action)
                        
                output[env_id] = {
                    'action': action,
                    'visit_count_distributions': distributions,
                    'root_sampled_actions': root_sampled_actions,
                    'visit_count_distribution_entropy': visit_count_distribution_entropy,
                    'searched_value': value,
                    'predicted_value': pred_values[i],
                    'predicted_policy_logits': policy_logits[i],
                }

        return output

    def _monitor_vars_learn(self) -> List[str]:
        """
        Overview:
             Register the variables to be monitored in learn mode. The registered variables will be logged in
             tensorboard according to the return value ``_forward_learn``.
        """
        if self._cfg.model.continuous_action_space:
            return [
                'collect_mcts_temperature',
                'cur_lr',
                'total_loss',
                'weighted_total_loss',
                'policy_loss',
                'value_prefix_loss',
                'value_loss',
                'consistency_loss',
                'value_priority',
                'target_value_prefix',
                'target_value',
                'predicted_value_prefixs',
                'predicted_values',
                'transformed_target_value_prefix',
                'transformed_target_value',

                # ==============================================================
                # sampled related core code
                # ==============================================================
                'policy_entropy',
                'target_policy_entropy',
                'policy_mu_max',
                'policy_mu_min',
                'policy_mu_mean',
                'policy_sigma_max',
                'policy_sigma_min',
                'policy_sigma_mean',
                # take the fist dim in action space
                'target_sampled_actions_max',
                'target_sampled_actions_min',
                'target_sampled_actions_mean',
                'total_grad_norm_before_clip',
            ]
        else:
            return [
                'collect_mcts_temperature',
                'cur_lr',
                'total_loss',
                'weighted_total_loss',
                'loss_mean',
                'policy_loss',
                'value_prefix_loss',
                'value_loss',
                'consistency_loss',
                'value_priority',
                'target_value_prefix',
                'target_value',
                'predicted_value_prefixs',
                'predicted_values',
                'transformed_target_value_prefix',
                'transformed_target_value',

                # ==============================================================
                # sampled related core code
                # ==============================================================
                'policy_entropy',
                'target_policy_entropy',

                # take the fist dim in action space
                'target_sampled_actions_max',
                'target_sampled_actions_min',
                'target_sampled_actions_mean',
                'action0_taken_rate',
                'policy_action0_prob',
                'total_grad_norm_before_clip',
            ]

    def _state_dict_learn(self) -> Dict[str, Any]:
        """
        Overview:
            Return the state_dict of learn mode, usually including model and optimizer.
        Returns:
            - state_dict (:obj:`Dict[str, Any]`): the dict of current policy learn state, for saving and restoring.
        """
        state_dict: Dict[str, Any] = {
            'model': self._learn_model.state_dict(),
            'target_model': self._target_model.state_dict(),
            'optimizer': self._optimizer.state_dict(),
        }
        if hasattr(self, 'lr_scheduler') and self.lr_scheduler is not None:
            state_dict['lr_scheduler'] = self.lr_scheduler.state_dict()
        return state_dict

    def _load_state_dict_learn(self, state_dict: Dict[str, Any]) -> None:
        """
        Overview:
            Load the state_dict variable into policy learn mode.
        Arguments:
            - state_dict (:obj:`Dict[str, Any]`): the dict of policy learn state saved before.
        """
        self._learn_model.load_state_dict(state_dict['model'])
        self._target_model.load_state_dict(state_dict['target_model'])
        prev_fused = [bool(g.get('fused', False)) for g in self._optimizer.param_groups]
        self._optimizer.load_state_dict(state_dict['optimizer'])
        # Keep each param group's ``fused`` flag aligned with the live optimizer rather than the
        # saved checkpoint (so unfused -> fused CUDA resumes stay fused, and fused CUDA -> CPU
        # resumes stay unfused with CPU step tensors).
        if 'fused' in getattr(self._optimizer, 'defaults', {}):
            for group, was_fused in zip(self._optimizer.param_groups, prev_fused):
                can_fuse = (
                    was_fused
                    and bool(group['params'])
                    and all(p.is_cuda and p.is_floating_point() for p in group['params'])
                )
                group['fused'] = can_fuse
                target_step_device = group['params'][0].device if can_fuse else torch.device('cpu')
                for p in group['params']:
                    st = self._optimizer.state.get(p)
                    if (
                        st is not None
                        and isinstance(st.get('step'), torch.Tensor)
                        and st['step'].device != target_step_device
                    ):
                        st['step'] = st['step'].to(target_step_device)
        if hasattr(self, 'lr_scheduler') and self.lr_scheduler is not None and 'lr_scheduler' in state_dict:
            self.lr_scheduler.load_state_dict(state_dict['lr_scheduler'])

    def _process_transition(self, obs, policy_output, timestep):
        # be compatible with DI-engine Policy class
        pass

    def _get_train_sample(self, data):
        # be compatible with DI-engine Policy class
        pass
