import os
import shutil
import json
from copy import deepcopy
import logging
import time
import tree
import numpy as np
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from flax.training import orbax_utils
import orbax.checkpoint
import optax
import wandb
from trust_region_irl.hidden_metrics import hidden

from trust_region_irl.algorithms.airl_ppo.flax_full_jit.general_properties import GeneralProperties
from trust_region_irl.algorithms.airl_ppo.flax_full_jit.policy import get_policy, cap_std_dev
from trust_region_irl.algorithms.airl_ppo.flax_full_jit.critic import get_critic
from trust_region_irl.algorithms.airl_ppo.flax_full_jit.discriminator import get_discriminator
from trust_region_irl.algorithms.airl_ppo.flax_full_jit.data_utils import prepare_expert_data, expert_data_spec

rlx_logger = logging.getLogger("rl_x")


class AIRL_PPO:
    def __init__(self, config, train_env, eval_env, run_path, writer):
        self.config = config
        self.train_env = train_env
        self.eval_env = eval_env
        self.writer = writer

        self.save_model = config.runner.save_model
        self.save_path = os.path.join(run_path, "models")
        self.save_every_env_steps = int(float(config.algorithm.get("save_every_env_steps", 0)))   # > 0: also keep a checkpoint every this many env steps (step_<M>M.model)
        self.best_model_file_name = "best.model"
        self.best_eval_score = -np.inf
        self.retraining = config.algorithm.get("retraining", False)
        self.track_console = config.runner.track_console
        self.track_tb = config.runner.track_tb
        self.track_wandb = config.runner.track_wandb
        self.seed = config.environment.seed
        self.nr_parallel_seeds = config.algorithm.nr_parallel_seeds
        self.total_timesteps = config.algorithm.total_timesteps
        self.nr_envs = config.environment.nr_envs
        self.render = config.environment.render
        self.learning_rate = config.algorithm.learning_rate
        self.anneal_learning_rate = config.algorithm.anneal_learning_rate
        self.nr_steps = config.algorithm.nr_steps
        self.nr_epochs = config.algorithm.nr_epochs
        self.minibatch_size = config.algorithm.minibatch_size
        self.gamma = config.algorithm.gamma
        self.gae_lambda = config.algorithm.gae_lambda
        self.clip_range = config.algorithm.clip_range
        self.entropy_coef = config.algorithm.entropy_coef
        self.critic_coef = config.algorithm.critic_coef
        self.max_grad_norm = config.algorithm.max_grad_norm
        self.std_dev = config.algorithm.std_dev
        self.evaluation_and_save_frequency = config.algorithm.evaluation_and_save_frequency
        self.evaluation_active = config.algorithm.evaluation_active
        self.batch_size = config.environment.nr_envs * config.algorithm.nr_steps
        self.nr_updates = config.algorithm.total_timesteps // self.batch_size
        self.nr_minibatches = self.batch_size // self.minibatch_size
        if config.algorithm.evaluation_and_save_frequency == -1:
            self.evaluation_and_save_frequency = self.batch_size * (self.total_timesteps // self.batch_size)
        self.nr_multi_learning_and_eval_save_iterations = self.total_timesteps // self.evaluation_and_save_frequency
        self.nr_updates_per_multi_learning_iteration = self.evaluation_and_save_frequency // self.batch_size
        self.os_shape = self.train_env.single_observation_space.shape
        self.as_shape = self.train_env.single_action_space.shape
        self.horizon = self.train_env.horizon
        self.nr_eval_envs = getattr(self.eval_env, "eval_nr_envs", None) or self.nr_envs   # a deterministic eval env (fixed pizza) needs one episode, not nr_envs identical ones

        # AIRL Attributes
        self.data_path = config.algorithm.data_path
        self.nr_epochs_disc = config.algorithm.nr_epochs_disc
        self.nr_disc_steps = int(config.algorithm.get("nr_disc_steps", -1))   # > 0: this many discriminator gradient steps per iteration (each on a fresh minibatch); <= 0: nr_epochs_disc passes over the batch
        self.disc_steps_per_update = self.nr_disc_steps if self.nr_disc_steps > 0 else self.nr_epochs_disc * (self.batch_size // config.algorithm.minibatch_size)
        if self.disc_steps_per_update > self.nr_epochs_disc * (self.batch_size // config.algorithm.minibatch_size):
            raise ValueError("nr_disc_steps must not exceed nr_epochs_disc * (batch size // minibatch size)")
        self.learning_rate_disc = config.algorithm.learning_rate_disc
        self.env_reward_frac = config.algorithm.env_reward_frac
        self.handle_absorbing_states = config.algorithm.handle_absorbing_states
        self.terminal_tail = config.algorithm.get("terminal_tail", "single")
        self.log_pi_weight = float(config.algorithm.get("log_pi_weight", 1.0))   # w in the policy reward f - w log pi (the discriminator always uses f - log pi)
        self.max_std_dev = float(config.algorithm.get("max_std_dev", -1.0))     # > 0: the learnable policy std is projected to at most this after every update
        if self.log_pi_weight <= 0:
            raise ValueError("log_pi_weight must be > 0 (the retraining reward is scaled by entropy_coef / log_pi_weight)")
        if self.terminal_tail not in ("single", "double"):
            raise ValueError(f"terminal_tail must be 'single' or 'double', got {self.terminal_tail}")
        self.gp_lambda = config.algorithm.gp_lambda
        self.gp_alpha = config.algorithm.gp_alpha
        self.num_data_samples = prepare_expert_data(self.data_path)["states"].shape[0]

        if self.minibatch_size > self.batch_size:
            raise ValueError("Minibatch size must not be larger than batch size")

        if self.evaluation_and_save_frequency % self.batch_size != 0:
            raise ValueError("Evaluation and save frequency must be a multiple of batch size")
        
        if self.nr_parallel_seeds > 1:
            raise ValueError("Parallel seeds are not supported yet. This is mainly limited by not being able to log mutliple wandb runs at the same time.")

        rlx_logger.info(f"Using device: {jax.default_backend()}")

        self.key = jax.random.PRNGKey(self.seed)
        self.key, policy_key, critic_key, discriminator_key, reset_key = jax.random.split(self.key, 5)
        reset_key = jax.random.split(reset_key, 1)

        self.policy, self.get_processed_action = get_policy(self.config, self.train_env)
        self.critic = get_critic(self.config, self.train_env)
        self.discriminator = get_discriminator(config, self.train_env)

        def linear_schedule(count):
            fraction = 1.0 - (count // (self.nr_minibatches * self.nr_epochs)) / self.nr_updates
            return self.learning_rate * fraction

        def linear_schedule_disc(count):
            fraction = 1.0 - (count // self.disc_steps_per_update) / self.nr_updates
            return self.learning_rate_disc * fraction

        learning_rate = linear_schedule if self.anneal_learning_rate else self.learning_rate
        learning_rate_disc = linear_schedule_disc if self.anneal_learning_rate else self.learning_rate_disc

        self.key, sampling_key = jax.random.split(self.key)
        env_state = self.train_env.reset(reset_key, False)
        action = jnp.array([self.train_env.single_action_space.sample(sampling_key)])
        log_prob = jnp.zeros_like(env_state.terminated, dtype=jnp.float32)
        self.H_terminal = jnp.sum(jnp.log(self.train_env.single_action_space.high - self.train_env.single_action_space.low))

        self.policy_state = TrainState.create(
            apply_fn=self.policy.apply,
            params=cap_std_dev(self.policy.init(policy_key, env_state.next_observation), self.max_std_dev),
            tx=optax.chain(
                optax.clip_by_global_norm(self.max_grad_norm),
                optax.inject_hyperparams(optax.adam)(learning_rate=learning_rate),
            )
        )

        self.critic_state = TrainState.create(
            apply_fn=self.critic.apply,
            params=self.critic.init(critic_key, env_state.next_observation),
            tx=optax.chain(
                optax.clip_by_global_norm(self.max_grad_norm),
                optax.inject_hyperparams(optax.adam)(learning_rate=learning_rate),
            )
        )

        self.discriminator_state = TrainState.create(
            apply_fn=self.discriminator.apply,
            params=self.discriminator.init(discriminator_key, env_state.next_observation, action, env_state.actual_next_observation, env_state.terminated, log_prob),
            tx=optax.chain(
                optax.clip_by_global_norm(self.max_grad_norm),
                optax.inject_hyperparams(optax.adam)(learning_rate=learning_rate_disc),
            )
        )

        if self.save_model:
            os.makedirs(self.save_path, exist_ok=True)   # a rerun under the same run name (e.g. after a failed attempt) reuses the folder
            self.latest_model_file_name = "latest.model"
            self.latest_model_checkpointer = orbax.checkpoint.PyTreeCheckpointer()

 
    def train(self):
        def jitable_train_function(key, parallel_seed_id):
            key, reset_key = jax.random.split(key, 2)
            reset_keys = jax.random.split(reset_key, self.nr_envs)
            env_state = self.train_env.reset(reset_keys, False)

            # Expert demonstrations
            def _prepare_expert_data():
                return prepare_expert_data(self.data_path)
            
            demonstrations = jax.experimental.io_callback(_prepare_expert_data, expert_data_spec(num_samples=self.num_data_samples, state_dim=self.train_env.single_observation_space.shape[0], action_dim=self.train_env.single_action_space.shape[0]))
            expert_states = demonstrations["states"]
            expert_next_states = demonstrations["next_states"]
            expert_actions = demonstrations["actions"]
            expert_absorbing = demonstrations["absorbing"].flatten()

            # Set up carry objects
            policy_state = self.policy_state
            critic_state = self.critic_state
            discriminator_state = self.discriminator_state

            def multi_learning_and_eval_save_iteration(multi_learning_and_eval_save_iteration_carry, multi_learning_iteration_step):
                policy_state, critic_state, discriminator_state, \
                (expert_states, expert_actions, expert_next_states, expert_absorbing), \
                env_state, key = multi_learning_and_eval_save_iteration_carry

                def learning_iteration(learning_iteration_carry, learning_iteration_step):
                    policy_state, critic_state, discriminator_state, \
                    (expert_states, expert_actions, expert_next_states, expert_absorbing), \
                    env_state, key = learning_iteration_carry

                    # Acting
                    def single_rollout(single_rollout_carry, _):
                        policy_state, critic_state, env_state, key = single_rollout_carry

                        key, subkey = jax.random.split(key)
                        observation = env_state.next_observation
                        action_mean, action_logstd = self.policy.apply(policy_state.params, observation)
                        action_std = jnp.exp(action_logstd)
                        action = action_mean + action_std * jax.random.normal(subkey, shape=action_mean.shape)
                        log_prob = (-0.5 * ((action - action_mean) / action_std) ** 2 - 0.5 * jnp.log(2.0 * jnp.pi) - action_logstd).sum(1)
                        processed_action = self.get_processed_action(action)
                        value = self.critic.apply(critic_state.params, observation).squeeze(-1)
                        action_logstd = jnp.repeat(action_logstd[None, :], action_mean.shape[0], axis=0)

                        env_state = self.train_env.step(env_state, processed_action)
                        transition = (observation, env_state.actual_next_observation, action, env_state.reward, value, env_state.terminated, log_prob, action_mean, action_logstd, env_state.info, env_state.terminated | env_state.truncated)

                        if self.render:
                            def render(env_state):
                                return self.train_env.render(env_state)
                            
                            env_state = jax.experimental.io_callback(render, env_state, env_state)

                        return (policy_state, critic_state, env_state, key), transition

                    single_rollout_carry, batch = jax.lax.scan(single_rollout, (policy_state, critic_state, env_state, key), None, self.nr_steps)
                    policy_state, critic_state, env_state, key = single_rollout_carry
                    states, next_states, actions, rewards, values, terminations, log_probs, old_action_means, old_action_logstd, infos, dones = batch

                    """ AIRL Components """
                    def get_log_prob(policy_state, state, action):
                        """
                        Get the log probability of an action given a mean and std.
                        """
                        mean, logstd = self.policy.apply(policy_state.params, state)
                        std = jnp.exp(logstd)
                        log_prob = -0.5 * ((action - mean) / std) ** 2 - 0.5 * jnp.log(2.0 * jnp.pi) - logstd
                        return jax.lax.stop_gradient(log_prob.sum(1))
                    

                    # Update discriminator
                    def airl_loss_fn(discriminator_params, state, action, expert_state, expert_action, label, expert_label, next_state=None, absorbing=None, expert_next_state=None, expert_absorbing=None, log_prob=None, expert_log_prob=None):
                        logits = self.discriminator.apply(discriminator_params, state, action, next_state, absorbing, log_prob)
                        expert_logits = self.discriminator.apply(discriminator_params, expert_state, expert_action, expert_next_state, expert_absorbing, expert_log_prob)
                        bce_agent = optax.sigmoid_binary_cross_entropy(logits, label).mean()
                        bce_expert = optax.sigmoid_binary_cross_entropy(expert_logits, expert_label).mean()

                        # Gradient penalty on an interpolated sample between the expert and agent
                        alpha = self.gp_alpha
                        gp_lambda = self.gp_lambda
                        interpolated_state = alpha * expert_state + (1 - alpha) * state
                        interpolated_action = alpha * expert_action + (1 - alpha) * action
                        interpolated_next_state = alpha * expert_next_state + (1 - alpha) * next_state
                        interpolated_abs = 0.0 * expert_absorbing # assume interpolated state to be non-absorbing
                        interpolated_log_prob = 0.0 * expert_log_prob # assume that the interpolated action is the expert's action 
                        grad_state, grad_action, grad_next_state = jax.grad(lambda s, a, sn, ab, log_p: jnp.sum(self.discriminator.apply(discriminator_params, s, a, sn, ab, log_p)), argnums=(0, 1, 2))(interpolated_state, interpolated_action, interpolated_next_state, interpolated_abs, interpolated_log_prob)
                        grad_norm = jnp.sqrt(jnp.sum(jnp.square(grad_state)) + jnp.sum(jnp.square(grad_next_state)))
                        gp = (grad_norm - 1.0) ** 2

                        bce_loss = bce_agent + bce_expert + gp_lambda * gp
                        metrics = {
                            "loss/discriminator_loss": bce_loss,
                            "loss/discriminator_agent_loss": bce_agent,
                            "loss/discriminator_expert_loss": bce_expert,
                            "loss/discriminator_gp": gp
                        }
                        return bce_loss, (metrics)

                    batch_states = states.reshape((-1,) + self.os_shape)
                    batch_actions = actions.reshape((-1,) + self.as_shape)
                    batch_log_probs = log_probs.reshape(-1)

                    # Expert batch
                    key, expert_key = jax.random.split(key)
                    expert_indices = jax.random.randint(expert_key, (self.batch_size,), 0, expert_states.shape[0])
                    batch_expert_states = expert_states[expert_indices]
                    batch_expert_actions = expert_actions[expert_indices]
                    expert_labels = jnp.ones((self.batch_size, 1), dtype=jnp.float32)
                    rollout_labels = jnp.zeros((self.batch_size, 1), dtype=jnp.float32)

                    batch_next_states = next_states.reshape((-1,) + self.os_shape)
                    batch_absorbing = terminations.reshape(-1)

                    batch_expert_next_states = expert_next_states[expert_indices]
                    batch_expert_absorbing = expert_absorbing[expert_indices]
                    batch_expert_log_probs = get_log_prob(policy_state, batch_expert_states, batch_expert_actions)

                    vmap_airl_loss_fn = jax.vmap(airl_loss_fn, in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), out_axes=0)
                    safe_mean = lambda x: jnp.mean(x) if x is not None else x
                    mean_vmapped_airl_loss_fn = lambda *a, **k: tree.map_structure(safe_mean, vmap_airl_loss_fn(*a, **k))
                    grad_airl_loss_fn = jax.value_and_grad(mean_vmapped_airl_loss_fn, argnums=(0), has_aux=True)

                    key, subkey = jax.random.split(key)
                    batch_indices_disc = jnp.tile(jnp.arange(self.batch_size), (self.nr_epochs_disc, 1))
                    batch_indices_disc = jax.random.permutation(subkey, batch_indices_disc, axis=1, independent=True)
                    batch_indices_disc = batch_indices_disc[:, :self.nr_minibatches * self.minibatch_size]
                    batch_indices_disc = batch_indices_disc.reshape((self.nr_epochs_disc * self.nr_minibatches, self.minibatch_size))
                    batch_indices_disc = batch_indices_disc[:self.disc_steps_per_update]   # all of them unless nr_disc_steps > 0

                    def airl_minibatch_update(carry, minibatch_indices_disc):

                        discriminator_state = carry

                        # AIRL UPDATE
                        (airl_loss, (metrics)), (discriminator_gradients) = grad_airl_loss_fn(
                            discriminator_state.params,
                            batch_states[minibatch_indices_disc],
                            batch_actions[minibatch_indices_disc],
                            batch_expert_states[minibatch_indices_disc],
                            batch_expert_actions[minibatch_indices_disc],
                            rollout_labels[minibatch_indices_disc],
                            expert_labels[minibatch_indices_disc],
                            batch_next_states[minibatch_indices_disc],
                            batch_absorbing[minibatch_indices_disc],
                            batch_expert_next_states[minibatch_indices_disc],
                            batch_expert_absorbing[minibatch_indices_disc],
                            batch_log_probs[minibatch_indices_disc],
                            batch_expert_log_probs[minibatch_indices_disc],
                        )

                        discriminator_state = discriminator_state.apply_gradients(grads=discriminator_gradients)
                        carry = (discriminator_state)

                        return carry, (metrics)
                    
                    init_carry = (discriminator_state)
                    carry, (disc_optimization_metrics) = jax.lax.scan(airl_minibatch_update, init_carry, batch_indices_disc)
                    discriminator_state = carry
                    
                    """ Reward Computation """
                    
                    # Define Apply Functions
                    def get_reward(inputs, discriminator_state):
                        state, action, next_state, absorbing, log_prob = inputs
                        logits = self.discriminator.apply(discriminator_state.params, state, action, next_state, absorbing, log_prob)
                        return logits

                    get_reward = jax.vmap(get_reward, in_axes=(0, None), out_axes=0)

                    airl_reward = get_reward((states.reshape((-1,) + self.os_shape),
                                actions.reshape((-1,) + self.as_shape),
                                next_states.reshape((-1,) + self.os_shape),
                                terminations.flatten(),
                                log_probs.flatten(),
                                ),
                                discriminator_state,
                                ).reshape(rewards.shape)

                    # Reward of the absorbing state entered when an episode ends in s' (GAE adds gamma/(1-gamma) times it plus entropy_coef H_T).
                    # The ending step's own f = g(s) + gamma/(1-gamma) g(s') - h(s) already holds g(s') for all later steps, so "single" adds only
                    # -log pi of the uniform absorbing policy (H_T): g(s') counts once, as in the discriminator's loss. "double" (RL-X) also adds the
                    # discriminator's absorbing branch at (s', s'): g(s') then enters the return with weight gamma/(1-gamma) + gamma/(1-gamma)^2 (~10,000 at gamma 0.99)
                    if self.handle_absorbing_states and self.terminal_tail == "single":
                        airl_reward_absorbing_state = self.log_pi_weight * self.H_terminal * jnp.ones_like(log_probs)   # -w log pi of the uniform absorbing policy
                    elif self.handle_absorbing_states:
                        next_log_probs = -self.H_terminal * jnp.ones_like(log_probs)
                        airl_reward_absorbing_state = get_reward((next_states.reshape((-1,) + self.os_shape),
                                    actions.reshape((-1,) + self.as_shape),
                                    next_states.reshape((-1,) + self.os_shape),
                                    jnp.ones_like(terminations.flatten()),
                                    next_log_probs.reshape(-1,),
                                    ),
                                    discriminator_state,
                                    ).reshape(rewards.shape)
                    else:
                        airl_reward_absorbing_state = jnp.asarray(0.0)

                    # The discriminator logits are f - log pi; the policy reward is f - w log pi (w = log_pi_weight; 1 = RL-X / TRIRL paper code, the original
                    # AIRL code used an entropy weight of 0.1). With actions clipped to [-1, 1], -log pi can grow with the std at no cost, see max_std_dev
                    f_reward = airl_reward + log_probs
                    airl_reward = f_reward - self.log_pi_weight * log_probs
                    if self.handle_absorbing_states and self.terminal_tail == "double":
                        airl_reward_absorbing_state = airl_reward_absorbing_state + (1.0 - self.log_pi_weight) * (-self.H_terminal)   # same w in the absorbing branch
                    reward_metrics = {"reward/airl_reward": airl_reward, "reward/f": f_reward, "reward/minus_log_pi": -log_probs}   # the PPO reward and its two parts (logging)
                    airl_reward = self.env_reward_frac * rewards + (1 - self.env_reward_frac) * airl_reward
                    airl_reward_absorbing_state = (1 - self.env_reward_frac) * airl_reward_absorbing_state # the environment pays no reward in the absorbing state


                    """ PPO """

                    # Calculating advantages and returns
                    def calculate_gae_advantages(critic_state, next_states, rewards, values, terminations):
                        def compute_advantages(carry, t):
                            prev_advantage = carry[0]
                            advantage = delta[t] + self.gamma * self.gae_lambda * (1 - dones[t]) * prev_advantage   # stop at every episode end (terminated or truncated): after it the env has reset
                            return (advantage,), advantage

                        next_values = self.critic.apply(critic_state.params, next_states).squeeze(-1)
                        delta = rewards + self.gamma * next_values * (1.0 - terminations) - values
                        init_advantages = delta[-1]
                        _, advantages = jax.lax.scan(compute_advantages, (init_advantages,), jnp.arange(self.nr_steps - 2, -1, -1))
                        advantages = jnp.concatenate([advantages[::-1], jnp.array([init_advantages])])
                        returns = advantages + values
                        return advantages, returns

                    def calculate_gae_advantages_absorbing(critic_state, next_states, rewards, rewards_next_state, values, terminations):
                        """
                        Correctly handle absorbing state value and entropy (instead of setting to 0.0)
                        """
                        def compute_advantages(carry, t):
                            prev_advantage = carry[0]
                            advantage = delta[t] + self.gamma * self.gae_lambda * (1 - dones[t]) * prev_advantage   # stop at every episode end (terminated or truncated): after it the env has reset
                            return (advantage,), advantage

                        next_values = self.critic.apply(critic_state.params, next_states).squeeze(-1)
                        terminal_tail = (self.gamma / (1.0 - self.gamma)) * (rewards_next_state + self.entropy_coef * self.H_terminal)
                        delta = rewards + self.gamma * next_values * (1.0 - terminations) + (terminations * terminal_tail) - values
                        init_advantages = delta[-1]
                        _, advantages = jax.lax.scan(compute_advantages, (init_advantages,), jnp.arange(self.nr_steps - 2, -1, -1))
                        advantages = jnp.concatenate([advantages[::-1], jnp.array([init_advantages])])
                        returns = advantages + values
                        return advantages, returns

                
                    if self.handle_absorbing_states:
                        advantages, returns = calculate_gae_advantages_absorbing(critic_state, next_states, airl_reward, airl_reward_absorbing_state, values, terminations)
                    else:
                        advantages, returns = calculate_gae_advantages(critic_state, next_states, airl_reward, values, terminations)


                    # Optimizing
                    def loss_fn(policy_params, critic_params, state_b, action_b, log_prob_b, return_b, advantage_b):
                        # Policy loss
                        action_mean, action_logstd = self.policy.apply(policy_params, state_b)
                        action_std = jnp.exp(action_logstd)
                        new_log_prob = -0.5 * ((action_b - action_mean) / action_std) ** 2 - 0.5 * jnp.log(2.0 * jnp.pi) - action_logstd
                        new_log_prob = new_log_prob.sum(1)
                        entropy = action_logstd + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e)

                        logratio = new_log_prob - log_prob_b
                        ratio = jnp.exp(logratio)
                        approx_kl_div = (ratio - 1) - logratio
                        clip_fraction = jnp.float32((jnp.abs(ratio - 1) > self.clip_range))

                        pg_loss1 = -advantage_b * ratio
                        pg_loss2 = -advantage_b * jnp.clip(ratio, 1 - self.clip_range, 1 + self.clip_range)
                        pg_loss = jnp.maximum(pg_loss1, pg_loss2)
                        entropy_loss = entropy.sum(1)
                        
                        # Critic loss
                        new_value = self.critic.apply(critic_params, state_b)
                        critic_loss = 0.5 * (new_value - return_b) ** 2

                        # Combine losses
                        loss = pg_loss - self.entropy_coef * entropy_loss + self.critic_coef * critic_loss
                        # Create metrics
                        metrics = {
                            "loss/policy_gradient_loss": pg_loss,
                            "loss/critic_loss": critic_loss,
                            "loss/entropy_loss": entropy_loss,
                            "policy_ratio/approx_kl": approx_kl_div,
                            "policy_ratio/clip_fraction": clip_fraction,
                        }

                        return loss, (metrics)

                    batch_states = states.reshape((-1,) + self.os_shape)
                    batch_actions = actions.reshape((-1,) + self.as_shape)
                    batch_advantages = advantages.reshape(-1)
                    batch_returns = returns.reshape(-1)
                    batch_log_probs = log_probs.reshape(-1)
                    batch_action_means = old_action_means.reshape((-1,) + self.as_shape)

                    vmap_loss_fn = jax.vmap(loss_fn, in_axes=(None, None, 0, 0, 0, 0, 0), out_axes=0)
                    safe_mean = lambda x: jnp.mean(x) if x is not None else x
                    mean_vmapped_loss_fn = lambda *a, **k: tree.map_structure(safe_mean, vmap_loss_fn(*a, **k))
                    grad_loss_fn = jax.value_and_grad(mean_vmapped_loss_fn, argnums=(0, 1), has_aux=True)

                    key, subkey = jax.random.split(key)
                    batch_indices = jnp.tile(jnp.arange(self.batch_size), (self.nr_epochs, 1))
                    batch_indices = jax.random.permutation(subkey, batch_indices, axis=1, independent=True)
                    batch_indices = batch_indices[:, :self.nr_minibatches * self.minibatch_size]
                    batch_indices = batch_indices.reshape((self.nr_epochs * self.nr_minibatches, self.minibatch_size))

                    def ppo_minibatch_update(carry, minibatch_indices):
                        policy_state, critic_state = carry

                        minibatch_advantages = batch_advantages[minibatch_indices]
                        minibatch_advantages = (minibatch_advantages - jnp.mean(minibatch_advantages)) / (jnp.std(minibatch_advantages) + 1e-8)

                        (loss, (metrics)), (policy_gradients, critic_gradients) = grad_loss_fn(
                            policy_state.params,
                            critic_state.params,
                            batch_states[minibatch_indices],
                            batch_actions[minibatch_indices],
                            batch_log_probs[minibatch_indices],
                            batch_returns[minibatch_indices],
                            minibatch_advantages,
                        )

                        policy_state = policy_state.apply_gradients(grads=policy_gradients)
                        critic_state = critic_state.apply_gradients(grads=critic_gradients)

                        metrics["gradients/policy_grad_norm"] = optax.global_norm(policy_gradients)
                        metrics["gradients/critic_grad_norm"] = optax.global_norm(critic_gradients)

                        carry = (policy_state, critic_state)
                        return carry, (metrics)

                    init_carry = (policy_state, critic_state)
                    carry, (ppo_optimization_metrics) = jax.lax.scan(ppo_minibatch_update, init_carry, batch_indices)
                    policy_state, critic_state = carry
                    policy_state = policy_state.replace(params=cap_std_dev(policy_state.params, self.max_std_dev))   # std cap (no-op when max_std_dev <= 0)

                    ppo_optimization_metrics["lr/learning_rate"] = policy_state.opt_state[1].hyperparams["learning_rate"]
                    ppo_optimization_metrics["v_value/explained_variance"] = 1 - jnp.var(returns - values) / (jnp.var(returns) + 1e-8)
                    ppo_optimization_metrics["policy/std_dev"] = jnp.mean(jnp.exp(policy_state.params["params"]["policy_logstd"]))

                    # Logging
                    combined_metrics = {**infos, **disc_optimization_metrics, **ppo_optimization_metrics, **reward_metrics}
                    combined_metrics = tree.map_structure(lambda x: jnp.mean(x), combined_metrics)

                    def callback(carry):
                        metrics, learning_iteration_step, combined_learning_iteration_step, parallel_seed_id = carry
                        current_time = time.time()
                        metrics["time/sps"] = int((self.nr_steps * self.nr_envs) / (current_time - self.last_time[parallel_seed_id]))
                        self.last_time[parallel_seed_id] = current_time
                        global_step = int(combined_learning_iteration_step.item() * self.nr_steps * self.nr_envs)
                        metrics["steps/nr_env_steps"] = global_step
                        metrics["steps/nr_updates"] = combined_learning_iteration_step.item() * self.nr_epochs * self.nr_minibatches
                        is_last_train_update_before_eval = self.evaluation_active and (learning_iteration_step + 1 == self.nr_updates_per_multi_learning_iteration)
                        self.start_logging(global_step)
                        for key, value in metrics.items():
                            self.log(f"{key}", np.asarray(value), global_step)
                        self.end_logging(wandb_commit=not is_last_train_update_before_eval)

                    combined_learning_iteration_step = (multi_learning_iteration_step * self.nr_updates_per_multi_learning_iteration) + learning_iteration_step + 1
                    jax.debug.callback(callback, (combined_metrics, learning_iteration_step, combined_learning_iteration_step, parallel_seed_id))
                    
                    return (policy_state, critic_state, discriminator_state, (expert_states, expert_actions, expert_next_states, expert_absorbing), env_state, key), None

                key, subkey = jax.random.split(key)
                learning_iteration_carry, _ = jax.lax.scan(learning_iteration, (policy_state, critic_state, discriminator_state,
                                                                                (expert_states, expert_actions, expert_next_states, expert_absorbing),
                                                                                env_state, subkey), jnp.arange(self.nr_updates_per_multi_learning_iteration))

                policy_state, critic_state, discriminator_state, \
                (expert_states, expert_actions, expert_next_states, expert_absorbing), \
                env_state, key = learning_iteration_carry


                # Evaluating
                if self.evaluation_active:
                    def single_eval_rollout(single_eval_rollout_carry, _):
                        policy_state, eval_env_state = single_eval_rollout_carry

                        eval_action_mean, _ = self.policy.apply(policy_state.params, eval_env_state.next_observation)
                        eval_action = eval_action_mean
                        eval_processed_action = self.get_processed_action(eval_action)
                        eval_env_state = self.eval_env.step(eval_env_state, eval_processed_action)

                        return (policy_state, eval_env_state), None

                    key, reset_key = jax.random.split(key)
                    reset_keys = jax.random.split(reset_key, self.nr_eval_envs)
                    eval_env_state = self.eval_env.reset(reset_keys, True)
                    single_eval_rollout_carry, _ = jax.lax.scan(single_eval_rollout, (policy_state, eval_env_state), jnp.arange(self.horizon))
                    _, eval_env_state = single_eval_rollout_carry

                    eval_metrics = {
                        "eval/episode_return": jnp.mean(eval_env_state.info["rollout/episode_return"]),
                        "eval/episode_length": jnp.mean(eval_env_state.info["rollout/episode_length"]),
                    }
                    if "rollout/is_success" in eval_env_state.info:
                        eval_metrics["eval/is_success"] = jnp.mean(eval_env_state.info["rollout/is_success"])
                    if "rollout/task_score" in eval_env_state.info:   # the env's task score (higher is better); best.model is chosen by it
                        eval_metrics["eval/task_score"] = jnp.mean(eval_env_state.info["rollout/task_score"])
                    for name in ("coverage", "off_pizza_frac", "wandered_off"):   # pizza: spreading details of the eval episode
                        if f"rollout/{name}" in eval_env_state.info:
                            eval_metrics[f"eval/{name}"] = jnp.mean(eval_env_state.info[f"rollout/{name}"])

                    def callback(metrics_and_global_step):
                        metrics, combined_learning_iteration_step = metrics_and_global_step
                        global_step = int(combined_learning_iteration_step.item() * self.nr_steps * self.nr_envs)
                        self.start_logging(global_step)
                        for key, value in metrics.items():
                            self.log(f"{key}", np.asarray(value), global_step)
                        self.end_logging()

                    combined_learning_iteration_step = (multi_learning_iteration_step + 1) * self.nr_updates_per_multi_learning_iteration
                    jax.debug.callback(callback, (eval_metrics, combined_learning_iteration_step))
                

                # Saving
                if self.save_model:
                    eval_score = (eval_metrics.get("eval/task_score", eval_metrics["eval/episode_return"]) if self.evaluation_active else jnp.asarray(-jnp.inf))
                    def save_with_check(policy_state, critic_state, discriminator_state, eval_score, iteration):
                        self.save_all(lambda file_name=None: self.save(policy_state, critic_state, discriminator_state, file_name=file_name), eval_score, iteration)
                    jax.debug.callback(save_with_check, policy_state, critic_state, discriminator_state, eval_score, multi_learning_iteration_step)

                
                return (policy_state, critic_state, discriminator_state, (expert_states, expert_actions, expert_next_states, expert_absorbing), env_state, key), None


            jax.lax.scan(multi_learning_and_eval_save_iteration, (policy_state, critic_state, discriminator_state,
                                                                  (expert_states, expert_actions, expert_next_states, expert_absorbing),
                                                                  env_state, key), jnp.arange(self.nr_multi_learning_and_eval_save_iterations))
            

        self.key, subkey = jax.random.split(self.key)
        seed_keys = jax.random.split(subkey, self.nr_parallel_seeds)
        train_function = jax.jit(jax.vmap(jitable_train_function))
        self.last_time = [time.time() for _ in range(self.nr_parallel_seeds)]
        self.start_time = deepcopy(self.last_time)
        jax.block_until_ready(train_function(seed_keys, jnp.arange(self.nr_parallel_seeds)))
        rlx_logger.info(f"Average time: {max([time.time() - t for t in self.start_time]):.2f} s")
    

    def log(self, name, value, step):
        if hidden(name):   # constant / duplicated metrics (trust_region_irl/hidden_metrics.py)
            return
        if self.track_tb:
            self.writer.add_scalar(name, value, step)
        if self.track_wandb:
            self.wandb_log_cache[name] = value
        if self.track_console:
            self.log_console(name, value)


    def log_console(self, name, value):
        value = np.format_float_positional(value, trim="-")
        rlx_logger.info(f"│ {name.ljust(30)}│ {str(value).ljust(14)[:14]} │", flush=False)


    def start_logging(self, step):
        if self.track_wandb:
            self.wandb_log_cache = {"global_step": int(step)}
        if self.track_console:
            rlx_logger.info("┌" + "─" * 31 + "┬" + "─" * 16 + "┐", flush=False)
        else:
            rlx_logger.info(f"Step: {step}")


    def end_logging(self, wandb_commit=True):
        if self.track_wandb:
            wandb.log(self.wandb_log_cache, commit=wandb_commit)
        if self.track_console:
            rlx_logger.info("└" + "─" * 31 + "┴" + "─" * 16 + "┘")


    def save_all(self, save_fn, eval_score, iteration):
        """latest.model at every save, a periodic checkpoint every save_every_env_steps, best.model by the eval score."""
        save_fn()

        if self.save_every_env_steps > 0:   # periodic checkpoint when this save crosses a multiple of save_every_env_steps
            steps_per_save = self.nr_updates_per_multi_learning_iteration * self.nr_steps * self.nr_envs
            step = (int(np.asarray(iteration).reshape(-1)[0]) + 1) * steps_per_save
            if step // self.save_every_env_steps > (step - steps_per_save) // self.save_every_env_steps:
                name = f"step_{int(round(step / 1e6)):04d}M.model"
                save_fn(file_name=name)
                rlx_logger.info(f"[save-periodic] {name} at {step} env steps")
        if self.evaluation_active:
            score = float(np.asarray(eval_score).reshape(-1)[0])
            if score > self.best_eval_score:   # best.model: the highest eval/task_score (eval/episode_return if the env has no task score)
                self.best_eval_score = score
                save_fn(file_name=self.best_model_file_name)
                rlx_logger.info(f"[save-best] new best eval score={score:.4f} -> {self.best_model_file_name}")


    def save(self, policy_state, critic_state, discriminator_state, file_name=None):
        file_name = file_name or self.latest_model_file_name
        checkpoint = {
            "policy": policy_state,
            "critic": critic_state,
            "discriminator": discriminator_state,
        }
        save_args = orbax_utils.save_args_from_target(checkpoint)
        self.latest_model_checkpointer.save(f"{self.save_path}/tmp", checkpoint, save_args=save_args)
        with open(f"{self.save_path}/tmp/config_algorithm.json", "w") as f:
            json.dump(self.config.algorithm.to_dict(), f)
        shutil.make_archive(f"{self.save_path}/{file_name}", "zip", f"{self.save_path}/tmp")
        os.rename(f"{self.save_path}/{file_name}.zip", f"{self.save_path}/{file_name}")
        shutil.rmtree(f"{self.save_path}/tmp")

        # latest and best are uploaded to W&B; the periodic step_<M>M checkpoints stay on disk only (they filled the W&B storage)
        if self.track_wandb and file_name in (self.latest_model_file_name, self.best_model_file_name):
            wandb.save(f"{self.save_path}/{file_name}", base_path=self.save_path, policy="end")   # uploaded once, at the end of the run (live re-uploads every evaluation)
    

    def load(config, train_env, eval_env, run_path, writer, explicitly_set_algorithm_params):
        splitted_path = config.runner.load_model.split("/")
        checkpoint_dir = os.path.abspath("/".join(splitted_path[:-1]))
        checkpoint_file_name = splitted_path[-1]
        shutil.unpack_archive(f"{checkpoint_dir}/{checkpoint_file_name}", f"{checkpoint_dir}/tmp", "zip")
        checkpoint_dir = f"{checkpoint_dir}/tmp"
        
        loaded_algorithm_config = json.load(open(f"{checkpoint_dir}/config_algorithm.json", "r"))
        for key, value in loaded_algorithm_config.items():
            if f"algorithm.{key}" not in explicitly_set_algorithm_params and key in config.algorithm:
                config.algorithm[key] = value
        model = AIRL_PPO(config, train_env, eval_env, run_path, writer)

        # Retraining (PPO from scratch on the frozen reward) needs only the reward: restore just the parts it is built from, so
        # the reward also loads into an env whose observation size differs from the training env's (e.g. pusht_viperx, 20-D,
        # from a pusht_mjx checkpoint, 24-D: the policy and critic would not fit there). The reward reads only the env's
        # encoder_input_indices (embodiment-free), so its networks fit both.
        reward_only = bool(config.algorithm.retraining)
        target = {"discriminator": model.discriminator_state}
        if not reward_only:
            target = {"policy": model.policy_state, "critic": model.critic_state, **target}
        restore_args = orbax_utils.restore_args_from_target(target)
        checkpointer = orbax.checkpoint.PyTreeCheckpointer()
        checkpoint = checkpointer.restore(checkpoint_dir, item=target, restore_args=restore_args, partial_restore=reward_only)

        if not reward_only:
            model.policy_state = checkpoint["policy"]
            model.critic_state = checkpoint["critic"]
        model.discriminator_state = checkpoint["discriminator"]

        shutil.rmtree(checkpoint_dir)

        return model


    def make_reward_function(self, with_theta=False):
        """Frozen learned reward for retraining: g(s) of the shaped discriminator (shaping=0 drops gamma h(s') - h(s) and -log pi), scaled by entropy_coef / log_pi_weight.

        Training weighs the reward f against the policy entropy as 1 : w (policy reward f - w log pi); with the retraining PPO's
        entropy bonus entropy_coef, the reward entropy_coef / w * g keeps that ratio. with_theta: signature of
        ppo_retraining_curriculum, which passes a reward theta first (unused here: the AIRL reward has none)."""
        discriminator = self.discriminator
        discriminator_params = self.discriminator_state.params
        entropy_coef = self.entropy_coef / self.log_pi_weight   # training weighs reward f against entropy as 1 : w; the retraining PPO's entropy bonus is entropy_coef

        def reward_function(state, action, next_state, absorbing, log_prob):
            return entropy_coef * discriminator.apply(discriminator_params, state, action, next_state, absorbing, 0.0, shaping=0.0)   # log pi is unused at shaping=0; a scalar keeps the (N, 1) output from broadcasting

        if with_theta:
            return jax.vmap(lambda theta, s, a, sn, ab, lp: reward_function(s, a, sn, ab, lp), in_axes=(None, 0, 0, 0, 0, 0), out_axes=0)
        return jax.vmap(reward_function, in_axes=(0, 0, 0, 0, 0), out_axes=0)


    def test(self, episodes):
        if self.retraining:
            self.retrain_ppo()
        else:
            self.test_irl(episodes)


    def retrain_ppo(self):
        """PPO from scratch on the frozen reward of the loaded checkpoint (runner.mode=test, algorithm.retraining=True)."""
        self.config.runner.track_tb = True
        self.config.runner.track_wandb = True
        self.config.runner.track_console = True
        self.config.runner.save_model = True   # RL-X test mode forbids saving; the retrained policy is the result, so keep it
        run_name = f"{self.config.runner.run_name}_ppo_retraining"
        run_path = os.path.abspath(f"runs/{self.config.runner.project_name}/{self.config.runner.exp_name}/{run_name}")
        os.makedirs(run_path, exist_ok=True)

        if self.config.runner.track_wandb:
            wandb.init(
                entity=self.config.runner.wandb_entity,
                project=self.config.runner.project_name,
                group=self.config.runner.exp_name,
                name=run_name,
                notes=self.config.runner.notes,
                sync_tensorboard=True,
                config=self.config.to_dict(),
                monitor_gym=True,
                save_code=True,
            )

        writer = None
        if self.config.runner.track_tb:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(run_path)
            all_config_items = self.config.runner.items() + self.config.algorithm.items() + self.config.environment.items()
            writer.add_text("hyperparameters", "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in all_config_items])))

        # Retraining is always the KL trust-region PPO with absorbing-state handling (as for SPIRL), on the fixed reward
        from trust_region_irl.algorithms.ppo_retraining_curriculum import PPO_RETRAINING_CURRICULUM
        model = PPO_RETRAINING_CURRICULUM(self.config, self.train_env, self.eval_env, run_path, writer, self.make_reward_function(with_theta=True))

        try:
            model.train()
        finally:
            self.train_env.close()
            self.eval_env.close()
            if writer is not None:
                writer.close()
            if self.config.runner.track_wandb:
                wandb.finish()


    def test_irl(self, episodes):
        rlx_logger.info("Testing runs infinitely. The episodes parameter is ignored.")

        @jax.jit
        def rollout(env_state, key):
            # key, subkey = jax.random.split(key)
            action_mean, action_logstd = self.policy.apply(self.policy_state.params, env_state.next_observation)
            # action_std = jnp.exp(action_logstd)
            action = action_mean # + action_std * jax.random.normal(subkey, shape=action_mean.shape)
            processed_action = self.get_processed_action(action)
            env_state = self.train_env.step(env_state, processed_action)
            return env_state, key

        self.key, subkey = jax.random.split(self.key)
        reset_keys = jax.random.split(subkey, self.nr_envs)
        env_state = self.train_env.reset(reset_keys, True)
        while True:
            env_state, self.key = rollout(env_state, self.key)
            if self.render:
                env_state = self.train_env.render(env_state)


    def general_properties():
        return GeneralProperties
