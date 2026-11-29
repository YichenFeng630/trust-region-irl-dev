import numpy as np
import flax.linen as nn
import jax.numpy as jnp
from flax.linen.initializers import constant, orthogonal
from rl_x.environments.action_space_type import ActionSpaceType
from rl_x.environments.observation_space_type import ObservationSpaceType


def reward_input_indices(config, env):
    """State entries the reward sees: with embodiment_free_reward the env's encoder_input_indices (no arm joints, as SPIRL's reward), else all."""
    if config.algorithm.get("embodiment_free_reward", False):
        return tuple(int(i) for i in env.encoder_input_indices)
    return tuple(range(env.single_observation_space.shape[0]))


def get_discriminator(config, env):
    action_space_type = env.general_properties.action_space_type
    observation_space_type = env.general_properties.observation_space_type

    if action_space_type == ActionSpaceType.CONTINUOUS and observation_space_type == ObservationSpaceType.FLAT_VALUES:
        return Discriminator(
            handle_absorbing_states=config.algorithm.handle_absorbing_states,
            hidden_dims=config.algorithm.disc_hidden_dims,
            input_indices=reward_input_indices(config, env),
        )


class Discriminator(nn.Module):
    handle_absorbing_states: int
    hidden_dims: str = "512,256"
    input_indices: tuple = None   # state entries D sees (None = all)

    @nn.compact
    def __call__(self, x, y, x_n, absorbing, shaping=None):
        """
        D(s,a)

        Args:
            x : state
            y: action 
            x_n: next state (not used)
            absorbing: bool for whether the next state is absorbing (not used)
        """
        if self.input_indices is not None:
            x = x[..., jnp.array(self.input_indices)]
        if self.handle_absorbing_states:
            x = jnp.concatenate([x.flatten(), absorbing.flatten(), y.flatten()])
        else:
            x = jnp.concatenate([x.flatten(), y.flatten()])
        discriminator = x
        for dim in [int(d) for d in self.hidden_dims.split(",")]:
            discriminator = nn.Dense(dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(discriminator)
            discriminator = nn.tanh(discriminator)
        discriminator = nn.Dense(1, kernel_init=orthogonal(0.1), bias_init=constant(0.0))(discriminator)
        return discriminator


def get_reward_approximator(config, env):
    action_space_type = env.general_properties.action_space_type
    observation_space_type = env.general_properties.observation_space_type

    if action_space_type == ActionSpaceType.CONTINUOUS and observation_space_type == ObservationSpaceType.FLAT_VALUES:
        return RewardApproximator(input_indices=reward_input_indices(config, env))


class RewardApproximator(nn.Module):
    input_indices: tuple = None   # state entries r sees (None = all)

    @nn.compact
    def __call__(self, x, y, xn, shaping=None):
        """
        r(s,a)
        Args:
            x : state
            y: action
            x_n: next state (not used)
        """
        if self.input_indices is not None:
            x = x[..., jnp.array(self.input_indices)]
        x = jnp.concatenate([x.flatten(), y.flatten()])
        reward = nn.Dense(512, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        reward = nn.relu(reward)
        reward = nn.Dense(256, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(reward)
        reward = nn.relu(reward)
        reward = nn.Dense(1, kernel_init=orthogonal(1), bias_init=constant(0.0))(reward)
        return reward