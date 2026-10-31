import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import constant, orthogonal
from typing import Sequence

from flowrl import distributions as distrax
import jax

class ActorCriticConvSymbolicCraftax(nn.Module):
    action_dim: Sequence[int]
    map_obs_shape: Sequence[int]
    layer_width: int

    @nn.compact
    def __call__(self, obs):
        # Split into map and flat obs
        flat_map_obs_shape = (
            self.map_obs_shape[0] * self.map_obs_shape[1] * self.map_obs_shape[2]
        )
        image_obs = obs[:, :flat_map_obs_shape]
        image_dim = self.map_obs_shape
        image_obs = image_obs.reshape((image_obs.shape[0], *image_dim))

        flat_obs = obs[:, flat_map_obs_shape:]

        # Convolutions on map
        image_embedding = nn.Conv(features=32, kernel_size=(2, 2))(image_obs)
        image_embedding = nn.relu(image_embedding)
        image_embedding = nn.max_pool(
            image_embedding, window_shape=(2, 2), strides=(1, 1)
        )
        image_embedding = nn.Conv(features=32, kernel_size=(2, 2))(image_embedding)
        image_embedding = nn.relu(image_embedding)
        image_embedding = nn.max_pool(
            image_embedding, window_shape=(2, 2), strides=(1, 1)
        )
        image_embedding = image_embedding.reshape(image_embedding.shape[0], -1)
        # image_embedding = jnp.concatenate([image_embedding, obs[:, : CraftaxEnv.get_flat_map_obs_shape()]], axis=-1)

        # Combine embeddings
        embedding = jnp.concatenate([image_embedding, flat_obs], axis=-1)
        embedding = nn.Dense(
            self.layer_width, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        embedding = nn.relu(embedding)

        actor_mean = nn.Dense(
            self.layer_width, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        actor_mean = nn.relu(actor_mean)

        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        actor_mean = nn.relu(actor_mean)

        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)

        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            self.layer_width, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(
            self.layer_width, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(critic)
        critic = nn.relu(critic)
        critic = nn.Dense(
            self.layer_width, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(critic)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)


class ActorCriticConv(nn.Module):
    action_dim: Sequence[int]
    layer_width: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, obs):
        x = nn.Conv(features=32, kernel_size=(5, 5))(obs)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(3, 3))
        x = nn.Conv(features=32, kernel_size=(5, 5))(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(3, 3))
        x = nn.Conv(features=32, kernel_size=(5, 5))(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(3, 3), strides=(3, 3))

        embedding = x.reshape(x.shape[0], -1)

        actor_mean = nn.Dense(
            self.layer_width, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        actor_mean = nn.relu(actor_mean)

        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        actor_mean = nn.relu(actor_mean)

        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)

        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            self.layer_width, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)


class ActorCritic(nn.Module):
    action_dim: Sequence[int]
    layer_width: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        actor_mean = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        actor_mean = activation(actor_mean)

        actor_mean = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(actor_mean)
        actor_mean = activation(actor_mean)

        actor_mean = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(actor_mean)
        actor_mean = activation(actor_mean)

        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        critic = activation(critic)

        critic = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(critic)
        critic = activation(critic)

        critic = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(critic)
        critic = activation(critic)

        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)


class ActorCriticWithEmbedding(nn.Module):
    action_dim: Sequence[int]
    layer_width: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        actor_emb = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        actor_emb = activation(actor_emb)

        actor_emb = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(actor_emb)
        actor_emb = activation(actor_emb)

        actor_emb = nn.Dense(
            128, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(actor_emb)
        actor_emb = activation(actor_emb)

        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_emb)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        critic = activation(critic)

        critic = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(critic)
        critic = activation(critic)

        critic = nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(critic)
        critic = activation(critic)

        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1), actor_emb

from typing import Sequence, Callable, Optional, Any, Tuple, Union, Dict

# Import promote_dtype and default_kernel_init
from flax.linen.linear import default_kernel_init
from flax.linen.dtypes import promote_dtype
from flax.linen import Module
from jax import numpy as jnp, lax, vmap
from jax.random import PRNGKey
from flax.linen.initializers import constant, orthogonal, zeros

# Define type aliases
Array = Any  # JAX array type
Shape = Tuple[int, ...]  # Shape type alias
Dtype = Any  # Dtype type alias
PrecisionLike = Any  # Precision type


import jax
import jax.numpy as jnp
from typing import Callable, Optional
from jax.random import PRNGKey
from flax import linen as nn
from flax.linen.initializers import zeros
import numpy as np

# Try to import Pallas
try:
    import jax.experimental.pallas as pl
    PALLAS_AVAILABLE = True
except ImportError:
    PALLAS_AVAILABLE = False

# Define task-based matrix multiplication using Pallas
import math

def task_based_matmul_with_pallas(inputs, task_idx, kernels, biases, use_bias=True):
    """Memory-efficient task-based matrix multiplication using Pallas."""
    if not PALLAS_AVAILABLE:
        raise ImportError("Pallas is not available. Install it with pip install jax[experimental]")
    
    # Extract dimensions from the actual shapes
    batch_size, input_features = inputs.shape
    n_tasks, kernel_input_features, output_features = kernels.shape
    
    # Calculate padded dimensions to next power of 2 (at least 16)
    def next_power_of_2(n, min_size=16):
        p = 1
        while p < n or p < min_size:
            p *= 2
        return p
    
    padded_input_features = next_power_of_2(input_features)
    padded_output_features = next_power_of_2(output_features)
    
    # Pad inputs and kernels
    padded_inputs = jnp.pad(inputs, ((0, 0), (0, padded_input_features - input_features)))
    padded_kernels = jnp.pad(kernels, ((0, 0), 
                                      (0, padded_input_features - kernel_input_features),
                                      (0, padded_output_features - output_features)))
    
    # Pad biases if using them
    if use_bias:
        padded_biases = jnp.pad(biases, ((0, 0), (0, padded_output_features - output_features)))
    else:
        padded_biases = None
    
    # Define the Pallas kernel (without slices)
    def matmul_kernel(kernels_ref, biases_ref, inputs_ref, task_ref, output_ref):
        # Get the current program ID (batch index)
        batch_idx = pl.program_id(0)
        
        # Load the input vector for this batch
        x = pl.load(inputs_ref, (batch_idx, slice(None)))
        
        # Load the task index for this batch
        task = pl.load(task_ref, (batch_idx,))
        
        # Load the corresponding weight matrix for this task
        kernel = pl.load(kernels_ref, (task, slice(None), slice(None)))
        
        # Perform matrix multiplication
        x_2d = x.reshape((1, -1))
        result = pl.dot(x_2d, kernel).reshape(-1)
        
        # Add bias if needed
        if use_bias:
            bias = pl.load(biases_ref, (task, slice(None)))
            result = result + bias
        
        # Store the full result
        pl.store(output_ref, (batch_idx, slice(None)), result)
    
    # Prepare output shape for padded output
    padded_output_shape = jax.ShapeDtypeStruct((batch_size, padded_output_features), inputs.dtype)
    
    # Call the Pallas kernel (using the full padded shape)
    padded_result = pl.pallas_call(
        matmul_kernel,
        out_shape=padded_output_shape,
        grid=(batch_size,),
    )(padded_kernels, padded_biases if use_bias else None, padded_inputs, task_idx)
    
    # Extract only the relevant part of the output outside of Pallas
    return padded_result[:, :output_features]

# Default kernel initializer
def default_kernel_init(key, shape, dtype):
    stddev = 1.0 / jnp.sqrt(shape[1])
    return jax.random.normal(key, shape, dtype) * stddev

class MoEDense(nn.Module):
    """A Mixture of Experts linear transformation that maintains separate parameters for each task."""
    features: int
    n_tasks: int
    use_bias: bool = True
    dtype: Optional[Dtype] = None
    param_dtype: Dtype = jnp.float32
    precision: PrecisionLike = None
    kernel_init: Callable[[PRNGKey, Shape, Dtype], Array] = default_kernel_init
    bias_init: Callable[[PRNGKey, Shape, Dtype], Array] = zeros
    use_pallas: bool = True  # Option to use Pallas for memory efficiency

    @nn.compact
    def __call__(self, inputs: Array, task_idx: int) -> Array:
        """Applies a task-specific linear transformation to the inputs.
        
        Args:
          inputs: The nd-array to be transformed.
          task_idx: Integer specifying which expert/task parameters to use.
        
        Returns:
          The transformed input.
        """
        input_features = inputs.shape[-1]
        
        # Create parameters for all tasks at once
        kernel_shape = (self.n_tasks, input_features, self.features)
        kernels = self.param('kernel', 
                           self.kernel_init,
                           kernel_shape,
                           self.param_dtype)
        
        if self.use_bias:
            bias_shape = (self.n_tasks, self.features)
            biases = self.param('bias', 
                              self.bias_init, 
                              bias_shape,
                              self.param_dtype)
        else:
            biases = None
            
        # Ensure task_idx is valid
        task_idx = jnp.clip(task_idx, 0, self.n_tasks - 1)
        
        # For scalar task_idx, direct indexing is most efficient
        if task_idx.ndim == 0:
            kernel = kernels[task_idx]
            bias = None if biases is None else biases[task_idx]
            
            # Apply the transformation
            y = jnp.dot(inputs, kernel)
            if bias is not None:
                y = y + bias
        else:
            print(inputs.shape, task_idx.shape, kernels.shape, biases.shape)
            y = task_based_matmul_with_pallas(
                        inputs, task_idx, kernels, biases, self.use_bias
                    )
        return y



class ActorCriticMoE(nn.Module):
    action_dim: int
    layer_width: int
    num_layers: int  # Total depth of networks
    num_tasks: int   # Number of tasks
    activation: str = "tanh"

    def setup(self):
        # Initialize separate networks for each task
        self.actor_networks = [
            self.create_network(is_actor=True) 
            for _ in range(self.num_tasks)
        ]
        self.critic_networks = [
            self.create_network(is_actor=False) 
            for _ in range(self.num_tasks)
        ]

    def create_network(self, is_actor=True):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        # Define a simple MLP structure
        layers = []
        for _ in range(self.num_layers - 1):
            layers.append(
                nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )
            )
            layers.append(activation)
        # Output layer
        layers.append(
            nn.Dense(
                self.action_dim if is_actor else 1,
                kernel_init=orthogonal(0.01 if is_actor else 1.0),
                bias_init=constant(0.0),
            )
        )
        return nn.Sequential(layers)

    def call_single_expert(self, x, task_id):
        """
        Efficiently call only a single expert network.
        Used during single-skill training to avoid running all experts.

        Args:
            x: Input observations [batch_size, obs_dim]
            task_id: Scalar integer specifying which expert to use

        Returns:
            pi: Categorical distribution over actions
            value: Critic values [batch_size]
        """
        # Directly call the specific expert networks (no computation for other experts)
        actor_output = vmap(self.actor_networks[task_id])(x)  # [batch_size, action_dim]
        critic_output = vmap(self.critic_networks[task_id])(x).squeeze(-1)  # [batch_size]

        pi = distrax.Categorical(logits=actor_output)
        return pi, critic_output

    def __call__(self, x, task_ids):
        batch_size = x.shape[0]

        # Process input through all actor and critic networks, batching over networks
        actor_outputs = jnp.stack(
            [vmap(self.actor_networks[i])(x) for i in range(self.num_tasks)],
            axis=1,
        )  # Shape: [batch_size, num_tasks, action_dim]

        critic_outputs = jnp.stack(
            [vmap(self.critic_networks[i])(x) for i in range(self.num_tasks)],
            axis=1,
        )  # Shape: [batch_size, num_tasks, 1]

        # Select the correct actor and critic output for each item in the batch based on task_ids
        task_ids_one_hot = jnp.eye(self.num_tasks)[task_ids]  # Shape: [batch_size, num_tasks]

        # Use the one-hot encoding to select the correct outputs
        selected_actor_outputs = jnp.sum(
            actor_outputs * task_ids_one_hot[:, :, None], axis=1
        )
        selected_critic_outputs = jnp.sum(
            critic_outputs * task_ids_one_hot[:, :, None], axis=1
        ).squeeze(-1)

        # Convert actor logits to distribution
        pi = distrax.Categorical(logits=selected_actor_outputs)

        return pi, selected_critic_outputs


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    epsilon: float = 1e-6

    @nn.compact
    def __call__(self, x):
        scale = self.param('scale', nn.initializers.ones, (x.shape[-1],))
        rms = jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + self.epsilon)
        return (x / rms) * scale


class SwiGLUBlock(nn.Module):
    """SwiGLU feedforward block with RMSNorm and residual connection."""
    width: int
    expansion: int = 2  # Expansion factor for hidden dim

    @nn.compact
    def __call__(self, x):
        residual = x
        hidden_dim = self.width * self.expansion

        # Pre-norm
        x = RMSNorm()(x)

        # SwiGLU: gate and value projections
        gate = nn.Dense(hidden_dim, use_bias=False,
                       kernel_init=orthogonal(np.sqrt(2)))(x)
        value = nn.Dense(hidden_dim, use_bias=False,
                        kernel_init=orthogonal(np.sqrt(2)))(x)
        x = nn.silu(gate) * value

        # Project back to original dimension
        x = nn.Dense(self.width, use_bias=False,
                    kernel_init=orthogonal(np.sqrt(2)))(x)

        return x + residual


class ImprovedMLPBlock(nn.Module):
    """Modern MLP block with RMSNorm, SiLU activation, and residual connection."""
    width: int

    @nn.compact
    def __call__(self, x):
        residual = x

        # Pre-norm
        x = RMSNorm()(x)

        # Two-layer MLP with SiLU
        x = nn.Dense(self.width, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.silu(x)
        x = nn.Dense(self.width, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)

        return x + residual


class ActorCriticMoEImproved(nn.Module):
    """
    Improved Mixture-of-Experts Actor-Critic with modern MLP design.

    Improvements over ActorCriticMoE:
    - RMSNorm for stable training
    - SiLU activation (smoother gradients than tanh/relu)
    - Residual connections for better gradient flow
    - Optional SwiGLU blocks for more expressive gating

    Drop-in replacement for ActorCriticMoE.
    """
    action_dim: int
    layer_width: int
    num_layers: int  # Total depth of networks
    num_tasks: int   # Number of tasks/experts
    use_swiglu: bool = False  # Use SwiGLU blocks instead of standard MLP blocks

    def setup(self):
        # Initialize separate networks for each task
        self.actor_networks = [
            self.create_network(is_actor=True)
            for _ in range(self.num_tasks)
        ]
        self.critic_networks = [
            self.create_network(is_actor=False)
            for _ in range(self.num_tasks)
        ]

    def create_network(self, is_actor=True):
        """Create an improved MLP network."""
        layers = []

        # Initial projection to layer_width
        layers.append(nn.Dense(
            self.layer_width,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        ))

        # Stack of improved blocks (num_layers - 1 because we have input projection + output)
        for _ in range(max(self.num_layers - 2, 0)):
            if self.use_swiglu:
                layers.append(SwiGLUBlock(self.layer_width))
            else:
                layers.append(ImprovedMLPBlock(self.layer_width))

        # Final norm before output
        layers.append(RMSNorm())

        # Output layer
        layers.append(nn.Dense(
            self.action_dim if is_actor else 1,
            kernel_init=orthogonal(0.01 if is_actor else 1.0),
            bias_init=constant(0.0),
        ))

        return nn.Sequential(layers)

    def call_single_expert(self, x, task_id):
        """
        Efficiently call only a single expert network.
        Used during single-skill training to avoid running all experts.

        Args:
            x: Input observations [batch_size, obs_dim]
            task_id: Scalar integer specifying which expert to use

        Returns:
            pi: Categorical distribution over actions
            value: Critic values [batch_size]
        """
        # Directly call the specific expert networks
        actor_output = vmap(self.actor_networks[task_id])(x)
        critic_output = vmap(self.critic_networks[task_id])(x).squeeze(-1)

        pi = distrax.Categorical(logits=actor_output)
        return pi, critic_output

    def __call__(self, x, task_ids):
        batch_size = x.shape[0]

        # Process input through all actor and critic networks
        actor_outputs = jnp.stack(
            [vmap(self.actor_networks[i])(x) for i in range(self.num_tasks)],
            axis=1,
        )  # Shape: [batch_size, num_tasks, action_dim]

        critic_outputs = jnp.stack(
            [vmap(self.critic_networks[i])(x) for i in range(self.num_tasks)],
            axis=1,
        )  # Shape: [batch_size, num_tasks, 1]

        # Select outputs based on task_ids
        task_ids_one_hot = jnp.eye(self.num_tasks)[task_ids]

        selected_actor_outputs = jnp.sum(
            actor_outputs * task_ids_one_hot[:, :, None], axis=1
        )
        selected_critic_outputs = jnp.sum(
            critic_outputs * task_ids_one_hot[:, :, None], axis=1
        ).squeeze(-1)

        pi = distrax.Categorical(logits=selected_actor_outputs)

        return pi, selected_critic_outputs


class FrameEncoder(nn.Module):
    """Shared encoder for individual frames - keeps parameter count manageable."""
    embed_dim: int = 128

    @nn.compact
    def __call__(self, frame):
        # frame: [batch, obs_dim] (single frame)
        # Compress large observation to small embedding
        x = nn.Dense(256, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(frame)
        x = nn.silu(x)
        x = nn.Dense(self.embed_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.silu(x)
        return x


class TemporalAggregator(nn.Module):
    """Aggregates frame embeddings with optional attention."""
    output_dim: int = 512
    use_attention: bool = False
    num_frames: int = 4

    @nn.compact
    def __call__(self, frame_embeds):
        # frame_embeds: [batch, num_frames, embed_dim]
        batch_size = frame_embeds.shape[0]

        if self.use_attention:
            # Self-attention over frames
            # Add learnable position embeddings
            pos_embed = self.param(
                'pos_embed',
                nn.initializers.normal(0.02),
                (1, self.num_frames, frame_embeds.shape[-1])
            )
            x = frame_embeds + pos_embed

            # Simple self-attention (no multi-head for efficiency)
            query = nn.Dense(64)(x)
            key = nn.Dense(64)(x)
            value = nn.Dense(frame_embeds.shape[-1])(x)

            attn_weights = nn.softmax(
                jnp.einsum('bqd,bkd->bqk', query, key) / jnp.sqrt(64),
                axis=-1
            )
            attended = jnp.einsum('bqk,bkd->bqd', attn_weights, value)

            # Pool over time (mean of attended)
            pooled = attended.mean(axis=1)
        else:
            # Simple concatenation and projection
            # Flatten: [batch, num_frames * embed_dim]
            x = frame_embeds.reshape(batch_size, -1)
            pooled = nn.Dense(self.output_dim, kernel_init=orthogonal(np.sqrt(2)))(x)
            pooled = nn.silu(pooled)

        # Final projection
        out = nn.Dense(self.output_dim, kernel_init=orthogonal(np.sqrt(2)))(pooled)
        return out


class ActorCriticMoEFrameStack(nn.Module):
    """
    MoE Actor-Critic with efficient frame stacking.

    Instead of Dense(obs_dim * num_frames, hidden), which explodes parameters,
    we use:
    1. Shared per-frame encoder: obs_dim -> embed_dim (reused for each frame)
    2. Temporal aggregator: [num_frames, embed_dim] -> hidden_dim
    3. Per-task actor/critic heads

    For 8k obs_dim, 4 frames, 128 embed_dim:
    - Naive: 32k * 512 = 16M params in first layer
    - Ours: 8k * 256 + 256 * 128 = 2M params (shared across frames)
    """
    action_dim: int
    layer_width: int
    num_layers: int
    num_tasks: int
    num_frames: int = 4
    frame_embed_dim: int = 128
    use_temporal_attention: bool = False

    def setup(self):
        # Shared frame encoder (used for all frames)
        self.frame_encoder = FrameEncoder(embed_dim=self.frame_embed_dim)

        # Temporal aggregator
        self.temporal_aggregator = TemporalAggregator(
            output_dim=self.layer_width,
            use_attention=self.use_temporal_attention,
            num_frames=self.num_frames,
        )

        # Per-task actor and critic heads
        self.actor_heads = [
            self._create_head(is_actor=True)
            for _ in range(self.num_tasks)
        ]
        self.critic_heads = [
            self._create_head(is_actor=False)
            for _ in range(self.num_tasks)
        ]

    def _create_head(self, is_actor=True):
        """Create actor or critic head (smaller since encoder does heavy lifting)."""
        layers = []
        # Just 1-2 layers since frame encoding already did feature extraction
        for _ in range(max(self.num_layers - 2, 1)):
            layers.append(nn.Dense(
                self.layer_width,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            ))
            layers.append(RMSNorm())
            layers.append(nn.silu)

        layers.append(nn.Dense(
            self.action_dim if is_actor else 1,
            kernel_init=orthogonal(0.01 if is_actor else 1.0),
            bias_init=constant(0.0),
        ))
        return nn.Sequential(layers)

    def encode_frames(self, stacked_obs):
        """
        Encode stacked observations efficiently.

        Args:
            stacked_obs: [batch, obs_dim * num_frames] - concatenated frames

        Returns:
            temporal_features: [batch, layer_width]
        """
        batch_size = stacked_obs.shape[0]
        obs_dim = stacked_obs.shape[1] // self.num_frames

        # Reshape to [batch, num_frames, obs_dim]
        frames = stacked_obs.reshape(batch_size, self.num_frames, obs_dim)

        # Encode each frame with shared encoder
        # vmap over frames dimension
        encode_fn = jax.vmap(self.frame_encoder, in_axes=1, out_axes=1)
        frame_embeds = encode_fn(frames)  # [batch, num_frames, embed_dim]

        # Aggregate temporally
        temporal_features = self.temporal_aggregator(frame_embeds)

        return temporal_features

    def __call__(self, stacked_obs, task_ids):
        """
        Forward pass with stacked observations.

        Args:
            stacked_obs: [batch, obs_dim * num_frames]
            task_ids: [batch] task indices

        Returns:
            pi: Categorical distribution
            value: [batch] values
        """
        batch_size = stacked_obs.shape[0]

        # Encode frames
        features = self.encode_frames(stacked_obs)  # [batch, layer_width]

        # Run through all heads
        actor_outputs = jnp.stack(
            [vmap(self.actor_heads[i])(features) for i in range(self.num_tasks)],
            axis=1,
        )  # [batch, num_tasks, action_dim]

        critic_outputs = jnp.stack(
            [vmap(self.critic_heads[i])(features) for i in range(self.num_tasks)],
            axis=1,
        )  # [batch, num_tasks, 1]

        # Select by task
        task_one_hot = jnp.eye(self.num_tasks)[task_ids]
        selected_actor = jnp.sum(actor_outputs * task_one_hot[:, :, None], axis=1)
        selected_critic = jnp.sum(critic_outputs * task_one_hot[:, :, None], axis=1).squeeze(-1)

        pi = distrax.Categorical(logits=selected_actor)
        return pi, selected_critic

    def call_single_expert(self, stacked_obs, task_id):
        """Call single expert efficiently."""
        features = self.encode_frames(stacked_obs)
        actor_output = vmap(self.actor_heads[task_id])(features)
        critic_output = vmap(self.critic_heads[task_id])(features).squeeze(-1)
        pi = distrax.Categorical(logits=actor_output)
        return pi, critic_output


class SharedTrunk(nn.Module):
    """Shared encoder trunk used by all tasks."""
    layer_width: int
    num_shared_layers: int
    use_improved: bool = True  # Use RMSNorm + SiLU + residuals

    @nn.compact
    def __call__(self, x):
        # Initial projection if input dim != layer_width
        if x.shape[-1] != self.layer_width:
            x = nn.Dense(
                self.layer_width,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(x)

        # Shared layers
        for _ in range(self.num_shared_layers):
            if self.use_improved:
                # Modern block: pre-norm + residual
                residual = x
                x = RMSNorm()(x)
                x = nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )(x)
                x = nn.silu(x)
                x = nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )(x)
                x = x + residual
            else:
                # Standard block
                x = nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )(x)
                x = nn.tanh(x)

        return x


class TaskHead(nn.Module):
    """Per-task head (actor or critic)."""
    output_dim: int
    layer_width: int
    num_layers: int
    is_actor: bool
    use_improved: bool = True

    @nn.compact
    def __call__(self, x):
        # Per-task layers
        for _ in range(self.num_layers):
            if self.use_improved:
                residual = x
                x = RMSNorm()(x)
                x = nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )(x)
                x = nn.silu(x)
                x = nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )(x)
                x = x + residual
            else:
                x = nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                )(x)
                x = nn.tanh(x)

        # Final norm before output (if using improved)
        if self.use_improved:
            x = RMSNorm()(x)

        # Output projection
        x = nn.Dense(
            self.output_dim,
            kernel_init=orthogonal(0.01 if self.is_actor else 1.0),
            bias_init=constant(0.0),
        )(x)

        return x


class ActorCriticMoEShared(nn.Module):
    """
    MoE Actor-Critic with configurable shared trunk layers.

    Architecture:
    - Shared trunk: First `num_shared_layers` layers (same weights for all tasks)
    - Per-task heads: Remaining layers are task-specific

    Example with num_layers=4, num_shared_layers=2:
        obs -> [Shared L1] -> [Shared L2] -> [Task-specific L3] -> [Task-specific L4] -> output

    Benefits:
    - Reduced parameters (shared layers count once)
    - Knowledge transfer between tasks
    - Task-specific fine-tuning in heads
    """
    action_dim: int
    layer_width: int
    num_layers: int  # Total depth
    num_tasks: int
    num_shared_layers: int = 2  # How many layers to share (0 = no sharing)
    use_improved: bool = True  # Use RMSNorm + SiLU + residuals

    def setup(self):
        if self.num_shared_layers > self.num_layers:
            raise ValueError(
                f"num_shared_layers ({self.num_shared_layers}) must be <= num_layers ({self.num_layers})"
            )

        shared_all = self.num_shared_layers == self.num_layers
        if shared_all:
            trunk_layers = max(self.num_shared_layers - 1, 0)
            num_head_layers = 0
        else:
            trunk_layers = self.num_shared_layers
            num_head_layers = self.num_layers - self.num_shared_layers - 1  # -1 for output layer

        self.shared_all = shared_all

        # Separate shared trunks for actor and critic.
        self.actor_trunk = SharedTrunk(
            layer_width=self.layer_width,
            num_shared_layers=trunk_layers,
            use_improved=self.use_improved,
        )
        self.critic_trunk = SharedTrunk(
            layer_width=self.layer_width,
            num_shared_layers=trunk_layers,
            use_improved=self.use_improved,
        )

        if self.shared_all:
            self.shared_actor_head = TaskHead(
                output_dim=self.action_dim,
                layer_width=self.layer_width,
                num_layers=num_head_layers,
                is_actor=True,
                use_improved=self.use_improved,
            )
            self.shared_critic_head = TaskHead(
                output_dim=1,
                layer_width=self.layer_width,
                num_layers=num_head_layers,
                is_actor=False,
                use_improved=self.use_improved,
            )
            self.actor_heads = []
            self.critic_heads = []
        else:
            self.shared_actor_head = None
            self.shared_critic_head = None
            self.actor_heads = [
                TaskHead(
                    output_dim=self.action_dim,
                    layer_width=self.layer_width,
                    num_layers=num_head_layers,
                    is_actor=True,
                    use_improved=self.use_improved,
                )
                for _ in range(self.num_tasks)
            ]
            self.critic_heads = [
                TaskHead(
                    output_dim=1,
                    layer_width=self.layer_width,
                    num_layers=num_head_layers,
                    is_actor=False,
                    use_improved=self.use_improved,
                )
                for _ in range(self.num_tasks)
            ]

    def encode_actor(self, x):
        """Pass through actor trunk."""
        return self.actor_trunk(x)

    def encode_critic(self, x):
        """Pass through critic trunk."""
        return self.critic_trunk(x)

    def __call__(self, x, task_ids):
        actor_features = vmap(self.encode_actor)(x)  # [batch, layer_width]
        critic_features = vmap(self.encode_critic)(x)  # [batch, layer_width]

        if self.shared_all:
            actor_logits = vmap(self.shared_actor_head)(actor_features)
            critic_values = vmap(self.shared_critic_head)(critic_features).squeeze(-1)
            pi = distrax.Categorical(logits=actor_logits)
            return pi, critic_values

        actor_outputs = jnp.stack(
            [vmap(self.actor_heads[i])(actor_features) for i in range(self.num_tasks)],
            axis=1,
        )  # [batch, num_tasks, action_dim]

        critic_outputs = jnp.stack(
            [vmap(self.critic_heads[i])(critic_features) for i in range(self.num_tasks)],
            axis=1,
        )  # [batch, num_tasks, 1]

        task_one_hot = jnp.eye(self.num_tasks)[task_ids]
        selected_actor = jnp.sum(actor_outputs * task_one_hot[:, :, None], axis=1)
        selected_critic = jnp.sum(critic_outputs * task_one_hot[:, :, None], axis=1).squeeze(-1)

        pi = distrax.Categorical(logits=selected_actor)
        return pi, selected_critic

    def call_single_expert(self, x, task_id):
        """Call single expert efficiently."""
        actor_features = vmap(self.encode_actor)(x)
        critic_features = vmap(self.encode_critic)(x)
        if self.shared_all:
            actor_output = vmap(self.shared_actor_head)(actor_features)
            critic_output = vmap(self.shared_critic_head)(critic_features).squeeze(-1)
        else:
            actor_output = vmap(self.actor_heads[task_id])(actor_features)
            critic_output = vmap(self.critic_heads[task_id])(critic_features).squeeze(-1)
        pi = distrax.Categorical(logits=actor_output)
        return pi, critic_output


class ActorCriticMoEGV(nn.Module):
    """
    MoE Actor-Critic with Global Value head.

    Extends ActorCriticMoEShared with an additional task-agnostic global value head
    that predicts the value of the full episode (not per-skill). This enables:
    - GAE bootstrapping on skill transitions (bootstrap with global value instead of resetting)
    - Auxiliary loss for learning long-horizon value estimates

    Returns (pi, value, value_g) where:
    - pi: Categorical distribution over actions
    - value: Per-skill value estimates [batch]
    - value_g: Global (task-agnostic) value estimates [batch]
    """
    action_dim: int
    layer_width: int
    num_layers: int  # Total depth
    num_tasks: int
    num_shared_layers: int = 2  # How many layers to share (0 = no sharing)
    use_improved: bool = True  # Use RMSNorm + SiLU + residuals

    def setup(self):
        if self.num_shared_layers > self.num_layers:
            raise ValueError(
                f"num_shared_layers ({self.num_shared_layers}) must be <= num_layers ({self.num_layers})"
            )

        shared_all = self.num_shared_layers == self.num_layers
        if shared_all:
            trunk_layers = max(self.num_shared_layers - 1, 0)
            num_head_layers = 0
        else:
            trunk_layers = self.num_shared_layers
            num_head_layers = self.num_layers - self.num_shared_layers - 1  # -1 for output layer

        self.shared_all = shared_all

        # Separate shared trunks for actor and critic
        self.actor_trunk = SharedTrunk(
            layer_width=self.layer_width,
            num_shared_layers=trunk_layers,
            use_improved=self.use_improved,
        )
        self.critic_trunk = SharedTrunk(
            layer_width=self.layer_width,
            num_shared_layers=trunk_layers,
            use_improved=self.use_improved,
        )

        if self.shared_all:
            self.shared_actor_head = TaskHead(
                output_dim=self.action_dim,
                layer_width=self.layer_width,
                num_layers=num_head_layers,
                is_actor=True,
                use_improved=self.use_improved,
            )
            self.shared_critic_head = TaskHead(
                output_dim=1,
                layer_width=self.layer_width,
                num_layers=num_head_layers,
                is_actor=False,
                use_improved=self.use_improved,
            )
            self.actor_heads = []
            self.critic_heads = []
        else:
            self.shared_actor_head = None
            self.shared_critic_head = None
            self.actor_heads = [
                TaskHead(
                    output_dim=self.action_dim,
                    layer_width=self.layer_width,
                    num_layers=num_head_layers,
                    is_actor=True,
                    use_improved=self.use_improved,
                )
                for _ in range(self.num_tasks)
            ]
            self.critic_heads = [
                TaskHead(
                    output_dim=1,
                    layer_width=self.layer_width,
                    num_layers=num_head_layers,
                    is_actor=False,
                    use_improved=self.use_improved,
                )
                for _ in range(self.num_tasks)
            ]

        # Global value head - task-agnostic, predicts full episode value
        # Uses critic features but has its own head
        self.global_critic_head = TaskHead(
            output_dim=1,
            layer_width=self.layer_width,
            num_layers=num_head_layers,
            is_actor=False,
            use_improved=self.use_improved,
        )

    def encode_actor(self, x):
        """Pass through actor trunk."""
        return self.actor_trunk(x)

    def encode_critic(self, x):
        """Pass through critic trunk."""
        return self.critic_trunk(x)

    def __call__(self, x, task_ids):
        actor_features = vmap(self.encode_actor)(x)  # [batch, layer_width]
        critic_features = vmap(self.encode_critic)(x)  # [batch, layer_width]

        # Global value (task-agnostic)
        global_values = vmap(self.global_critic_head)(critic_features).squeeze(-1)

        if self.shared_all:
            actor_logits = vmap(self.shared_actor_head)(actor_features)
            critic_values = vmap(self.shared_critic_head)(critic_features).squeeze(-1)
            pi = distrax.Categorical(logits=actor_logits)
            return pi, critic_values, global_values

        actor_outputs = jnp.stack(
            [vmap(self.actor_heads[i])(actor_features) for i in range(self.num_tasks)],
            axis=1,
        )  # [batch, num_tasks, action_dim]

        critic_outputs = jnp.stack(
            [vmap(self.critic_heads[i])(critic_features) for i in range(self.num_tasks)],
            axis=1,
        )  # [batch, num_tasks, 1]

        task_one_hot = jnp.eye(self.num_tasks)[task_ids]
        selected_actor = jnp.sum(actor_outputs * task_one_hot[:, :, None], axis=1)
        selected_critic = jnp.sum(critic_outputs * task_one_hot[:, :, None], axis=1).squeeze(-1)

        pi = distrax.Categorical(logits=selected_actor)
        return pi, selected_critic, global_values

    def call_single_expert(self, x, task_id):
        """Call single expert efficiently."""
        actor_features = vmap(self.encode_actor)(x)
        critic_features = vmap(self.encode_critic)(x)

        # Global value (always computed)
        global_values = vmap(self.global_critic_head)(critic_features).squeeze(-1)

        if self.shared_all:
            actor_output = vmap(self.shared_actor_head)(actor_features)
            critic_output = vmap(self.shared_critic_head)(critic_features).squeeze(-1)
        else:
            actor_output = vmap(self.actor_heads[task_id])(actor_features)
            critic_output = vmap(self.critic_heads[task_id])(critic_features).squeeze(-1)
        pi = distrax.Categorical(logits=actor_output)
        return pi, critic_output, global_values
