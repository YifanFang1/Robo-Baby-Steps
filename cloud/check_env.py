"""Sanity check for a cloud session: GPU visible to JAX, G1 envs registered."""
import jax

print("JAX devices:", jax.devices())
assert any(d.platform == "gpu" for d in jax.devices()), (
    "JAX does not see a GPU. Install a CUDA-enabled jax build and rerun."
)

from mujoco_playground import registry

g1_envs = [name for name in registry.ALL_ENVS if "G1" in name]
print("G1 environments:", g1_envs)
assert g1_envs, "No G1 environments found in this Playground version."
