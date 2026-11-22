"""Shared Craftax PPO runtime used by the ARM-FM adaptation."""
def phase_train_module():
    from beat.craftax import train
    return train
