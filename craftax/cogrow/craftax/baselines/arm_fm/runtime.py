"""Shared Craftax PPO runtime used by the ARM-FM adaptation."""
def phase_train_module():
    from cogrow.craftax import train
    return train
