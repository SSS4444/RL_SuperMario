from stable_baselines3.common.callbacks import BaseCallback

class EntropyCallback(BaseCallback):
    def _on_step(self) -> bool:
        entropy = self.model.policy.entropy().mean().item()
        self.logger.record("train/entropy", entropy)
        return True