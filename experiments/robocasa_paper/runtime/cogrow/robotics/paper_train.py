"""Entry point for the nine-task RoboCasa training protocol."""
from stable_baselines3.common.vec_env import SubprocVecEnv

from cogrow_core.training.robocasa import run
from cogrow_core.training.robocasa_control import PaperOnlineControl as OnlineControl
from cogrow_core.training.robocasa_control import evaluate, schedule_next_review, write


def main(argv=None, experiment=None, *, vec_env_class=None):
    run(argv, experiment=experiment, paper_protocol=True, vec_env_class=vec_env_class or SubprocVecEnv)


if __name__ == "__main__":
    main()
