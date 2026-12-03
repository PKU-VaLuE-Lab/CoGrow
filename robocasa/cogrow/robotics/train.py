"""Entry point for the archived RoboCasa and robosuite training recipes."""
from cogrow_core.training.robocasa import run
from cogrow_core.training.robocasa_control import OnlineControl, evaluate, schedule_next_review, write


def main():
    run()


if __name__ == "__main__":
    main()
