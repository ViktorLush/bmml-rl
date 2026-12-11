"""Run the three original ImageNet64 Adjoint Matching comparisons on the project server."""

from configs import compose_recipe
from distributional_rl.training.imagenet_runner import train


if __name__ == "__main__":
    for objective in ("mmd", "disc", "class"):
        train(compose_recipe(f"train_midtrain_imagenet_am_{objective}"))
