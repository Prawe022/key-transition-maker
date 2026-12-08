import sys


def self_test() -> int:
    import numpy as np

    from skycut.engine import ProcessOptions, SkySegmentationEngine

    image = np.zeros((180, 320, 3), dtype=np.uint8)
    image[:115] = (105, 175, 235)
    image[115:] = (45, 100, 45)
    alpha, _, info = SkySegmentationEngine().process(
        image,
        (25, 15, 220, 90),
        ProcessOptions(sensitivity=55, feather=2, mode="connected"),
    )
    valid = (
        info["backend"] == "离线 AI 模型"
        and float(np.mean(alpha[:70])) < 80.0
        and float(np.mean(alpha[145:])) > 220.0
    )
    return 0 if valid else 2


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())

    from skycut.app import run

    raise SystemExit(run())
