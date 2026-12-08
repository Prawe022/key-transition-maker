import sys


def self_test() -> int:
    import tempfile
    from pathlib import Path

    import cv2
    import numpy as np

    from skycut.engine import ProcessOptions, SkySegmentationEngine
    from skycut.video_engine import LockKeyVideoEngine, VideoOptions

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
    keep = np.zeros((180, 320), dtype=np.uint8)
    keep[85:160, 45:245] = 255
    video_engine = LockKeyVideoEngine(
        image,
        keep,
        (45, 75, 245, 160),
        VideoOptions(
            strip_count=8,
            duration=1.0,
            fps=5,
            width=320,
            height=180,
            handle_style="classic",
        ),
    )
    video_frame = video_engine.render_frame(0.8)
    valid = valid and video_frame.shape == (180, 320, 3)
    with tempfile.TemporaryDirectory(prefix="skycut-selftest-") as temp_dir:
        video_path = Path(temp_dir) / "codec-test.mp4"
        video_engine.write_video(video_path)
        capture = cv2.VideoCapture(str(video_path))
        valid = (
            valid
            and video_path.stat().st_size > 1_000
            and capture.isOpened()
            and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
        )
        capture.release()
    return 0 if valid else 2


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())

    from skycut.app import run

    raise SystemExit(run())
