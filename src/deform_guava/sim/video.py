"""Optional, streaming episode video. Recording never advances simulation."""
from contextlib import contextmanager
from pathlib import Path
import json
import math


def add_video_arguments(parser):
    parser.add_argument('--record-video', action='store_true',
                        help='Save an MP4 of each episode from the active observation camera.')
    parser.add_argument('--video-fps', type=int, default=20,
                        help='Simulation-time playback FPS (1–60; default 20).')


def validate_video_fps(fps):
    if not isinstance(fps, int) or isinstance(fps, bool) or not 1 <= fps <= 60:
        raise ValueError('Video FPS must be an integer between 1 and 60')


def tile(main, others, side='right'):
    """`main` with the `others` images in a column on its right or a row under it. Each one is scaled, keeping its
    shape, to share the main view's height (or width) with at least one other tile; the rest of the strip is black."""
    import numpy as np
    from PIL import Image
    if not others:
        return main
    if side not in ('right', 'bottom'):
        raise ValueError("side must be 'right' or 'bottom'")
    along = 0 if side == 'right' else 1
    span = main.shape[along] // max(len(others), 2)
    tiles = []
    for im in others:
        h, w = im.shape[:2]
        size = (round(w * span / h), span) if side == 'right' else (span, round(h * span / w))
        tiles.append(np.asarray(Image.fromarray(im).resize(size, Image.BILINEAR)))
    across = max(t.shape[1 - along] for t in tiles)
    across += across % 2
    strip = np.zeros((main.shape[0], across, 3) if side == 'right' else (across, main.shape[1], 3), main.dtype)
    at = 0
    for t in tiles:
        if side == 'right':
            strip[at:at + t.shape[0], :t.shape[1]] = t
        else:
            strip[:t.shape[0], at:at + t.shape[1]] = t
        at += t.shape[along]
    return np.concatenate([main, strip], 1 - along)


class EpisodeVideo:
    def __init__(self, env, path, fps, tiles=(), tile_side='right'):
        import imageio.v2 as imageio
        validate_video_fps(fps)
        self.env, self.path, self.fps = env, Path(path), fps
        main = getattr(env, 'capture_video', env.capture)
        self.tiles = tuple(tiles)
        self.grab = main if not self.tiles else lambda: tile(main(), [env.capture(n) for n in self.tiles], tile_side)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() or self.path.with_suffix('.video.json').exists():
            raise FileExistsError(f'Refusing to overwrite video: {self.path}')
        self.start_time = env.sim_time
        self.frames = 0
        self.writer = imageio.get_writer(str(self.path), format='FFMPEG', fps=fps,
                                        codec='libx264', pixelformat='yuv420p',
                                        macro_block_size=2,
                                        output_params=['-movflags', 'frag_keyframe+empty_moov+default_base_moof'])

    def capture(self):
        self.writer.append_data(self.grab())
        self.frames += 1

    def on_step(self):
        # Control steps can be slower than video FPS. Repeat the current frame
        # for missed sample slots; never add physics steps to manufacture frames.
        elapsed = max(0., self.env.sim_time - self.start_time)
        target = math.floor(elapsed * self.fps + 1e-6) + 1
        if self.frames < target:
            frame = self.grab()
            while self.frames < target:
                self.writer.append_data(frame)
                self.frames += 1

    def close(self, completed):
        try:
            self.capture()  # Include the final state, even for a no-action episode.
        finally:
            self.writer.close()
        camera = self.env._cam_cfg or self.env.cfg.camera
        self.path.with_suffix('.video.json').write_text(json.dumps({
            'fps': self.fps, 'frames': self.frames, 'camera': camera.name, 'tiles': list(self.tiles),
            'simulation_start': self.start_time,
            'simulation_end': self.env.sim_time,
            'completed_without_exception': completed,
            'timing': 'simulation time; model/API waiting is omitted',
        }, indent=2) + '\n')


@contextmanager
def record_episode(env, path, enabled=False, fps=20, tiles=(), tile_side='right'):
    if not enabled:
        yield
        return
    if getattr(env, '_video', None) is not None:
        raise RuntimeError('An episode recorder is already active')
    recorder = EpisodeVideo(env, path, fps, tiles, tile_side)
    env._video = recorder
    completed = False
    try:
        recorder.capture()
        yield
        completed = True
    finally:
        env._video = None  # Never retain a writer in reused environments/checkpoints.
        recorder.close(completed)
