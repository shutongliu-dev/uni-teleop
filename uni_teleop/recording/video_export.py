"""Encode rendered RGB frames without resampling or synthesizing frames."""
import json
from pathlib import Path
import shutil
import subprocess


def encode_videos(images, *, control_dt_s, ffmpeg=None):
    images = Path(images)
    executable = ffmpeg or shutil.which('ffmpeg')
    if not executable:
        raise RuntimeError('ffmpeg is needed for MP4 export; lossless PNGs and trajectory data are retained')
    rows = [json.loads(line) for line in (images / 'frames.jsonl').read_text().splitlines()]
    if not rows or [row['frame'] for row in rows] != list(range(len(rows))):
        raise ValueError('Video export requires contiguous rendered frame indices')
    for i, row in enumerate(rows):
        if i and abs(row['sim_time_s']-rows[i-1]['sim_time_s']-control_dt_s) > 1e-8:
            raise ValueError('Video clock differs from robot control clock')
    output = images / 'videos'
    output.mkdir(exist_ok=True)
    videos = {}
    for camera in rows[0]['images']:
        if any(row['images'][camera] != f'{row["frame"]:06d}_{camera}.png' for row in rows):
            raise ValueError('Unexpected rendered camera filename')
        path = output / f'{camera}.mp4'
        temporary = output / f'{camera}.partial.mp4'
        subprocess.run([executable, '-v', 'error', '-nostdin', '-y', '-framerate', str(1/control_dt_s),
            '-start_number', '0', '-i', str(images / f'%06d_{camera}.png'), '-frames:v', str(len(rows)),
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(temporary)], check=True)
        temporary.replace(path)
        videos[camera] = path.name
    result = dict(videos=videos, frames=len(rows), fps=1/control_dt_s, clock='simulation',
        frame_alignment='Video frame i equals trajectory state row i; final frame is terminal state',
        resolution='original camera resolution', codec='H.264 CRF17', interpolated_frames=False,
        source_frames='../frames.jsonl')
    (output / 'videos.json').write_text(json.dumps(result, indent=2)+'\n')
    return result
