import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from uni_teleop.recording.video_export import encode_videos


@unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg required for real MP4 encoding check')
class VideoExportTests(unittest.TestCase):
    def test_each_video_frame_maps_to_one_robot_state_without_blending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for i in range(4):
                name=f'{i:06d}_wrist.png'
                Image.fromarray(np.full((64,64,3),i*60,dtype=np.uint8)).save(root/name)
                rows.append(dict(frame=i,sim_time_s=i*.04,images={'wrist':name}))
            (root/'frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            result=encode_videos(root,control_dt_s=.04)
            self.assertEqual(result['fps'],25)
            self.assertFalse(result['interpolated_frames'])
            raw=subprocess.run([shutil.which('ffmpeg'),'-v','error','-i',str(root/'videos/wrist.mp4'),
                '-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
            decoded=np.frombuffer(raw,dtype=np.uint8).reshape(-1,64,64,3)
            self.assertEqual(len(decoded),4)
            np.testing.assert_allclose(decoded.mean(axis=(1,2,3)),[0,60,120,180],atol=3)
