import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from uni_teleop.recording.deferred import EpisodeArchives
from uni_teleop.recording.demonstration import DemonstrationCapture
from scripts.teleop.pico_isaac import Controls


class DemonstrationCaptureTests(unittest.TestCase):
    def test_practice_excluded_two_clips_without_reset_and_empty_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            for name in ('scene.json','initial_state.json'):
                (output/name).write_text('{}')
            spec=dict(joint_names=['arm'],arm_joint_names=['arm'],hand_joint_names=[])
            manifest=dict(schema='rigid_visual_replay.v1',cameras={},joint_names=['arm'],
                          physics_dt_s=.004,control_dt_s=.04,robot_control={'action_spec':spec})
            archive=EpisodeArchives(output,manifest,{})
            capture=DemonstrationCapture(archive)
            def state(i):
                return dict(joint_q=np.array([i],dtype=float),joint_qd=np.array([25.]),
                            root_q=np.array([[0,0,0,0,0,0,1.]]))
            def row(i):
                return dict(episode=0,host_ns=1_000_000_000+i*50_000_000,sim_time_s=i*.04,
                            action={'joint_positions_rad':{'arm':float(i)},'duration_s':.04},
                            executed=True,action_completed_host_ns=1_040_000_000+i*50_000_000)
            for i in range(3):capture.append(state(i),row(i))
            self.assertFalse((output/'episodes').exists())
            for first,stop in [(3,5),(7,9)]:
                capture.start();capture.start()  # repeated start does not split the clip
                for i in range(first,stop):capture.append(state(i),row(i))
                capture.stop(state(stop),dict(row(stop),event='terminal_capture_stop'))
                capture.stop(state(stop),row(stop))  # repeated stop is a no-op
                capture.append(state(stop+1),row(stop+1))  # further teleop remains practice
            self.assertEqual(len(archive.episodes),2)
            for recording_id,first in enumerate([3,7]):
                root=output/'episodes'/f'{recording_id:06d}'
                with np.load(root/'trajectory.npz',allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['measured_q_rad'][:,0],[first,first+1,first+2])
                    np.testing.assert_allclose(data['time_s'],[0,.04,.08])
                rows=[json.loads(line) for line in (root/'replay/frames.jsonl').read_text().splitlines()]
                self.assertEqual({r['episode'] for r in rows},{0})
                self.assertIsNone(rows[-1]['action'])
            capture.start();capture.stop(state(10),row(10))
            self.assertEqual(len(archive.episodes),2)
            self.assertEqual(capture.recording_id,2)
            self.assertFalse(capture.recording)

    def test_f6_f7_only_control_collection_and_ignore_key_repeat(self):
        controls=Controls.__new__(Controls)
        controls.deferred_recording=True
        controls.joint_control=False
        controls.capture_requests=[]
        controls.mapper=SimpleNamespace(armed=True)
        event_type=SimpleNamespace(KEY_PRESS='press')
        carb_input=SimpleNamespace(KeyboardEventType=event_type)
        with patch.dict('sys.modules',{'carb':SimpleNamespace(input=carb_input),'carb.input':carb_input}):
            for key,kind in [('F6','press'),('F6','repeat'),('F7','press')]:
                controls.key(SimpleNamespace(type=kind,input=SimpleNamespace(name=key)))
        self.assertEqual(controls.capture_requests,['start','stop'])
        self.assertTrue(controls.mapper.armed)

    def test_discard_removes_active_episode_without_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            for name in ('scene.json','initial_state.json'):
                (output/name).write_text('{}')
            archive=EpisodeArchives(output, {'schema':'test','cameras':[]}, {})
            capture=DemonstrationCapture(archive)
            state={'joint_q': np.zeros(1)}
            capture.start()
            capture.append(state, {'episode': 0, 'action': {'target': 1}})
            self.assertTrue((output/'episodes'/'000000').exists())
            self.assertTrue(capture.discard())
            self.assertFalse((output/'episodes'/'000000').exists())
            self.assertFalse((output/'episodes.json').exists())
            self.assertEqual(archive.episodes, [])
            self.assertFalse(capture.recording)

    def test_f9_requests_discard_reset(self):
        controls=Controls.__new__(Controls)
        controls.deferred_recording=True
        controls.capture_requests=[]
        controls.discard_reset_requested=False
        controls.reset_requested=False
        controls.feedback=None
        controls.reference_request=None
        controls.joint_control=False
        controls.mapper=SimpleNamespace(armed=True)
        event_type=SimpleNamespace(KEY_PRESS='press')
        carb_input=SimpleNamespace(KeyboardEventType=event_type)
        with patch.dict('sys.modules',{'carb':SimpleNamespace(input=carb_input),'carb.input':carb_input}):
            controls.key(SimpleNamespace(type='press', input=SimpleNamespace(name='F9')))
        self.assertTrue(controls.discard_reset_requested)
        self.assertFalse(controls.reset_requested)
