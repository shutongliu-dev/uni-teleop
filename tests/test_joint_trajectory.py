import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from uni_teleop.recording.deferred import EpisodeArchives
from uni_teleop.recording.trajectory import export_trajectory, iter_actions


class JointTrajectoryTests(unittest.TestCase):
    def episode(self, output, *, executed=True):
        for name in ('scene.json', 'initial_state.json'):
            (output/name).write_text('{}')
        # State has one passive joint; commands use an intentionally different order.
        spec = dict(joint_names=['finger', 'arm'], arm_joint_names=['arm'], hand_joint_names=['finger'])
        manifest = dict(schema='rigid_visual_replay.v1', cameras={}, joint_names=['arm','passive','finger'],
                        physics_dt_s=.004, control_dt_s=.04, robot_control={'action_spec':spec})
        archive = EpisodeArchives(output, manifest, {})
        for i in range(4):
            arrays = dict(joint_q=np.array([i, 2*i, -i], dtype=float),
                          joint_qd=np.array([25,50,-25.]), root_q=np.array([[0,0,0,0,0,0,1.]]))
            archive.append(arrays, dict(episode=0, host_ns=1_000_000_000+i*50_000_000+(2_000_000_000 if i>1 else 0),
                sim_time_s=4.+i*.04, action=None if i==3 else {
                    'joint_positions_rad':{'arm':i+.2,'finger':-i-.1}, 'duration_s':.04},
                executed=executed, action_completed_host_ns=1_030_000_000+i*50_000_000))
        return output/'episodes/000000'

    def test_named_commands_states_terminal_and_pause_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = self.episode(Path(tmp))
            info = json.loads((episode/'trajectory.json').read_text())
            self.assertEqual((info['states'],info['actions']), (4,3))
            self.assertEqual(info['command_joint_names'], ['finger','arm'])
            with np.load(episode/'trajectory.npz',allow_pickle=False) as data:
                np.testing.assert_allclose(data['time_s'], [0,.04,.08,.12])
                np.testing.assert_array_equal(data['action_state_index'], [0,1,2])
                np.testing.assert_allclose(data['measured_q_rad'][-1], [3,6,-3])
                np.testing.assert_allclose(data['command_q_rad'][0], [-.1,.2])
                self.assertGreater(np.diff(data['host_monotonic_ns'])[1], 2_000_000_000)
            commands=list(iter_actions(episode))
            self.assertEqual(len(commands),3)
            self.assertEqual(commands[0], {'joint_positions_rad':{'finger':-.1,'arm':.2}, 'duration_s':.04})
            self.assertFalse(any('object' in k for c in commands for k in c))

    def test_unexecuted_commands_are_not_exported_as_robot_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'confirmed physics execution'):
                self.episode(Path(tmp), executed=False)

    def test_wrong_action_clock_is_rejected_without_losing_raw_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode=self.episode(Path(tmp))
            p=episode/'replay/frames.jsonl'
            rows=[json.loads(line) for line in p.read_text().splitlines()]
            rows[1]['sim_time_s']+=.01
            p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'duration'):
                export_trajectory(episode)
            self.assertEqual(len(list((episode/'replay').glob('*.npz'))),4)
