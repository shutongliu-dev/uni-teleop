import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from uni_teleop.catalog import load_profile
from uni_teleop.devices.manus.process_source import ManusProcessSource, ManusSourceConfig


class BimanualStreamTests(unittest.TestCase):
    def test_one_reader_demultiplexes_gloves_without_cross_overwrite(self):
        source = ManusProcessSource(ManusSourceConfig(Path('/sdk'), Path('/python'), 7, 'test',
                                                     additional_glove_ids=(8,)))
        def packet(device, seq):
            return {'protocol': 'manus_acquisition_v1', 'device': {'device_id': str(device)},
                    'sequence': seq, 'capture_time_ns': seq}
        rows = [packet(7, 1), packet(8, 2), packet(9, 3), packet(8, 4)]
        source.process = SimpleNamespace(stdout=io.StringIO(''.join(json.dumps(v)+'\n' for v in rows)),
                                         poll=lambda: None)
        source._read()
        self.assertEqual(source.for_glove(7).latest['sequence'], 1)
        self.assertEqual(source.for_glove(8).latest['sequence'], 4)
        self.assertEqual(source.latest['device']['device_id'], '7')
        self.assertEqual(source.received, 3)

    def test_dual_cloth_recipe_keeps_native_physics_and_pause_start(self):
        profile = load_profile('isaac-pico-manus-bimanual')
        cmd = profile['command']
        self.assertIn('--manus-left-glove-id', cmd)
        self.assertIn('--manus-glove-id', cmd)
        for flag in ('--start-active', '--physics-dt', '--deferred-recording', '--no-task-scoring'):
            self.assertNotIn(flag, cmd)
        self.assertNotIn('cpu_rigid_v1', cmd)
        self.assertIn('keyboard', cmd)
