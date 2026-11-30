from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from uni_teleop.devices.manus.sdk_process import PacketWriter
from uni_teleop.devices.manus.process_source import ManusProcessSource, ManusSourceConfig


class ManusStreamTests(unittest.TestCase):
    def test_nonfinite_sample_does_not_kill_or_poison_next_valid_sample(self):
        output=io.StringIO();writer=PacketWriter(output)
        good={'capture_time_ns':123,'nodes':[{'position':[1.,2.,3.]}]}
        before=deepcopy(good)
        with redirect_stderr(io.StringIO()):
            for invalid in [float('-inf'),float('inf'),float('nan')]:
                self.assertFalse(writer.write({'nodes':[{'position':[invalid,0.,0.]}]}))
        self.assertEqual(output.getvalue(),'')
        self.assertTrue(writer.write(good))
        packet=json.loads(output.getvalue())
        self.assertEqual(packet['nodes'],good['nodes'])
        self.assertEqual(packet['capture_time_ns'],123)
        self.assertEqual(writer.invalid_frames,3)
        self.assertEqual(set(packet),set(good))  # The acquisition schema forbids extra fields.
        self.assertEqual(good,before)

    def test_health_reports_exit_even_if_stdout_eof_races_process_exit(self):
        source=ManusProcessSource(ManusSourceConfig(Path('/unused'),Path('/unused'),1,'test'))
        source.process=SimpleNamespace(poll=lambda:1)
        state=source.health()
        self.assertFalse(state['running'])
        self.assertEqual(state['exit_code'],1)
        self.assertIn('exited with code 1',state['error'])

    def test_producer_output_passes_the_actual_control_schema(self):
        from uni_teleop.devices.manus.schema import AcquisitionPacket
        packet=dict(stream_id='test',sequence=1,clock_id='test',capture_time_ns=123,
            device=dict(device_id='1',product='test',firmware='test',sdk_version='3.2.0',
                        core_version='3.2.0',hand='right',source_kind='synthetic'),
            calibration_id='test',topology_id='test',frame_id='manus_world',glove_tracking_valid=True,
            nodes=[dict(node_id='0',parent_id=None,semantic='Hand/Invalid',valid=True,
                        pose=dict(position=[0,0,0],quaternion_wxyz=[1,0,0,0]))])
        output=io.StringIO()
        self.assertTrue(PacketWriter(output).write(packet))
        parsed=AcquisitionPacket.model_validate_json(output.getvalue())
        self.assertEqual(parsed.sequence,1)
        self.assertEqual(parsed.device.hand,'right')
