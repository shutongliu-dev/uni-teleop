"""Use actual left/right SHARPA geometry; no SDK or native simulator required."""
import copy
import time
from pathlib import Path

import pytest

from bench.control.factory import public_robot_geometry
from bench.paths import DATA_ROOT
from uni_teleop.devices.pico.protocol import Frame
from uni_teleop.devices.manus.sources import host_clock_id
from uni_teleop.mapping.bimanual_manus import BimanualManusRetargeter
from uni_teleop.mapping.manus.sharpa import SEMANTICS, kinematic_signature


@pytest.fixture
def system():
    geometry = public_robot_geometry({'assets_root': str(Path(DATA_ROOT)/'assets'),
        'base_position_m': [0., 0., .77], 'hand_id': 'dual_fr3_sharpa_w01'})
    initial = dict.fromkeys(geometry.names, 0.)
    for model in geometry.sides.values():
        initial.update(zip(model.arm.names, [0., -.5, 0., -2., 0., 1.6, .7]))
    metadata = {side: {'side': side, 'joint_names': model.hand.names,
        'kinematic_signature': kinematic_signature(model.hand_path, side)}
        for side, model in geometry.sides.items()}
    mapper = BimanualManusRetargeter(geometry, initial, {'left': 'left', 'right': 'right'},
        glove_ids={'left': 8, 'right': 7}, calibration_id='test', optimizer_metadata=metadata,
        mode='controllers', controller_clutch='keyboard')
    mapper.set_active(True)
    return mapper, initial


def frame(mapper, sequence=0):
    now = time.monotonic_ns()
    hands, targets = {}, {}
    for side, model in mapper.models.items():
        p = dict(protocol='manus_acquisition_v1', stream_id='test', sequence=sequence,
            capture_time_ns=now, clock_id=host_clock_id(), calibration_id='test',
            topology_id='test', frame_id='manus_world', position_unit='m', node_space='world',
            axes='right_handed_z_up_x_forward', glove_tracking_valid=True,
            device=dict(device_id=mapper.glove_ids[side], product='synthetic', firmware='none',
                        sdk_version='none', core_version='none', hand=side, source_kind='synthetic'),
            nodes=[dict(node_id=str(i), parent_id='0' if i else None, semantic=s, valid=True,
                pose=dict(position=[i*.003, i*.002, i*.001], quaternion_wxyz=[1.,0.,0.,0.]))
                for i, s in enumerate(SEMANTICS)])
        c = {k:p[k] for k in ('stream_id','sequence','capture_time_ns','clock_id','calibration_id','topology_id')}
        c.update(protocol='sharpa_optimizer_v1', executable=True, device_id=mapper.glove_ids[side],
                 joint_positions_rad=dict.fromkeys(model.hand.names, 0.))
        c['joint_positions_rad'][side+'_thumb_MCP_FE'] = .8 if side == 'left' else .3
        hands[side], targets[side] = p, c
    return Frame('pico', sequence, now, '', 'synthetic', {
        'pico_present':False, 'pico_host_ns':0, 'controllers':{}, 'hands':{}, 'head':None,
        'manus_hands':hands, 'manus_optimizers':targets})


def test_both_hands_follow_separately_and_manual_pause_holds(system):
    mapper, q = system
    f = frame(mapper)
    out = mapper.command(f, q, now_ns=f.host_ns)
    assert out['left_thumb_MCP_FE'] > q['left_thumb_MCP_FE']
    assert out['right_thumb_MCP_FE'] > q['right_thumb_MCP_FE']
    assert all(out[n] == q[n] for model in mapper.models.values() for n in model.arm.names)
    mapper.acknowledge(out); mapper.set_active(False)
    assert mapper.command(frame(mapper, 1), out, now_ns=time.monotonic_ns()) == out


@pytest.mark.parametrize('fault', ['stale', 'wrong_id', 'wrong_side', 'candidate_swap'])
def test_left_fault_does_not_freeze_right_and_fresh_data_recovers(system, fault):
    mapper, q = system
    f = frame(mapper)
    raw = f.tracking['manus_hands']['left']
    if fault == 'stale': raw['capture_time_ns'] -= 200_000_000
    elif fault == 'wrong_id': raw['device']['device_id'] = '7'
    elif fault == 'wrong_side': raw['device']['hand'] = 'right'
    else: f.tracking['manus_optimizers']['left'] = copy.deepcopy(f.tracking['manus_optimizers']['right'])
    out = mapper.command(f, q, now_ns=f.host_ns)
    assert out['left_thumb_MCP_FE'] == q['left_thumb_MCP_FE']
    assert out['right_thumb_MCP_FE'] > q['right_thumb_MCP_FE']
    mapper.acknowledge(out)
    fresh = frame(mapper, 1)
    recovered = mapper.command(fresh, out, now_ns=fresh.host_ns)
    assert recovered['left_thumb_MCP_FE'] > out['left_thumb_MCP_FE']
