"""Portable joint trajectories, separate from scene-state visual playback."""
import json
from pathlib import Path

import numpy as np


def export_trajectory(episode):
    episode = Path(episode)
    root = episode / 'replay'
    manifest = json.loads((root / 'manifest.json').read_text())
    control = manifest['robot_control']
    names = manifest['joint_names']
    command_names = control['action_spec']['joint_names']
    rows = [json.loads(line) for line in (root / 'frames.jsonl').read_text().splitlines()]
    if not rows or rows[-1]['action'] is not None:
        raise ValueError('Seal the episode before exporting its trajectory')
    q, qd, roots = [], [], []
    action_indices, commands, durations = [], [], []
    for index, row in enumerate(rows):
        with np.load(root / row['file'], allow_pickle=False) as state:
            q.append(state['joint_q'])
            qd.append(state['joint_qd'])
            roots.append(state['root_q'])
        action = row['action']
        if action is not None:
            if not row.get('executed', False):
                raise ValueError('Archive action has no confirmed physics execution')
            if set(action['joint_positions_rad']) != set(command_names):
                raise ValueError('Recorded command joint inventory differs from action_spec')
            action_indices.append(index)
            commands.append([action['joint_positions_rad'][name] for name in command_names])
            durations.append(action['duration_s'])
    sim_time = np.asarray([row['sim_time_s'] for row in rows], dtype=np.float64)
    host_ns = np.asarray([row['host_ns'] for row in rows], dtype=np.int64)
    if (np.diff(sim_time) <= 0).any() or (np.diff(host_ns) <= 0).any():
        raise ValueError('Trajectory clocks must increase strictly')
    indices = np.asarray(action_indices, dtype=np.int64)
    duration = np.asarray(durations, dtype=np.float64)
    if not np.allclose(sim_time[indices+1]-sim_time[indices], duration, atol=1e-8, rtol=0):
        raise ValueError('Action duration does not match the measured next-state timestamp')
    arrays = dict(
        joint_names=np.asarray(names), command_joint_names=np.asarray(command_names),
        sim_time_s=sim_time, time_s=sim_time-sim_time[0], host_monotonic_ns=host_ns,
        measured_q_rad=np.asarray(q), measured_qd_rad_s=np.asarray(qd),
        robot_root_pose_xyzw=np.asarray(roots),
        action_state_index=indices, command_q_rad=np.asarray(commands), action_duration_s=duration,
        action_completed_host_ns=np.asarray([rows[i]['action_completed_host_ns'] for i in indices], dtype=np.int64),
        source_sequence=np.asarray([row.get('input_sequence', -1) if row.get('input_sequence') is not None else -1
                                    for row in rows], dtype=np.int64))
    if arrays['measured_q_rad'].shape != (len(rows), len(names)):
        raise ValueError('Measured state joint inventory differs from manifest')
    if any(not np.isfinite(value).all() for value in arrays.values() if value.dtype.kind in 'fiu'):
        raise ValueError('Nonfinite trajectory data')
    with (episode / 'trajectory.npz.partial').open('wb') as output:
        np.savez(output, **arrays)
    (episode / 'trajectory.npz.partial').replace(episode / 'trajectory.npz')
    info = dict(schema='uni_teleop.joint_trajectory.v1', source='Isaac Sim measured joints',
        control_mode='joint_position_targets', robot_control=control,
        states=len(rows), actions=len(commands), joint_names=names, command_joint_names=command_names,
        arm_joint_names=control['action_spec']['arm_joint_names'],
        hand_joint_names=control['action_spec']['hand_joint_names'],
        physics_dt_s=manifest['physics_dt_s'], control_dt_s=manifest['control_dt_s'],
        action_alignment='state_before_action; action_state_index maps actions to state rows',
        terminal_state='last state has no action',
        playback_clock='time_s is simulation/robot execution time; host_monotonic_ns includes operator pauses',
        units={'joint_position':'rad', 'joint_velocity':'rad/s', 'position':'m', 'time':'s'},
        quaternion_order='xyzw', video_frame_alignment='replay_images/frames.jsonl frame equals state row index',
        real_robot_playback='Use command_joint_names to map named position commands to the matching robot driver; '
            'approach measured_q_rad[0] first and retime to the driver servo rate. Simulation gains are metadata, '
            'not hardware gains. No physical robot execution is claimed.',
        files={'arrays':'trajectory.npz', 'commands':'actions.jsonl'},
        session_files_sha256=manifest.get('session_files_sha256', {}))
    (episode / 'trajectory.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    with (episode / 'actions.jsonl').open('w') as output:
        for i in indices:
            output.write(json.dumps(dict(state_index=int(i), time_s=float(sim_time[i]-sim_time[0]),
                **rows[i]['action']), allow_nan=False)+'\n')
    return {'schema':info['schema'], 'states':len(rows), 'actions':len(commands),
            'path':'trajectory.npz', 'metadata':'trajectory.json'}


def iter_actions(episode):
    """Yield simulator/driver-neutral named commands; never set object states."""
    episode = Path(episode)
    info = json.loads((episode / 'trajectory.json').read_text())
    if info['schema'] != 'uni_teleop.joint_trajectory.v1':
        raise ValueError('Unsupported trajectory schema')
    with np.load(episode / 'trajectory.npz', allow_pickle=False) as data:
        names = data['command_joint_names'].tolist()
        for values, duration in zip(data['command_q_rad'], data['action_duration_s']):
            yield {'joint_positions_rad':dict(zip(names, values.tolist())), 'duration_s':float(duration)}
