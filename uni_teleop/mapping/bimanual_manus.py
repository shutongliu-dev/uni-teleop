"""Two independently timed MANUS hands, sharing one SDK and a PICO arm mapper."""
from dataclasses import replace
import time

import numpy as np

from uni_teleop.devices.manus.schema import AcquisitionPacket, CaptureConfig
from uni_teleop.devices.manus.sources import host_clock_id
from uni_teleop.devices.pico.protocol import Frame
from uni_teleop.mapping.franka.retarget import Retargeter
from uni_teleop.mapping.manus.bridge import CaptureBridge
from uni_teleop.mapping.manus.sharpa import candidate_targets, kinematic_signature


class BimanualManusReceiver:
    rejected = 0

    def __init__(self, pico, source, gloves, optimizers):
        self.pico, self.source = pico, source
        self.gloves, self.optimizers = gloves, optimizers

    def read(self):
        pico = self.pico.read()
        hands = {side: glove.latest for side, glove in self.gloves.items()}
        if pico is None and not any(hands.values()):
            return None
        base = pico or Frame('pico-missing', 0, 0, '', 'PICO+MANUS',
                             {'head': None, 'hands': {}, 'controllers': {}})
        return replace(base, tracking=base.tracking | {
            'pico_host_ns': base.host_ns, 'pico_present': pico is not None,
            'manus_hands': hands,
            'manus_optimizers': {side: opt.latest for side, opt in self.optimizers.items()}})

    def health(self):
        return {'pico': self.pico.health(), 'manus': self.source.health(),
                'hands': {side: glove.health() for side, glove in self.gloves.items()},
                'optimizers': {side: opt.health() for side, opt in self.optimizers.items()}}

    def close(self):
        for optimizer in self.optimizers.values():
            optimizer.close()
        self.source.close()
        self.pico.close()


class BimanualManusRetargeter(Retargeter):
    input_hint = 'Left/right PICO: arms. Left/right MANUS: fingers. Space: start/pause.'

    def __init__(self, geometry, initial, bindings, *, glove_ids, calibration_id,
                 optimizer_metadata, finger_speed=4., **kwargs):
        super().__init__(geometry, initial, bindings, arm_only=True, **kwargs)
        if set(bindings) != {'left', 'right'} or bindings != {'left': 'left', 'right': 'right'}:
            raise ValueError('Bimanual MANUS requires left=left and right=right robot/controller bindings')
        if set(glove_ids) != {'left', 'right'} or len(set(map(str, glove_ids.values()))) != 2:
            raise ValueError('Select distinct left and right MANUS gloves')
        if not np.isfinite(finger_speed) or finger_speed <= 0:
            raise ValueError('Finger speed must be finite and positive')
        self.glove_ids = {side: str(value) for side, value in glove_ids.items()}
        self.calibration_id, self.finger_speed = calibration_id, finger_speed
        self.bridges = {}
        self.hand_frames = {}
        self.session_active = False
        for side, model in self.models.items():
            meta = optimizer_metadata[side]
            if (meta['side'] != side or set(meta['joint_names']) != set(model.hand.names)
                    or meta['kinematic_signature'] != kinematic_signature(model.hand_path, side)):
                raise ValueError(f'{side} optimizer differs from the simulated hand')
            self.bridges[side] = CaptureBridge(CaptureConfig(calibration_id=calibration_id,
                glove_calibrated=True, target_clock_id=host_clock_id(),
                robot_profile_id='sharpa', retarget_version='sharpa_official_v4'))
        self.input_mapping = {'space': 'bimanual_pico_wrist_manus_fingers',
                              'glove_ids': self.glove_ids, 'optimizer': optimizer_metadata}

    def set_active(self, active):
        self.session_active = bool(active)
        super().set_active(active)

    @staticmethod
    def arm_frame(frame):
        if frame is None or not frame.tracking.get('pico_present'):
            return None
        return replace(frame, host_ns=frame.tracking['pico_host_ns'])

    def hold(self, frame, *, now_ns):
        return super().hold(self.arm_frame(frame), now_ns=now_ns)

    def command(self, frame, measured, *, now_ns):
        targets = super().command(self.arm_frame(frame), measured, now_ns=now_ns)
        arm_status = self.status
        if not self.session_active:
            return targets
        messages = []
        for side, model in self.models.items():
            try:
                raw = frame.tracking['manus_hands'][side] if frame else None
                if raw is None:
                    raise ValueError('no glove data')
                packet = AcquisitionPacket.model_validate(raw)
                if packet.device.device_id != self.glove_ids[side] or packet.device.hand != side:
                    raise ValueError('glove identity/side mismatch')
                accepted = self.bridges[side].accept(packet, now_ns)
                if accepted.status == 'accepted':
                    self.hand_frames[side] = accepted.frame
                elif accepted.status != 'duplicate':
                    raise ValueError(accepted.reason)
                hand = self.hand_frames.get(side)
                if (hand is None or not hand['hand_control_valid'] or
                        not 0 <= now_ns-hand['mapped_capture_time_ns'] <= 150_000_000):
                    raise ValueError('glove data stale/invalid')
                candidate = frame.tracking['manus_optimizers'][side]
                desired = candidate_targets(candidate, raw, model, now_ns=now_ns)
                if desired is None or time.monotonic_ns()-candidate['capture_time_ns'] > 150_000_000:
                    raise ValueError('waiting for fresh optimizer data')
                for joint in model.hand.active:
                    old = self.acknowledged[joint.name]
                    delta = min(joint.velocity, self.finger_speed)*self.control_dt
                    targets[joint.name] = old+float(np.clip(desired[joint.name]-old, -delta, delta))
                messages.append(side+': fingers following')
            except (ValueError, KeyError) as error:
                # Only this hand holds; fresh data resumes without relatching Start.
                targets.update({name: self.acknowledged[name] for name in model.hand.names})
                self.diagnostics[side+'/manus'] = str(error)
                messages.append(side+': '+str(error))
        self.status = 'PICO: '+arm_status+'; '+'; '.join(messages)
        return targets
