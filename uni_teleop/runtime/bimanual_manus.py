"""Compose two gloves without opening a second MANUS Core/USB owner."""
from functools import partial
import hashlib
import json
import time

from uni_teleop.devices.manus.process_source import ManusProcessSource, ManusSourceConfig
from uni_teleop.mapping.bimanual_manus import BimanualManusReceiver, BimanualManusRetargeter
from uni_teleop.mapping.manus.sharpa import SharpaOptimizerSource


def run_bimanual(args, run, pico):
    source = None
    optimizers = {}
    try:
        if (args.backend != 'isaac' or args.arm_source != 'pico' or args.manus_native_reader
                or not all((args.manus_sdk_python, args.manus_python, args.manus_calibration,
                            args.manus_retarget_root, args.manus_retarget_python, args.output))):
            raise ValueError('Dual MANUS requires Isaac/PICO, the Python SDK, saved calibration and official optimizer')
        ids = {'left': args.manus_left_glove_id, 'right': args.manus_glove_id}
        if None in ids.values() or len(set(ids.values())) != 2:
            raise ValueError('Provide distinct --manus-left-glove-id and --manus-glove-id (right)')
        calibration = args.manus_calibration.read_bytes()
        text = calibration.decode()
        profiles = json.loads(text[text.index('{'):])['gloveProfiles']
        for side, glove_id in ids.items():
            profile = profiles[f'0x{glove_id:08X}']
            if profile['side'] != side or not profile['calibrationProfile']:
                raise ValueError(f'Saved calibration does not match the selected {side} glove')
        calibration_id = 'official/'+hashlib.sha256(calibration).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        source = ManusProcessSource(ManusSourceConfig(args.manus_sdk_python, args.manus_python,
            ids['right'], calibration_id, sdk_version=args.manus_sdk_version,
            stderr_log=args.output.parent/'manus_sdk.log', additional_glove_ids=(ids['left'],)))
        source.start()
        gloves = {side: source.for_glove(value) for side, value in ids.items()}
        for side, glove in gloves.items():
            optimizer = SharpaOptimizerSource(glove, args.manus_retarget_python, args.manus_retarget_root,
                                              args.output.parent/f'sharpa_{side}.log', side=side)
            optimizers[side] = optimizer
            optimizer.start()
        deadline = time.monotonic()+30
        while any(opt.metadata is None for opt in optimizers.values()):
            errors = [opt.error for opt in optimizers.values() if opt.error]
            if errors or time.monotonic() >= deadline:
                raise RuntimeError('; '.join(errors) or 'Dual SHARPA optimizer startup timed out')
            time.sleep(.02)
        receiver = BimanualManusReceiver(pico, source, gloves, optimizers)
        run(args, receiver=receiver, source_kind='pico_manus_hardware',
            mapper_factory=partial(BimanualManusRetargeter, glove_ids=ids,
                calibration_id=calibration_id, finger_speed=args.manus_finger_speed,
                optimizer_metadata={side: opt.metadata for side, opt in optimizers.items()}))
    finally:
        for optimizer in optimizers.values():
            optimizer.close()
        if source:
            source.close()
        pico.close()
