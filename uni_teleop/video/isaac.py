"""Robot-mounted or optional head-tracked stereo cameras and XRoboToolkit frame transport."""
from __future__ import annotations

import mmap
import os
from pathlib import Path
from importlib.resources import files
import struct
import subprocess
import tempfile

import numpy as np

from uni_teleop.mapping.franka.retarget import pose_matrix, wrist_matrix

HEADER = struct.Struct('<4sIIII')


class FrameWriter:
    def __init__(self, width, height, *, listen='0.0.0.0:13579', python='/usr/bin/python3'):
        self.width, self.height = width*2, height
        self.file = tempfile.NamedTemporaryFile(prefix='dexbench-pico-', dir='/dev/shm')
        self.file.truncate(HEADER.size + self.width*height*3)
        self.memory = mmap.mmap(self.file.fileno(), 0)
        self.sequence = 0
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        self.publish(blank, blank)
        bridge = Path(str(files("scripts.teleop"))) / "pico_video.py"
        environment = os.environ.copy()
        for name in ('LD_LIBRARY_PATH', 'LD_PRELOAD', 'PYTHONHOME', 'PYTHONPATH'):
            environment.pop(name, None)
        self.process = subprocess.Popen([python, '-B', str(bridge), '--frames', self.file.name, '--listen', listen], env=environment)

    def publish(self, left, right):
        frame = np.concatenate((left, right), axis=1)
        if frame.dtype != np.uint8 or frame.shape != (self.height, self.width, 3):
            raise ValueError('Stereo frame dimensions or dtype changed')
        self.sequence += 1
        self.memory[:HEADER.size] = HEADER.pack(b'SMVF', self.sequence, self.width, self.height, frame.nbytes)
        self.memory[HEADER.size:] = frame.tobytes()
        self.sequence += 1
        self.memory[:HEADER.size] = HEADER.pack(b'SMVF', self.sequence, self.width, self.height, frame.nbytes)

    def check(self):
        if self.process.poll() is not None:
            raise RuntimeError('PICO video bridge exited; inspect its terminal output')

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.memory.close()
        self.file.close()


class _CameraMount:
    def __init__(self, env, camera, robot_poses=None):
        from pxr import Gf, UsdGeom
        spec = env.cameras[camera]
        self.source = env.stage.GetPrimAtPath(env.prepare_cameras()[camera])
        self.XformCache = UsdGeom.XformCache
        self.mount_link = spec.get('mount_link')
        self.local = np.array(UsdGeom.Xformable(self.source).GetLocalTransformation()).T
        if self.mount_link and spec.get('aim_target_m') is not None:
            from bench.simulation.isaacsim_backend.cameras import aimed_link_matrix
            poses = robot_poses if robot_poses is not None else env.observation()['robot']
            mount = wrist_matrix({'wrist': poses[self.mount_link]})
            self.local = np.array(aimed_link_matrix(Gf.Matrix4d(mount.T.tolist()),
                spec['offset_xyz_m'], spec['aim_target_m'], spec['standoff_m'])).T
        self.env, self.Gf = env, Gf

    def camera(self, name, width, height):
        from pxr import UsdGeom
        source = UsdGeom.Camera(self.source)
        path = '/World/Cameras/'+name
        self.env.cameras[name] = {'kind': 'world', 'id': name, 'resolution': [width, height]}
        self.env.camera_paths[name] = path
        camera = UsdGeom.Camera.Define(self.env.stage, path)
        aperture = source.GetHorizontalApertureAttr().Get()
        self.focal_ratio = source.GetFocalLengthAttr().Get() / aperture
        camera.CreateFocalLengthAttr(source.GetFocalLengthAttr().Get())
        camera.CreateHorizontalApertureAttr(aperture)
        camera.CreateVerticalApertureAttr(aperture*height/width)
        camera.CreateClippingRangeAttr(source.GetClippingRangeAttr().Get())
        return UsdGeom.Xformable(camera).AddTransformOp()

    def matrix(self, robot_poses):
        # Fabric renders live robot poses without writing them back into USD.
        # Use the same measured physics state as control, never stale USD xforms.
        if self.mount_link:
            poses = robot_poses if robot_poses is not None else self.env.observation()['robot']
            return wrist_matrix({'wrist': poses[self.mount_link]}) @ self.local
        return np.array(self.XformCache().GetLocalToWorldTransform(self.source)).T


class StereoView:
    def __init__(self, env, camera='wrist', *, width=640, height=480, ipd=.064,
                 head_tracked=False, robot_poses=None, inset_camera=None, rear_camera=False,
                 operator_view='scene', operator_inset='none', preview_scale=1., operator_hide_arm=False,
                 dual_wrist_cameras=False):
        from pxr import Gf
        spec = env.cameras[camera]
        if head_tracked and spec['kind'] != 'world':
            raise ValueError('Head tracking requires a world camera; a wrist camera follows its mount')
        self.mount = _CameraMount(env, camera, robot_poses)
        self.head_tracked = head_tracked
        self.env, self.Gf = env, Gf
        self.width, self.height, self.ipd = width, height, ipd
        self.dual_wrist_cameras = bool(dual_wrist_cameras)
        self.base = self.mount.matrix(robot_poses)
        self.reference = None
        self.relative = np.eye(4)
        # Operator-only cameras preserve the source optics and leave scene cameras intact.
        self.ops = {side: self.mount.camera('pico_'+side, width, height) for side in ('left', 'right')}
        self.operator_ops = {}
        self.operator_base = None
        self.operator_inset_op = None
        self.operator_wrist = operator_inset in ('wrist', 'table-wrist')
        from uni_teleop.video.wrist_orientation import WristDisplayRotation
        self.wrist_display_rotation = WristDisplayRotation()
        if operator_inset not in ('none', 'table', 'table-wrist', 'wrist') or (operator_inset != 'none' and operator_view != 'rear'):
            raise ValueError('Operator insets require the rear operator view')
        if operator_view not in ('scene', 'rear'):
            raise ValueError('Unknown operator view')
        preview_width, preview_height = int(width*preview_scale), int(height*preview_scale)
        if operator_view == 'rear':
            from uni_teleop.video.isaac_camera import operator_rear_pose
            eye, target = operator_rear_pose(env.scene_spec)
            world = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
            self.operator_base = np.array(world).T
            self.operator_ops = {side: self.mount.camera('pico_operator_'+side, preview_width, preview_height)
                                 for side in ('left', 'right')}
            from uni_teleop.video.isaac_camera import operator_workspace_pose
            if operator_workspace_pose(env.scene_spec) is not None:
                from pxr import UsdGeom
                # Uniform preview optics; recording cameras retain their optics.
                for side in ('left', 'right'):
                    camera = UsdGeom.Camera(env.stage.GetPrimAtPath(env.camera_paths['pico_operator_'+side]))
                    camera.GetFocalLengthAttr().Set(24.)
                    camera.GetHorizontalApertureAttr().Set(36.)
                    camera.GetVerticalApertureAttr().Set(36.*preview_height/preview_width)

        if operator_inset in ('table', 'table-wrist'):
            from uni_teleop.video.isaac_camera import table_closeup_pose
            self.operator_inset_op = self.mount.camera('pico_operator_table', preview_width//2, preview_height//2)
            eye, target = table_closeup_pose(env.scene_spec)
            world = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
            self.operator_inset_op.Set(world)
        self.arm_visibility = None
        if operator_hide_arm:
            if operator_view != 'rear':
                raise ValueError('Arm hiding requires a separate rear operator view')
            from uni_teleop.backends.isaac.visibility import ArmVisibility
            self.arm_visibility = ArmVisibility(env)
        self.inset = None
        self.insets = {}
        self.rear_op = None
        if self.dual_wrist_cameras:
            if inset_camera in (None, 'none'):
                raise ValueError('Dual wrist cameras require a main camera and --inset-camera is not none')
            missing = [name for name in ('left_wrist', 'right_wrist') if name not in env.cameras]
            if missing:
                raise ValueError(f'Dual wrist cameras require scene cameras: {", ".join(missing)}')
            inset_width, inset_height = width*2//5, height*2//5
            for side in ('left', 'right'):
                name = f'{side}_wrist'
                mount = _CameraMount(env, name, robot_poses)
                op = mount.camera(f'pico_inset_{side}', inset_width, inset_height)
                self.insets[side] = (mount, op, name.upper())
            self.inset = self.insets['left'][0]
            self.inset_op = self.insets['left'][1]
            self.inset_label = 'LEFT WRIST'
        elif inset_camera and inset_camera != camera:
            self.inset = _CameraMount(env, inset_camera, robot_poses)
            inset_width, inset_height = width*2//5, height*2//5
            self.inset_op = self.inset.camera('pico_inset', inset_width, inset_height)
            self.inset_label = inset_camera.upper()
        if self.operator_wrist and (inset_camera != 'wrist' or self.inset is None):
            raise ValueError('Wrist operator inset requires --inset-camera wrist and a separate main camera')
        if rear_camera:
            from pxr import UsdGeom
            from uni_teleop.video.isaac_camera import rear_camera_pose
            self.rear_op = self.mount.camera('pico_rear', width*3//4, height*3//4)
            rear = UsdGeom.Camera(env.stage.GetPrimAtPath(env.camera_paths['pico_rear']))
            rear.GetHorizontalApertureAttr().Set(36.)
            rear.GetVerticalApertureAttr().Set(36.*height/width)
            rear.GetFocalLengthAttr().Set(22.)
            rear.GetClippingRangeAttr().Set(Gf.Vec2f(.02, 20.))
            eye, target = rear_camera_pose(env.scene_spec)
            world = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
            self.rear_op.Set(world)
        self.update(None, robot_poses)

    def recenter(self):
        self.reference = None
        self.relative = np.eye(4)

    @property
    def control_base(self):
        return self.base if self.operator_base is None else self.operator_base

    def update(self, head, robot_poses=None):
        self.base = self.mount.matrix(robot_poses)
        if head is not None:
            current = pose_matrix(head)
            if self.reference is None:
                self.reference = current
            if self.head_tracked:
                self.relative = np.linalg.inv(self.reference) @ current
        for side, sign in (('left', -1), ('right', 1)):
            eye = np.eye(4)
            eye[0, 3] = sign*self.ipd/2
            world = self.base @ self.relative @ eye
            self.ops[side].Set(self.Gf.Matrix4d(world.T.tolist()))
            if self.operator_ops:
                world = self.operator_base @ self.relative @ eye
                self.operator_ops[side].Set(self.Gf.Matrix4d(world.T.tolist()))

        if self.dual_wrist_cameras:
            for mount, op, _ in self.insets.values():
                world = mount.matrix(robot_poses)
                op.Set(self.Gf.Matrix4d(world.T.tolist()))
        elif self.inset:
            world = self.inset.matrix(robot_poses)
            self.inset_op.Set(self.Gf.Matrix4d(world.T.tolist()))

    def render(self, markers=(), *, include_recording=True):
        dual = getattr(self, 'dual_wrist_cameras', False)
        original = include_recording or not self.operator_ops
        cameras = ('pico_left', 'pico_right')
        if original:
            if dual:
                cameras += ('pico_inset_left', 'pico_inset_right')
            elif self.inset:
                cameras += ('pico_inset',)
        else:
            cameras = ()
        if self.rear_op is not None:
            cameras += ('pico_rear',)
        if self.operator_ops:
            cameras += ('pico_operator_left', 'pico_operator_right')
        if self.operator_inset_op is not None:
            cameras += ('pico_operator_table',)
        if self.operator_wrist and 'pico_inset' not in cameras:
            cameras += ('pico_inset',)
        visibility = self.arm_visibility
        wrist_preview = None
        if visibility is None:
            frames = self.env.render_many(cameras)
        else:
            headset = tuple(name for name in cameras if name.startswith('pico_operator_'))
            if self.operator_wrist:
                headset += ('pico_inset',)
            if dual:
                headset += ('pico_inset_left', 'pico_inset_right')
            visible = tuple(name for name in cameras if name not in headset or
                            (name == 'pico_inset' and original))
            frames = self.env.render_many(visible) if visible else {}
            # Preserve full-robot recording pixels when reusing the wrist product.
            if 'pico_inset' in frames:
                frames['pico_inset'] = frames['pico_inset'].copy()
            with visibility.hidden():
                preview = self.env.render_many(headset)
            wrist_preview = preview.get('pico_inset')
            frames.update({name: pixels for name, pixels in preview.items()
                           if name != 'pico_inset' or not original})
        if self.operator_wrist and wrist_preview is None:
            wrist_preview = frames['pico_inset']
        if markers:
            for side, op in self.ops.items():
                name = 'pico_'+side
                if name in frames:
                    frames[name] = control_point_overlay(frames[name], markers, np.array(op.Get()).T, self.mount.focal_ratio)
            for side, op in self.operator_ops.items():
                name = 'pico_operator_'+side
                if name in frames:
                    frames[name] = control_point_overlay(frames[name], markers, np.array(op.Get()).T, self.mount.focal_ratio)
            if self.inset and original and 'pico_inset' in frames:
                frames['pico_inset'] = control_point_overlay(frames['pico_inset'], markers,
                    np.array(self.inset_op.Get()).T, self.inset.focal_ratio)
        self.frames = frames
        eyes = (frames['pico_left'], frames['pico_right']) if original else (None, None)
        operator_eyes = ((frames['pico_operator_left'], frames['pico_operator_right'])
                         if self.operator_ops else eyes)
        if dual:
            if original and all(name in frames for name in
                                ('pico_inset_left', 'pico_inset_right')):
                eyes = (dual_hand_composite(frames['pico_left'], frames['pico_inset_left'],
                                            frames['pico_right'], frames['pico_inset_right']),) * 2
            if self.operator_ops and all(name in frames for name in
                                         ('pico_inset_left', 'pico_inset_right')):
                operator_eyes = (dual_hand_composite(frames['pico_operator_left'], frames['pico_inset_left'],
                                                     frames['pico_operator_right'], frames['pico_inset_right']),) * 2
            else:
                operator_eyes = eyes
        elif self.inset and original:
            eyes = tuple(picture_in_picture(eye, frames['pico_inset'], self.inset_label) for eye in eyes)
            if not self.operator_ops:
                operator_eyes = eyes
        self.operator_eyes = operator_eyes
        if self.operator_wrist:
            wrist_preview = self.wrist_display_rotation.render(
                wrist_preview, np.array(self.inset_op.Get()).T, self.control_base)
        if self.operator_inset_op is not None:
            panels = {'second': wrist_preview} if self.operator_wrist else {}
            self.operator_eyes = tuple(operator_panels(eye, frames['pico_operator_table'], 'TABLE DETAIL', **panels)
                                       for eye in operator_eyes)
        elif self.operator_wrist:
            self.operator_eyes = tuple(operator_panels(eye, wrist_preview, 'WRIST')
                                       for eye in operator_eyes)
        # Dual-arm views are already composed as a single four-panel frame above.
        return eyes


def operator_panels(main, detail, label, *, second=None):
    """Fit the full stereo image above one or two mono panels; no overlay."""
    from PIL import Image, ImageDraw, ImageOps
    height, width = main.shape[:2]
    canvas = Image.new('RGB', (width, height), (18, 22, 26))
    main_height = height * 2 // 3
    full = ImageOps.contain(Image.fromarray(main), (width, main_height), Image.Resampling.LANCZOS)
    canvas.paste(full, ((width-full.width)//2, 0))
    y = main_height + 20
    panels = [(detail, label)] if second is None else [(detail, label), (second, 'WRIST')]
    cell_width = width // len(panels)
    for index, (pixels, title) in enumerate(panels):
        closeup = ImageOps.contain(Image.fromarray(pixels), (cell_width-8, max(1, height-y-4)), Image.Resampling.LANCZOS)
        x = index*cell_width + (cell_width-closeup.width)//2
        ImageDraw.Draw(canvas).text((x, main_height+4), title, fill=(230, 235, 240))
        canvas.paste(closeup, (x, y))
    return np.asarray(canvas).copy()


def operator_panels_multi(main, panels):
    """Fit a main stereo view above multiple labeled mono detail panels."""
    from PIL import Image, ImageDraw, ImageOps
    height, width = main.shape[:2]
    canvas = Image.new('RGB', (width, height), (18, 22, 26))
    main_height = height * 2 // 3
    full = ImageOps.contain(Image.fromarray(main), (width, main_height), Image.Resampling.LANCZOS)
    canvas.paste(full, ((width-full.width)//2, 0))
    y = main_height + 20
    cell_width = width // len(panels)
    draw = ImageDraw.Draw(canvas)
    for index, (pixels, title) in enumerate(panels):
        closeup = ImageOps.contain(Image.fromarray(pixels), (cell_width-8, max(1, height-y-4)), Image.Resampling.LANCZOS)
        x = index*cell_width + (cell_width-closeup.width)//2
        draw.text((x, main_height+4), title, fill=(230, 235, 240))
        canvas.paste(closeup, (x, y))
    return np.asarray(canvas).copy()


def picture_in_picture(main, inset, label):
    """A screen-fixed mono inset shared by both eyes; preserve the main stereo pair."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(main)
    width, height = inset.shape[1], inset.shape[0]
    x, y = main.shape[1]-width-8, 24
    draw = ImageDraw.Draw(image)
    draw.rectangle((x-2, y-18, x+width+1, y+height+1), fill=(25, 30, 35))
    draw.text((x+4, y-15), label, fill=(255, 255, 255))
    image.paste(Image.fromarray(inset), (x, y))
    return np.asarray(image).copy()


def picture_in_picture_multi(main, panels):
    """Overlay multiple mono detail feeds in a shared screen-fixed layout."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(main)
    width, height = image.size
    margin, gap = 8, 6
    cell_width = (width - 2*margin - gap) // len(panels)
    cell_height = max(1, int(cell_width * panels[0][0].shape[0] / panels[0][0].shape[1]))
    y = margin + 18
    draw = ImageDraw.Draw(image)
    for index, (pixels, label) in enumerate(panels):
        x = margin + index*(cell_width+gap)
        draw.rectangle((x-2, y-18, x+cell_width+1, y+cell_height+1), fill=(25, 30, 35))
        draw.text((x+4, y-15), label, fill=(255, 255, 255))
        image.paste(Image.fromarray(pixels).resize((cell_width, cell_height)), (x, y))
    return np.asarray(image).copy()


def dual_hand_composite(left_main, left_wrist, right_main, right_wrist):
    """Compose the four dual-arm operator views into one headset frame.

    The headset receives the same merged frame in both eye channels: left main,
    left wrist, right main and right wrist. This keeps the hand/view pairing
    explicit instead of treating the stereo eye channels as robot sides.
    """
    from PIL import Image, ImageDraw, ImageOps
    panels = ((left_main, 'LEFT MAIN'), (left_wrist, 'LEFT WRIST'),
              (right_main, 'RIGHT MAIN'), (right_wrist, 'RIGHT WRIST'))
    height, width = left_main.shape[:2]
    canvas = Image.new('RGB', (width, height), (18, 22, 26))
    draw = ImageDraw.Draw(canvas)
    cell_w, cell_h = width // 2, height // 2
    for index, (pixels, label) in enumerate(panels):
        row, col = divmod(index, 2)
        x, y = col * cell_w, row * cell_h
        draw.text((x + 6, y + 4), label, fill=(255, 255, 255))
        image = ImageOps.contain(Image.fromarray(pixels), (cell_w - 8, cell_h - 24), Image.Resampling.LANCZOS)
        canvas.paste(image, (x + (cell_w-image.width)//2, y + 22))
    return np.asarray(canvas).copy()


def control_point_overlay(frame, points, camera_world, focal_ratio):
    """Project measured control references; crosshairs are not contact indicators."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    height, width = frame.shape[:2]
    focal = width*focal_ratio
    for point in points:
        local = (np.asarray(point)-camera_world[:3, 3]) @ camera_world[:3, :3]
        if local[2] >= -.001:
            continue
        x, y = width/2 + focal*local[0]/-local[2], height/2 - focal*local[1]/-local[2]
        if not (0 <= x < width and 0 <= y < height):
            continue
        for color, stroke in (((15, 25, 30), 4), ((255, 220, 60), 2)):
            draw.line((x-7, y, x+7, y), fill=color, width=stroke)
            draw.line((x, y-7, x, y+7), fill=color, width=stroke)
    return np.asarray(image).copy()
