from types import SimpleNamespace
import time
import unittest

import numpy as np

from uni_teleop.devices.pico.protocol import Frame
from uni_teleop.mapping.franka.pedal import toggle_clutch
from uni_teleop.mapping.franka.retarget import Retargeter


class ControllerClutchTests(unittest.TestCase):
    def mapper(self, clutch='keyboard'):
        # A one-joint linear kinematic fixture makes target changes observable.
        model=SimpleNamespace(names=['j'],arm=SimpleNamespace(names=['j']),
            measured_reference=lambda q:q,
            public_geometry=lambda q:{'wrist':{'position_m':[q['j'],0,0],'quaternion_wxyz':[1,0,0,0]}},
            solve=lambda q,*,wrist,deadline_ns:({'j':wrist['position_m'][0]},{}))
        m=Retargeter.__new__(Retargeter)
        m.controller_clutch=clutch
        m.models={'right':model};m.bindings={'right':'right'}
        m.mode='controllers';m.scale=1.;m.rotation=np.eye(3)
        m.acknowledged={'j':0.};m.anchors={};m.stream=None
        m.hand_recovery=None;m.tracking_grace_ns=300_000_000
        m.control_point='wrist';m.lock_orientation=False;m.arm_only=True
        m.velocity={'j':100.};m.control_dt=.02
        m.set_active(True)
        return m

    def frame(self, x=0., grip=0.):
        return Frame('source',0,time.monotonic_ns(),'0','pico',
            {'focused':True,'controllers':{'right':{'pose':[x,0,0,0,0,0,1], 'grip':grip,'trigger':0.}}})

    def tick(self, m, f):
        result=m.command(f,m.acknowledged,now_ns=f.host_ns)
        m.acknowledge(result)
        return result

    def test_zero_grip_moves_arm_and_space_resume_reanchors_without_jump(self):
        m=self.mapper()
        self.assertEqual(self.tick(m,self.frame()),{'j':0.})
        self.assertAlmostEqual(self.tick(m,self.frame(.1))['j'],.1)
        f=self.frame(10.)
        self.assertEqual(toggle_clutch(m,f,now_ns=f.host_ns,view_ready=True),'paused')
        self.assertEqual(self.tick(m,f),{'j':.1})
        self.assertEqual(toggle_clutch(m,f,now_ns=f.host_ns,view_ready=True),'resumed_reanchor')
        self.assertEqual(self.tick(m,f),{'j':.1})
        self.assertAlmostEqual(self.tick(m,self.frame(10.05))['j'],.15)

    def test_network_loss_auto_reanchors_but_manual_pause_stays_paused(self):
        m=self.mapper();f=self.frame();self.tick(m,f)
        m.command(None,m.acknowledged,now_ns=f.host_ns+400_000_000)
        self.assertTrue(m.armed)
        self.assertTrue(m.interrupted)
        self.assertEqual(m.anchors,{})
        self.assertIsNone(m.grip_recovery)
        self.assertEqual(self.tick(m,self.frame(2.,grip=0.)),{'j':0.})
        self.assertFalse(m.interrupted)
        self.assertAlmostEqual(self.tick(m,self.frame(2.1))['j'],.1)
        m.set_active(False)
        m.command(None,m.acknowledged,now_ns=time.monotonic_ns()+2_000_000_000)
        self.assertFalse(m.armed)
        self.assertEqual(self.tick(m,self.frame(5.)),{'j':m.acknowledged['j']})
        self.assertFalse(m.armed)
        f=self.frame(5.)
        self.assertEqual(toggle_clutch(m,f,now_ns=f.host_ns,view_ready=True),'resumed_reanchor')
        self.assertAlmostEqual(self.tick(m,f)['j'],.1)

    def test_reconnected_stream_reanchors_and_expired_data_never_moves(self):
        from dataclasses import replace
        m=self.mapper();f=self.frame();self.tick(m,f)
        expired=self.frame(3.)
        self.assertEqual(m.command(expired,m.acknowledged,now_ns=expired.host_ns+200_000_000),{'j':0.})
        self.assertTrue(m.interrupted)
        fresh=replace(self.frame(10.),stream='reconnected-source')
        self.assertEqual(self.tick(m,fresh),{'j':0.})
        self.assertTrue(m.armed)
        self.assertFalse(m.interrupted)
        self.assertAlmostEqual(self.tick(m,replace(self.frame(10.1),stream=fresh.stream))['j'],.1)

    def test_existing_grip_mode_still_waits_for_grip(self):
        m=self.mapper('grip')
        self.assertEqual(self.tick(m,self.frame()),{'j':0.})
        self.assertEqual(self.tick(m,self.frame(.2)),{'j':0.})
        self.assertFalse(m.anchors)
        self.tick(m,self.frame(.2,grip=1.))
        self.assertAlmostEqual(self.tick(m,self.frame(.3,grip=1.))['j'],.1)

    def test_keyboard_wrist_timeout_uses_only_a_verified_short_step(self):
        mapper = self.mapper()
        mapper.velocity['j'] = .25
        self.tick(mapper, self.frame())
        requested = []
        nearby_pose_available = True

        def solve(q, *, wrist, deadline_ns):
            self.assertIsNotNone(deadline_ns)
            position = wrist['position_m'][0]
            requested.append(position)
            if not nearby_pose_available or position > .010001:
                raise TimeoutError('IK time budget exhausted')
            return {'j': position}, {}

        mapper.models['right'].solve = solve
        self.assertEqual(self.tick(mapper, self.frame(.2)), {'j': .005})
        self.assertEqual(len(requested), 2)
        self.assertAlmostEqual(requested[0], .2)
        self.assertAlmostEqual(requested[1], .01)
        self.assertIn('verified short wrist step', mapper.status)

        # If the nearby target also fails, keep the last applied command.
        nearby_pose_available = False
        self.assertEqual(self.tick(mapper, self.frame(.2)), {'j': .005})
        self.assertIn('IK budget exhausted', mapper.status)
        self.assertTrue(mapper.armed)
