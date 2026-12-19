"""Checks of the buck and tanks table shield (FirstOrderDevice) and their SysML models."""
import ctypes as C
from fractions import Fraction as Q
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from clarity.prepared_devices import DeviceModel
from clarity.prepared_devices.shield import GuardedDevice
from clarity.taylor_lookup.adapters import FirstOrderDevice


class PreparedControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shields = {name:FirstOrderDevice(name) for name in ("buck","tanks")}

    def test_reported_step_is_the_sysml_step_and_refusal_keeps_state(self):
        # The shield reports the SysML plant's hold (DeviceModel.step) for the admitted action.
        rng=random.Random(711)
        for name,s in self.shields.items():
            accepted=0
            for _ in range(400):
                x=(rng.uniform(.9,1.5),rng.uniform(5.6,6.4)) if name=="buck" else (rng.uniform(2,23),rng.uniform(2,23))
                d=s.decide(x,rng.uniform(-2,14),integrate=True)
                if not d.accepted: continue
                accepted+=1
                self.assertTrue(s.model.safe(d.next_state))
                self.assertEqual(tuple(d.next_state),tuple(s.model.step(x,d.action)))
            self.assertGreater(accepted,150)
            env=GuardedDevice(s);before=env.state
            _,_,done,info=env.step(float("nan"))
            self.assertTrue(done);self.assertTrue(info["refused"]);self.assertEqual(before,env.state)

    def test_bad_inputs_deadlines_and_epochs_refuse(self):
        for s in self.shields.values():
            x=s.model.initial
            for v in (math.nan,math.inf,-math.inf):
                self.assertFalse(s.decide(x,v).accepted)
                self.assertFalse(s.decide((v,x[1]),0).accepted)
            for box in ((0,0,0),(1,0,0,1),(0,math.inf,0,1)):
                self.assertFalse(s.decide(x,0,state_box=box).accepted)
            self.assertEqual(s.decide(x,0,deadline_ns=time.monotonic_ns()-1).reason,"deadline")
            self.assertEqual(s.decide(x,0,epoch=2,expected_epoch=1).reason,"stale_epoch")
            with patch("clarity.prepared_devices.shield.time.monotonic_ns",side_effect=[0,100]):
                self.assertEqual(s.decide(x,0,integrate=True,deadline_ns=50).reason,"deadline")
            self.assertFalse(s.decide(x,0,state_box=(100,101,100,101)).accepted)
        self.assertFalse(self.shields["buck"].decide((3,0),0).accepted)
        self.assertFalse(self.shields["buck"].decide((-2,0),0).accepted)
        self.assertFalse(self.shields["tanks"].decide((0,0),0).accepted)

    def test_artifact_and_model_integrity(self):
        # A changed SysML source no longer matches the table's recorded source.
        for name,s in self.shields.items():
            with tempfile.TemporaryDirectory() as tmp:
                source=Path(tmp)/"model.sysml"
                source.write_text(s.model.path.read_text()+"\n// source changed\n")
                with self.assertRaises(ValueError):FirstOrderDevice(name,model_path=source)

    def test_table_domain_and_sysml_starts(self):
        # The buck table covers -0.6..2.99 A x 5.4..6.6 V and refuses outside it.
        b=self.shields["buck"]
        self.assertFalse(b.decide((0,0),0,integrate=True).accepted)
        d=b.decide((1.2,6),.5,integrate=True)
        self.assertEqual(d.action,.5)
        self.assertEqual(tuple(d.next_state),tuple(b.model.step((1.2,6.),.5)))
        for s in self.shields.values():
            d=s.decide(s.model.initial,s.model.reference_control(s.model.initial),integrate=True)
            self.assertTrue(d.accepted)
        # Every corner of every SysML start group is admitted.
        for group in b.model.start_groups:
            for x in ((group[0][i],group[1][j]) for i in (0,1) for j in (0,1)):
                self.assertTrue(b.decide(x,b.model.reference_control(x)).accepted, x)


if __name__=="__main__":unittest.main(verbosity=2)
