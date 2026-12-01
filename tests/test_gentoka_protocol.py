import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import os
import re
import subprocess
import sys

import numpy as np

from training.gentoka_metrics import NativeScores,risk_scores
from training.gentoka_native import Signal,binned_context,channel_indices,role_window
from training.gentoka_prepare import decode_runs
from training.gentoka_protocol import GAS,extensions,soft_ttd
from training.gentoka_windows import Windows


class GenTokaProtocolTests(unittest.TestCase):
    @unittest.skipUnless(os.name=="nt","The local receiver uses a Windows file lock.")
    def test_backup_resumes_and_verifies_metrics_before_checkpoint(self):
        from tools.backup_gentoka_results import sync
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"source";dest=root/"dest"
            job=source/"formal/1-1-M3-S-scratch";job.mkdir(parents=True)
            metric=job/"metrics.json"
            metric.write_text(json.dumps(dict(split="test",task="1-1",arch="M3-S",init="scratch",windows=4,nrmse=.2)))
            ck=job/"latest.pt";ck.write_bytes(b"checkpoint test bytes")
            local=dest/"formal/1-1-M3-S-scratch";local.mkdir(parents=True)
            (local/"latest.pt.partial").write_bytes(ck.read_bytes()[:7])
            (local/"latest.pt.partial-version.json").write_text(json.dumps([ck.stat().st_size,ck.stat().st_mtime_ns]))
            reads=[]
            def transport(make_code,start,timeout):
                code=re.sub(r"(?m)^base=Path\(.*\)$",lambda _:f"base=Path({str(source)!r})",make_code("mock"))
                if "sys.stdout.buffer.write" in code:reads.append(code)
                return subprocess.run([sys.executable,"-B","-"],input=code.encode(),capture_output=True,check=True).stdout
            args=SimpleNamespace(transport=root,destination=dest,node=1,once=True,poll=0,paper_text=None)
            with patch.dict(sys.modules,{"link":SimpleNamespace(remote_any=transport)}):sync(args)
            self.assertIn("metrics.json",reads[0])
            self.assertIn("f.seek(7)",reads[-1])
            self.assertEqual((local/"latest.pt").read_bytes(),ck.read_bytes())
            ledger=json.loads((dest/"verified-files.json").read_text())
            self.assertEqual(ledger["formal/1-1-M3-S-scratch/latest.pt"]["sha256"],hashlib.sha256(ck.read_bytes()).hexdigest())

    def test_output_channel_indices_are_dense_when_pretraining_slots_repeat(self):
        name="magnetics/field"
        rows=[[name,"diagnostic",unit,"named_channel","sensor",channel,None]
              for unit,channel in [("","A"),("V","A"),("V","B")]]
        spec={"tasks":{"4-5":{"target":[name]}},"slots":{"scalar":rows},"events":{}}
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"train").mkdir()
            (root/"train/5.json").write_text(json.dumps(dict(shot=5,cuts={"4-5":[[1]]},
                dims={name:2},stats={name:[2,0,2]})))
            ds=Windows(root,spec,root,"4-5","train")
            self.assertEqual(ds.target_channels[name],{"A":0,"B":1})
            sig=Signal(np.array([0.]),np.zeros((1,2)),("B","A"))
            self.assertEqual(ds.scalar_slots(name,sig,[0,1]),[2,1])

    def test_score_is_shot_then_target_macro(self):
        scorer=NativeScores()
        scorer.add(1,"a",0.);scorer.add(1,"a",8.);scorer.add(1,"b",16.)
        scorer.add(2,"a",1.)
        self.assertEqual(scorer.result()["nrmse"],2.)

    def test_risk_thresholds_and_ties(self):
        y=soft_ttd(np.array([0.,.01,.0525,.1,.101]))
        self.assertTrue(np.isnan(y[0]))
        np.testing.assert_allclose(y[[1,2,4]],[1,.5,0])
        scores=risk_scores([1,0,.5],[.4,.4,.3])
        self.assertEqual(scores["f1"],.5)
        self.assertEqual(scores["auroc"],.25)

    def test_future_perturbation_and_half_open_range(self):
        signal=Signal(np.array([.088,.098,.0985,.1,.1005]),np.arange(5.).reshape(-1,1),())
        before=binned_context(signal,90,100)
        signal.value[3:]=1e10
        np.testing.assert_equal(binned_context(signal,90,100),before)
        self.assertEqual(before[8,0],1.5)

    def test_no_positional_valve_alias(self):
        names=("XDC_GAS_F_G11","XDC_GAS_F_G3","XDC_GAS_F_G4","XDC_GAS_F_G12","XDC_GAS_F_G2","XDC_GAS_F_G1")
        self.assertEqual(channel_indices(GAS,names,role="target",task="5-2"),[5,4,1,2,0,3])
        with self.assertRaises(ValueError):
            channel_indices(GAS,["TC5A"]*20,role="target",task="5-3")

    def test_windows_and_shared_risk_grid(self):
        tasks={"1-1":{"history":["magnetics/flux_loop_flux"]}}
        extensions(tasks)
        self.assertEqual([len(tasks["6-"+str(i)]["history"]) for i in range(1,4)],[9,5,1])
        self.assertEqual(role_window(tasks["5-2"],"thomson_scattering/n_e","history",200),(195,200))
        self.assertEqual(role_window(tasks["5-2"],"thomson_scattering/n_e","future",200),(200,250))
        np.testing.assert_equal(decode_runs([[5,8,1],[12,13],[23]]),[5,6,7,8,12,13,23])
