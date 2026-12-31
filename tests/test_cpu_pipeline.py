"""One standalone command chain, using a sparse header and a fixture trace only."""
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

CLI = Path(__file__).resolve().parents[1] / "inference_agent.py"


class StandaloneCPU(unittest.TestCase):
    def test_kernel_from_scan_to_first_ticket(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root/"demo"
            (project/"model").mkdir(parents=True)
            (project/"engine").mkdir()
            with (project/"model"/"model.bin").open("wb") as f:
                f.write(struct.pack("<7i",64,172,5,8,4,512,512))
                f.truncate(1056540)
            (project/"engine"/"private_src.c").write_text("""
                void matmul(float *x, float *w) {
                    for(int i=0;i<8;i++) for(int j=0;j<8;j++) y[i]+=w[i*8+j]*x[j];
                }
                void forward() { matmul(x, w); }
                void read_checkpoint() {}
            """)
            def invoke(*args):
                out = subprocess.check_output([sys.executable,"-B",str(CLI),*args],
                                              cwd=root,timeout=30)
                return json.loads(out)
            def store(name, obj):
                (root/name).write_text(json.dumps(obj), encoding="utf-8")
            result = invoke("start","--project","demo","--headers","--goal","optimize","--json")
            self.assertEqual(result["static"]["raw_checkpoint"]["selection"],"single")
            store("map.json",result)
            store("trace.json",[
                dict(name="decode",ph="X",cat="cpu_op",pid=1,tid=1,ts=0,dur=100),
                dict(name="matmul",ph="X",cat="cpu_op",pid=1,tid=1,ts=5,dur=85)])
            trace = invoke("profile-trace","trace.json","--json","--source-map","map.json")
            self.assertNotIn("private_src",json.dumps(trace))
            hit = trace["cpu"]["operations"][0]
            self.assertEqual(hit["share_pct"],85)
            index, = hit["source_indices"]
            kernel = result["implementation"]["kernels"][index]
            self.assertEqual(kernel["operation"],"matmul")
            self.assertEqual(kernel["line"],2)
            store("measured.json",trace)
            plan = invoke("autotune","--template")
            plan["context"]["hardware"]="cpu-t1"
            plan["space"] = {
                "cache":dict(focus="compute",operation="rope",values=[False,True]),
                "rows":dict(focus="compute",operation="matmul",values=[0,8,16])}
            store("plan.json",plan)
            args = ("autotune","--plan","plan.json","--state","session.json")
            self.assertEqual(invoke(*args)["next_trial"]["changed"],"cache")
            trial = invoke(*args,"--profile","measured.json")["next_trial"]
            self.assertEqual(trial["reason"],"operation_matmul")
            self.assertEqual(trial["candidate"],{"cache":False,"rows":8})
            self.assertFalse((root/"session.json").exists())


if __name__ == "__main__":
    unittest.main()
