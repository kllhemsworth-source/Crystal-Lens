import unittest
import numpy as np
from community_editor.engine import Editor, DemoBackend, compile_patch, kl_divergence, fingerprint

class EditorTests(unittest.TestCase):
    def setUp(self): self.e=Editor()
    def test_demo_baseline(self):
        r=self.e.compare(["Zaren","Velmox","Cobra"])
        self.assertEqual(r["mean_kl"],0)
        self.assertEqual([x["before"] for x in r["results"]],["mystery .","mystery .","snake ."])
    def test_manual_and_exact_rollback(self):
        original=self.e.backend.snapshot("transition.weight")
        self.e.apply("transition.weight",{"method":"manual","entries":[[8,2,8]]})
        r=self.e.compare(["Zaren","Velmox","Cobra"])
        self.assertEqual([x["after"] for x in r["results"]],["snake .","mystery .","snake ."])
        self.assertGreater(r["results"][0]["kl"],0)
        self.assertEqual(r["results"][1]["kl"],0)
        self.assertEqual(r["top1_preserved"],2)
        self.assertIsNotNone(self.e.active)
        self.assertTrue(self.e.rollback()["last_rollback"]["exact"])
        self.assertEqual(fingerprint(original),fingerprint(self.e.backend.weight))
    def test_low_rank_equivalent(self):
        spec={"method":"low_rank","scale":8,"terms":[{"u":[[8,1]],"v":[[2,1]]}]}
        self.e.apply("transition.weight",spec)
        self.assertEqual(self.e.compare(["Zaren"])["results"][0]["after"],"snake .")
        self.assertTrue(self.e.rollback()["last_rollback"]["exact"])
    def test_rank_two(self):
        spec={"method":"low_rank","scale":2,"terms":[{"u":[[1,3],[2,-1]],"v":[[0,2],[3,4]]},{"u":[[1,2]],"v":[[0,1]]}]}
        result={(r,c):v for r,c,v in compile_patch(spec,(5,5))}
        self.assertEqual(result,{(1,0):16,(1,3):24,(2,0):-4,(2,3):-8})
    def test_kl_exact(self):
        self.assertAlmostEqual(kl_divergence([0,0],[np.log(3),0]),.5*np.log(4/3),places=10)
        self.assertEqual(kl_divergence([1000,999],[1000,999]),0)
    def test_invalid_atomic(self):
        before=fingerprint(self.e.backend.weight)
        for spec in [{"method":"manual","entries":[[8,2,8],[80,2,8]]},{"method":"manual","entries":[[8,2,float("nan")]]},{"method":"manual","entries":[[8,2,1e-30]]},{"method":"low_rank","terms":[{"u":[[8,1],[8,1]],"v":[[2,1]]}]}]:
            with self.assertRaises(ValueError):self.e.apply("transition.weight",spec)
            self.assertEqual(fingerprint(self.e.backend.weight),before)
    def test_single_active(self):
        self.e.apply("transition.weight",{"method":"manual","entries":[[8,2,8]]})
        with self.assertRaises(ValueError):self.e.apply("transition.weight",{"method":"manual","entries":[[8,2,8]]})
        with self.assertRaises(ValueError):self.e.load("demo")
        self.e.rollback()
        self.assertEqual(self.e.load("demo")["kind"],"demo")
    def test_restore_on_inference_error(self):
        self.e.apply("transition.weight",{"method":"manual","entries":[[8,2,8]]})
        patched=fingerprint(self.e.backend.weight)
        def fail(*args):raise RuntimeError("test")
        self.e.backend.infer=fail
        with self.assertRaises(RuntimeError):self.e.compare(["Zaren"])
        self.assertEqual(fingerprint(self.e.backend.weight),patched)
        self.assertTrue(self.e.rollback()["last_rollback"]["exact"])
    def test_matrix_bounds(self):
        self.assertEqual(self.e.matrix("transition.weight",8,2)["value"],-3)
        with self.assertRaises(ValueError):self.e.matrix("transition.weight",-1,2)
    def test_load_failure_keeps_model(self):
        with self.assertRaises(ValueError):self.e.load("unknown")
        self.assertEqual(self.e.status()["kind"],"demo")

if __name__=="__main__":unittest.main()
