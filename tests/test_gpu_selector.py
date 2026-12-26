import unittest
from gpu_selector import *
class TestGpuSelector(unittest.TestCase):
    def test_small_model_fits_t4(self): self.assertTrue(fits("T4","nova-3b"))
    def test_7b_fp16_too_big_for_t4(self): self.assertFalse(fits("T4","nova-7b"))
    def test_7b_fp16_fits_l4(self): self.assertTrue(fits("L4","nova-7b"))
    def test_7b_int8_fits_t4(self): self.assertTrue(fits("T4","nova-7b",quant="int8"))
    def test_13b_needs_a100(self): self.assertEqual(select_gpu("nova-13b"),"A100-40")
    def test_cheapest_selected(self): self.assertEqual(select_gpu("nova-3b"),"T4")
    def test_34b_fp16_fits_nothing(self): self.assertIsNone(select_gpu("nova-34b"))
    def test_34b_int4_fits_a100(self): self.assertEqual(select_gpu("nova-34b",quant="int4",context_tokens=8192),"A100-40")
    def test_longer_context_needs_more(self):
        self.assertGreater(estimate_memory_gb("nova-7b",context_tokens=32768),
                           estimate_memory_gb("nova-7b",context_tokens=4096))
    def test_batch_needs_more(self):
        self.assertGreater(estimate_memory_gb("nova-7b",batch=4),estimate_memory_gb("nova-7b",batch=1))
    def test_quantization_shrinks(self):
        self.assertLess(estimate_memory_gb("nova-7b",quant="int4"),estimate_memory_gb("nova-7b",quant="fp16"))
    def test_usable_reserve(self): self.assertAlmostEqual(usable_memory_gb("T4"),14.72)
    def test_recommend_largest_first(self):
        r=recommend_models("L4"); self.assertEqual(r[0],"nova-7b"); self.assertNotIn("nova-13b",r)
    def test_recommend_a10080(self): self.assertIn("nova-13b",recommend_models("A100-80"))
    def test_max_context_positive_and_rounded(self):
        v=max_context_tokens("T4","nova-3b"); self.assertGreater(v,4096); self.assertEqual(v%256,0)
    def test_max_context_zero_when_weights_too_big(self): self.assertEqual(max_context_tokens("T4","nova-34b"),0)
    def test_max_context_shrinks_with_batch(self):
        self.assertLess(max_context_tokens("L4","nova-7b",batch=4),max_context_tokens("L4","nova-7b",batch=1))
    def test_unknown_gpu(self):
        with self.assertRaises(ValueError): fits("H100","nova-3b")
    def test_unknown_model_and_quant(self):
        with self.assertRaises(ValueError): select_gpu("nova-99b")
        with self.assertRaises(ValueError): select_gpu("nova-3b",quant="fp4")
    def test_invalid_context_and_batch(self):
        with self.assertRaises(ValueError): estimate_memory_gb("nova-3b",context_tokens=0)
        with self.assertRaises(ValueError): estimate_memory_gb("nova-3b",batch=0)
    def test_explain_shape(self):
        e=explain_selection("nova-7b"); self.assertEqual(e["selected_gpu"],"L4"); self.assertIn("estimated_gb",e)
if __name__=="__main__": unittest.main()
