import importlib.util
import pathlib
import unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('voxl_benchmark', ROOT/'voxl'/'benchmark.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def sample(temp=60):
    return {'flags':{'cpu_governor':'cool','pitmode_active':True,'automatic_pitmode_enabled':True},'cpus':[{'temp_c':temp}],'gpu':{'temp_c':temp},'memory':{'temp_c':temp}}

class GuardTests(unittest.TestCase):
    def test_normal(self): self.assertIsNone(mod.thermal_reason(sample()))
    def test_hot(self): self.assertIsNotNone(mod.thermal_reason(sample(80)))
    def test_overheat(self):
        a=sample(); a['flags']['cpu_overheat_critical']=True; self.assertEqual(mod.thermal_reason(a),'cpu_overheat_critical')
    def test_memory_leak(self):
        a=sample(); a['flags']['memory_leak_detected']=True; self.assertEqual(mod.thermal_reason(a),'memory_leak_detected')
    def test_governor(self):
        a=sample(); a['flags']['cpu_governor']='auto'; self.assertIsNotNone(mod.thermal_reason(a))

class TemperatureComparisonTests(unittest.TestCase):
    def test_hottest_cpu(self):
        a=sample(); a['cpus'].append({'temp_c':65})
        self.assertEqual(mod.temperatures(a), {'cpu_max_c':65.,'gpu_c':60.,'memory_c':60.})
    def test_target_boundary(self):
        ref=mod.temperatures(sample(50))
        self.assertTrue(mod.comparable_temperatures(mod.temperatures(sample(55)),ref))
        self.assertFalse(mod.comparable_temperatures(mod.temperatures(sample(55.1)),ref))
    def test_each_sensor_matters(self):
        ref=mod.temperatures(sample(50))
        now=ref.copy(); now['gpu_c']=44.9
        self.assertFalse(mod.comparable_temperatures(now,ref))

if __name__=='__main__': unittest.main()
