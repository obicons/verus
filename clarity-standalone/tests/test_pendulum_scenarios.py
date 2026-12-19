
import _bootstrap  # centralized package paths for direct and discovery runs
from pathlib import Path
import sys,unittest,math,tempfile
from unittest.mock import patch
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'rl'),str(ROOT/'sysml-models')]
from clarity.pendulum.scenarios import scenario_bank,bind_scenarios,region_value,FAMILIES,STATE_KEYS,first_decision_state,_sysml_ranges
from continuous_env import ContinuousSysMLEnv
from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield

class ScenarioTests(unittest.TestCase):
 def test_coverage_mirrors_bounds_and_reproducibility(self):
  bank=scenario_bank(64,98321,'evaluation');self.assertEqual(bank,scenario_bank(64,98321,'evaluation'))
  self.assertEqual({f:sum(r['family']==f for r in bank) for f in FAMILIES},{f:16 for f in FAMILIES})
  top=math.degrees(_sysml_ranges()['target_high'])   # the SysML target bound (pi/2 to 12 decimals)
  self.assertEqual(max(r['target_degrees'] for r in bank),top)
  self.assertEqual(min(r['target_degrees'] for r in bank),-top)
  for i,r in enumerate(bank):
   self.assertLessEqual(region_value(r['initial_state']),Q(1,2))
   self.assertLessEqual(region_value(r['first_decision_state']),Q(1,2))
   self.assertGreater(abs(r['initial_state'][0]-math.radians(r['target_degrees'])),math.radians(1.05))
   self.assertLessEqual(abs(r['target_degrees']),top)
   if i%2==1:
    self.assertEqual(r['target_degrees'],-bank[i-1]['target_degrees'])
    self.assertEqual(r['initial_state'],[-v for v in bank[i-1]['initial_state']])
  validation=scenario_bank(16,78321,'validation')
  val={tuple(sorted(r['overrides'].items())) for r in validation}
  self.assertFalse(val & {tuple(sorted(r['overrides'].items())) for r in bank})
 def test_existing_zero_voltage_startup_is_certified(self):
  shield=PendulumLipschitzShield(ROOT/'sysml-models/uniform/pendulum/model.sysml')
  for row in scenario_bank(64,691047,'evaluation'):
   action,changed,_=shield.select_state(0.,row['initial_state'][1:])
   self.assertEqual(action,0.);self.assertFalse(changed)
 def test_native_initialization_matches_requested_state_and_shield_accepts(self):
  model=ROOT/'sysml-models/uniform/pendulum/model.sysml'
  env=ContinuousSysMLEnv(str(model),dt=.01,max_steps=10,phase=2,rng_seed=43,terminate_on_violation=False,terminating_metadata=frozenset({'Prohibition'}))
  self.addCleanup(env.close);bank=bind_scenarios(env,8,98732,'evaluation');shield=PendulumLipschitzShield(model)
  for row in bank:
   env.reset();state=env.process_state
   for key,expected in zip(STATE_KEYS,row['first_decision_state']):self.assertAlmostEqual(state[key],expected,places=12)
   self.assertEqual(env.raw_model_inputs['done'],False)
   shield.configure_environment(env)
   selected,_,_=shield.select_for_env(0.,env)
   _,_,_,info=env.step([selected]);self.assertFalse(info['unsafe_executed'])
  with self.assertRaisesRegex(RuntimeError,'exhausted'):env.reset()
if __name__=='__main__':unittest.main()
