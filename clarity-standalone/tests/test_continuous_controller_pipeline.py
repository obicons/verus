"""Focused regressions for the type-driven continuous controller path."""

import _bootstrap  # centralized package paths for direct and discovery runs

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp_validation"))
sys.path.insert(0, str(ROOT / "rl"))

from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield


MODEL = ROOT / "sysml-models/uniform/pendulum/model.sysml"
EXTRACTOR = ROOT / "sysml-models/mc-extract.py"


class ContinuousControllerPipelineTests(unittest.TestCase):
    def test_safe_actions_are_not_replaced_by_feedback_formula(self):
        shield = PendulumLipschitzShield(str(MODEL))
        for voltage in [-7., 0., 8.]:
            selected, changed, correction = shield.select_state(voltage, [0., 0., 0.])
            self.assertEqual(selected, voltage)
            self.assertFalse(changed)
            self.assertEqual(correction, 0.)

    def test_nonfinite_inputs_fail_closed(self):
        shield = PendulumLipschitzShield(str(MODEL))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            shield.select_state(0., [math.nan, 0., 0.])

    def test_smv_extractor_preserves_real_neural_output_type(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            smv = Path(directory) / "model.smv"
            subprocess.run(
                [sys.executable, str(EXTRACTOR), str(MODEL),
                 "--dt", "0.001", "-o", str(smv)],
                cwd=ROOT, check=True, capture_output=True, text=True)
            source = smv.read_text()
        self.assertIn(
            "controller_policyCall_proposedMotorVoltage : real;", source)
        self.assertNotIn(
            "controller_policyCall_proposedMotorVoltage : boolean;", source)
        # Every #Prohibition of the model is checked.
        from sysml_parser import SysMLParser
        parser = SysMLParser(str(MODEL)); parser.parse()
        names = [r.name for r in parser.parsed_requirements if "Prohibition" in r.metadata]
        self.assertTrue(names)
        for name in names:
            self.assertIn("-- Requirement: " + name, source)

    def test_smv_couples_controller_command_to_amplifier(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            smv = Path(directory) / "model.smv"
            subprocess.run(
                [sys.executable, str(EXTRACTOR), str(MODEL),
                 "--dt", "0.001", "-o", str(smv)],
                cwd=ROOT, check=True, capture_output=True, text=True)
            source = smv.read_text()

        ivar_block = source.split("IVAR", 1)[1].split("DEFINE", 1)[0]
        self.assertNotIn(
            "amplifier_proposalPort_MotorVoltageCommand_available", ivar_block)
        self.assertNotIn("amplifier_proposal_volts", ivar_block)
        self.assertIn(
            "amplifier_proposalPort_MotorVoltageCommand_available := "
            "(scan_phase = 1);",
            source,
        )
        self.assertIn(
            "amplifier_proposal_volts := "
            "controller_command_volts;",
            source,
        )
        self.assertNotIn(
            "amplifier_proposal_volts := "
            "controller_policyCall_proposedMotorVoltage;",
            source,
        )
        self.assertNotIn(
            "scan_phase >= 1 & scan_phase < 1 : scan_phase + 1",
            source,
        )
        self.assertEqual(source.count("controller_lastProposedVoltage : real;"), 1)
        self.assertNotIn("controller_lastProposedVoltage :=", source)
        self.assertNotRegex(
            source,
            r"INVARSPEC (?:plant|encoder|controller)_\w+ >= 0",
        )
        self.assertNotIn("scan_phase >= 2 & scan_phase <= 1", source)
        self.assertNotIn("Sensor amplifier_", source)


if __name__ == "__main__":
    unittest.main()
