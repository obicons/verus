"""The results stage's line count of the certification method (case-b/results/cert_loc.py) gives
every file of the certificate chain's import closure a role, so a new import fails here instead
of at the end of a run."""

import _bootstrap  # centralized package paths for direct and discovery runs
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'case-b/results'))
import cert_loc


class CertLocTest(unittest.TestCase):
    def test_every_file_has_a_role(self):
        _, by_role = cert_loc.count()   # raises on a file with no role
        self.assertNotIn('unclassified', by_role)

    def test_named_files_exist(self):
        missing = [f for f in cert_loc.NAMED if not (cert_loc.S/f).exists()]
        self.assertEqual(missing, [], 'cert_loc.py names files that are gone')


if __name__ == '__main__':
    unittest.main()
