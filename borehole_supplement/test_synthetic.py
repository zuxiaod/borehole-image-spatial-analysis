import unittest

from recompute_audit import ComputationalChecks

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ComputationalChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
