"""Muse Pilot X for N-BOX: off-car invariants. No car, no CAN hardware."""
import unittest

import numpy as np

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.fw_versions import match_fw_to_car_exact
from opendbc.car.honda.eps_lockout_guard import EpsLockoutGuard
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams, HondaSafetyFlags

Ecu = structs.CarParams.Ecu


def nbox_params(alpha_long=False, is_release=False):
  return CarInterface.get_params(CAR.HONDA_NBOX_2G, gen_empty_fingerprint(), [], alpha_long, is_release, docs=False)


class TestNboxXParams(unittest.TestCase):
  def test_lateral_only_whatever_was_carried_over(self):
    for alpha_long in (False, True):
      for is_release in (False, True):
        CP = nbox_params(alpha_long, is_release)
        self.assertFalse(CP.openpilotLongitudinalControl)
        self.assertTrue(CP.pcmCruise)
        self.assertFalse(CP.alphaLongitudinalAvailable)
        self.assertTrue(CP.radarUnavailable)
        for cfg in CP.safetyConfigs:
          self.assertFalse(cfg.safetyParam & HondaSafetyFlags.BOSCH_LONG)

  def test_specs_and_limits_not_wider_than_current(self):
    CP = nbox_params()
    self.assertAlmostEqual(CP.wheelbase, 2.520, places=3)
    self.assertAlmostEqual(CP.steerRatio, 18.64, places=2)
    self.assertAlmostEqual(CP.centerToFront, 2.520 * 0.398, places=3)
    self.assertEqual(CP.minSteerSpeed, 0.0)
    self.assertAlmostEqual(CP.steerLimitTimer, 0.8, places=3)
    params = CarControllerParams(CP)
    self.assertEqual((params.BOSCH_ACCEL_MIN, params.BOSCH_ACCEL_MAX), (-3.5, 2.0))
    self.assertEqual(params.STEER_MAX, 4096)
    self.assertEqual((params.STEER_DELTA_UP, params.STEER_DELTA_DOWN), (3, 3))

  def test_gas_ceiling_and_shape(self):
    params = CarControllerParams(nbox_params())
    accel = np.linspace(-3.5, 10.0, 13501)
    gas = np.interp(accel, params.BOSCH_GAS_LOOKUP_BP, params.BOSCH_GAS_LOOKUP_V)
    current = np.interp(accel, [0.0, 0.3, 1.2, 2.0], [0, 0, 450, 1300])
    self.assertLessEqual(float(gas.max()), 1300.0)
    # Identical gas function to the current table, brake switch point unmoved.
    np.testing.assert_array_equal(gas, current)
    self.assertEqual(params.BOSCH_GAS_LOOKUP_BP[0], -0.2)

  def test_gas_table_does_not_leak_between_cars(self):
    # Generating another Honda first (one that mutates the class table) and then
    # the N-BOX, and vice versa, must not change the N-BOX instance table.
    for order in ((CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_NBOX_2G), (CAR.HONDA_NBOX_2G, CAR.HONDA_CIVIC_BOSCH)):
      cps = {c: CarInterface.get_params(c, gen_empty_fingerprint(), [], False, False, docs=False) for c in order}
      params = CarControllerParams(cps[CAR.HONDA_NBOX_2G])
      self.assertEqual(params.BOSCH_GAS_LOOKUP_V, [0, 0, 450, 1300])


class TestNboxXFingerprint(unittest.TestCase):
  def live(self, idx, drop=(), wrong=()):
    return {(addr, sub): {b'WRONG' if ecu in wrong else vals[idx]}
            for (ecu, addr, sub), vals in FW_VERSIONS[CAR.HONDA_NBOX_2G].items() if ecu not in drop}

  def test_2018_and_2020_exact_unique(self):
    for idx in (0, -1):
      self.assertEqual(match_fw_to_car_exact(self.live(idx), match_brand='honda', log=False), {CAR.HONDA_NBOX_2G})

  def test_missing_non_essential_still_exact(self):
    for ecu in (Ecu.vsa, Ecu.srs):
      self.assertEqual(match_fw_to_car_exact(self.live(-1, (ecu,)), match_brand='honda', log=False), {CAR.HONDA_NBOX_2G})

  def test_missing_or_wrong_essential_not_exact(self):
    # Exact matching only: upstream fuzzy matching excludes EPS/camera and may
    # still name this car, which is recorded as a known upstream behaviour.
    self.assertEqual(match_fw_to_car_exact(self.live(-1, (Ecu.eps,)), match_brand='honda', log=False), set())
    self.assertEqual(match_fw_to_car_exact(self.live(-1, (), (Ecu.eps,)), match_brand='honda', log=False), set())
    self.assertEqual(match_fw_to_car_exact(self.live(-1, (Ecu.fwdCamera,)), match_brand='honda', log=False), set())


class TestEpsLockoutGuard(unittest.TestCase):
  def run_guard(self, segments):
    guard, out = EpsLockoutGuard(), []
    for status, v, seconds in segments:
      out += [guard.update(status, v, 0.01) for _ in range(round(seconds / 0.01))]
    return out

  def test_benign_low_speed_and_blips_do_not_trigger(self):
    self.assertFalse(any(self.run_guard([('LOW_SPEED_LOCKOUT', 1.4, 30.0)])))
    self.assertFalse(any(self.run_guard([('NO_TORQUE_ALERT_1', 15.0, 0.05), ('NORMAL', 15.0, 5.0)])))
    self.assertFalse(any(self.run_guard([('LOW_SPEED_LOCKOUT', 5.0, 0.88), ('NORMAL', 5.0, 5.0)])))

  def test_sustained_episode_triggers_holds_and_cools_down(self):
    out = self.run_guard([('LOW_SPEED_LOCKOUT', 15.0, 1.4)])
    self.assertFalse(any(out))
    out = self.run_guard([('LOW_SPEED_LOCKOUT', 15.0, 10.0), ('LOW_SPEED_LOCKOUT', 0.0, 5.0),
                          ('NORMAL', 0.0, 2.9)])
    self.assertTrue(out[-1])  # held through speed drop and most of cooldown
    out = self.run_guard([('LOW_SPEED_LOCKOUT', 15.0, 10.0), ('NORMAL', 15.0, 3.1)])
    self.assertFalse(out[-1])


if __name__ == '__main__':
  unittest.main()
