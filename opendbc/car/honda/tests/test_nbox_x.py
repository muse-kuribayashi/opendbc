"""Muse Pilot X for N-BOX: off-car invariants. No car, no CAN hardware."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.fw_versions import match_fw_to_car_exact
from opendbc.car.honda.eps_lockout_guard import EpsLockoutGuard
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda import interface as honda_interface
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, CarControllerParams, HondaSafetyFlags

Ecu = structs.CarParams.Ecu


def nbox_params(alpha_long=False, is_release=False):
  return CarInterface.get_params(CAR.HONDA_NBOX_2G, gen_empty_fingerprint(), [], alpha_long, is_release, docs=False)


class TestNboxXParams(unittest.TestCase):
  def test_alpha_off_is_stock_acc(self):
    # Default: no AlphaLongitudinalEnabled param reads as False in card.py
    for is_release in (False, True):
      CP = nbox_params(False, is_release)
      self.assertFalse(CP.openpilotLongitudinalControl)
      self.assertTrue(CP.pcmCruise)
      self.assertTrue(CP.alphaLongitudinalAvailable)  # toggle can be shown
      self.assertTrue(CP.radarUnavailable)
      for cfg in CP.safetyConfigs:
        self.assertFalse(cfg.safetyParam & HondaSafetyFlags.BOSCH_LONG)

  def test_alpha_on_is_openpilot_longitudinal_all_speeds(self):
    CP = nbox_params(True)
    self.assertTrue(CP.openpilotLongitudinalControl)
    self.assertFalse(CP.pcmCruise)
    self.assertTrue(CP.alphaLongitudinalAvailable)
    self.assertTrue(CP.radarUnavailable)
    self.assertEqual(CP.minEnableSpeed, -1.0)
    self.assertTrue(CP.autoResumeSng)
    self.assertEqual(CP.stopAccel, -2.0)
    self.assertTrue(any(cfg.safetyParam & HondaSafetyFlags.BOSCH_LONG for cfg in CP.safetyConfigs))

  def test_radar_disable_only_when_alpha_on(self):
    for alpha_long, expected in ((False, 0), (True, 1)):
      with patch.object(honda_interface, "disable_ecu") as disable:
        CarInterface.init(nbox_params(alpha_long), lambda *a, **k: [], lambda msgs: None)
      self.assertEqual(disable.call_count, expected)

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


class TestNboxXControllerSends(unittest.TestCase):
  # ACC_CONTROL, ACC_CONTROL_ON, ACC_HUD, RADAR_HUD, radar diagnostics
  LONG_ADDRS = {0x1DF, 0x1EF, 0x30C, 0x39F, 0x18DAB0F1}

  def sends(self, alpha_long, accel=1.0, long_active=True, state="pid", frames=30):
    CP = nbox_params(alpha_long)
    controller = CarController(DBC[CP.carFingerprint], CP)
    out = structs.CarState()
    out.vEgo = 10.0
    out.cruiseState.available = True
    CS = SimpleNamespace(out=out, v_cruise_factor=1 / 3.6, is_metric=True, acc_hud={}, lkas_hud={}, stock_brake={})
    CC = structs.CarControl()
    CC.enabled = CC.latActive = True
    CC.longActive = long_active
    CC.actuators.accel = accel
    CC.actuators.longControlState = getattr(structs.CarControl.Actuators.LongControlState, state)
    sent, actuators = [], None
    for _ in range(frames):
      actuators, frame_sends = controller.update(CC.as_reader(), CS, 0)
      sent += frame_sends
    return controller, actuators, sent

  def test_alpha_off_sends_no_longitudinal_or_diagnostics(self):
    # Even an (impossible) longActive request must not produce ACC or
    # tester-present messages while stock ACC owns longitudinal.
    for long_active in (False, True):
      _, actuators, sent = self.sends(False, accel=2.0, long_active=long_active)
      self.assertFalse({addr for addr, _, _ in sent} & self.LONG_ADDRS)
      self.assertIn(0xE4, {addr for addr, _, _ in sent})  # steering still sent
      self.assertEqual((actuators.accel, actuators.gas), (0.0, 0.0))

  def test_alpha_on_sends_acc_within_unchanged_limits(self):
    for accel, expected_accel, expected_gas in ((10.0, 2.0, 1300.0), (2.0, 2.0, 1300.0), (-10.0, -3.5, 0.0)):
      _, actuators, sent = self.sends(True, accel=accel)
      self.assertTrue({0x1DF, 0x1EF, 0x18DAB0F1} <= {addr for addr, _, _ in sent})
      self.assertEqual(actuators.accel, expected_accel)
      self.assertEqual(actuators.gas, expected_gas)

  def test_alpha_on_stopping_counter(self):
    controller, _, _ = self.sends(True, accel=-2.0, state="stopping", frames=20)
    self.assertEqual(controller.stopping_counter, 10)  # 50 Hz ACC frames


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
