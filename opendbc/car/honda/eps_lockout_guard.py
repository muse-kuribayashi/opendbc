"""
N-BOX (JF3) EPS lockout guard, ported unchanged from Muse Pilot for N-BOX.

Measured background (aggregates only): two episodes where the EPS STEER_STATUS
went NO_TORQUE_ALERT_1 (0.05 s) -> LOW_SPEED_LOCKOUT (about 60 s) -> FAULT_1.
During LOW_SPEED_LOCKOUT the EPS was not accepting steering, but carstate did
not treat it as a fault, so steering requests and large torque commands kept
going for 60 s until FAULT_1 latched and steering assist stopped until restart.

LOW_SPEED_LOCKOUT is also the normal low-speed lockout: in the measured sample
every benign episode stayed at or below about 5.1 km/h, and only the two fatal
episodes sat in these states at driving speed, satisfying the condition from
the start for the full 60 s.

This guard is HONDA_NBOX_2G only: a sustained bad status at driving speed is a
temporary fault (dropping the steering request), held for a few seconds after
the status clears. Whether dropping the request lets the EPS recover is itself
unproven (no such sample); at minimum it stops 60 s of useless large torque
commands and the march to a latched fault.

Thresholds: 10 km/h sits between the benign maximum (about 5.1 km/h) and the
lowest fatal start speed (14.3 km/h). 1.5 s exceeds the longest benign
continuous bad-status-above-10-km/h stretch (0.88 s, a standstill lockout
tailing into launch) and the longest blip (0.05 s), while leaving about 58.5 s
before the observed latch.
"""


class EpsLockoutGuard:
  MIN_SPEED_MS = 2.78  # 10 km/h
  SUSTAIN_TIME_S = 1.5
  COOLDOWN_TIME_S = 3.0

  BAD_STATUSES = ("NO_TORQUE_ALERT_1", "LOW_SPEED_LOCKOUT")

  def __init__(self):
    self.bad_time_s = 0.
    self.release_time_s = 0.
    self.triggered = False

  def update(self, steer_status: str, v_ego: float, dt: float) -> bool:
    in_bad_status = steer_status in self.BAD_STATUSES
    if self.triggered:
      # Hold while the bad status lasts, even if speed drops; then cool down.
      if in_bad_status:
        self.release_time_s = 0.
      else:
        self.release_time_s += dt
        if self.release_time_s >= self.COOLDOWN_TIME_S:
          self.triggered = False
          self.release_time_s = 0.
    elif in_bad_status and v_ego > self.MIN_SPEED_MS:
      self.bad_time_s += dt
      if self.bad_time_s >= self.SUSTAIN_TIME_S:
        self.triggered = True
        self.bad_time_s = 0.
    else:
      self.bad_time_s = 0.
    return self.triggered
