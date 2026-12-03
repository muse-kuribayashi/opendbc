"""
N-BOX (JF3) EPS ロックアウトエピソードのガード — Muse Pilot for N-BOX 独自追加。

実測の背景 (2026-12-01 route 0 / 2026-12-03 route 2a の rlog を CAN フレーム単位で解析):
EPS の STEER_STATUS が 2 (NO_TORQUE_ALERT_1, 0.05 秒) -> 3 (LOW_SPEED_LOCKOUT, 約 60 秒)
-> 5 (FAULT_1) と遷移するエピソードが 2 回観測された。状態 3 の間 EPS は操舵を
受け付けていない (STEER_CONTROL_ACTIVE=0) が、carstate の既存判定では状態 3 は
故障扱いされないため、openpilot は操舵要求と大トルク指令を 60 秒出し続け、
最後に FAULT_1 がラッチして再始動するまで操舵支援が完全に止まった。

一方、状態 3 は約 5 km/h 以下の正常な低速ロックアウトでもあり、実測した全ルートで
良性の状態 3 は v_max <= 5.1 km/h だった。走行速度域で状態 2/3 が居座ったのは
致命 2 件のみで、いずれも開始直後から 60 秒間条件を満たし続けた。

このガードは HONDA_NBOX_2G 限定で、「状態 2/3 が走行速度域で持続したら一時故障
として扱い、操舵要求を落とす。状態が抜けた後も数秒は故障を保持し、再投入を
遅らせる」ための状態機械を提供する。要求を落とすことで EPS に回復の窓を与える
狙いだが、「要求を落とせば状態 3 が解ける」こと自体は未検証 (落とした事例がない)
であり、少なくとも 60 秒間の無駄な大トルク指令と FAULT_1 ラッチへの行進は断てる。

閾値の根拠 (2026-12-03 朝の全ルート + 2026-12-01 route 0 の再生集計):
- 速度ゲート 10 km/h: 良性ロックアウトの実測上限 約 5.1 km/h と、致命例の
  最低開始速度 14.3 km/h の間。
- 持続 1.5 秒: 良性の「状態 2/3 かつ 10 km/h 超」の最長連続は 0.88 秒
  (route 2b、停止中の状態 3 が発進加速に尾を引いたもの)。ブリップ (状態 2) は
  最長 0.05 秒。致命 2 件は発動まで 1.5 秒、ラッチまで約 58.5 秒の余裕がある。
"""


class EpsLockoutGuard:
  # 速度ゲート [m/s] (10 km/h)
  MIN_SPEED_MS = 2.78
  # 発動までの持続 [s]
  SUSTAIN_TIME_S = 1.5
  # 状態が抜けた後も故障を保持する時間 [s] (再投入の遅延)
  COOLDOWN_TIME_S = 3.0

  # EPS が操舵を受け付けていない状態 (STEER_STATUS の DBC 値名)
  BAD_STATUSES = ("NO_TORQUE_ALERT_1", "LOW_SPEED_LOCKOUT")

  def __init__(self):
    self.bad_time_s = 0.
    self.release_time_s = 0.
    self.triggered = False

  def update(self, steer_status: str, v_ego: float, dt: float) -> bool:
    in_bad_status = steer_status in self.BAD_STATUSES
    if self.triggered:
      # 発動中は状態 2/3 が続く限り保持する (速度が落ちても解除しない)。
      # 状態が抜けたらクールダウンを数え、満了で解除する。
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
