"""Heading selection, smoothing and rate-gate mixin for the follow driver.

Keeps the heading source choice (fresh motion course vs the measured map
heading), the physical yaw-rate gate, the low-speed lockout and the blind-mode
decision out of the main control loop. The state lives on FollowDriver
(`_heading`, `_th_hist`, `_heading_rejects`, `_blind`), so this mixin only
supplies the decisions.
"""

from __future__ import annotations

import math
from typing import Any

from .follow_base import FollowDriverBase
from .steering_controller import wrap180

#: Motion course (`mh`) is trusted only while genuinely fresh. It stops
#: updating below ~10 px of travel per 0.5 s window (~36 km/h at 2 px/m);
#: a frozen course used to steer the truck against the map heading. The
#: 0.35 s window tolerates 2-3 dropped pose frames; beyond it the run data
#: showed half of the ticks >20 deg off the map heading.
MH_MAX_AGE_S = 0.35
#: The truck cannot yaw faster than this (deg/s) at speed; measured sustained
#: maximum is ~28 deg/s under braking. A measured pose whose heading rate over
#: the recent window exceeds the physically available rate is a wrong
#: re-acquisition, not a manoeuvre: after a tracking gap the matcher can lock
#: the same place with the wrong orientation and publish a coherent-looking
#: but rotated track (2026-10-03 02:29 run: 39-50 deg/s -> phantom xte 30 m).
MAX_POSE_YAW_DEG_S = 38.0
#: Lateral budgets (m/s^2) used to raise the allowed heading rate at low speed:
#: the same yaw is physically possible at 20 km/h that is impossible at 80
#: (a_lat / v). Values from the recorded runs (coast p95 3.5, SPACE p95 7.5).
GATE_LAT_ACCEL_COAST_MPS2 = 3.5
GATE_LAT_ACCEL_BRAKE_MPS2 = 7.5
#: Measured-pose gap (s) after which the driver goes blind: keys are released
#: and the truck coasts until a fresh pose arrives. Driving on the frozen pose
#: chased a phantom the moment the delayed (possibly wrong) pose arrived.
POSE_BLIND_S = 0.4
#: Above this speed a rate-rejected heading is never accepted by the lockout:
#: a real spin needs low speed, so at speed the flip can only be a wrong lock.
LOCKOUT_MAX_KMH = 30.0


class FollowHeadingMixin(FollowDriverBase):
    """Heading source, smoothing, yaw-rate gate and lockout."""

    def _smooth_heading(self, src: float, now: float, yaw_max: float | None) -> float:
        """Low-pass the heading source, rate-limited by the physical yaw.

        The motion-course source occasionally steps by tens of degrees (a
        localization glitch or a slip): feeding that into `err` made the relay
        flip sides. The truck cannot yaw faster than the grip-limited model
        value, so any faster change is rejected instead of tracked.
        """
        src = float(src) % 360.0
        dt = now - self._last_heading_t
        self._last_heading_t = now
        if self._heading is None or dt <= 1e-3 or dt > 0.5:
            self._heading = src
            return self._heading
        dd = wrap180(src - self._heading)
        lim = max(10.0, (yaw_max or 45.0) * 1.6) * dt
        step = max(-lim, min(lim, dd * 0.5))
        self._heading = (self._heading + step) % 360.0
        return self._heading

    def _heading_source(
        self, pose: dict[str, Any], now: float
    ) -> tuple[float, str, float | None, bool]:
        """Pick the control heading and report where it came from.

        The motion course (`mh`) is the direction over the last `mh_dt` of
        poses; it stops updating below ~10 px of travel in that window and is
        then stale, even though `pose["th"]` (the map heading) keeps tracking.
        It is used only while genuinely fresh; otherwise the measured map
        heading drives the loop. The pose rate is ~10 Hz, so at low speed the
        fallback is both accurate and faster than the frozen course.
        """
        pose_th = float(pose["th"]) % 360.0 if pose.get("th") is not None else None
        mh_age = self.path.mh_age(now)
        mh_on = (
            self.path.mh is not None
            and self.path.mv > 10.0
            and mh_age is not None
            and mh_age < MH_MAX_AGE_S
        )
        if mh_on:
            return float(self.path.mh) % 360.0, "mh", mh_age, True
        if pose_th is not None:
            return pose_th, "pose", mh_age, False
        fallback = float(self.path.mh) % 360.0 if self.path.mh is not None else 0.0
        return fallback, "none", mh_age, False

    def _heading_rate_ok(self, ts: float, th: float, now: float) -> bool:
        """False when the measurement implies a physically impossible yaw rate.

        The recent accepted headings are compared with the new one over the
        window that is at least one pose interval old; a rate above the
        physically available one means the matcher re-acquired at the wrong
        orientation (a coherent rotated track), not that the truck turned. The
        allowance grows at low speed as `a_lat / v`: the same yaw rate is
        possible at 20 km/h that is impossible at 80.
        """
        speed_kmh = max(0.0, self._speed_kmh_estimate(now))
        v = speed_kmh / 3.6
        a_lat = (
            GATE_LAT_ACCEL_BRAKE_MPS2 if self.speed_ctrl.is_braking else GATE_LAT_ACCEL_COAST_MPS2
        )
        allowed = MAX_POSE_YAW_DEG_S
        if v > 1.0:
            allowed = max(allowed, math.degrees(a_lat / v))
        # Compare with the NEWEST sample at least one pose interval old: the
        # immediately previous heading, not the whole history. Scanning every
        # entry kept rejecting a persistent change for as long as the old
        # samples stayed in the deque (a 3.6 s driver lockout in the
        # 2026-10-03 22:44 run), and the old `dt > 0.8: break` skipped the
        # check entirely after long gaps.
        for t_old, th_old in reversed(self._th_hist):
            dt = ts - t_old
            if dt < 0.15:
                continue
            return abs(wrap180(th - th_old)) / dt <= allowed
        return True

    def _heading_acceptable(self, ts: float, th: float, now: float) -> bool:
        """Rate gate with a bounded lockout.

        A persistent high-yaw track may be a real spin (the gate cannot tell
        it from a wrong lock), so after two rejections the pose is accepted and
        the driver's own spin handling takes over instead of going blind for
        seconds. That reasoning only holds at LOW speed: at 80 km/h a
        180-degree flip is physically impossible, i.e. a wrong lock — the
        2026-10-04 02:52 run drove off route because the lockout accepted a
        flipped pose at speed. Above LOCKOUT_MAX_KMH the lockout is disabled
        and the driver stays blind (keys released, coast) until the locator
        agrees with the track again.
        """
        if self._heading_rate_ok(ts, th, now):
            self._heading_rejects = 0
            return True
        self._heading_rejects += 1
        return self._heading_rejects >= 3 and self._speed_kmh_estimate(now) <= LOCKOUT_MAX_KMH

    def _pose_blind(self, now: float) -> bool:
        """True while the measured pose is too old to drive on."""
        return self._last_measured_t is not None and now - self._last_measured_t > POSE_BLIND_S
