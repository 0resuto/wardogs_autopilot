"""Speed-target, rejoin-cap and vehicle-tuning mixin for the follow driver.

Keeps the planned speed target, the rejoin/recovery speed caps and the live
vehicle/planner tuning out of the main control loop. The state lives on
FollowDriver.
"""

from __future__ import annotations

from typing import cast

from ..common.config import NavigatorConfig
from .follow_base import FollowDriverBase
from .speed_profile import G

#: Progressive rejoin: the heading error (deg) above which the speed target
#: starts easing down while the car is back inside the corridor. Pure pursuit
#: holds a 15-25 deg error through every bend, so a lower gate braked through
#: normal cornering (23% of the ticks in the 2026-10-01 22:19 run).
REJOIN_ALIGN_DEG = 20.0
#: Inside-corridor rejoin cap debounce (s) and deviation factor: a single
#: bearing spike (err 30-57 deg at xte 2-4 m on a straight, 2026-10-03 23:14
#: run) used to drop the target to ~55 km/h and brake the truck; the cap now
#: needs a sustained misalignment past 1.5x the inner corridor half-width.
REJOIN_DEBOUNCE_S = 0.4
REJOIN_XTE_FACTOR = 1.5
#: Cap anchors ((err_deg, cap_kmh), ...) the target eases through; the first
#: anchor is the cruise speed, so the cap grows continuously from the gate.
#: The inside-corridor cap only applies past the inner corridor edge.
REJOIN_ERR_KMH = ((30.0, 65.0), (45.0, 50.0), (60.0, 38.0))
#: Off-corridor rejoin target range (km/h): never a crawl — a stopped truck
#: cannot turn — easing down as the excursion gets deeper.
REJOIN_KMH = 30.0
REJOIN_MIN_KMH = 20.0


class FollowSpeedMixin(FollowDriverBase):
    """Speed target, rejoin/recovery caps and live vehicle tuning."""

    def _speed_kmh_estimate(self, now: float) -> float:
        """Best available speed for model lookups: OCR when fresh, else the track."""
        if self._speed_fresh(now):
            return self._speed_kmh
        return self._kmh(self.path.mv)

    def _yaw_rate_max(self, speed_kmh: float) -> float | None:
        """Grip-limited yaw authority at a speed (None when no profile is loaded).

        This is the physical ceiling used to reject localization glitches and
        to bound smoothing, so it excludes the fitted tracking gain: the truck's
        real rotation (up to ~28 deg/s under braking) must not be clipped.
        """
        if self.vehicle_model is None:
            return None
        lat_accel = (
            self.planner.lat_accel if self.planner is not None else self.nav_cfg.corner_lat_g * G
        )
        return cast(
            float | None,
            self.vehicle_model.yaw_rate_max_deg_s(
                speed_kmh, lat_accel_mps2=lat_accel, include_gain=False
            ),
        )

    def _route_target_kmh(self, mp: tuple[float, float]) -> float | None:
        """Planned corner/braking speed limit ahead (None when disabled)."""
        if self.planner is None:
            return None
        px_per_m = self._px_per_m_now()
        if px_per_m <= 0:
            return None
        return cast(
            float | None, self.planner.target_speed_kmh(mp, self.pts, self.path.idx, px_per_m)
        )

    def _speed_target(self, road_turn: float, plan_kmh: float | None) -> float:
        """Speed target in px/s: the planner caps cruise when it is enabled.

        The legacy vertex-angle heuristic applies the corner speed the moment
        any vertex enters its ~200 px horizon, which braked the whole approach
        to every waypoint; with the planner the baseline is cruise speed and
        the planned limit (distance- and brake-aware) does the capping.
        """
        if plan_kmh is not None:
            return cast(
                float,
                min(
                    self.speed_ctrl.calc_target_speed(0.0),
                    self.speed_ctrl.from_kmh(plan_kmh),
                ),
            )
        return cast(float, self.speed_ctrl.calc_target_speed(road_turn))

    def _rejoin_cap_debounced(
        self, xte_px: float, err: float, outside_outer: bool, now: float
    ) -> float | None:
        """Rejoin cap with an inside-corridor debounce.

        A single-frame bearing spike (|err| > 20 deg with xte just past the
        inner edge) used to drop the target and brake the truck on straights
        (2026-10-03 23:14 run). Inside the outer corridor the cap now needs a
        sustained misalignment past `REJOIN_XTE_FACTOR` x the inner edge;
        outside it stays immediate (a genuine excursion must slow now).
        """
        if outside_outer:
            self._rejoin_since = None
            return self._recovery_speed_cap_kmh(self._m(abs(xte_px)), err, True)
        xte_abs_m = self._m(abs(xte_px))
        active = abs(err) > REJOIN_ALIGN_DEG and xte_abs_m > self.xte_m * REJOIN_XTE_FACTOR
        if not active:
            self._rejoin_since = None
            return None
        if self._rejoin_since is None:
            self._rejoin_since = now
            return None
        if now - self._rejoin_since < REJOIN_DEBOUNCE_S:
            return None
        return self._recovery_speed_cap_kmh(xte_abs_m, err, False)

    def _recovery_speed_cap_kmh(
        self, xte_m: float, err: float, outside_outer: bool
    ) -> float | None:
        """Speed ceiling (km/h) while the car returns to the line, or None.

        The old rule capped the target to a crawl only once the car was outside
        the outer corridor and dropped the cap entirely the moment it was back
        inside — the truck either stopped (no steering authority at ~0 speed)
        or jumped to cruise while still ~25 deg off the line and oscillated.
        The cap now follows the deviation: deepest off the line -> lowest
        target, easing back to cruise only as the heading error closes.
        """
        if outside_outer:
            # Continuous from the outer edge: a marginal excursion (xte just
            # past the corridor) used to drop the target from cruise to 30 km/h
            # in a single step and demanded hard braking in the bend - with the
            # wheel already held that spun the truck (2026-10-03 02:19 run:
            # xte 6.4 m at 85 km/h -> SPACE + full lock -> 180 deg spin). The
            # cap now eases from the cruise speed at the edge to REJOIN_MIN
            # one corridor width deeper.
            over = min(1.0, max(0.0, (xte_m - self.xte_outer_m) / max(self.xte_outer_m, 1.0)))
            cap = self.speed_cap_kmh - over * (self.speed_cap_kmh - REJOIN_MIN_KMH)
            return max(self.nav_cfg.corner_min_kmh, cap)

        err_abs = abs(err)
        if err_abs <= REJOIN_ALIGN_DEG or xte_m <= self.xte_m:
            # Centered and merely aiming through a bend: no cap. The cap is
            # for actually returning to the line, not for any heading error.
            return None
        anchors = ((REJOIN_ALIGN_DEG, self.speed_cap_kmh), *REJOIN_ERR_KMH)
        cap = anchors[-1][1]
        for (e0, c0), (e1, c1) in zip(anchors, anchors[1:], strict=False):
            if err_abs <= e1:
                k = (err_abs - e0) / (e1 - e0)
                cap = c0 + (c1 - c0) * k
                break
        return min(cap, self.speed_cap_kmh)

    def apply_vehicle_tuning(self, cfg: NavigatorConfig) -> None:
        """Apply live vehicle/planner tuning changed in the UI."""
        if self.vehicle_model is not None and cfg.yaw_gain is not None:
            self.vehicle_model.yaw_gain = float(cfg.yaw_gain)
        if self.planner is not None:
            self.planner.lat_accel = max(0.1, cfg.corner_lat_g * G)
            self.planner.brake_decel = max(0.1, cfg.brake_g * G)
            self.planner.min_speed_kmh = max(0.0, cfg.corner_min_kmh)
            self.planner.lookahead_m = max(10.0, cfg.plan_ahead_m)
            self.planner.cut_m = max(1.0, cfg.corner_cut_m)
        self.xte_m = max(0.0, float(cfg.xte_m))
        self.xte_outer_m = max(self.xte_m, float(cfg.xte_outer_m))
        self.steer_look_s = max(0.4, float(cfg.steer_look_s))
        self.path.xte_m = self.xte_m
        self.path.xte_outer_m = self.xte_outer_m
        self.path.steer_look_s = self.steer_look_s
        self.speed_ctrl.corner_min_kmh = max(0.0, float(cfg.corner_min_kmh))
        self.speed_ctrl.corner_max_kmh = max(
            self.speed_ctrl.corner_min_kmh, float(cfg.corner_max_kmh)
        )
        self.steer_ctrl.settle_t = max(0.1, min(2.0, float(cfg.settle_s)))
        self.steer_ctrl.ant_s = max(0.0, min(1.0, float(cfg.steer_lead_s)))
        self.steer_lead_s = self.steer_ctrl.ant_s
        self.skip_ahead_m = max(0.0, float(cfg.skip_ahead_m))
        self.path.skip_ahead_m = self.skip_ahead_m
