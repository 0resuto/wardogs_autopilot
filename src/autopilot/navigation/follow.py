"""Autopilot route follower thread for WARDOGS.

Coordinates localization poses, route tracking, speed control, steering impulses,
and Arduino keyboard driver injection.

The per-domain decisions live in mixins that keep each responsibility in its
own module: `FollowHeadingMixin` (heading source, smoothing, yaw-rate gate),
`FollowRecoveryMixin` (stuck/escape watchdog, spin recovery), `FollowSpeedMixin`
(speed target, rejoin/recovery caps, live tuning) and `FollowTickMixin` (frame
ingest, route entry, driving and final-stop ticks). The constants are
re-exported here so existing imports keep working.
"""

from __future__ import annotations

import hashlib
import math
import random
import threading
import time
from collections import deque
from collections.abc import Sequence
from typing import Any, cast

from ..common.config import NavigatorConfig
from ..common.log import get_logger
from .follow_heading import (
    GATE_LAT_ACCEL_BRAKE_MPS2,
    GATE_LAT_ACCEL_COAST_MPS2,
    LOCKOUT_MAX_KMH,
    MAX_POSE_YAW_DEG_S,
    MH_MAX_AGE_S,
    POSE_BLIND_S,
    FollowHeadingMixin,
)
from .follow_recovery import (
    ESCAPE_ERR_DEG,
    ESCAPE_MAX_REVERSES,
    ESCAPE_REVERSE_AFTER_S,
    ESCAPE_REVERSE_DUR_S,
    ESCAPE_SPEED_KMH,
    GHOST_MARGIN_PX_S,
    SPIN_ERR_DEG,
    SPIN_RECOVER_KMH,
    STUCK_MIN_PROGRESS_M,
    STUCK_WINDOW_S,
    FollowRecoveryMixin,
)
from .follow_speed import (
    REJOIN_ALIGN_DEG,
    REJOIN_DEBOUNCE_S,
    REJOIN_ERR_KMH,
    REJOIN_KMH,
    REJOIN_MIN_KMH,
    REJOIN_XTE_FACTOR,
    FollowSpeedMixin,
)
from .follow_tick import FollowTickMixin
from .path_tracker import PathTracker
from .speed_controller import SpeedController
from .speed_profile import G, RouteSpeedPlanner
from .steering_controller import SteeringController, wrap180  # noqa: F401
from .stop_logic import FinalStopMixin
from .telemetry import NavTelemetryLogger
from .vehicle_model import VehicleModel

logger = get_logger("follow")

__all__ = [
    "ESCAPE_ERR_DEG",
    "ESCAPE_MAX_REVERSES",
    "ESCAPE_REVERSE_AFTER_S",
    "ESCAPE_REVERSE_DUR_S",
    "ESCAPE_SPEED_KMH",
    "GATE_LAT_ACCEL_BRAKE_MPS2",
    "GATE_LAT_ACCEL_COAST_MPS2",
    "GHOST_MARGIN_PX_S",
    "LOCKOUT_MAX_KMH",
    "MAX_POSE_YAW_DEG_S",
    "MH_MAX_AGE_S",
    "POSE_BLIND_S",
    "REJOIN_ALIGN_DEG",
    "REJOIN_DEBOUNCE_S",
    "REJOIN_ERR_KMH",
    "REJOIN_KMH",
    "REJOIN_MIN_KMH",
    "REJOIN_XTE_FACTOR",
    "SPIN_ERR_DEG",
    "SPIN_RECOVER_KMH",
    "STUCK_MIN_PROGRESS_M",
    "STUCK_WINDOW_S",
    "FollowDriver",
    "config_hash",
]


def config_hash(path: str | None) -> str:
    """Short hash of the config file (provenance for the run telemetry)."""
    if not path:
        return "none"
    try:
        with open(path, "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()[:10]
    except OSError:
        return "none"


class FollowDriver(
    FinalStopMixin,
    FollowHeadingMixin,
    FollowRecoveryMixin,
    FollowSpeedMixin,
    FollowTickMixin,
    threading.Thread,
):
    """Route-following background driver thread.

    Takes a LiveLocator and a list of route points, computes target bearing
    and speed, steers via pulse impulses, and injects keys into the key driver.
    """

    def __init__(
        self,
        loc: Any,
        pts: Sequence[tuple[float, float]],
        arrive_r: float | None = None,
        dead: float | None = None,
        poll: float | None = None,
        kb: Any = None,
        brake_d: float | None = None,
        dead_off: float | None = None,
        speed_cap_kmh: float | None = None,
        xte_m: float | None = None,
        debug: bool | None = None,
        turn_deg: float | None = None,
        hold_max: float | None = None,
        stop_speed_kmh: float | None = None,
        stop_min_px_s: float | None = None,
        stop_confirm_s: float | None = None,
        stop_hold: float | None = None,
        stop_timeout: float | None = None,
        vehicle_model: Any = None,
        px_per_m: float | None = None,
        nav_cfg: NavigatorConfig | dict[str, Any] | None = None,
        config_path: str | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self._config_hash = config_hash(config_path)
        if isinstance(nav_cfg, dict):
            try:
                self.nav_cfg = NavigatorConfig(**nav_cfg)
            except Exception:
                self.nav_cfg = NavigatorConfig()
        elif isinstance(nav_cfg, NavigatorConfig):
            self.nav_cfg = nav_cfg
        else:
            self.nav_cfg = NavigatorConfig()

        self.loc = loc
        self.pts = list(pts)
        self.arrive_r = float(arrive_r if arrive_r is not None else self.nav_cfg.arrive_r)
        base_dead = dead if dead is not None else self.nav_cfg.dead
        self.dead = max(float(base_dead), 6.0)
        self.poll = float(poll if poll is not None else self.nav_cfg.poll)
        self.brake_d = float(brake_d if brake_d is not None else self.nav_cfg.brake_d)
        cfg_dead_off = dead_off if dead_off is not None else self.nav_cfg.dead_off
        self.dead_off = max(
            float(cfg_dead_off if cfg_dead_off is not None else self.dead * 0.3), 2.0
        )
        self.speed_cap_kmh = float(
            speed_cap_kmh if speed_cap_kmh is not None else self.nav_cfg.speed_cap_kmh
        )
        self.xte_m = float(xte_m if xte_m is not None else self.nav_cfg.xte_m)
        self.xte_outer_m = max(self.xte_m, float(self.nav_cfg.xte_outer_m))
        self.steer_look_s = float(self.nav_cfg.steer_look_s)
        self.steer_lead_s = float(self.nav_cfg.steer_lead_s)
        self.skip_ahead_m = float(self.nav_cfg.skip_ahead_m)
        self.dbg = bool(debug if debug is not None else self.nav_cfg.debug)
        self.stop_speed_kmh = float(
            stop_speed_kmh if stop_speed_kmh is not None else self.nav_cfg.stop_speed_kmh
        )
        self.stop_min_px_s = float(
            stop_min_px_s if stop_min_px_s is not None else self.nav_cfg.stop_min_px_s
        )
        self.stop_confirm_s = float(
            stop_confirm_s if stop_confirm_s is not None else self.nav_cfg.stop_confirm_s
        )
        self.stop_hold = float(stop_hold if stop_hold is not None else self.nav_cfg.stop_hold)
        self.stop_timeout = float(
            stop_timeout if stop_timeout is not None else self.nav_cfg.stop_timeout
        )
        self.kb = kb
        self.vehicle_model = vehicle_model
        if self.vehicle_model is None and self.nav_cfg.vehicle_profile:
            try:
                self.vehicle_model = VehicleModel.load(self.nav_cfg.vehicle_profile)
                logger.info(
                    "[nav] vehicle profile %s loaded (%s)",
                    self.nav_cfg.vehicle_profile,
                    self.vehicle_model.name,
                )
            except (OSError, ValueError, KeyError) as exc:
                logger.warning(
                    "[nav] vehicle profile %r not loaded: %s",
                    self.nav_cfg.vehicle_profile,
                    exc,
                )
        if self.vehicle_model is not None and self.nav_cfg.yaw_gain is not None:
            self.vehicle_model.yaw_gain = float(self.nav_cfg.yaw_gain)

        # Sub-controllers
        self.planner = (
            RouteSpeedPlanner(
                lat_accel_mps2=self.nav_cfg.corner_lat_g * G,
                brake_decel_mps2=self.nav_cfg.brake_g * G,
                min_speed_kmh=self.nav_cfg.corner_min_kmh,
                lookahead_m=self.nav_cfg.plan_ahead_m,
                cut_m=self.nav_cfg.corner_cut_m,
            )
            if self.nav_cfg.speed_profile
            else None
        )
        self.path = PathTracker(
            self.pts,
            arrive_r=self.arrive_r,
            xte_m=self.xte_m,
            xte_outer_m=self.xte_outer_m,
            steer_look_s=self.steer_look_s,
            skip_ahead_m=self.skip_ahead_m,
        )
        self.speed_ctrl = SpeedController(
            speed_cap_kmh=self.speed_cap_kmh,
            brake_d=self.brake_d,
            corner_min_kmh=self.nav_cfg.corner_min_kmh,
            corner_max_kmh=self.nav_cfg.corner_max_kmh,
            px_per_m=float(px_per_m or 0.0),
        )
        self.steer_ctrl = SteeringController(
            dead=self.dead,
            dead_off=self.dead_off,
            settle_t=self.nav_cfg.settle_s,
            ant_s=self.steer_lead_s,
            turn_deg=(turn_deg if turn_deg is not None else self.nav_cfg.turn_deg),
            hold_max=(hold_max if hold_max is not None else self.nav_cfg.hold_max),
        )
        self.telemetry = NavTelemetryLogger(dbg_target=self.dbg)

        # Public state for UI polling
        self.state = "idle"
        self.last: dict[str, Any] = dict(
            idx=0, dist=0.0, bearing=0.0, err=0.0, heading=0.0, turn=0.0, speed=0.0
        )
        self.err: Exception | None = None
        self.speed = 0.0

        self._last_mp: tuple[float, float] | None = None
        self._last_t = 0.0
        self._last_measured_t: float | None = None
        self._last_speed_t: float | None = None
        self._speed_kmh = 0.0
        self._heading: float | None = None
        self._last_heading_t = 0.0
        self._th_hist: deque[tuple[float, float]] = deque(maxlen=8)
        self._heading_rejects = 0
        self._blind = False
        self._rejoin_since: float | None = None
        self._stuck_t0: float | None = None
        self._stuck_dist = 0.0
        self._stuck_idx = -1
        self._stuck_since: float | None = None
        self._stuck_active = False
        self._stuck_reverses = 0
        self._escape_until = 0.0
        self._escape_steer = 0
        self._lost = False
        self._route_snapped = False
        self._dbg_n = 0
        self._stop_ev = threading.Event()
        self._final_stop = False
        self._stop_s_t: float | None = None
        self._final_t0: float | None = None
        self._kb_closed = False

    @property
    def idx(self) -> int:
        return cast(int, self.path.idx)

    @idx.setter
    def idx(self, val: int) -> None:
        self.path.idx = val

    # Backward-compatible property facades
    @property
    def _samples(self) -> list[tuple[float, float, float]]:
        return cast(list[tuple[float, float, float]], self.path.samples)

    @_samples.setter
    def _samples(self, val: list[tuple[float, float, float]]) -> None:
        self.path._samples = val

    @property
    def _mv(self) -> float:
        return cast(float, self.path.mv)

    @property
    def _mh(self) -> float | None:
        return cast(float | None, self.path.mh)

    @property
    def _mh_t(self) -> float:
        return cast(float, self.path.mh_t)

    @property
    def _px_per_m(self) -> float:
        return cast(float, self.speed_ctrl._px_per_m)

    @property
    def _vmax_px(self) -> float:
        return cast(float, self.speed_ctrl._vmax_px)

    @property
    def _braking(self) -> bool:
        return cast(bool, self.speed_ctrl.is_braking)

    def stop(self) -> None:
        """Signal thread to stop, release all held keys, and close the key driver."""
        self._stop_ev.set()
        try:
            if self.kb is not None:
                self.kb.release_all()
        except OSError:
            pass
        self.telemetry.close()
        if self.is_alive() and self is not threading.current_thread():
            self.join(timeout=1.0)
        self._close_kb()

    def _close_kb(self) -> None:
        """Close the key driver's serial port exactly once (never raises)."""
        if self._kb_closed:
            return
        self._kb_closed = True
        close = getattr(self.kb, "close", None)
        if callable(close):
            try:
                close()
            except OSError:
                pass

    def _px_per_m_now(self) -> float:
        return cast(float, self.speed_ctrl.px_per_m_now())

    def _kmh(self, px_s: float) -> float:
        return cast(float, self.speed_ctrl.to_kmh(px_s))

    def _m(self, d_px: float) -> float:
        return cast(float, self.speed_ctrl.to_meters(d_px))

    def _push_pose(self, ts: float, x: float, y: float) -> bool:
        added: bool = self.path.push_pose(ts, x, y)
        if added:
            ocr = self._speed_kmh if self._speed_fresh(ts) else None
            self.speed_ctrl.update_scale(self.path.mv, ocr_kmh=ocr)
        return added

    def _dbg_tick(self, row: dict[str, Any]) -> None:
        self.telemetry.tick(row, self.pts, self._get_telemetry_params())

    def _wait(self, base: float) -> None:
        self._stop_ev.wait(base * random.uniform(0.75, 1.35))

    def _rel(self, state: str) -> None:
        try:
            if self.kb is not None:
                self.kb.release_all()
        except OSError:
            pass
        self.state = state

    def _update_speed(self, now: float, mp: tuple[float, float]) -> None:
        """Smoothed instantaneous speed estimate from successive poses."""
        prev = self._last_mp
        self._last_mp = (float(mp[0]), float(mp[1]))
        if prev is not None and self._last_t:
            dtp = max(now - self._last_t, 1e-3)
            inst = math.hypot(mp[0] - prev[0], mp[1] - prev[1]) / dtp
            self.speed = min(400.0, self.speed * 0.6 + inst * 0.4)
        else:
            self.speed = 0.0
        self._last_t = now

    def _get_telemetry_params(self) -> dict[str, Any]:
        return dict(
            config_hash=self._config_hash,
            arrive_r=self.arrive_r,
            dead=self.dead,
            dead_off=self.dead_off,
            brake_d=self.brake_d,
            settle_t=self.steer_ctrl.settle_t,
            imp_k=self.steer_ctrl.imp_k,
            w_est=self.steer_ctrl.w_est,
            t_min=self.steer_ctrl.t_min,
            t_max=self.steer_ctrl.t_max,
            turn_deg=self.steer_ctrl.turn_deg,
            hold_max=self.steer_ctrl.hold_max,
            speed_cap_kmh=self.speed_cap_kmh,
            v_cruise=self.speed_ctrl.v_cruise,
            xte_m=self.xte_m,
            xte_outer_m=self.xte_outer_m,
            steer_look_s=self.path.steer_look_s,
            settle_s=self.steer_ctrl.settle_t,
            corner_max_kmh=self.speed_ctrl.corner_max_kmh,
            skip_ahead_m=self.path.skip_ahead_m,
            stop_speed_kmh=self.stop_speed_kmh,
            stop_min_px_s=self.stop_min_px_s,
            stop_confirm_s=self.stop_confirm_s,
            stop_hold=self.stop_hold,
            stop_timeout=self.stop_timeout,
            vehicle=self.vehicle_model.vehicle_id if self.vehicle_model else None,
            speed_profile=self.nav_cfg.speed_profile,
            corner_lat_g=self.nav_cfg.corner_lat_g,
            brake_g=self.nav_cfg.brake_g,
            corner_min_kmh=self.nav_cfg.corner_min_kmh,
            plan_ahead_m=self.nav_cfg.plan_ahead_m,
        )

    def run(self) -> None:
        """Main navigation control loop."""
        try:
            while not self._stop_ev.is_set():
                now = time.time()
                it = getattr(self.loc, "latest", None)
                new_sample, keep_going = self._ingest(now, it)
                if not keep_going:
                    continue

                # Blind mode: the measured pose is too old to drive on. Keys
                # are released and the truck coasts; driving on the frozen pose
                # chased a phantom the moment the delayed pose arrived. The
                # final stop is exempt: there a fresh speedometer reading is
                # the ground truth, and its own state machine handles staleness.
                if not self._final_stop and self._pose_blind(now):
                    if not self._blind:
                        self._blind = True
                        measured = self._last_measured_t
                        self._dbg_tick(
                            dict(
                                kind="blind",
                                t=round(now, 4),
                                sa=round(now - measured, 2) if measured is not None else -1.0,
                            )
                        )
                    self._rel("wait_pose")
                    self._wait(0.05)
                    continue
                self._blind = False

                if not self.path.clean_stale_samples(now, max_age=1.5):
                    self._rel("wait_pose")
                    self._wait(0.2)
                    continue

                mp = self.path.pose_at(now)
                if mp is None:
                    self._rel("wait_pose")
                    self._wait(0.2)
                    continue

                pose = it.get("pose") if it else None
                if pose is None:
                    self._rel("wait_pose")
                    self._wait(0.3)
                    continue

                course = (
                    self._heading
                    if self._heading is not None
                    else (float(pose["th"]) if pose.get("th") is not None else None)
                )

                self._enter_route(mp, course)
                self._maybe_reacquire(mp, course, now)

                # Advance waypoints
                final_seg = len(self.pts) > 1 and self.path.idx >= len(self.pts) - 1
                tx, ty, dist, arrived = self.path.advance_waypoint(mp)
                if arrived and not final_seg:
                    self._rel("arrived")
                    self._wait(0.3)
                    continue

                if (
                    final_seg
                    and not self._final_stop
                    and (arrived or dist < self._final_brake_dist())
                ):
                    self._begin_final_stop(now, dist)

                if self._final_stop:
                    self._tick_final_stop(now, it, mp, dist, new_sample)
                    continue

                self._drive_tick(now, it, pose, mp, tx, ty, dist, new_sample)
        finally:
            self.telemetry.close()
            try:
                if self.kb is not None:
                    self.kb.release_all()
            except OSError:
                pass
            self._close_kb()
