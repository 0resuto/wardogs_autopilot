"""Shared interface for the follow-driver mixins (annotations and stubs only).

FollowDriver composes the heading, recovery, speed and tick mixins; this base
carries the attributes and the few cross-mixin method signatures so mypy can
check each mixin on its own. The concrete implementations live in the mixins
and in FollowDriver, and always precede this class in the MRO.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

from ..common.config import NavigatorConfig


class FollowDriverBase:
    """Attributes and cross-mixin signatures shared by the follow mixins."""

    loc: Any
    pts: list[tuple[float, float]]
    nav_cfg: NavigatorConfig
    arrive_r: float
    dead: float
    dead_off: float
    poll: float
    brake_d: float
    speed_cap_kmh: float
    xte_m: float
    xte_outer_m: float
    steer_look_s: float
    steer_lead_s: float
    skip_ahead_m: float
    dbg: bool
    stop_speed_kmh: float
    stop_min_px_s: float
    stop_confirm_s: float
    stop_hold: float
    stop_timeout: float
    kb: Any
    vehicle_model: Any
    planner: Any
    path: Any
    speed_ctrl: Any
    steer_ctrl: Any
    telemetry: Any
    state: str
    last: dict[str, Any]
    err: Exception | None
    speed: float
    _config_hash: str
    _last_mp: tuple[float, float] | None
    _last_t: float
    _last_measured_t: float | None
    _last_speed_t: float | None
    _speed_kmh: float
    _heading: float | None
    _last_heading_t: float
    _th_hist: deque[tuple[float, float]]
    _heading_rejects: int
    _blind: bool
    _rejoin_since: float | None
    _stuck_t0: float | None
    _stuck_dist: float
    _stuck_idx: int
    _stuck_since: float | None
    _stuck_active: bool
    _stuck_reverses: int
    _escape_until: float
    _escape_steer: int
    _lost: bool
    _route_snapped: bool
    _dbg_n: int
    _stop_ev: threading.Event
    _final_stop: bool
    _stop_s_t: float | None
    _final_t0: float | None
    _kb_closed: bool

    def _rel(self, state: str) -> None: ...
    def _wait(self, base: float) -> None: ...
    def _dbg_tick(self, row: dict[str, Any]) -> None: ...
    def _update_speed(self, now: float, mp: tuple[float, float]) -> None: ...
    def _finish(self) -> None: ...

    def _m(self, d_px: float) -> float:
        raise NotImplementedError

    def _kmh(self, px_s: float) -> float:
        raise NotImplementedError

    def _px_per_m_now(self) -> float:
        raise NotImplementedError

    def _push_pose(self, ts: float, x: float, y: float) -> bool:
        raise NotImplementedError

    def _speed_fresh(self, now: float) -> bool:
        raise NotImplementedError

    def _stop_state(self, now: float) -> str:
        raise NotImplementedError

    def _smooth_heading(self, src: float, now: float, yaw_max: float | None) -> float:
        raise NotImplementedError

    def _heading_source(
        self, pose: dict[str, Any], now: float
    ) -> tuple[float, str, float | None, bool]:
        raise NotImplementedError

    def _heading_rate_ok(self, ts: float, th: float, now: float) -> bool:
        raise NotImplementedError

    def _heading_acceptable(self, ts: float, th: float, now: float) -> bool:
        raise NotImplementedError

    def _pose_blind(self, now: float) -> bool:
        raise NotImplementedError

    def _tick_stuck(
        self,
        now: float,
        mp: tuple[float, float],
        err: float,
        xte: float,
        dist: float,
        idx: int,
    ) -> bool:
        raise NotImplementedError

    def _spin_recovery_override(self, tgt_spd: float, err: float) -> tuple[bool, float]:
        raise NotImplementedError

    def _speed_kmh_estimate(self, now: float) -> float:
        raise NotImplementedError

    def _yaw_rate_max(self, speed_kmh: float) -> float | None:
        raise NotImplementedError

    def _route_target_kmh(self, mp: tuple[float, float]) -> float | None:
        raise NotImplementedError

    def _speed_target(self, road_turn: float, plan_kmh: float | None) -> float:
        raise NotImplementedError

    def _rejoin_cap_debounced(
        self, xte_px: float, err: float, outside_outer: bool, now: float
    ) -> float | None:
        raise NotImplementedError

    def _recovery_speed_cap_kmh(
        self, xte_m: float, err: float, outside_outer: bool
    ) -> float | None:
        raise NotImplementedError
