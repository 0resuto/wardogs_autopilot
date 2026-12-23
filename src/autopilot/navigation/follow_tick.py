"""Per-tick ingest and driving mixin for the follow driver.

Holds the frame ingest (OCR speed, ghost/lost/yaw-rate checks), route entry and
re-acquisition, the final-stop braking tick and the normal driving tick that
computes steering, throttle/brake keys and per-tick telemetry. The state lives
on FollowDriver.
"""

from __future__ import annotations

import math
from typing import Any

from ..common.log import get_logger
from .follow_base import FollowDriverBase
from .follow_recovery import ESCAPE_SPEED_KMH, GHOST_MARGIN_PX_S
from .steering_controller import wrap180

logger = get_logger("follow")


class FollowTickMixin(FollowDriverBase):
    """Frame ingest, route entry and the driving/final-stop ticks."""

    def _ingest(self, now: float, it: Any) -> tuple[bool, bool]:
        """Update OCR speed and the pose track from the latest locator frame.

        Returns (new_sample, keep_going): keep_going is False when a ghost pose
        was detected, so the caller should wait instead of driving.
        """
        if it is None:
            return False, True
        ts = it.get("ts", now)
        speed_ok = bool(it.get("speed_ok", False))
        speed_kmh = it.get("speed_kmh")
        if speed_ok and speed_kmh is not None:
            self._speed_kmh = float(speed_kmh)
            self._last_speed_t = ts
        # good=True marks a MEASURED pose; held (frozen) poses of a capture void
        # keep the last position with good=False. Held poses are only used for
        # aiming: feeding them to the track would fake a zero speed and a false
        # full stop.
        mpx = it.get("map_px")
        if mpx is None or not bool(it.get("good", False)):
            return False, True
        x, y = float(mpx[0]), float(mpx[1])
        self._last_measured_t = ts
        # Ghost pose detection
        if self.path.samples and ts > self.path.samples[-1][0]:
            lt, lx, ly = self.path.samples[-1]
            dts = ts - lt
            d = math.hypot(x - lx, y - ly)
            if dts > 1e-3 and d / dts > self.path.lost_limit() + GHOST_MARGIN_PX_S:
                self._lost = True
                self._dbg_tick(
                    dict(
                        kind="lost",
                        t=now,
                        sa=round(now - lt, 2),
                        d=round(self._m(d), 1),
                        v_claim=round(d / dts, 1),
                    )
                )
                self._rel("lost")
                self._wait(0.25)
                return False, False
        # Heading continuity: a wrong re-acquisition after a tracking gap
        # publishes a coherent-looking but rotated track. The yaw rate implied
        # by the new measurement is checked before the sample is accepted.
        th_new = None
        pose_d = it.get("pose")
        if isinstance(pose_d, dict) and pose_d.get("th") is not None:
            th_new = float(pose_d["th"]) % 360.0
            if not self._heading_acceptable(ts, th_new, now):
                self._lost = True
                self._dbg_tick(
                    dict(
                        kind="lost",
                        t=now,
                        sa=round(now - self.path.samples[-1][0], 2) if self.path.samples else -1.0,
                        d=-1.0,
                        v_claim="heading_rate",
                    )
                )
                self._rel("lost")
                self._wait(0.25)
                return False, False
        new_sample = self._push_pose(ts, x, y)
        if new_sample:
            self._lost = False
            if th_new is not None:
                self._th_hist.append((ts, th_new))
        return new_sample, True

    def _enter_route(self, mp: tuple[float, float], course: float | None) -> None:
        """Route entry, once per run: engage at the nearest point instead of
        U-turning back to pts[0] when F6 is pressed mid-route."""
        if self._route_snapped:
            return
        self.path.snap_to_nearest(mp, course_deg=course)
        self._route_snapped = True
        px, py = self.pts[self.path.idx]
        logger.info(
            "[nav] route entry at point %d/%d (dist=%.0fm)",
            self.path.idx + 1,
            len(self.pts),
            self._m(math.hypot(px - mp[0], py - mp[1])),
        )

    def _maybe_reacquire(self, mp: tuple[float, float], course: float | None, now: float) -> None:
        """Forward re-acquisition after an excursion (outside the outer corridor
        only): jump the index to the nearest route point ahead instead of
        chasing a stale one."""
        if self.path.maybe_reacquire(mp, self._px_per_m_now(), course, now):
            logger.info(
                "[nav] re-acquired route at point %d/%d",
                self.path.idx + 1,
                len(self.pts),
            )
            self._dbg_tick(dict(kind="reacquire", t=round(now, 4), idx=self.path.idx))

    def _begin_final_stop(self, now: float, dist: float) -> None:
        """Enter the full-stop phase at the final waypoint."""
        self._final_stop = True
        self._final_t0 = now
        self._stop_s_t = None
        logger.info(
            "[nav] final waypoint %d in stop range (dist=%.0fm) sv=%.0fpx/s mv=%.0fpx/s",
            self.path.idx,
            self._m(dist),
            self.speed,
            self.path.mv,
        )

    def _tick_final_stop(
        self, now: float, it: Any, mp: tuple[float, float], dist: float, new_sample: bool
    ) -> None:
        """Brake with SPACE down to a full stop, then disable the autopilot.

        Reaching the arrival radius must trigger the stop as well: otherwise
        the waypoint index runs past the last point and the segment math
        (calc_xte_and_bearing) indexes out of range.
        """
        self._update_speed(now, mp)
        stop_state = self._stop_state(now)
        if stop_state != "braking":
            if stop_state == "timeout":
                pose_age = (
                    now - self._last_measured_t if self._last_measured_t is not None else -1.0
                )
                logger.warning(
                    "[nav] final stop timeout after %.1fs "
                    "(last measured pose %.1fs ago) — releasing keys",
                    self.stop_timeout,
                    pose_age,
                )
            self._finish()
            return
        self._rel("final_stop")
        try:
            if self.kb is not None:
                self.kb.set_state({"SPACE": True})
        except OSError as exc:
            self.err = exc
            self.state = "key_error"
            self._wait(0.3)
            return
        self.steer_ctrl.force_release(now, self.path.mh_t)
        self.err = None
        if self.dbg:
            self._dbg_tick(
                dict(
                    t=round(now, 4),
                    tick=self._dbg_n,
                    kind="final_stop",
                    pose_age=round(now - float(it["ts"]), 3) if it else 0.0,
                    sample_age=round(now - self.path.samples[-1][0], 3),
                    new_sample=bool(new_sample),
                    mode="S",
                    mv=round(self.path.mv, 1),
                    heading=round(self._heading or 0.0, 2),
                    speed=round(self.speed, 1),
                    ocr=round(self._speed_kmh, 1) if self._speed_fresh(now) else None,
                    dist=round(dist, 1),
                    keys="SPACE",
                    idx=self.path.idx,
                )
            )
        if self._dbg_n % 5 == 0:
            logger.info(
                "[nav] final-stop braking sv=%.1fpx/s mv=%.1fpx/s dist=%.0fm%s",
                self.speed,
                self.path.mv,
                self._m(dist),
                f" ocr={self._speed_kmh:.0f}km/h" if self._speed_fresh(now) else "",
            )
        self._dbg_n += 1
        self.last = dict(
            idx=self.path.idx,
            dist=dist,
            bearing=0.0,
            err=0.0,
            heading=self._heading or 0.0,
            turn=0.0,
            speed=self.speed,
        )
        self.state = "final_stop"
        self._wait(self.poll)

    def _drive_tick(
        self,
        now: float,
        it: Any,
        pose: dict[str, Any],
        mp: tuple[float, float],
        tx: float,
        ty: float,
        dist: float,
        new_sample: bool,
    ) -> None:
        """Normal driving tick: speed/heading estimation, steering and keys."""
        # Speed estimation from successive positions
        self._update_speed(now, mp)

        # Cross-track error & pure pursuit bearing (now enables the centering trend)
        xte, xte_lim, bearing = self.path.calc_xte_and_bearing(mp, self._px_per_m_now(), now=now)

        # Heading calculation & smoothing: the motion course only while it is
        # genuinely fresh, otherwise the measured map heading (accurate at low
        # speed, where the motion course freezes).
        heading_src, head_src, mh_age, mh_on = self._heading_source(pose, now)

        # Steering state machine (speed-dependent yaw authority)
        yaw_max = self._yaw_rate_max(self._speed_kmh_estimate(now))
        heading = self._smooth_heading(heading_src, now, yaw_max)
        err = wrap180(bearing - heading)

        # Stuck/escape watchdog: a truck crawling at a big error cannot turn
        stuck = self._tick_stuck(now, mp, err, xte, dist, self.path.idx)
        reversing = now < self._escape_until

        # Road geometry angles
        turn_angle, road_turn = self.path.calc_road_turn(heading)
        plan_kmh = self._route_target_kmh(mp)
        tgt_spd = self._speed_target(road_turn, plan_kmh)
        outside_outer = abs(xte) > self.xte_outer_m * self._px_per_m_now()
        rejoin_cap = self._rejoin_cap_debounced(xte, err, outside_outer, now)
        if rejoin_cap is not None:
            # Returning to the line: cap the speed progressively instead of
            # the old binary crawl-outside / cruise-inside switch.
            tgt_spd = min(tgt_spd, self.speed_ctrl.from_kmh(rejoin_cap))

        # Centering urgency (0 at the inner edge, 1 at the outer edge): the
        # wheel amplitude and cadence scale continuously with it, so a long
        # bend is held by firmer/more frequent taps instead of running to the
        # wall and braking.
        xte_abs_m = self._m(abs(xte))
        span = max(self.xte_outer_m - self.xte_m, 0.1)
        center_urgency = (
            1.0 if outside_outer else max(0.0, min(1.0, (xte_abs_m - self.xte_m) / span))
        )
        spin, tgt_spd = self._spin_recovery_override(tgt_spd, err)
        if spin:
            rejoin_cap = None
        if stuck and not spin:
            # stalled off-route: give it yaw authority instead of the crawl
            rejoin_cap = None
            tgt_spd = max(tgt_spd, self.speed_ctrl.from_kmh(ESCAPE_SPEED_KMH))

        # Age of the last MEASURED pose: the tracker republishes a
        # frozen position with a fresh frame timestamp during a capture
        # void, so the frame age alone cannot gate the wheel.
        steer_pose_age = (
            (now - self._last_measured_t) if self._last_measured_t is not None else None
        )
        raw_heading = float(pose["th"]) % 360.0 if pose.get("th") is not None else None
        steer_action = self.steer_ctrl.step(
            now,
            err,
            heading,
            self.path.mh,
            self.path.mh_t,
            yaw_rate_max=yaw_max,
            fresh_sample=bool(new_sample),
            pose_age=steer_pose_age,
            mv_mps=self._m(self.path.mv),
            heading_meas=raw_heading,
            # The speed controller latches its last decision; the wheels on the
            # ground still reflect it while this tick decides the new keys.
            braking=bool(self.speed_ctrl.is_braking),
            center_urgency=center_urgency,
            recovery=spin,
            curve=road_turn,
        )
        keys: dict[str, bool] = {}
        gas_w = brake_space = False
        if reversing:
            # escape manoeuvre: back out of the stall with the opposite lock
            keys["S"] = True
            if self._escape_steer == 1:
                keys["D"] = True
            elif self._escape_steer == -1:
                keys["A"] = True
        else:
            if steer_action == 1:
                keys["D"] = True
            elif steer_action == -1:
                keys["A"] = True

            # Throttle and braking evaluation
            gas_w, brake_space = self.speed_ctrl.decide_throttle_and_brake(
                mv=self.path.mv,
                tgt_spd=tgt_spd,
                steer=self.steer_ctrl.steer,
                micro=self.steer_ctrl.micro,
                road_turn=road_turn,
                turn_min=10.0,
                xte=xte,
                xte_lim=xte_lim,
                hold_window=rejoin_cap is None,
                err=err,
            )

            if brake_space:
                # Keep A/D: dropping the wheel here left the vehicle unable
                # to catch a slide until it slowed down to the target.
                keys["SPACE"] = True
            elif gas_w:
                keys["W"] = True

        if self._dbg_n % 5 == 0:
            logger.info(
                "[nav] mp=%.0f,%.0f goal=%d (%.0f,%.0f) dist=%.0fm "
                "bearing=%.1f heading=%.1f err=%.1f xte=%.1fm "
                "turn=%.0f tgt=%.0fkm/h spar=%.0fkm/h(%.0f) "
                "keys=%s th=%s%s",
                mp[0],
                mp[1],
                self.path.idx,
                tx,
                ty,
                self._m(dist),
                bearing,
                heading,
                err,
                self._m(abs(xte)),
                turn_angle,
                self._kmh(tgt_spd),
                self._kmh(self.path.mv),
                self.path.mv,
                "".join(k for k in ("W", "A", "D", "SPACE") if keys.get(k)),
                head_src,
                f" ocr={self._speed_kmh:.0f}km/h" if self._speed_fresh(now) else "",
            )

        self._dbg_n += 1
        try:
            if self.kb is not None:
                self.kb.set_state(keys)
        except OSError as exc:
            self.err = exc
            self.state = "key_error"
            self._wait(0.3)
            return

        self.err = None
        if self.dbg:
            self._dbg_tick(
                dict(
                    t=round(now, 4),
                    tick=self._dbg_n,
                    x=round(mp[0], 1),
                    y=round(mp[1], 1),
                    pose_age=round(now - float(it["ts"]), 3) if it else 0.0,
                    sample_age=round(now - self.path.samples[-1][0], 3),
                    new_sample=bool(new_sample),
                    fresh=bool(new_sample),
                    mode="M" if mh_on else "S",
                    head_src=head_src,
                    mv=round(self.path.mv, 1),
                    mh=round(self.path.mh, 1) if self.path.mh is not None else None,
                    mh_age=round(mh_age, 3) if mh_age is not None else None,
                    heading=round(heading, 2),
                    bearing=round(bearing, 2),
                    err=round(err, 2),
                    turn=round(turn_angle, 1),
                    roadT=round(road_turn, 1),
                    tgt=round(tgt_spd, 1),
                    dist=round(dist, 1),
                    xte=round(abs(xte), 1),
                    xte_m=round(self._m(abs(xte)), 1),
                    speed=round(self.speed, 1),
                    ocr=round(self._speed_kmh, 1) if self._speed_fresh(now) else None,
                    v=round(self.path.mv, 1),
                    pxm=round(self._px_per_m_now(), 3),
                    good=bool(it.get("good", False)) if it else False,
                    th_raw=round(float(pose["th"]), 2) if pose else None,
                    yaw_max=round(yaw_max, 1) if yaw_max else None,
                    plan_kmh=round(plan_kmh, 1) if plan_kmh is not None else None,
                    rejoin=round(rejoin_cap, 1) if rejoin_cap is not None else None,
                    ang=round(self.steer_ctrl.ang, 2),
                    lead=round(self.steer_ctrl.last_lead, 1),
                    steer=self.steer_ctrl.steer,
                    micro=self.steer_ctrl.micro,
                    hold=bool(self.steer_ctrl.hold),
                    hold_left=round(max(0.0, self.steer_ctrl.imp_end - now), 2),
                    settle=round(max(0.0, self.steer_ctrl.settle_until - now), 2),
                    urg=round(center_urgency, 2),
                    spin=bool(spin),
                    stuck=bool(stuck),
                    rev=bool(reversing),
                    elapsed=round(float(it.get("elapsed") or 0.0), 3),
                    reject=(it.get("diag") or {}).get("reject"),
                    anchor=bool((it.get("diag") or {}).get("anchor")),
                    cc=it.get("cc"),
                    vkmh=round(self._kmh(self.path.mv), 1),
                    inl=int(pose.get("inl", 0)) if pose else 0,
                    braking=bool(brake_space),
                    keys="".join(k for k in ("W", "A", "D", "SPACE") if keys.get(k)),
                    idx=self.path.idx,
                )
            )

        self.last = dict(
            idx=self.path.idx,
            dist=dist,
            bearing=bearing,
            err=err,
            heading=heading,
            turn=turn_angle,
            speed=self.speed,
        )
        self.state = "run"
        self._wait(self.poll)
