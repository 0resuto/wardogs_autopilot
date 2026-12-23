"""Stuck/escape watchdog and spin-recovery mixin for the follow driver.

Keeps the progress watchdog (speed floor, reverse escape) and the spin-recovery
speed floor out of the main control loop. The state lives on FollowDriver
(`_stuck_*`, `_escape_*`).
"""

from __future__ import annotations

from .follow_base import FollowDriverBase

#: A spun or backwards car (heading error beyond this) is recovering, not
#: tracking: the corridor crawl stalls it, and the W/SPACE chatter at 1-3 km/h
#: had it circling 40 m off route for 15 s (2026-10-01 23:18 run).
SPIN_ERR_DEG = 100.0
#: Stuck/escape watchdog: a truck crawling at a big off-route error cannot
#: turn (a 2026-10-03 run ended stuck for 40 s at xte 27 m; a 23:53 run crept
#: 20 m sideways for 5 s - net displacement hid it, so progress is measured as
#: closing on the active waypoint). No approach for STUCK_WINDOW_S -> a
#: yaw-authority speed floor; still stuck after ESCAPE_REVERSE_AFTER_S -> a
#: short reverse with opposite lock, then retry.
STUCK_WINDOW_S = 3.0
STUCK_MIN_PROGRESS_M = 2.0
#: Excess (px/s) over the ghost limit required to call a pose a ghost. Without
#: it a steady speed sitting exactly on the 40 px/s floor flapped the gate on
#: floating-point noise (unit test test_frozen_hold_pose_releases_the_wheel).
GHOST_MARGIN_PX_S = 5.0
ESCAPE_ERR_DEG = 40.0
ESCAPE_SPEED_KMH = 30.0
ESCAPE_REVERSE_AFTER_S = 2.0
ESCAPE_REVERSE_DUR_S = 1.0
ESCAPE_MAX_REVERSES = 3
#: Target speed floor while recovering from a spin (km/h): enough yaw
#: authority to complete the turn without flying off again.
SPIN_RECOVER_KMH = 35.0


class FollowRecoveryMixin(FollowDriverBase):
    """Stuck/escape watchdog and spin-recovery speed floor."""

    def _tick_stuck(
        self,
        now: float,
        mp: tuple[float, float],
        err: float,
        xte: float,
        dist: float,
        idx: int,
    ) -> bool:
        """Stuck/escape watchdog: no approach to the active waypoint at a big error.

        Returns True while the escape state is active (speed floor); after
        `ESCAPE_REVERSE_AFTER_S` seconds of no progress it arms a short
        reverse with the opposite lock (a stopped truck cannot turn). The
        progress is measured as the closing speed to the active waypoint, so a
        creeping or circling truck counts as stuck too (net displacement did
        not: the 2026-10-03 23:53 run crept 20 m sideways for 5 s). The window
        restarts whenever the active waypoint advances: `dist` then measures a
        different target and the difference is meaningless (a 2026-10-04 00:15
        run got a false stuck + reverse right after a waypoint switch).
        """
        if self._stuck_t0 is None or idx != self._stuck_idx:
            self._stuck_t0 = now
            self._stuck_dist = dist
            self._stuck_idx = idx
            return False
        if now - self._stuck_t0 >= STUCK_WINDOW_S:
            progress_m = self._m(self._stuck_dist - dist)  # positive = closer
            # genuinely off the route (not merely outside the centering band)
            off = (
                abs(xte) > self.xte_outer_m * 1.5 * self._px_per_m_now()
                and abs(err) > ESCAPE_ERR_DEG
            )
            self._stuck_active = progress_m < STUCK_MIN_PROGRESS_M and off
            self._stuck_t0 = now
            self._stuck_dist = dist
            self._stuck_idx = idx
        if self._stuck_active:
            if self._stuck_since is None:
                self._stuck_since = now
                self._dbg_tick(dict(kind="stuck", t=round(now, 4), err=round(err, 1)))
            elif (
                now - self._stuck_since >= ESCAPE_REVERSE_AFTER_S
                and self._stuck_reverses < ESCAPE_MAX_REVERSES
                and now >= self._escape_until
            ):
                self._stuck_reverses += 1
                self._stuck_since = now
                self._escape_until = now + ESCAPE_REVERSE_DUR_S
                self._escape_steer = -1 if err > 0 else 1
                self._dbg_tick(
                    dict(
                        kind="reverse",
                        t=round(now, 4),
                        n=self._stuck_reverses,
                        err=round(err, 1),
                    )
                )
        else:
            self._stuck_since = None
        return self._stuck_active

    def _spin_recovery_override(self, tgt_spd: float, err: float) -> tuple[bool, float]:
        """(spin, target) for a spun car: no corridor crawl, keep yaw authority.

        A backwards car at the 20 km/h corridor crawl cannot turn: the relay
        chatters W/SPACE between 1 and 40 km/h and the truck circles instead of
        coming around. In recovery the corridor cap is dropped and the target
        is raised to `SPIN_RECOVER_KMH` until the heading error closes.
        """
        if abs(err) < SPIN_ERR_DEG:
            return False, tgt_spd
        return True, max(tgt_spd, self.speed_ctrl.from_kmh(SPIN_RECOVER_KMH))
