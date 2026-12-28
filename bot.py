"""Winning SkyFleetController for Decode the Storm (Engine 2.1.0).

Single-file, deterministic, sandbox-compliant online controller featuring:
- Adaptive config-driven tick-0 fleet drafting (HEAVY -> RUNNER -> SCOUT order)
- Wind-coupled surging storm, NFZ, and hub blackout multi-tick hazard forecasting
- Exact crab-angle wind-compensated steering & delivery/dock disk-boundary clipping
- Fast inline-math tangent-graph router with storm-vs-detour cost arbitrage
- Multi-order batch optimization with exact permutations, weight-shedding, perishable
  freshness decay, open-jaw recovery, and marginal asymptotic efficiency calculus
- Persistent zero-tick hub-to-hub trunk relay shuttles (HEAVY -> RUNNER/SCOUT)
- Sensor-rim timed & opportunistic passive reconnaissance sweeps
- Exact charging-pad contention simulation, pre-blackout evacuation & outage-hub loading
- End-of-horizon last-shift no-return dispatch & single-step battery/NFZ safety shield
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Any

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    EARLY_BONUS_MAX,
    EFFICIENCY_HALF_SAT,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    WORK_WEIGHT_FLOOR,
)

MAP_MIN = 0.0
MAP_MAX = 1000.0
SAFE_DELIVERY_R = DELIVERY_RADIUS - 0.40
SAFE_DOCK_R = HUB_DOCK_RADIUS - 0.40
INTER_DROP_CLIP = 15.0
INTER_DROP_R = 4.4  # 15.0 + 4.4 = 19.4 < 20.0 delivery radius
STORM_R_PAD = 0.08
NFZ_R_PAD = 0.08
DELIVER_AIR_DRAIN = 0.3
MAX_FORECAST_HORIZON = 44

PRIORITY_WEIGHTS: dict[str, float] = {
    "STANDARD": 1.0,
    "URGENT": 2.0,
    "CRITICAL": 4.0,
}

SWEEP_ANGLES: tuple[float, ...] = (
    0.0,
    0.10, -0.10,
    0.20, -0.20,
    0.35, -0.35,
    0.55, -0.55,
    0.80, -0.80,
    1.10, -1.10,
    1.45, -1.45,
    1.85, -1.85,
    2.25, -2.25,
    2.70, -2.70,
    math.pi,
)

_sqrt = math.sqrt
_hypot = math.hypot
_cos = math.cos
_sin = math.sin
_atan2 = math.atan2
_ceil = math.ceil


def _clamp01(v: float) -> float:
    return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else v)


def _safe_xy(x: float, y: float) -> tuple[float, float]:
    fx = float(x) if math.isfinite(x) else 500.0
    fy = float(y) if math.isfinite(y) else 500.0
    if fx < 0.0:
        fx = 0.0
    elif fx > 1000.0:
        fx = 1000.0
    if fy < 0.0:
        fy = 0.0
    elif fy > 1000.0:
        fy = 1000.0
    return fx, fy


def _seg_circle_sq(
    x1: float, y1: float, x2: float, y2: float, cx: float, cy: float, r: float
) -> bool:
    dx = x2 - x1
    dy = y2 - y1
    seg_sq = dx * dx + dy * dy
    r_sq = r * r
    if seg_sq <= 1e-12:
        ex = cx - x1
        ey = cy - y1
        return ex * ex + ey * ey <= r_sq
    t = ((cx - x1) * dx + (cy - y1) * dy) / seg_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    ex = cx - (x1 + t * dx)
    ey = cy - (y1 + t * dy)
    return ex * ex + ey * ey <= r_sq


def _in_any_fast(
    x: float,
    y: float,
    circles: tuple[tuple[float, float, float, str], ...] | list[tuple[float, float, float, str]],
    pad: float = 0.0,
) -> bool:
    for cx, cy, cr, _ in circles:
        dx = x - cx
        dy = y - cy
        rr = cr + pad
        if dx * dx + dy * dy <= rr * rr:
            return True
    return False


def _seg_hits_any_fast(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    circles: tuple[tuple[float, float, float, str], ...] | list[tuple[float, float, float, str]],
    pad: float = 0.0,
) -> bool:
    for cx, cy, cr, _ in circles:
        if _seg_circle_sq(x1, y1, x2, y2, cx, cy, cr + pad):
            return True
    return False


def _step_physics_fast(
    sx: float,
    sy: float,
    tx: float,
    ty: float,
    max_speed: float,
    base_drain: float,
    payload_w: float,
    wx: float,
    wy: float,
    storms: tuple[tuple[float, float, float, str], ...],
    active_nfzs: tuple[tuple[float, float, float, str], ...],
    r_pad: float = 0.08,
) -> tuple[float, float, float, bool, bool]:
    in_s = False
    for scx, scy, sr, _ in storms:
        dx0 = sx - scx
        dy0 = sy - scy
        rr = sr + r_pad
        if dx0 * dx0 + dy0 * dy0 <= rr * rr:
            in_s = True
            break
    in_n = False
    for zcx, zcy, zr, _ in active_nfzs:
        dx0 = sx - zcx
        dy0 = sy - zcy
        rr = zr + r_pad
        if dx0 * dx0 + dy0 * dy0 <= rr * rr:
            in_n = True
            break
    eff_speed = (
        max_speed
        * (STORM_SPEED_MULT if in_s else 1.0)
        * (NFZ_SPEED_MULT if in_n else 1.0)
    )
    dx = tx - sx
    dy = ty - sy
    d_sq = dx * dx + dy * dy
    wdx = WIND_DRIFT_FACTOR * wx
    wdy = WIND_DRIFT_FACTOR * wy
    if d_sq > 1e-12:
        d = _sqrt(d_sq)
        if d < eff_speed:
            mdx = dx + wdx
            mdy = dy + wdy
        else:
            sc = eff_speed / d
            mdx = dx * sc + wdx
            mdy = dy * sc + wdy
    else:
        mdx = wdx
        mdy = wdy
    nx = sx + mdx
    if nx < 0.0:
        nx = 0.0
    elif nx > 1000.0:
        nx = 1000.0
    ny = sy + mdy
    if ny < 0.0:
        ny = 0.0
    elif ny > 1000.0:
        ny = 1000.0
    adx = nx - sx
    ady = ny - sy
    actual_dist = _sqrt(adx * adx + ady * ady)

    storm_hit = False
    for scx, scy, sr, _ in storms:
        if _seg_circle_sq(sx, sy, nx, ny, scx, scy, sr + r_pad):
            storm_hit = True
            break
    nfz_hit = False
    for zcx, zcy, zr, _ in active_nfzs:
        if _seg_circle_sq(sx, sy, nx, ny, zcx, zcy, zr + r_pad):
            nfz_hit = True
            break

    drain = (base_drain + DIST_DRAIN_COEFF * actual_dist + WEIGHT_DRAIN_COEFF * payload_w)
    if storm_hit:
        drain *= STORM_BATTERY_MULT
    if nfz_hit:
        drain += NFZ_EXTRA_DRAIN
    return nx, ny, drain, storm_hit, nfz_hit


def _crab_aim(
    sx: float,
    sy: float,
    gx: float,
    gy: float,
    eff_speed: float,
    wx: float,
    wy: float,
    goal_r: float,
) -> tuple[float, float]:
    wdx = WIND_DRIFT_FACTOR * wx
    wdy = WIND_DRIFT_FACTOR * wy
    fx = sx + wdx
    fy = sy + wdy
    vgx = gx - fx
    vgy = gy - fy
    df_sq = vgx * vgx + vgy * vgy
    reach = eff_speed + goal_r

    if df_sq <= reach * reach:
        # Aim strictly inside goal_r so 1e-15 floating-point rounding never misses arrival!
        aim_r = goal_r - 0.65 if goal_r > 0.8 else max(0.0, goal_r * 0.5)
        df = _sqrt(df_sq)
        sgx = gx - sx
        sgy = gy - sy
        ds = _sqrt(sgx * sgx + sgy * sgy)
        if aim_r > 0.0 and ds > aim_r:
            sc = aim_r / ds
            pmx = gx - sgx * sc
            pmy = gy - sgy * sc
        elif aim_r > 0.0:
            pmx, pmy = sx, sy
        else:
            pmx, pmy = gx, gy
        efx = pmx - fx
        efy = pmy - fy
        lim = eff_speed - 0.05
        if efx * efx + efy * efy <= lim * lim:
            ax = pmx - wdx
            ay = pmy - wdy
            if 0.0 <= ax <= 1000.0 and 0.0 <= ay <= 1000.0:
                return ax, ay
        if df > aim_r and df > 1e-6:
            sc = aim_r / df
            px = gx - vgx * sc
            py = gy - vgy * sc
        elif df <= aim_r:
            px, py = fx, fy
        else:
            px, py = gx, gy
        ax = px - wdx
        ay = py - wdy
        if 0.0 <= ax <= 1000.0 and 0.0 <= ay <= 1000.0:
            return ax, ay
        return _safe_xy(gx, gy)

    dx = gx - sx
    dy = gy - sy
    d_sq = dx * dx + dy * dy
    if d_sq <= 1e-12:
        return _safe_xy(gx, gy)
    inv_d = 1.0 / _sqrt(d_sq)
    ux = dx * inv_d
    uy = dy * inv_d
    proj = wdx * ux + wdy * uy
    perp_sq = (wdx * wdx + wdy * wdy) - proj * proj
    rem = eff_speed * eff_speed - perp_sq
    if rem > 0.01:
        alpha = proj + _sqrt(rem)
        if alpha > 0.5:
            hx = (alpha * ux - wdx) / eff_speed
            hy = (alpha * uy - wdy) / eff_speed
            ax = sx + hx * eff_speed
            ay = sy + hy * eff_speed
            if 0.0 <= ax <= 1000.0 and 0.0 <= ay <= 1000.0:
                return ax, ay
            t_max = 1.0
            step_x = hx * eff_speed
            step_y = hy * eff_speed
            if ax < 0.0 and step_x < -1e-9:
                t_max = min(t_max, -sx / step_x)
            elif ax > 1000.0 and step_x > 1e-9:
                t_max = min(t_max, (1000.0 - sx) / step_x)
            if ay < 0.0 and step_y < -1e-9:
                t_max = min(t_max, -sy / step_y)
            elif ay > 1000.0 and step_y > 1e-9:
                t_max = min(t_max, (1000.0 - sy) / step_y)
            if t_max > 0.05:
                return _safe_xy(sx + step_x * t_max, sy + step_y * t_max)
    return _safe_xy(gx, gy)


def _tangent_points(
    sx: float, sy: float, cx: float, cy: float, r: float
) -> list[tuple[float, float]]:
    dx = cx - sx
    dy = cy - sy
    d = _hypot(dx, dy)
    if d <= 1e-6:
        return []
    if d <= r:
        ux, uy = -dx / d, -dy / d
        return [_safe_xy(cx + ux * (r + 5.0), cy + uy * (r + 5.0))]
    ux, uy = dx / d, dy / d
    px, py = -uy, ux
    return [
        _safe_xy(cx + px * r, cy + py * r),
        _safe_xy(cx - px * r, cy - py * r),
    ]


def _order_freshness(order: dict[str, Any], load_tick: int, drop_tick: int) -> float:
    if not order.get("perishable", False):
        return 1.0
    decay = float(order.get("decay_rate", 0.0))
    if decay <= 0.0:
        return 1.0
    transit = drop_tick - load_tick
    if transit <= 0:
        return 1.0
    f = 1.0 - decay * transit
    if f < PERISHABLE_MIN_FRESHNESS:
        return PERISHABLE_MIN_FRESHNESS
    return 1.0 if f > 1.0 else f


def _order_score_raw(order: dict[str, Any], load_tick: int, drop_tick: int) -> float:
    if drop_tick > int(order["expire_tick"]):
        return 0.0
    prio = order["priority"]
    pw = PRIORITY_WEIGHTS.get(prio, 1.0)
    fresh = _order_freshness(order, load_tick, drop_tick)
    val_w = float(order["base_reward"]) * pw * fresh
    dl = int(order["deadline_tick"])
    if drop_tick <= dl:
        base = 700.0 * val_w
        if prio in ("CRITICAL", "URGENT"):
            spawn_t = order["spawn_tick"] if order["spawn_tick"] is not None else 0
            span = dl - int(spawn_t)
            if span < 1:
                span = 1
            slack_frac = _clamp01((dl - drop_tick) / span)
            base += EARLY_BONUS_MAX * val_w * slack_frac
        return base
    return 225.0 * val_w


class _WorldModel:
    """Maintains multi-tick hazard predictions, blackout state, and running score telemetry."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.map_size = float(config.get("map_size", 1000.0))
        self.max_ticks = int(config.get("max_ticks", 240))
        self.hubs_static: dict[str, dict[str, Any]] = {h["id"]: dict(h) for h in config["hubs"]}
        self.hub_ids: list[str] = sorted(self.hubs_static.keys())
        self.drone_specs: dict[str, dict[str, float]] = {
            k: dict(v) for k, v in config.get("drone_specs", DRONE_SPECS).items()
        }
        self.hub_dist: dict[tuple[str, str], float] = {}
        for h1 in self.hub_ids:
            a = self.hubs_static[h1]
            for h2 in self.hub_ids:
                b = self.hubs_static[h2]
                self.hub_dist[(h1, h2)] = _hypot(a["x"] - b["x"], a["y"] - b["y"])

        self.all_recon: dict[str, dict[str, Any]] = {
            rz["id"]: dict(rz, scanned=False)
            for rz in config.get("initial_recon_zones", [])
        }
        self.known_blackouts: dict[str, dict[str, Any]] = {
            b["id"]: dict(b)
            for b in config.get("initial_hub_blackouts", [])
        }
        self.surge_warn_start: dict[str, int] = {}
        self.storm_prev_radius: dict[str, float] = {}
        self.storm_ramping_down: dict[str, bool] = {}

        self.seen_orders: dict[str, dict[str, Any]] = {}
        self.seen_weighted_total: float = 0.0
        self.running_work: float = 0.0
        self.running_bat: float = 0.0
        self.running_raw_pts: float = 0.0
        self.alive_drone_ticks: int = 0
        self.num_drones: int = len(config["drones"])

        self._prev_drones: dict[str, dict[str, Any]] = {}
        self._prev_actions: dict[str, dict[str, Any]] = {}
        self._prev_orders: dict[str, dict[str, Any]] = {}

        self.tick: int = 0
        self.wind_horizon: list[tuple[float, float]] = []
        self.storm_horizon: list[tuple[tuple[float, float, float, str], ...]] = []
        self.nfz_horizon: list[tuple[tuple[float, float, float, str], ...]] = []
        self.blackouts_by_hub: dict[str, list[tuple[int, int]]] = {}
        self.hub_map: dict[str, dict[str, Any]] = {}
        self.wind_known_until: int = 0
        self.metric_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}

    def update(self, state: dict[str, Any]) -> None:
        t = int(state["tick"])
        self.tick = t
        self.metric_cache.clear()

        cur_drones = {d["id"]: d for d in state["drones"]}
        cur_orders = {o["id"]: o for o in state["orders"]}
        if self._prev_drones:
            for did, pd in self._prev_drones.items():
                if pd["crashed"]:
                    continue
                cd = cur_drones.get(did)
                if cd is None:
                    continue
                act = self._prev_actions.get(did)
                atype = act["type"] if act else "IDLE"
                if atype == "DELIVER" and act is not None:
                    oid = act["order_id"]
                    po = self._prev_orders.get(oid)
                    co = cur_orders.get(oid)
                    if po is not None and (co is None or co["status"] != "LOADED") and not cd["crashed"]:
                        oh = self.hubs_static[po["origin_hub_id"]]
                        od = _hypot(po["x"] - oh["x"], po["y"] - oh["y"])
                        self.running_work += (po["weight"] + WORK_WEIGHT_FLOOR) * od
                        lt = po["first_loaded_tick"] if po.get("first_loaded_tick") is not None else (t - 1)
                        self.running_raw_pts += _order_score_raw(po, int(lt), t - 1)
                if atype != "CHARGE":
                    db = pd["battery"] - cd["battery"]
                    if db > 0.0:
                        self.running_bat += db
        self.alive_drone_ticks += sum(1 for d in state["drones"] if not d["crashed"])

        self._prev_drones = cur_drones
        self._prev_orders = cur_orders

        for b in state.get("hub_blackouts", []):
            self.known_blackouts[b["id"]] = dict(b)
        self.blackouts_by_hub = {hid: [] for hid in self.hub_ids}
        for b in self.known_blackouts.values():
            hid = b["hub_id"]
            if hid in self.blackouts_by_hub:
                self.blackouts_by_hub[hid].append((int(b["start_tick"]), int(b["end_tick"])))

        self.hub_map = {h["id"]: h for h in state["hubs"]}

        for o in state["orders"]:
            oid = o["id"]
            if oid not in self.seen_orders:
                self.seen_orders[oid] = o
                self.seen_weighted_total += float(o["base_reward"]) * PRIORITY_WEIGHTS.get(o["priority"], 1.0)
            else:
                self.seen_orders[oid] = o

        vis_rz = {rz["id"] for rz in state.get("recon_zones", [])}
        for zid, rz in self.all_recon.items():
            if not rz["scanned"] and rz["active_tick"] <= t <= rz["expire_tick"]:
                if zid not in vis_rz:
                    rz["scanned"] = True

        for s in state["storms"]:
            sid = s["id"]
            rad = float(s["radius"])
            base_r = float(s.get("base_radius", rad))
            ss = s.get("surge_status", "CALM")
            prev_r = self.storm_prev_radius.get(sid, rad)
            if ss == "WARNING":
                if sid not in self.surge_warn_start:
                    self.surge_warn_start[sid] = t
                self.storm_ramping_down[sid] = False
            elif ss == "SURGE":
                if rad < prev_r - 0.05:
                    self.storm_ramping_down[sid] = True
                elif rad <= base_r + 0.05:
                    self.storm_ramping_down[sid] = False
            else:
                self.surge_warn_start.pop(sid, None)
                self.storm_ramping_down[sid] = False
            self.storm_prev_radius[sid] = rad

        cur_wx = float(state["wind"]["vx"])
        cur_wy = float(state["wind"]["vy"])
        wf_sorted = sorted(state.get("wind_forecast", []), key=lambda w: w["tick"])
        self.wind_known_until = t + 20
        wf_idx = 0
        self.wind_horizon = []
        wx, wy = cur_wx, cur_wy
        for dt in range(MAX_FORECAST_HORIZON + 1):
            ft = t + dt
            while wf_idx < len(wf_sorted) and int(wf_sorted[wf_idx]["tick"]) <= ft:
                wx = float(wf_sorted[wf_idx]["vx"])
                wy = float(wf_sorted[wf_idx]["vy"])
                wf_idx += 1
            self.wind_horizon.append((wx, wy))

        sim_storms = []
        for s in state["storms"]:
            sid = s["id"]
            base_r = float(s.get("base_radius", s["radius"]))
            target_r = float(s.get("target_radius", base_r))
            rad = float(s["radius"])
            ss = s.get("surge_status", "CALM")
            warn_t = self.surge_warn_start.get(sid)
            if ss == "WARNING" and warn_t is not None:
                est_start = (warn_t + 10) if warn_t > 0 else t
            elif ss == "SURGE":
                est_start = t - 5
            else:
                est_start = None
            sim_storms.append([
                sid,
                float(s["x"]),
                float(s["y"]),
                float(s["vx"]),
                float(s["vy"]),
                rad,
                base_r,
                target_r,
                ss,
                est_start,
                bool(self.storm_ramping_down.get(sid, False)),
            ])

        self.storm_horizon = []
        for dt in range(MAX_FORECAST_HORIZON + 1):
            ft = t + dt
            self.storm_horizon.append(tuple((st[1], st[2], st[5], st[0]) for st in sim_storms))
            if dt == MAX_FORECAST_HORIZON:
                break
            nwx, nwy = self.wind_horizon[dt + 1]
            for st in sim_storms:
                nx = st[1] + st[3] + STORM_WIND_COUPLING * nwx
                ny = st[2] + st[4] + STORM_WIND_COUPLING * nwy
                if nx < 0.0:
                    nx = -nx
                    if st[3] < 0.0:
                        st[3] = -st[3]
                elif nx > 1000.0:
                    nx = 2000.0 - nx
                    if st[3] > 0.0:
                        st[3] = -st[3]
                if ny < 0.0:
                    ny = -ny
                    if st[4] < 0.0:
                        st[4] = -st[4]
                elif ny > 1000.0:
                    ny = 2000.0 - ny
                    if st[4] > 0.0:
                        st[4] = -st[4]
                st[1] = 0.0 if nx < 0.0 else (1000.0 if nx > 1000.0 else nx)
                st[2] = 0.0 if ny < 0.0 else (1000.0 if ny > 1000.0 else ny)
                base_r, target_r, ss, est_start, rdown = st[6], st[7], st[8], st[9], st[10]
                if ss == "WARNING" and est_start is not None:
                    ft_next = ft + 1
                    if ft_next >= est_start:
                        ramp = min(1.0, (ft_next - est_start) / 5.0)
                        st[5] = max(base_r, base_r + (target_r - base_r) * ramp)
                elif ss == "SURGE":
                    if rdown:
                        slope = max(0.0, (target_r - base_r) / 5.0)
                        st[5] = max(base_r, st[5] - slope)
                    else:
                        st[5] = max(st[5], target_r)

        nfz_list = state.get("no_fly_zones", [])
        self.nfz_horizon = []
        for dt in range(MAX_FORECAST_HORIZON + 1):
            ft = t + dt
            self.nfz_horizon.append(tuple(
                (float(z["x"]), float(z["y"]), float(z["radius"]), z["id"])
                for z in nfz_list
                if int(z["start_tick"]) <= ft <= int(z["end_tick"])
            ))

    def record_actions(self, actions: list[dict[str, Any]]) -> None:
        self._prev_actions = {a["drone_id"]: a for a in actions}

    def wind_at(self, abs_tick: int) -> tuple[float, float]:
        dt = abs_tick - self.tick
        if dt <= 0:
            return self.wind_horizon[0]
        if dt >= len(self.wind_horizon):
            return self.wind_horizon[-1]
        return self.wind_horizon[dt]

    def storms_at(self, abs_tick: int) -> tuple[tuple[float, float, float, str], ...]:
        dt = abs_tick - self.tick
        if dt <= 0:
            return self.storm_horizon[0]
        if dt >= len(self.storm_horizon):
            return self.storm_horizon[-1]
        return self.storm_horizon[dt]

    def nfzs_at(self, abs_tick: int) -> tuple[tuple[float, float, float, str], ...]:
        dt = abs_tick - self.tick
        if dt <= 0:
            return self.nfz_horizon[0]
        if dt >= len(self.nfz_horizon):
            return self.nfz_horizon[-1]
        return self.nfz_horizon[dt]

    def hub_power_at(self, hub_id: str, abs_tick: int) -> str:
        for st, en in self.blackouts_by_hub.get(hub_id, ()):
            if st <= abs_tick <= en:
                return "OUTAGE"
        for st, en in self.blackouts_by_hub.get(hub_id, ()):
            if st - 15 <= abs_tick < st:
                return "WARNING"
        return "ONLINE"

    def hub_outage_remaining(self, hub_id: str, abs_tick: int) -> int:
        for st, en in self.blackouts_by_hub.get(hub_id, ()):
            if st <= abs_tick <= en:
                return en - abs_tick + 1
        return 0

    def est_total_possible(self) -> float:
        t = max(1, self.tick + 1)
        seen_n = max(1, len(self.seen_orders))
        spawn_frac = min(1.0, max(0.14, t / 205.0))
        proj = max(15000.0, self.seen_weighted_total / spawn_frac)
        unscanned = sum(
            int(rz.get("hidden_order_count", 0))
            for rz in self.all_recon.values()
            if not rz["scanned"]
        )
        avg_val = self.seen_weighted_total / seen_n if seen_n > 0 else 350.0
        return max(self.seen_weighted_total, min(proj, 95000.0)) + unscanned * avg_val * 0.4

    def marginal_efficiency_pts(self, d_work: float, d_bat: float) -> float:
        w0 = self.running_work + 2500.0
        b0 = self.running_bat + 65.0
        k = EFFICIENCY_HALF_SAT
        eff0 = 175.0 * (w0 / (w0 + k * b0))
        eff1 = 175.0 * ((w0 + d_work) / ((w0 + d_work) + k * (b0 + d_bat)))
        return eff1 - eff0

    def tick_shadow_price(self) -> float:
        """Estimated marginal scenario points earned per drone-tick (Lagrangian lambda)."""
        tp = self.est_total_possible()
        earned_val = self.running_raw_pts / tp
        earned_eff = 175.0 * (self.running_work / (self.running_work + EFFICIENCY_HALF_SAT * self.running_bat)) if self.running_bat > 1.0 else 0.0
        prior_rate = min(0.50, 2.2 / max(1, self.num_drones))
        prior_ticks = 220.0
        lam = (earned_val + earned_eff * 0.75 + prior_rate * prior_ticks) / (self.alive_drone_ticks + prior_ticks)
        # Keep exact online shadow price (validated via 10-policy × 16-scenario sweep)
        lam *= 1.0
        if lam < 0.09:
            return 0.09
        if lam > 0.65:
            return 0.65
        return lam

    def hover_drain_to_end(self, x: float, y: float, start_tick: int) -> float:
        """Exact battery needed to hover safely in place from start_tick through max_ticks - 1."""
        if start_tick >= self.max_ticks:
            return 0.0
        total = 0.0
        for ft in range(start_tick, self.max_ticks):
            sm = STORM_BATTERY_MULT if _in_any_fast(x, y, self.storms_at(ft), STORM_R_PAD) else 1.0
            total += 0.6 * sm
            if _in_any_fast(x, y, self.nfzs_at(ft), NFZ_R_PAD):
                total += NFZ_EXTRA_DRAIN
        return total


class SkyFleetController:
    """Adaptive online controller for Decode the Storm (Engine 2.1.0)."""

    def select_fleet(self, config: dict[str, Any]) -> list[dict[str, str]] | None:
        """Pure/stateless Pareto fleet drafter ordered HEAVY -> RUNNER -> SCOUT."""
        budget = int(config["fleet_budget"])
        max_size = int(config["max_fleet_size"])
        hubs = list(config["hubs"])
        if not hubs or budget <= 0 or max_size <= 0:
            return None

        specs = config.get("drone_specs", DRONE_SPECS)
        c_s = int(specs["SCOUT"]["cost"])
        c_r = int(specs["RUNNER"]["cost"])
        c_h = int(specs["HEAVY"]["cost"])

        n_hubs = len(hubs)
        total_pads = sum(int(h["charge_pads"]) for h in hubs)
        pad_ratio = total_pads / max(1, n_hubs)

        inter_dists = [
            _hypot(hubs[i]["x"] - hubs[j]["x"], hubs[i]["y"] - hubs[j]["y"])
            for i in range(n_hubs)
            for j in range(i + 1, n_hubs)
        ]
        avg_hdist = sum(inter_dists) / max(1, len(inter_dists)) if inter_dists else 400.0
        cx_mean = sum(float(h["x"]) for h in hubs) / n_hubs
        cy_mean = sum(float(h["y"]) for h in hubs) / n_hubs
        hub_map_offsets = [_hypot(float(h["x"]) - 500.0, float(h["y"]) - 500.0) for h in hubs]
        centroid_offset = _hypot(cx_mean - 500.0, cy_mean - 500.0)
        asymmetry = min(1.5, max(0.0, centroid_offset / 220.0))

        recon_zones = config.get("initial_recon_zones", [])
        n_recon = len(recon_zones)
        wind_fc = config.get("initial_wind_forecast", [])
        max_wind = max((_hypot(float(w["vx"]), float(w["vy"])) for w in wind_fc), default=8.0)
        wind_factor = min(1.2, max(0.0, (max_wind - 10.0) / 15.0))
        n_storms = len(config.get("initial_storms", []))
        early_bo_hubs = {
            b["hub_id"] for b in config.get("initial_hub_blackouts", [])
            if int(b.get("warn_tick", 99)) <= 20
        }

        min_h = 2 if (budget >= 2 * c_h + 2 * c_r + 2 * c_s and max_size >= 6) else (1 if budget >= c_h + c_s else 0)
        min_r = 2 if (budget >= min_h * c_h + 2 * c_r + 2 * c_s and max_size >= 6) else (1 if (budget >= 520 and budget >= min_h * c_h + c_r) else 0)
        min_s = 2 if (budget >= min_h * c_h + min_r * c_r + 2 * c_s and max_size >= 5) else (1 if budget >= min_h * c_h + min_r * c_r + c_s else 0)

        # Target ratio empirically grounded in 16-scenario Pareto sweep (r_s_2h + asymmetry HEAVY boost)
        t_h = 0.30 + 0.10 * min(1.0, asymmetry) + (0.04 if pad_ratio <= 1.5 else 0.0)
        t_r = 0.36 + 0.05 * min(1.0, max(0.0, (avg_hdist - 500.0) / 300.0)) - 0.04 * min(1.0, asymmetry)
        t_s = max(0.18, 1.0 - t_h - t_r + 0.04 * min(2, n_recon) + 0.04 * wind_factor)
        t_sum = t_h + t_r + t_s
        t_h /= t_sum
        t_r /= t_sum
        t_s /= t_sum

        best_combo: tuple[int, int, int] | None = None
        best_val = -1e18

        max_h = min(max_size, budget // c_h)
        for nh in range(0, max_h + 1):
            rem_h = budget - nh * c_h
            max_r = min(max_size - nh, rem_h // c_r)
            for nr in range(0, max_r + 1):
                rem_r = rem_h - nr * c_r
                ns = min(max_size - nh - nr, rem_r // c_s)
                total_n = nh + nr + ns
                if total_n <= 0 or total_n > max_size:
                    continue
                if nh < min_h or nr < min_r or ns < min_s:
                    continue
                if n_recon > 0 and ns < 1 and budget >= c_h + c_s:
                    continue
                spent = nh * c_h + nr * c_r + ns * c_s
                if spent > budget:
                    continue

                ps, pr, ph = ns / total_n, nr / total_n, nh / total_n
                ratio_err = (ps - t_s) ** 2 + (pr - t_r) ** 2 + (ph - t_h) ** 2
                # Favor full budget utilization, strong fleet size (mild pad saturation), and target mix
                eff_cap = max(2.2, 2.5 * total_pads + 1.0)
                n_bonus = 2.6 * total_n if total_n <= eff_cap else (2.6 * eff_cap + 1.1 * (total_n - eff_cap))
                waste = budget - spent
                score = (
                    -120.0 * ratio_err
                    + n_bonus
                    + 0.03 * spent
                    - 0.05 * waste
                    + (1.5 if nh >= 2 else 0.0)
                    + 0.5 * n_storms * (0.3 * nh + 0.25 * nr)
                )
                if score > best_val:
                    best_val = score
                    best_combo = (nh, nr, ns)

        if best_combo is None:
            fallback: list[dict[str, str]] = []
            rem = budget
            for cls in ("HEAVY", "RUNNER", "SCOUT"):
                cost = int(specs[cls]["cost"])
                if rem >= cost and len(fallback) < max_size:
                    fallback.append({"drone_class": cls, "home_hub": hubs[0]["id"]})
                    rem -= cost
            while rem >= c_s and len(fallback) < max_size:
                fallback.append({"drone_class": "SCOUT", "home_hub": hubs[len(fallback) % n_hubs]["id"]})
                rem -= c_s
            return fallback if fallback else None

        nh, nr, ns = best_combo
        # Monotone dead-cash upgrade pass (ONLY when >= $30 unspent; never shrinks fleet size!).
        # Prefers 1-tier S->R (+$30, keeps speed=32) over jumping to extra HEAVY (+$70, speed=22)
        # once baseline HEAVY coverage is met, while preserving recon SCOUTs.
        cur_waste = budget - (nh * c_h + nr * c_r + ns * c_s)
        min_step = min(c_r - c_s, c_h - c_r)
        if cur_waste >= min_step:
            min_s_keep = max(1, min(ns, n_recon)) if n_recon > 0 else 0
            total_n_u = nh + nr + ns
            best_up = (nh, nr, ns)
            best_up_sc = -1e18
            for unh in range(nh, total_n_u + 1):
                for unr in range(nr, total_n_u - unh + 1):
                    uns = total_n_u - unh - unr
                    if uns < min_s_keep:
                        continue
                    spent_u = unh * c_h + unr * c_r + uns * c_s
                    if spent_u > budget:
                        continue
                    waste_u = budget - spent_u
                    ps_u, pr_u, ph_u = uns / total_n_u, unr / total_n_u, unh / total_n_u
                    r_err_u = (ps_u - t_s) ** 2 + (pr_u - t_r) ** 2 + (ph_u - t_h) ** 2
                    sc_u = -0.65 * waste_u - 95.0 * r_err_u
                    if unr > nr:
                        sc_u += 18.0 * (unr - nr)
                    if unh > nh:
                        if nh >= 2 or (budget < 520 and nr >= 2):
                            sc_u -= 18.0 * (unh - nh)
                        else:
                            sc_u += 14.0 * (unh - nh)
                    if sc_u > best_up_sc:
                        best_up_sc = sc_u
                        best_up = (unh, unr, uns)
            nh, nr, ns = best_up
        hub_weights: list[tuple[float, str]] = []
        for idx, h in enumerate(hubs):
            hid = h["id"]
            pads = float(h["charge_pads"])
            cent = 1.0 / (1.0 + hub_map_offsets[idx] / 400.0)
            bo_pen = 0.55 if hid in early_bo_hubs else 1.0
            hub_weights.append(((pads + 0.6 * cent) * bo_pen, hid))
        hub_weights.sort(key=lambda x: (-x[0], x[1]))

        assigned_counts: dict[str, int] = {h["id"]: 0 for h in hubs}

        def _pick_hub(prefer_hub_ids: list[str] | None = None, bias_central: bool = False) -> str:
            best_hid = hub_weights[0][1]
            best_score = -1e18
            for w, hid in hub_weights:
                load = assigned_counts[hid]
                h_obj = next(h for h in hubs if h["id"] == hid)
                pads = max(1.0, float(h_obj["charge_pads"]))
                sc = w / (1.0 + 0.85 * load / (0.65 + 0.35 * pads))
                if prefer_hub_ids and hid in prefer_hub_ids:
                    sc += 1.4
                if bias_central:
                    dist_mean = _hypot(float(h_obj["x"]) - cx_mean, float(h_obj["y"]) - cy_mean)
                    sc += 0.35 / (1.0 + dist_mean / 250.0)
                if hid in early_bo_hubs:
                    sc -= 0.8
                if sc > best_score or (abs(sc - best_score) < 1e-9 and hid < best_hid):
                    best_score = sc
                    best_hid = hid
            assigned_counts[best_hid] += 1
            return best_hid

        # Strictly HEAVY -> RUNNER -> SCOUT so same-tick UNLOAD -> LOAD executes in 0 ticks!
        draft: list[dict[str, str]] = []
        for _ in range(nh):
            draft.append({"drone_class": "HEAVY", "home_hub": _pick_hub(bias_central=True)})
        for _ in range(nr):
            draft.append({"drone_class": "RUNNER", "home_hub": _pick_hub()})

        recon_pref_hubs: list[str] = []
        for rz in sorted(recon_zones, key=lambda r: (int(r["active_tick"]), r["id"])):
            online_hubs = [h for h in hubs if h["id"] not in early_bo_hubs] or hubs
            nearest_rz_hub = min(
                online_hubs,
                key=lambda h: (_hypot(float(h["x"]) - float(rz["x"]), float(h["y"]) - float(rz["y"])), h["id"]),
            )
            recon_pref_hubs.append(nearest_rz_hub["id"])

        for i in range(ns):
            pref = [recon_pref_hubs[i]] if i < len(recon_pref_hubs) else None
            draft.append({"drone_class": "SCOUT", "home_hub": _pick_hub(prefer_hub_ids=pref)})

        valid_ids = {h["id"] for h in hubs}
        total_cost = sum(int(specs[d["drone_class"]]["cost"]) for d in draft)
        if (
            1 <= len(draft) <= max_size
            and total_cost <= budget
            and all(d["drone_class"] in specs and d["home_hub"] in valid_ids for d in draft)
        ):
            return draft
        return None

    def __init__(self, config: dict[str, Any]) -> None:
        self.wm = _WorldModel(config)
        self.drone_index: dict[str, int] = {
            d["id"]: i for i, d in enumerate(config["drones"])
        }
        self.drone_specs = self.wm.drone_specs
        # Persistent relay missions: drone_id -> {"target_hub_id": str, "order_ids": set[str]}
        self.relay_intent: dict[str, dict[str, Any]] = {}
        # Hysteresis targets so empty/repositioning drones never oscillate between hubs
        self.rtb_target: dict[str, str] = {}
        # Brief cooldown on (hub_id, order_id) if forced to unload back at same hub
        self.unload_cooldown: dict[tuple[str, str], int] = {}

    # ------------------------------------------------------------------
    # Fast Inline Routing & Safety Margin
    # ------------------------------------------------------------------

    def _safe_margin(
        self,
        start_tick: int,
        end_tick: int,
        storm_near: bool = False,
        drone_class: str | None = None,
    ) -> float:
        ticks = max(1, end_tick - start_tick)
        m = 1.6 + 0.12 * ticks
        if end_tick > self.wm.wind_known_until:
            unk = end_tick - self.wm.wind_known_until
            per_unk = 0.72 if drone_class == "HEAVY" else (0.52 if drone_class == "RUNNER" else 0.42)
            m += min(16.0, 2.2 + per_unk * unk)
        if storm_near:
            m += 1.8
        return m

    def _sim_leg(
        self,
        drone_class: str,
        sx: float,
        sy: float,
        payload_w: float,
        gx: float,
        gy: float,
        goal_r: float,
        start_tick: int,
        waypoints: tuple[tuple[float, float], ...] = (),
        max_steps: int = 48,
    ) -> tuple[bool, int, float, float, float, int, int, tuple[float, float]]:
        spec = self.drone_specs[drone_class]
        max_speed = spec["max_speed"]
        base_drain = spec["base_drain"]
        x, y = sx, sy
        bat = 0.0
        storm_ticks = 0
        nfz_hits = 0
        first_aim = _safe_xy(gx, gy)
        wp_idx = 0
        n_wp = len(waypoints)
        wp_reach = max(12.0, max_speed * 0.36)
        wp_reach_sq = wp_reach * wp_reach
        goal_r_sq = goal_r * goal_r

        wm = self.wm
        max_ticks = wm.max_ticks
        wind_h = wm.wind_horizon
        storm_h = wm.storm_horizon
        nfz_h_arr = wm.nfz_horizon
        wh_len = len(wind_h) - 1
        base_t = wm.tick

        for step in range(max_steps):
            ft = start_tick + step
            if ft >= max_ticks:
                return False, ft, x, y, bat, storm_ticks, nfz_hits, first_aim

            dt = ft - base_t
            if dt < 0:
                dt = 0
            elif dt > wh_len:
                dt = wh_len
            wx, wy = wind_h[dt]
            storms = storm_h[dt]
            nfzs = nfz_h_arr[dt]

            # Advance waypoint only when close AND shortcut doesn't clip NFZ/storm
            while wp_idx < n_wp:
                wpx, wpy = waypoints[wp_idx]
                dxw = x - wpx
                dyw = y - wpy
                if dxw * dxw + dyw * dyw <= wp_reach_sq:
                    nx_t, ny_t = waypoints[wp_idx + 1] if (wp_idx + 1 < n_wp) else (gx, gy)
                    if not _seg_hits_any_fast(x, y, nx_t, ny_t, nfzs, 1.5):
                        wp_idx += 1
                    else:
                        break
                else:
                    break

            if wp_idx < n_wp:
                tx, ty = waypoints[wp_idx]
                tr = 3.5
            else:
                tx, ty = gx, gy
                tr = goal_r

            in_s = _in_any_fast(x, y, storms, STORM_R_PAD)
            in_n = _in_any_fast(x, y, nfzs, NFZ_R_PAD)
            eff_speed = max_speed
            if in_s:
                eff_speed *= STORM_SPEED_MULT
            if in_n:
                eff_speed *= NFZ_SPEED_MULT

            ax, ay = _crab_aim(x, y, tx, ty, eff_speed, wx, wy, tr)
            if step == 0:
                first_aim = (ax, ay)

            nx, ny, drain, s_hit, n_hit = _step_physics_fast(
                x, y, ax, ay, max_speed, base_drain, payload_w, wx, wy, storms, nfzs, STORM_R_PAD
            )
            bat += drain
            if s_hit:
                storm_ticks += 1
            if n_hit:
                nfz_hits += 1
            x, y = nx, ny

            if wp_idx >= n_wp:
                dgx = x - gx
                dgy = y - gy
                if dgx * dgx + dgy * dgy <= goal_r_sq:
                    return True, ft + 1, x, y, bat, storm_ticks, nfz_hits, first_aim

        return False, start_tick + max_steps, x, y, bat, storm_ticks, nfz_hits, first_aim

    def _sparse_visibility_path(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        obstacles_nfz: list[tuple[float, float, float, str]],
        obstacles_storm: list[tuple[float, float, float, str]],
        avoid_storms: bool,
    ) -> tuple[tuple[float, float], ...] | None:
        nodes: list[tuple[float, float]] = [(sx, sy), (gx, gy)]
        for cx, cy, cr, _ in obstacles_nfz:
            rr = cr + 16.0
            for k in range(8):
                ang = k * 0.7853981633974483
                nx = cx + rr * _cos(ang)
                ny = cy + rr * _sin(ang)
                if 2.0 <= nx <= 998.0 and 2.0 <= ny <= 998.0:
                    if not _in_any_fast(nx, ny, obstacles_nfz, 2.0):
                        nodes.append((nx, ny))
        if avoid_storms:
            for cx, cy, cr, _ in obstacles_storm:
                rr = cr + 13.0
                for k in range(8):
                    ang = k * 0.7853981633974483
                    nx = cx + rr * _cos(ang)
                    ny = cy + rr * _sin(ang)
                    if 2.0 <= nx <= 998.0 and 2.0 <= ny <= 998.0:
                        if not _in_any_fast(nx, ny, obstacles_nfz, 2.0):
                            nodes.append((nx, ny))

        n = len(nodes)
        if n <= 2:
            return None

        dist_arr = [1e18] * n
        prev_arr = [-1] * n
        dist_arr[0] = 0.0
        frontier: list[tuple[float, int]] = [(0.0, 0)]

        while frontier:
            cur_d, u = heapq.heappop(frontier)
            if cur_d > dist_arr[u]:
                continue
            if u == 1:
                break
            ux, uy = nodes[u]
            for v in range(n):
                if v == u:
                    continue
                vx, vy = nodes[v]
                seg_d = _hypot(vx - ux, vy - uy)
                if seg_d < 1e-3:
                    continue
                w = seg_d
                if _seg_hits_any_fast(ux, uy, vx, vy, obstacles_nfz, 3.0):
                    w += 100000.0
                elif avoid_storms and _seg_hits_any_fast(ux, uy, vx, vy, obstacles_storm, 2.0):
                    w += seg_d * 2.3 + 95.0
                nd = cur_d + w
                if nd < dist_arr[v]:
                    dist_arr[v] = nd
                    prev_arr[v] = u
                    heapq.heappush(frontier, (nd, v))

        if prev_arr[1] == -1:
            return None
        path: list[tuple[float, float]] = []
        cur = 1
        while cur != 0 and cur != -1:
            if cur != 1:
                path.append(nodes[cur])
            cur = prev_arr[cur]
        path.reverse()
        return tuple(path) if path else None

    def _route_leg(
        self,
        drone_class: str,
        sx: float,
        sy: float,
        payload_w: float,
        gx: float,
        gy: float,
        goal_r: float,
        start_tick: int,
        time_value: float = 1.6,
        fast_detour: bool = False,
        use_cache: bool = True,
    ) -> tuple[bool, int, float, float, float, int, int, tuple[float, float]]:
        dgx = sx - gx
        dgy = sy - gy
        if dgx * dgx + dgy * dgy <= goal_r * goal_r:
            return True, start_tick, sx, sy, 0.0, 0, 0, _safe_xy(gx, gy)

        # Metric cache never overrides final emitted first_aim when start differs noticeably
        key = None
        if use_cache:
            key = (
                drone_class,
                round(sx, 0),
                round(sy, 0),
                round(gx, 0),
                round(gy, 0),
                int(goal_r),
                start_tick - self.wm.tick,
                int(payload_w * 2.0),
                fast_detour,
            )
            cached = self.wm.metric_cache.get(key)
            if cached is not None:
                return cached  # type: ignore[return-value]

        direct = self._sim_leg(drone_class, sx, sy, payload_w, gx, gy, goal_r, start_tick)
        if direct[0] and direct[5] == 0 and direct[6] == 0:
            if key is not None:
                self.wm.metric_cache[key] = direct
            return direct

        wm = self.wm
        spec = self.drone_specs[drone_class]
        est_ticks = max(3, min(26, _ceil(_hypot(gx - sx, gy - sy) / spec["max_speed"]) + 3))
        sample_dts = (0, max(1, est_ticks // 2), est_ticks)

        nfz_dict: dict[str, tuple[float, float, float, str]] = {}
        storm_dict: dict[str, tuple[float, float, float, str]] = {}
        for dt in sample_dts:
            ft = start_tick + dt
            for z in wm.nfzs_at(ft):
                if _seg_circle_sq(sx, sy, gx, gy, z[0], z[1], z[2] + 35.0):
                    if z[3] not in nfz_dict:
                        nfz_dict[z[3]] = z
            for s in wm.storms_at(ft):
                if _seg_circle_sq(sx, sy, gx, gy, s[0], s[1], s[2] + 35.0):
                    prev = storm_dict.get(s[3])
                    if prev is None or s[2] > prev[2]:
                        storm_dict[s[3]] = s

        # Also add any obstacles near midpoint if empty so visibility graph handles chained corridors
        if not nfz_dict and not storm_dict:
            if key is not None:
                self.wm.metric_cache[key] = direct
            return direct

        nfz_obs = list(nfz_dict.values())
        storm_obs = list(storm_dict.values())
        candidates = [direct]
        wp_sets: list[tuple[tuple[float, float], ...]] = []

        if fast_detour:
            for zcx, zcy, zr, _ in nfz_obs:
                for tp in _tangent_points(sx, sy, zcx, zcy, zr + 16.0):
                    wp_sets.append((tp,))
            for scx, scy, sr, _ in storm_obs:
                for tp in _tangent_points(sx, sy, scx, scy, sr + 12.0):
                    wp_sets.append((tp,))
            if len(nfz_obs) + len(storm_obs) >= 2:
                pv = self._sparse_visibility_path(sx, sy, gx, gy, nfz_obs, storm_obs, avoid_storms=True)
                if pv:
                    wp_sets.append(pv)
        else:
            for zcx, zcy, zr, _ in nfz_obs:
                for pad in (14.0, 26.0):
                    for tp in _tangent_points(sx, sy, zcx, zcy, zr + pad):
                        wp_sets.append((tp,))
            for scx, scy, sr, _ in storm_obs:
                for pad in (12.0, 24.0):
                    for tp in _tangent_points(sx, sy, scx, scy, sr + pad):
                        wp_sets.append((tp,))
            # Expand visibility search to include nearby secondary obstacles
            all_nfz = {z[3]: z for z in nfz_obs}
            all_storm = {s[3]: s for s in storm_obs}
            for dt in sample_dts:
                ft = start_tick + dt
                for z in wm.nfzs_at(ft):
                    if _seg_circle_sq(sx, sy, gx, gy, z[0], z[1], z[2] + 150.0):
                        all_nfz.setdefault(z[3], z)
                for s in wm.storms_at(ft):
                    if _seg_circle_sq(sx, sy, gx, gy, s[0], s[1], s[2] + 150.0):
                        prev = all_storm.get(s[3])
                        if prev is None or s[2] > prev[2]:
                            all_storm[s[3]] = s
            p_avoid = self._sparse_visibility_path(
                sx, sy, gx, gy, list(all_nfz.values()), list(all_storm.values()), avoid_storms=True
            )
            if p_avoid:
                wp_sets.append(p_avoid)
            if all_nfz and all_storm:
                p_nfz_only = self._sparse_visibility_path(
                    sx, sy, gx, gy, list(all_nfz.values()), list(all_storm.values()), avoid_storms=False
                )
                if p_nfz_only:
                    wp_sets.append(p_nfz_only)

        seen_wp: set[tuple[tuple[int, int], ...]] = set()
        for wps in wp_sets:
            sig = tuple((int(p[0] * 0.125), int(p[1] * 0.125)) for p in wps)
            if sig in seen_wp:
                continue
            seen_wp.add(sig)
            candidates.append(self._sim_leg(drone_class, sx, sy, payload_w, gx, gy, goal_r, start_tick, waypoints=wps))

        best = min(
            candidates,
            key=lambda r: (0 if r[0] else 1, r[6], r[4] + time_value * (r[1] - start_tick)),
        )
        if key is not None:
            self.wm.metric_cache[key] = best
        return best

    def _fast_leg_est(
        self,
        drone_class: str,
        sx: float,
        sy: float,
        payload_w: float,
        gx: float,
        gy: float,
        goal_r: float,
        start_tick: int,
    ) -> tuple[bool, int, float, float, float, int, int]:
        dx = gx - sx
        dy = gy - sy
        dist_raw = _hypot(dx, dy)
        if dist_raw <= goal_r:
            return True, start_tick, sx, sy, 0.0, 0, 0
        eff_dist = max(0.0, dist_raw - goal_r)
        spec = self.drone_specs[drone_class]
        max_speed = spec["max_speed"]
        base_drain = spec["base_drain"]
        wx, wy = self.wm.wind_at(start_tick)
        wind_along = WIND_DRIFT_FACTOR * (wx * (dx / dist_raw) + wy * (dy / dist_raw))
        eff_spd = max(5.0, max_speed + wind_along)

        mid_t = start_tick + max(0, int(eff_dist / eff_spd * 0.5))
        storms = self.wm.storms_at(mid_t)
        nfzs = self.wm.nfzs_at(mid_t)
        hit_s = _seg_hits_any_fast(sx, sy, gx, gy, storms, STORM_R_PAD + 4.0)
        hit_n = _seg_hits_any_fast(sx, sy, gx, gy, nfzs, NFZ_R_PAD + 4.0)

        detour_mult = 1.0
        if hit_n:
            detour_mult += 0.25
        if hit_s:
            detour_mult += 0.20
        d_est = eff_dist * detour_mult
        ticks = max(1, _ceil(d_est / eff_spd))
        if start_tick + ticks >= self.wm.max_ticks:
            return False, start_tick + ticks, gx, gy, 999.0, int(hit_s), int(hit_n)
        bat = ticks * (base_drain + WEIGHT_DRAIN_COEFF * payload_w) + DIST_DRAIN_COEFF * d_est
        if hit_s:
            bat += 2.5
        return True, start_tick + ticks, gx, gy, bat, int(hit_s), int(hit_n)

    def _best_recovery_hub(
        self,
        drone_class: str,
        x: float,
        y: float,
        payload_w: float,
        start_tick: int,
        battery: float,
        *,
        exact: bool = True,
        fast_detour: bool = True,
        require_online: bool = False,
        use_cache: bool = True,
        prefer_hub: str | None = None,
        hub_crowd: dict[str, int] | None = None,
        hub_demand: dict[str, float] | None = None,
    ) -> tuple[str | None, float, int, tuple[float, float], bool]:
        wm = self.wm
        best_choice: tuple[str | None, float, int, tuple[float, float], bool] = (None, 1e18, 999, (x, y), False)
        best_score = 1e18

        for hid in wm.hub_ids:
            h = wm.hubs_static[hid]
            hx, hy = float(h["x"]), float(h["y"])
            if exact:
                arrived, end_t, _ex, _ey, bat, st_t, nfz_h, aim = self._route_leg(
                    drone_class, x, y, payload_w, hx, hy, SAFE_DOCK_R, start_tick,
                    time_value=1.2, fast_detour=fast_detour, use_cache=use_cache,
                )
            else:
                arrived, end_t, _ex, _ey, bat, st_t, nfz_h = self._fast_leg_est(
                    drone_class, x, y, payload_w, hx, hy, SAFE_DOCK_R, start_tick
                )
                aim = (hx, hy)
            if not arrived:
                continue
            pstat = wm.hub_power_at(hid, end_t)
            if require_online and pstat == "OUTAGE":
                continue
            margin = self._safe_margin(start_tick, end_t, storm_near=(st_t > 0), drone_class=drone_class)
            if battery < bat + margin:
                continue
            outage_pen = 0.0
            if pstat == "OUTAGE":
                outage_pen = 10.0 + 1.8 * wm.hub_outage_remaining(hid, end_t)
            elif pstat == "WARNING":
                outage_pen = 3.0
            pads = float(h["charge_pads"])
            crowd_pen = 0.0
            if hub_crowd is not None:
                excess = hub_crowd.get(hid, 0) - pads
                if excess > 0:
                    crowd_pen = 7.5 * excess
                if hub_demand is not None:
                    d_val = hub_demand.get(hid, 0.0)
                    if d_val < 300.0 and hub_crowd.get(hid, 0) >= 2:
                        crowd_pen += 8.0
                    elif d_val > 1800.0 and hub_crowd.get(hid, 0) < pads + 1:
                        crowd_pen -= 7.0
            # Class-matched demand bonus: keep HEAVY drones near >7.5kg hubs and RUNNER near >4kg!
            h_obs = wm.hub_map.get(hid)
            waiting_bonus = -0.35 * min(12, h_obs["waiting_orders"]) if h_obs else 0.0
            pad_bonus = -1.2 * pads
            sticky_bonus = -16.0 if (prefer_hub is not None and hid == prefer_hub) else 0.0
            sc = bat + 1.0 * (end_t - start_tick) + outage_pen + waiting_bonus + pad_bonus + crowd_pen + sticky_bonus + 500.0 * nfz_h
            if sc < best_score:
                best_score = sc
                best_choice = (hid, bat, end_t, aim, pstat != "OUTAGE")
        return best_choice

    # ------------------------------------------------------------------
    # Multi-Order Batch Optimizer (Exact Permutations + Open-Jaw)
    # ------------------------------------------------------------------

    def _eval_sequence(
        self,
        drone_class: str,
        start_hub_id: str,
        sx: float,
        sy: float,
        battery: float,
        start_tick: int,
        seq: tuple[dict[str, Any], ...],
        *,
        exact: bool = False,
        fast_detour: bool = True,
        allow_no_return: bool = False,
        already_loaded: bool = False,
        use_cache: bool = True,
    ) -> dict[str, Any] | None:
        wm = self.wm
        cur_t = start_tick if already_loaded else (start_tick + 1)
        if cur_t >= wm.max_ticks:
            return None

        cur_x, cur_y = sx, sy
        cur_w = sum(float(o["weight"]) for o in seq)
        bat_used = 0.0
        storm_ticks = 0
        nfz_hits = 0
        load_tick_default = start_tick

        drop_ticks: list[int] = []
        raw_pts = 0.0
        d_work = 0.0
        first_aim: tuple[float, float] | None = None
        first_target_xy: tuple[float, float] | None = None
        n_seq = len(seq)

        for idx, o in enumerate(seq):
            ox, oy = float(o["x"]), float(o["y"])
            if idx + 1 < n_seq:
                nx_t, ny_t = float(seq[idx + 1]["x"]), float(seq[idx + 1]["y"])
                dx_n, dy_n = nx_t - ox, ny_t - oy
                dn = _hypot(dx_n, dy_n)
                if dn > 1e-3:
                    gx = ox + (dx_n / dn) * INTER_DROP_CLIP
                    gy = oy + (dy_n / dn) * INTER_DROP_CLIP
                    goal_r = INTER_DROP_R
                else:
                    gx, gy, goal_r = ox, oy, SAFE_DELIVERY_R
            else:
                gx, gy, goal_r = ox, oy, SAFE_DELIVERY_R

            if idx == 0:
                first_target_xy = (gx, gy)

            if exact:
                tv = 3.5 if o["priority"] == "CRITICAL" else (2.4 if o["priority"] == "URGENT" else 1.4)
                if o.get("perishable"):
                    tv += 1.5
                arrived, end_t, ex, ey, leg_bat, st_t, n_h, aim = self._route_leg(
                    drone_class, cur_x, cur_y, cur_w, gx, gy, goal_r, cur_t,
                    time_value=tv, fast_detour=fast_detour, use_cache=use_cache,
                )
                dl_o = int(o["deadline_tick"])
                if arrived and st_t == 0 and o["priority"] in ("CRITICAL", "URGENT") and dl_o < end_t <= dl_o + 4:
                    dir_res = self._sim_leg(drone_class, cur_x, cur_y, cur_w, gx, gy, goal_r, cur_t)
                    if dir_res[0] and dir_res[6] == 0 and dir_res[1] <= dl_o and (bat_used + dir_res[4] + 4.0 < battery):
                        arrived, end_t, ex, ey, leg_bat, st_t, n_h, aim = dir_res
            else:
                arrived, end_t, ex, ey, leg_bat, st_t, n_h = self._fast_leg_est(
                    drone_class, cur_x, cur_y, cur_w, gx, gy, goal_r, cur_t
                )
                aim = (gx, gy)

            if not arrived:
                return None
            if _hypot(ex - ox, ey - oy) > DELIVERY_RADIUS - 0.05:
                ex, ey = ox, oy
            if idx == 0:
                first_aim = aim

            drop_t = end_t
            if drop_t >= wm.max_ticks or drop_t > int(o["expire_tick"]):
                return None

            at_any_hub = False
            for h in wm.hubs_static.values():
                if _hypot(ex - float(h["x"]), ey - float(h["y"])) <= HUB_DOCK_RADIUS:
                    at_any_hub = True
                    break
            deliv_drain = 0.0
            if not at_any_hub:
                sm = STORM_BATTERY_MULT if _in_any_fast(ex, ey, wm.storms_at(drop_t), STORM_R_PAD) else 1.0
                deliv_drain = DELIVER_AIR_DRAIN * sm
                if _in_any_fast(ex, ey, wm.nfzs_at(drop_t), NFZ_R_PAD):
                    deliv_drain += NFZ_EXTRA_DRAIN
                    n_h += 1

        # Penalize stopping inside a WARNING NFZ right as it flips ACTIVE on next tick
            if _in_any_fast(ex, ey, wm.nfzs_at(drop_t + 1), NFZ_R_PAD):
                n_h += 1

            bat_used += leg_bat + deliv_drain
            storm_ticks += st_t
            nfz_hits += n_h

            lt = o["first_loaded_tick"] if o.get("first_loaded_tick") is not None else load_tick_default
            o_pts = _order_score_raw(o, int(lt), drop_t)
            if o_pts <= 0.0:
                return None
            dl_slack = int(o["deadline_tick"]) - drop_t
            if o["priority"] == "CRITICAL" and 0 <= dl_slack <= 8:
                o_pts *= 1.18
            elif o["priority"] == "URGENT" and 0 <= dl_slack <= 6:
                o_pts *= 1.10
            raw_pts += o_pts

            oh = wm.hubs_static[o["origin_hub_id"]]
            d_work += (float(o["weight"]) + WORK_WEIGHT_FLOOR) * _hypot(ox - float(oh["x"]), oy - float(oh["y"]))

            cur_x, cur_y = ex, ey
            cur_t = drop_t + 1
            cur_w = max(0.0, cur_w - float(o["weight"]))
            drop_ticks.append(drop_t)

        last_drop_t = drop_ticks[-1]
        min_rtb_dist = min(
            max(0.0, _hypot(cur_x - float(h["x"]), cur_y - float(h["y"])) - SAFE_DOCK_R)
            for h in wm.hubs_static.values()
        )
        min_rtb_ticks = _ceil(min_rtb_dist / self.drone_specs[drone_class]["max_speed"])
        no_return_ok = allow_no_return and (last_drop_t + min_rtb_ticks + 2 >= wm.max_ticks)

        # Last-shift no-return only when hovering to end actually fits & beats an impossible/costly RTB
        hov_need = wm.hover_drain_to_end(cur_x, cur_y, last_drop_t + 1) + 0.9 if no_return_ok else 1e18
        rec_hub_c, rec_bat_c, rec_end_c, _rec_aim_c, rec_pow_c = self._best_recovery_hub(
            drone_class, cur_x, cur_y, 0.0, cur_t, battery - bat_used,
            exact=exact, fast_detour=fast_detour, use_cache=use_cache,
        )
        if no_return_ok and (battery >= bat_used + hov_need) and (rec_hub_c is None or (hov_need - 0.9) < rec_bat_c):
            rec_hub = None
            rec_bat = 0.0
            end_t = last_drop_t + 1
            rec_powered = True
            total_bat = bat_used
        else:
            if rec_hub_c is None:
                return None
            rec_hub = rec_hub_c
            rec_bat = rec_bat_c
            end_t = rec_end_c
            rec_powered = rec_pow_c
            total_bat = bat_used + rec_bat

        trip_margin = 0.0 if rec_hub is None else self._safe_margin(start_tick, end_t, storm_near=(storm_ticks > 0), drone_class=drone_class)
        if rec_hub is not None and battery < total_bat + trip_margin:
            return None

        tp = wm.est_total_possible()
        val_sla_early_pts = raw_pts / tp
        # Include remaining hover drain if endgame no-return so efficiency accounts for it truthfully
        bat_for_eff = (total_bat + (hov_need - 0.9)) if rec_hub is None else total_bat
        eff_pts = wm.marginal_efficiency_pts(d_work, bat_for_eff)
        nfz_pen = 22.0 * nfz_hits
        outage_pen = 1.6 if (rec_hub is not None and not rec_powered) else 0.0

        total_pts = val_sla_early_pts + eff_pts - nfz_pen - outage_pen
        if rec_hub is None:
            charge_ticks = 0.0
        else:
            total_pads = max(1, sum(int(h["charge_pads"]) for h in wm.hubs_static.values()))
            pad_pressure = min(1.45, max(0.75, len(self.drone_index) / (2.0 * total_pads)))
            charge_ticks = (total_bat / CHARGE_RATE_PER_TICK) * (0.80 * pad_pressure)
        eff_ticks = max(1.0, (last_drop_t + 1 - start_tick) + 0.55 * (end_t - (last_drop_t + 1)) + charge_ticks)
        lam = wm.tick_shadow_price()
        # Lagrangian net profit over fleet opportunity cost: unlocks optimal multi-order batching!
        score_val = total_pts - lam * eff_ticks
        # Tiny tie-break reward per extra order batched when net profit is close
        if n_seq >= 2:
            score_val += 0.12 * (n_seq - 1)

        return {
            "kind": "DELIVER_BATCH",
            "orders": seq,
            "order_ids": tuple(o["id"] for o in seq),
            "start_hub_id": start_hub_id,
            "recovery_hub_id": rec_hub,
            "no_return": rec_hub is None,
            "total_pts": total_pts,
            "eff_ticks": eff_ticks,
            "rate": score_val,
            "total_bat": total_bat,
            "bat_out": bat_used,
            "drop_ticks": drop_ticks,
            "end_tick": end_t,
            "nfz_hits": nfz_hits,
            "storm_ticks": storm_ticks,
            "first_aim": first_aim or first_target_xy,
            "d_work": d_work,
        }

    def _build_best_batches(
        self,
        drone: dict[str, Any],
        hub_id: str,
        pool: list[dict[str, Any]],
        battery_override: float | None = None,
        start_tick_override: int | None = None,
        max_results: int = 8,
    ) -> list[dict[str, Any]]:
        wm = self.wm
        dclass = drone["drone_class"]
        max_payload = float(drone["max_payload"])
        bat = float(drone["battery"]) if battery_override is None else battery_override
        st_tick = wm.tick if start_tick_override is None else start_tick_override
        # Use ACTUAL drone position when docked so Phase 4 and Phase 1 match 100%!
        sx, sy = float(drone["x"]), float(drone["y"])

        feasible = [
            o for o in pool
            if float(o["weight"]) <= max_payload + 1e-6
            and int(o["expire_tick"]) >= st_tick + 2
        ]
        if not feasible:
            return []

        def _seed_key(o: dict[str, Any]) -> float:
            d = max(80.0, _hypot(float(o["x"]) - sx, float(o["y"]) - sy))
            pw = PRIORITY_WEIGHTS.get(o["priority"], 1.0)
            rem = max(1, int(o["deadline_tick"]) - st_tick)
            urg = 1.35 if (rem <= 22 and o["priority"] != "STANDARD") else 1.0
            wt_bonus = 1.25 if (dclass == "HEAVY" and float(o["weight"]) > 7.5) else (
                1.12 if (dclass == "RUNNER" and float(o["weight"]) > 4.0) else 1.0
            )
            return float(o["base_reward"]) * pw * urg * wt_bonus / (d + 120.0)

        feasible.sort(key=lambda o: (-_seed_key(o), int(o["deadline_tick"]), o["id"]))
        max_seeds = 14 if dclass == "HEAVY" else (12 if dclass == "RUNNER" else 10)
        seeds = feasible[:max_seeds]
        extra_ids = {o["id"] for o in seeds}
        for o in sorted(feasible, key=lambda x: (-float(x["weight"]), x["id"]))[:3]:
            if o["id"] not in extra_ids:
                seeds.append(o)
                extra_ids.add(o["id"])
        for o in sorted(
            [x for x in feasible if x["priority"] == "CRITICAL"],
            key=lambda x: (int(x["deadline_tick"]), x["id"]),
        )[:4]:
            if o["id"] not in extra_ids:
                seeds.append(o)
                extra_ids.add(o["id"])

        cand_sets: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for o in seeds:
            cand_sets[(o["id"],)] = [o]

        max_batch_k = 4 if dclass == "HEAVY" else (3 if dclass == "RUNNER" else 2)

        for s1 in seeds[:10]:
            s1x, s1y = float(s1["x"]), float(s1["y"])
            s1dx, s1dy = s1x - sx, s1y - sy
            s1d = max(1.0, _hypot(s1dx, s1dy))
            s1w = float(s1["weight"])
            if s1w + 1.0 > max_payload:
                continue

            neighbors: list[tuple[float, dict[str, Any]]] = []
            for o2 in feasible[:30]:
                if o2["id"] == s1["id"] or s1w + float(o2["weight"]) > max_payload + 1e-6:
                    continue
                o2x, o2y = float(o2["x"]), float(o2["y"])
                d_between = _hypot(o2x - s1x, o2y - s1y)
                o2dx, o2dy = o2x - sx, o2y - sy
                o2d = max(1.0, _hypot(o2dx, o2dy))
                cos_ang = (s1dx * o2dx + s1dy * o2dy) / (s1d * o2d)
                if d_between <= 340.0 or cos_ang >= 0.42:
                    o2_val = float(o2["base_reward"]) * PRIORITY_WEIGHTS.get(o2["priority"], 1.0)
                    neighbors.append((o2_val / (d_between + 130.0), o2))
            neighbors.sort(key=lambda x: (-x[0], x[1]["id"]))

            top_nb = [o for _, o in neighbors[:7]]
            for o2 in top_nb:
                key2 = tuple(sorted((s1["id"], o2["id"])))
                if key2 not in cand_sets:
                    cand_sets[key2] = [s1, o2]

            if max_batch_k >= 3 and len(top_nb) >= 2:
                for i in range(min(4, len(top_nb))):
                    o2 = top_nb[i]
                    w2 = s1w + float(o2["weight"])
                    group = [s1, o2]
                    for o3 in top_nb[i + 1 :]:
                        if w2 + float(o3["weight"]) <= max_payload + 1e-6:
                            key3 = tuple(sorted(x["id"] for x in (group + [o3])))
                            if key3 not in cand_sets:
                                cand_sets[key3] = group + [o3]
                            if max_batch_k >= 4:
                                w3 = w2 + float(o3["weight"])
                                g3 = group + [o3]
                                for o4 in top_nb[i + 2 :]:
                                    if o4["id"] == o3["id"]:
                                        continue
                                    if w3 + float(o4["weight"]) <= max_payload + 1e-6:
                                        key4 = tuple(sorted(x["id"] for x in (g3 + [o4])))
                                        if key4 not in cand_sets:
                                            cand_sets[key4] = g3 + [o4]
                                        break
                            if len(cand_sets) > 96:
                                break
                    if len(cand_sets) > 96:
                        break

        allow_nr = (wm.max_ticks - st_tick) <= 45
        fast_ranked: list[dict[str, Any]] = []
        for group in cand_sets.values():
            best_g: dict[str, Any] | None = None
            perms = itertools.permutations(group) if len(group) <= 4 else (tuple(group),)
            for perm in perms:
                ev = self._eval_sequence(
                    dclass, hub_id, sx, sy, bat, st_tick, perm,
                    exact=False, allow_no_return=allow_nr, already_loaded=False,
                )
                if ev is not None and (best_g is None or ev["rate"] > best_g["rate"]):
                    best_g = ev
            if best_g is not None:
                fast_ranked.append(best_g)

        if not fast_ranked:
            return []

        fast_ranked.sort(key=lambda r: (-r["rate"], r["order_ids"]))
        exact_results: list[dict[str, Any]] = []
        for cand in fast_ranked[: min(len(fast_ranked), max(6, max_results))]:
            ev = self._eval_sequence(
                dclass, hub_id, sx, sy, bat, st_tick, cand["orders"],
                exact=True, fast_detour=True, allow_no_return=allow_nr, already_loaded=False,
            )
            if ev is not None:
                exact_results.append(ev)
        exact_results.sort(key=lambda r: (-r["rate"], r["order_ids"]))
        return exact_results[:max_results]

    # ------------------------------------------------------------------
    # Persistent Zero-Tick Hub-to-Hub Relay Planner
    # ------------------------------------------------------------------

    def _build_relay_candidates(
        self,
        drone: dict[str, Any],
        hub_id: str,
        pool: list[dict[str, Any]],
        drones_by_hub: dict[str, list[dict[str, Any]]],
        avail_by_hub: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        wm = self.wm
        if len(wm.hub_ids) < 2:
            return []
        dclass = drone["drone_class"]
        if wm.max_ticks - wm.tick < 20:
            return []

        sx, sy = float(drone["x"]), float(drone["y"])
        max_payload = float(drone["max_payload"])
        bat = float(drone["battery"])
        is_scout = (dclass == "SCOUT")

        by_mid: dict[str, list[dict[str, Any]]] = {}
        for o in pool:
            wt = float(o["weight"])
            if wt > max_payload + 1e-6:
                continue
            ox, oy = float(o["x"]), float(o["y"])
            d_src = _hypot(ox - sx, oy - sy)
            dir_ok, dir_end, _, _, dir_bat, dir_st, _ = self._fast_leg_est(
                dclass, sx, sy, wt, ox, oy, SAFE_DELIVERY_R, wm.tick + 1
            )
            direct_feasible = dir_ok and (bat >= dir_bat + self._safe_margin(wm.tick + 1, dir_end, storm_near=(dir_st > 0), drone_class=dclass))
            # Check if order is actually reachable round-trip/open-jaw at full battery
            best_rec_any = min(max(0.0, _hypot(ox - float(h["x"]), oy - float(h["y"])) - SAFE_DOCK_R) for h in wm.hubs_static.values())
            rt_est_ok = dir_ok and (dir_bat + 0.3 + best_rec_any * 0.065 <= float(drone["max_battery"]) - 2.0)

            best_mid = None
            best_gain = 0.0
            for mid_id in wm.hub_ids:
                if mid_id == hub_id or mid_id == o["origin_hub_id"]:
                    continue
                hm = wm.hubs_static[mid_id]
                d_mid = _hypot(ox - float(hm["x"]), oy - float(hm["y"]))
                d_hop = wm.hub_dist[(hub_id, mid_id)]
                gain = d_src - d_mid
                min_gain = 120.0 if is_scout else 75.0
                if gain >= min_gain and (d_hop + d_mid <= 1.32 * d_src):
                    # Scouts only relay unreachable orders (frees idle CRITICAL dock_full ticks on spoke maps!)
                    if is_scout and rt_est_ok and d_src <= 600.0:
                        continue
                    if o.get("perishable") and rt_est_ok and d_src <= 560.0:
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_mid = mid_id
            if best_mid is not None:
                by_mid.setdefault(best_mid, []).append(o)

        results: list[dict[str, Any]] = []
        for mid_id, items in by_mid.items():
            hm = wm.hubs_static[mid_id]
            mx, my = float(hm["x"]), float(hm["y"])
            local_mid_drones = drones_by_hub.get(mid_id, [])
            max_mid_cap = max((float(d["max_payload"]) for d in local_mid_drones), default=16.0)
            if not is_scout and not local_mid_drones and len(items) < 2:
                continue

            items_sorted = sorted(
                items,
                key=lambda o: (
                    0 if float(o["weight"]) <= max_mid_cap else 1,
                    -PRIORITY_WEIGHTS.get(o["priority"], 1.0) * float(o["base_reward"]),
                    int(o["deadline_tick"]),
                    o["id"],
                ),
            )
            est_hop_t = _ceil(wm.hub_dist[(hub_id, mid_id)] / self.drone_specs[dclass]["max_speed"]) + 1
            batch: list[dict[str, Any]] = []
            tot_w = 0.0
            for o in items_sorted:
                ow = float(o["weight"])
                if tot_w + ow > max_payload + 1e-6:
                    continue
                d_mid = _hypot(float(o["x"]) - mx, float(o["y"]) - my)
                est_second_leg = _ceil(max(0.0, d_mid - DELIVERY_RADIUS) / 30.0) + 2
                if wm.tick + est_hop_t + est_second_leg > int(o["expire_tick"]) or wm.tick + est_hop_t + est_second_leg >= wm.max_ticks:
                    continue
                batch.append(o)
                tot_w += ow
                if len(batch) >= (2 if is_scout else 5):
                    break
            if not batch:
                continue

            arrived, end_t, _ex, _ey, leg_bat, st_t, nfz_h, first_aim = self._route_leg(
                dclass, sx, sy, tot_w, mx, my, SAFE_DOCK_R, wm.tick + 1, time_value=1.5, fast_detour=True
            )
            if not arrived or nfz_h > 0:
                continue
            margin = self._safe_margin(wm.tick + 1, end_t, storm_near=(st_t > 0), drone_class=dclass)
            if bat < leg_bat + margin:
                continue
            if wm.hub_power_at(mid_id, end_t) == "OUTAGE":
                esc_hub, _eb, _, _, _ = self._best_recovery_hub(
                    dclass, mx, my, 0.0, end_t + 1, bat - leg_bat, exact=False, require_online=True
                )
                if esc_hub is None and wm.hub_outage_remaining(mid_id, end_t) > 10:
                    continue

            # Stop wasting HEAVY/RUNNER relays on single-order STANDARD/reachable trips!
            if len(batch) == 1:
                o0 = batch[0]
                d_src0 = _hypot(float(o0["x"]) - sx, float(o0["y"]) - sy)
                ok_direct, d_end0, _, _, d_bat0, d_st0, _ = self._fast_leg_est(
                    dclass, sx, sy, tot_w, float(o0["x"]), float(o0["y"]), SAFE_DELIVERY_R, wm.tick + 1
                )
                if not is_scout:
                    if o0["priority"] == "STANDARD":
                        continue
                    best_rec0 = min(max(0.0, _hypot(float(o0["x"]) - float(h["x"]), float(o0["y"]) - float(h["y"])) - SAFE_DOCK_R) for h in wm.hubs_static.values())
                    if ok_direct and (d_bat0 + 0.3 + best_rec0 * 0.065 <= float(drone["max_battery"]) - 4.0) and d_src0 < 660.0:
                        continue

            # Check backhaul synergy at target mid_id!
            backhaul_bonus = 1.0
            if avail_by_hub is not None:
                mid_wait = avail_by_hub.get(mid_id, ())
                bh_cnt = 0
                for mo in mid_wait:
                    if _hypot(float(mo["x"]) - sx, float(mo["y"]) - sy) + 60.0 < _hypot(float(mo["x"]) - mx, float(mo["y"]) - my):
                        bh_cnt += 1
                if bh_cnt >= 2:
                    backhaul_bonus = 1.12

            tp = wm.est_total_possible()
            est_pts = 0.0
            for o in batch:
                d_mid = _hypot(float(o["x"]) - mx, float(o["y"]) - my)
                drop_est = end_t + _ceil(max(0.0, d_mid - DELIVERY_RADIUS) / 32.0) + (2 if is_scout else 1)
                lt = o["first_loaded_tick"] if o.get("first_loaded_tick") is not None else wm.tick
                est_pts += _order_score_raw(o, int(lt), drop_est) / tp
            relay_val = 0.80 * est_pts * backhaul_bonus
            if local_mid_drones:
                relay_val *= 1.15
            if dclass == "HEAVY":
                relay_val *= 1.15
            eff_ticks = max(2.0, (end_t + 1 - wm.tick) + (leg_bat / CHARGE_RATE_PER_TICK) * 0.70)
            lam = wm.tick_shadow_price()
            second_leg_ticks = sum(max(3.0, _hypot(float(o["x"]) - mx, float(o["y"]) - my) / 32.0) for o in batch) * 0.65
            relay_score = relay_val - lam * (eff_ticks + second_leg_ticks)
            results.append({
                "kind": "RELAY_BATCH",
                "orders": tuple(batch),
                "order_ids": tuple(o["id"] for o in batch),
                "start_hub_id": hub_id,
                "target_hub_id": mid_id,
                "total_pts": relay_val,
                "eff_ticks": eff_ticks,
                "rate": relay_score,
                "total_bat": leg_bat,
                "end_tick": end_t,
                "nfz_hits": nfz_h,
                "first_aim": first_aim,
            })

        results.sort(key=lambda r: (-r["rate"], r["order_ids"]))
        return results[:3]

    # ------------------------------------------------------------------
    # Recon Planner (Sensor-Rim Grazing & Active-Tick Timing)
    # ------------------------------------------------------------------

    def _recon_rim_target(
        self, sx: float, sy: float, rz: dict[str, Any], sensor_r: float
    ) -> tuple[float, float]:
        rx, ry = float(rz["x"]), float(rz["y"])
        rim_r = max(1.0, sensor_r - 4.0)
        dx, dy = sx - rx, sy - ry
        d = _hypot(dx, dy)
        if d <= rim_r:
            return _safe_xy(sx, sy)
        return _safe_xy(rx + (dx / d) * rim_r, ry + (dy / d) * rim_r)

    def _plan_recon_assignments(
        self,
        ready_drones: list[dict[str, Any]],
        claimed_drones: set[str],
    ) -> dict[str, dict[str, Any]]:
        wm = self.wm
        assignments: dict[str, dict[str, Any]] = {}
        unscanned = [
            rz for rz in wm.all_recon.values()
            if not rz["scanned"]
            and wm.tick <= int(rz["expire_tick"]) - 3
            and (wm.max_ticks - wm.tick) >= 22
        ]
        if not unscanned:
            return assignments

        unscanned.sort(key=lambda z: (
            0 if int(z["expire_tick"]) - wm.tick <= 28 else 1,
            int(z["active_tick"]),
            -int(z.get("hidden_order_count", 0)),
            z["id"],
        ))

        for rz in unscanned:
            active_t = int(rz["active_tick"])
            if wm.tick < active_t - 20:
                continue

            best_did: str | None = None
            best_plan: dict[str, Any] | None = None
            best_score = 1e18

            for d in ready_drones:
                did = d["id"]
                if did in claimed_drones or d["cargo"]:
                    continue
                dclass = d["drone_class"]
                sr = float(d["sensor_radius"])
                rx, ry = float(rz["x"]), float(rz["y"])
                if _hypot(d["x"] - rx, d["y"] - ry) <= sr - 1.5 and wm.tick >= active_t:
                    best_did = None
                    break

                tx, ty = self._recon_rim_target(d["x"], d["y"], rz, sr)
                arrived, end_t, ex, ey, leg_bat, st_t, nfz_h, aim = self._route_leg(
                    dclass, d["x"], d["y"], 0.0, tx, ty, 3.0, wm.tick, time_value=1.8, fast_detour=True
                )
                if not arrived or nfz_h > 0:
                    continue
                eta_t = end_t - wm.tick
                if wm.tick + eta_t < active_t - 1 or end_t > int(rz["expire_tick"]):
                    continue
                rec_hub, _rb, _, _, _ = self._best_recovery_hub(
                    dclass, ex, ey, 0.0, end_t, d["battery"] - leg_bat, exact=False
                )
                if rec_hub is None:
                    continue
                class_pen = 0.0 if dclass == "SCOUT" else (14.0 if dclass == "RUNNER" else 36.0)
                sc = eta_t * 2.2 + leg_bat * 0.8 + class_pen
                if sc < best_score:
                    best_score = sc
                    best_did = did
                    best_plan = {
                        "type": "MOVE",
                        "drone_id": did,
                        "x": aim[0],
                        "y": aim[1],
                        "debug_label": f"rz_{rz['id']}_rim",
                    }
            if best_did is not None and best_plan is not None:
                assignments[best_did] = best_plan
                claimed_drones.add(best_did)

        return assignments

    # ------------------------------------------------------------------
    # Main Per-Tick Decision Pipeline
    # ------------------------------------------------------------------

    def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        wm = self.wm
        wm.update(state)

        orders_map: dict[str, dict[str, Any]] = {o["id"]: o for o in state["orders"]}
        drones: list[dict[str, Any]] = state["drones"]
        hubs_list: list[dict[str, Any]] = state["hubs"]

        actions_by_id: dict[str, dict[str, Any]] = {}
        claimed_orders: set[str] = set()
        claimed_drones: set[str] = set()
        unloaded_this_tick: dict[tuple[str, str], int] = {}

        def _docked_hub(d: dict[str, Any]) -> dict[str, Any] | None:
            dx, dy = float(d["x"]), float(d["y"])
            for h in hubs_list:
                if _hypot(dx - float(h["x"]), dy - float(h["y"])) <= HUB_DOCK_RADIUS:
                    return h
            return None

        avail_by_hub: dict[str, list[dict[str, Any]]] = {hid: [] for hid in wm.hub_ids}
        for o in state["orders"]:
            if o["status"] == "AVAILABLE":
                avail_by_hub.setdefault(o["hub_id"], []).append(o)

        all_alive = [d for d in drones if not d["crashed"]]
        drones_by_hub: dict[str, list[dict[str, Any]]] = {hid: [] for hid in wm.hub_ids}
        for d in all_alive:
            if not d["cargo"]:
                self.relay_intent.pop(d["id"], None)
            dh = _docked_hub(d)
            if dh is not None:
                drones_by_hub[dh["id"]].append(d)
                self.rtb_target.pop(d["id"], None)

        # Clean expired unload cooldowns
        expired_cd = [k for k, v in self.unload_cooldown.items() if v <= wm.tick]
        for k in expired_cd:
            del self.unload_cooldown[k]

        # TRUE demand per hub (total + class-specific >7.5kg / >4.0kg for smart HEAVY/RUNNER balance)
        hub_demand: dict[str, float] = {hid: 0.0 for hid in wm.hub_ids}
        hub_heavy_demand: dict[str, float] = {hid: 0.0 for hid in wm.hub_ids}
        for hid in wm.hub_ids:
            for o in avail_by_hub.get(hid, ()):
                val = float(o["base_reward"]) * PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                hub_demand[hid] += val
                if float(o["weight"]) > 7.5:
                    hub_heavy_demand[hid] += val
        for rinfo in self.relay_intent.values():
            hub_demand[rinfo["target_hub_id"]] += 450.0 * len(rinfo["order_ids"])

        # Track how many drones are currently docked at or returning to each hub
        hub_fleet: dict[str, int] = {hid: len(drones_by_hub[hid]) for hid in wm.hub_ids}
        for d in all_alive:
            if _docked_hub(d) is None:
                rt = self.rtb_target.get(d["id"])
                if rt in hub_fleet:
                    hub_fleet[rt] += 1

        # --------------------------------------------------------------
        # PHASE 1: Committed cargo drones (relays first, then deliveries)
        # --------------------------------------------------------------
        for d in all_alive:
            if not d["cargo"]:
                continue
            did = d["id"]
            dclass = d["drone_class"]
            dx, dy = float(d["x"]), float(d["y"])
            bat = float(d["battery"])
            dh = _docked_hub(d)
            carried = [orders_map[oid] for oid in d["cargo"] if oid in orders_map]
            if not carried:
                self.relay_intent.pop(did, None)
                continue

            # 1A. Persistent Relay Mission execution!
            rinfo = self.relay_intent.get(did)
            if rinfo is not None:
                target_hid = rinfo["target_hub_id"]
                relay_oids = [o["id"] for o in carried if o["id"] in rinfo["order_ids"]]
                if not relay_oids:
                    self.relay_intent.pop(did, None)
                elif dh is not None and dh["id"] == target_hid:
                    # Arrived at target relay hub! Unload for 0-tick same-tick handoff!
                    uid_idx = self.drone_index[did]
                    actions_by_id[did] = {
                        "type": "UNLOAD", "drone_id": did, "hub_id": target_hid,
                        "order_ids": relay_oids, "debug_label": f"rly_ul_{target_hid}",
                    }
                    for oid in relay_oids:
                        unloaded_this_tick[(target_hid, oid)] = uid_idx
                        avail_by_hub[target_hid].append(orders_map[oid])
                    self.relay_intent.pop(did, None)
                    claimed_drones.add(did)
                    continue
                else:
                    # Fly toward target relay hub with exact routing!
                    hm = wm.hubs_static[target_hid]
                    arrived, end_t, _ex, _ey, leg_bat, st_t, nfz_h, aim = self._route_leg(
                        dclass, dx, dy, float(d["payload_weight"]),
                        float(hm["x"]), float(hm["y"]), SAFE_DOCK_R, wm.tick,
                        time_value=1.8, fast_detour=False, use_cache=False,
                    )
                    if arrived and nfz_h == 0 and bat >= leg_bat + self._safe_margin(wm.tick, end_t, storm_near=(st_t > 0)):
                        actions_by_id[did] = {
                            "type": "MOVE", "drone_id": did, "x": aim[0], "y": aim[1],
                            "debug_label": f"rly_fly->{target_hid}",
                        }
                        claimed_drones.add(did)
                        continue
                    # Relay no longer feasible with current battery/hazard!
                    if dh is not None:
                        if wm.hub_power_at(dh["id"], wm.tick) != "OUTAGE" and bat < float(d["max_battery"]) - 1.5:
                            actions_by_id[did] = {"type": "CHARGE", "drone_id": did, "hub_id": dh["id"], "debug_label": "rly_chg"}
                        else:
                            uid_idx = self.drone_index[did]
                            u_ids = [o["id"] for o in carried]
                            actions_by_id[did] = {
                                "type": "UNLOAD", "drone_id": did, "hub_id": dh["id"],
                                "order_ids": u_ids, "debug_label": f"rly_abrt_{dh['id']}",
                            }
                            for oid in u_ids:
                                unloaded_this_tick[(dh["id"], oid)] = uid_idx
                                avail_by_hub[dh["id"]].append(orders_map[oid])
                                self.unload_cooldown[(dh["id"], oid)] = wm.tick + 5
                            self.relay_intent.pop(did, None)
                        claimed_drones.add(did)
                        continue
                    else:
                        # Airborne emergency divert to closest reachable hub
                        self.relay_intent.pop(did, None)

            # 1B. Normal delivery execution while docked with cargo
            allow_nr = (wm.max_ticks - wm.tick) <= 45
            if dh is not None:
                hid = dh["id"]
                pstat = wm.hub_power_at(hid, wm.tick)
                # Deliverable right here?
                for o in carried:
                    if _hypot(dx - float(o["x"]), dy - float(o["y"])) <= DELIVERY_RADIUS:
                        actions_by_id[did] = {"type": "DELIVER", "drone_id": did, "order_id": o["id"], "debug_label": "hub_deliv"}
                        claimed_drones.add(did)
                        break
                if did in claimed_drones:
                    continue

                best_ev = None
                perms = itertools.permutations(carried) if len(carried) <= 4 else (tuple(carried),)
                for perm in perms:
                    ev = self._eval_sequence(
                        dclass, hid, dx, dy, bat, wm.tick, perm,
                        exact=True, fast_detour=False, allow_no_return=allow_nr,
                        already_loaded=True, use_cache=False,
                    )
                    if ev is not None and (best_ev is None or ev["rate"] > best_ev["rate"]):
                        best_ev = ev
                if best_ev is not None:
                    ax, ay = best_ev["first_aim"]
                    actions_by_id[did] = {
                        "type": "MOVE", "drone_id": did, "x": ax, "y": ay,
                        "debug_label": f"fly{len(carried)}->{best_ev['orders'][0]['id']}",
                    }
                    claimed_drones.add(did)
                    continue

                # If battery is not full and powered, charge instead of unloading ping-pong!
                if pstat != "OUTAGE" and bat < float(d["max_battery"]) - 1.5:
                    actions_by_id[did] = {"type": "CHARGE", "drone_id": did, "hub_id": hid, "debug_label": "chg_cargo"}
                else:
                    uid_idx = self.drone_index[did]
                    u_ids = [o["id"] for o in carried]
                    actions_by_id[did] = {
                        "type": "UNLOAD", "drone_id": did, "hub_id": hid,
                        "order_ids": u_ids, "debug_label": f"ul_{hid}",
                    }
                    for oid in u_ids:
                        unloaded_this_tick[(hid, oid)] = uid_idx
                        avail_by_hub[hid].append(orders_map[oid])
                        self.unload_cooldown[(hid, oid)] = wm.tick + 6
                claimed_drones.add(did)
                continue

            # 1C. Airborne with cargo: deliver if in range AND safe afterwards!
            in_range = [
                o for o in carried
                if _hypot(dx - float(o["x"]), dy - float(o["y"])) <= DELIVERY_RADIUS
            ]
            if in_range:
                in_range.sort(key=lambda o: (
                    -PRIORITY_WEIGHTS.get(o["priority"], 1.0),
                    0 if o.get("perishable") else 1,
                    -float(o.get("decay_rate", 0.0)),
                    -float(o["weight"]),
                    int(o["deadline_tick"]),
                    o["id"],
                ))
                o0 = in_range[0]
                sm = STORM_BATTERY_MULT if _in_any_fast(dx, dy, wm.storms_at(wm.tick), STORM_R_PAD) else 1.0
                d_drain = DELIVER_AIR_DRAIN * sm
                if _in_any_fast(dx, dy, wm.nfzs_at(wm.tick), NFZ_R_PAD):
                    d_drain += NFZ_EXTRA_DRAIN
                post_w = max(0.0, float(d["payload_weight"]) - float(o0["weight"]))
                rec_ok, *_ = self._best_recovery_hub(
                    dclass, dx, dy, post_w, wm.tick + 1, bat - d_drain, exact=True, fast_detour=True, use_cache=False
                )
                end_nr_ok = allow_nr and (bat >= d_drain + wm.hover_drain_to_end(dx, dy, wm.tick + 1) + 0.5)
                # Always DELIVER when already inside DELIVERY_RADIUS: costs only 0.3 bat (0 at hub)
                # while immediately shedding weight (saves 0.12*w per tick on return leg!) and preventing
                # MOVE-in-place loops.
                if (rec_ok is not None and bat >= d_drain + 0.45) or end_nr_ok or (bat >= d_drain + 0.45 and float(o0["weight"]) >= 2.5 and not allow_nr):
                    actions_by_id[did] = {
                        "type": "DELIVER", "drone_id": did, "order_id": o0["id"],
                        "debug_label": f"drop_{o0['priority'][:4]}",
                    }
                    claimed_drones.add(did)
                    continue

            # 1D. Re-optimize airborne drop sequence from exact current position
            best_ev = None
            perms = itertools.permutations(carried) if len(carried) <= 4 else (tuple(carried),)
            for perm in perms:
                ev = self._eval_sequence(
                    dclass, "", dx, dy, bat, wm.tick, perm,
                    exact=True, fast_detour=True, allow_no_return=allow_nr,
                    already_loaded=True, use_cache=False,
                )
                if ev is not None and (best_ev is None or ev["rate"] > best_ev["rate"]):
                    best_ev = ev
            if best_ev is not None:
                o_first = best_ev["orders"][0]
                if _hypot(dx - float(o_first["x"]), dy - float(o_first["y"])) <= DELIVERY_RADIUS:
                    sm_f = STORM_BATTERY_MULT if _in_any_fast(dx, dy, wm.storms_at(wm.tick), STORM_R_PAD) else 1.0
                    d_drain_f = DELIVER_AIR_DRAIN * sm_f + (NFZ_EXTRA_DRAIN if _in_any_fast(dx, dy, wm.nfzs_at(wm.tick), NFZ_R_PAD) else 0.0)
                    if bat >= d_drain_f + 0.4:
                        actions_by_id[did] = {"type": "DELIVER", "drone_id": did, "order_id": o_first["id"], "debug_label": f"drop_{o_first['priority'][:4]}"}
                        claimed_drones.add(did)
                        continue
                ax, ay = best_ev["first_aim"]
                lbl = f"end->{o_first['id']}" if best_ev["no_return"] else f"b{len(carried)}->{o_first['id']}"
                actions_by_id[did] = {"type": "MOVE", "drone_id": did, "x": ax, "y": ay, "debug_label": lbl}
                claimed_drones.add(did)
                continue

            if len(carried) > 1:
                best_sub = None
                for o in carried:
                    ev = self._eval_sequence(
                        dclass, "", dx, dy, bat, wm.tick, (o,),
                        exact=True, fast_detour=True, allow_no_return=allow_nr,
                        already_loaded=True, use_cache=False,
                    )
                    if ev is not None and (best_sub is None or ev["rate"] > best_sub["rate"]):
                        best_sub = ev
                if best_sub is not None:
                    ax, ay = best_sub["first_aim"]
                    actions_by_id[did] = {
                        "type": "MOVE", "drone_id": did, "x": ax, "y": ay,
                        "debug_label": f"salv->{best_sub['orders'][0]['id']}",
                    }
                    claimed_drones.add(did)
                    continue

            # Safe endgame hover when remaining time is short (matches Phase 3 end_hov!)
            if (wm.max_ticks - wm.tick) <= 22:
                hov_need_c = wm.hover_drain_to_end(dx, dy, wm.tick)
                if bat >= hov_need_c + 0.15:
                    actions_by_id[did] = {"type": "IDLE", "drone_id": did, "debug_label": "end_hov"}
                    claimed_drones.add(did)
                    continue

            # Emergency divert to safest reachable hub
            rec_hub, _rb, _rt, rec_aim, _rp = self._best_recovery_hub(
                dclass, dx, dy, float(d["payload_weight"]), wm.tick, bat,
                exact=True, fast_detour=False, use_cache=False,
            )
            if rec_hub is None:
                nh = min(hubs_list, key=lambda h: _hypot(dx - float(h["x"]), dy - float(h["y"])))
                _, _, _, _, _, _, _, rec_aim = self._route_leg(
                    dclass, dx, dy, float(d["payload_weight"]),
                    float(nh["x"]), float(nh["y"]), SAFE_DOCK_R, wm.tick,
                    time_value=1.0, fast_detour=False, use_cache=False,
                )
                rec_hub = nh["id"]
            actions_by_id[did] = {
                "type": "MOVE", "drone_id": did, "x": rec_aim[0], "y": rec_aim[1],
                "debug_label": f"emrg->{rec_hub}",
            }
            claimed_drones.add(did)

        # --------------------------------------------------------------
        # PHASE 2: Recon scans (sensor-rim, active-tick timed)
        # --------------------------------------------------------------
        free_for_recon = [
            d for d in all_alive
            if d["id"] not in claimed_drones and not d["cargo"]
            and (float(d["battery"]) >= 0.42 * float(d["max_battery"]) or _docked_hub(d) is None)
        ]
        actions_by_id.update(self._plan_recon_assignments(free_for_recon, claimed_drones))

        # --------------------------------------------------------------
        # PHASE 3: Empty airborne drones -> best powered recovery hub (or hover-survive endgame!)
        # --------------------------------------------------------------
        for d in all_alive:
            did = d["id"]
            if did in claimed_drones or _docked_hub(d) is not None:
                continue
            dx, dy = float(d["x"]), float(d["y"])
            dclass = d["drone_class"]
            bat = float(d["battery"])
            hov_need = wm.hover_drain_to_end(dx, dy, wm.tick)
            rec_hub, rb, rt, rec_aim, _rp = self._best_recovery_hub(
                dclass, dx, dy, 0.0, wm.tick, bat,
                exact=True, fast_detour=False, use_cache=False,
                prefer_hub=self.rtb_target.get(did),
                hub_crowd=hub_fleet,
                hub_demand=hub_demand,
            )
            # If trapped inside 1+ ACTIVE NFZs, pick step that exits the UNION of overlapping NFZs fastest!
            nfzs_now = wm.nfzs_at(wm.tick)
            active_in = [z for z in nfzs_now if _hypot(dx - z[0], dy - z[1]) <= z[2] + NFZ_R_PAD]
            if active_in:
                spec_d = self.drone_specs[dclass]
                wx0, wy0 = wm.wind_at(wm.tick)
                in_s0 = _in_any_fast(dx, dy, wm.storms_at(wm.tick), STORM_R_PAD)
                eff_sp0 = spec_d["max_speed"] * (STORM_SPEED_MULT if in_s0 else 1.0) * NFZ_SPEED_MULT
                best_exit = None
                best_key = (999, 1e18, 1e18)
                target_hx, target_hy = (float(wm.hubs_static[rec_hub]["x"]), float(wm.hubs_static[rec_hub]["y"])) if rec_hub else (500.0, 500.0)
                for k in range(24):
                    ang = k * (2.0 * math.pi / 24.0)
                    atx, aty = _safe_xy(dx + _cos(ang) * eff_sp0, dy + _sin(ang) * eff_sp0)
                    anx, any_, adrain, _as, _an = _step_physics_fast(
                        dx, dy, atx, aty, spec_d["max_speed"], spec_d["base_drain"], 0.0, wx0, wy0,
                        wm.storms_at(wm.tick), nfzs_now, STORM_R_PAD,
                    )
                    if bat < adrain + 0.15:
                        continue
                    # Count remaining NFZs containing (anx, any_) and max penetration depth
                    inside_cnt = 0
                    max_pen = -1e18
                    for zcx, zcy, zr, _zid in nfzs_now:
                        pen = (zr + NFZ_R_PAD) - _hypot(anx - zcx, any_ - zcy)
                        if pen >= 0.0:
                            inside_cnt += 1
                        if pen > max_pen:
                            max_pen = pen
                    # If still inside any NFZ, minimize deepest remaining penetration (breaks overlaps cleanly!)
                    dist_h = _hypot(anx - target_hx, any_ - target_hy)
                    cand_key = (inside_cnt, max_pen if inside_cnt > 0 else 0.0, dist_h)
                    if cand_key < best_key:
                        best_key = cand_key
                        best_exit = (atx, aty)
                if best_exit is not None:
                    actions_by_id[did] = {"type": "MOVE", "drone_id": did, "x": best_exit[0], "y": best_exit[1], "debug_label": "nfz_exit"}
                    claimed_drones.add(did)
                    continue
            # In final ticks when no second trip is possible, hovering beats an expensive RTB (and prevents end-> crashes!)
            if (wm.max_ticks - wm.tick) <= 14:
                if rec_hub is None and bat >= hov_need + 0.15:
                    actions_by_id[did] = {"type": "IDLE", "drone_id": did, "debug_label": "end_hov"}
                    claimed_drones.add(did)
                    continue
                if rec_hub is not None and (rt + 4 >= wm.max_ticks) and hov_need < rb and bat >= hov_need + 0.25:
                    actions_by_id[did] = {"type": "IDLE", "drone_id": did, "debug_label": "end_hov"}
                    claimed_drones.add(did)
                    continue
            if rec_hub is None:
                if bat >= hov_need + 0.15:
                    actions_by_id[did] = {"type": "IDLE", "drone_id": did, "debug_label": "safe_hov"}
                    claimed_drones.add(did)
                    continue
                nh = min(hubs_list, key=lambda h: _hypot(dx - float(h["x"]), dy - float(h["y"])))
                _, _, _, _, _, _, _, rec_aim = self._route_leg(
                    dclass, dx, dy, 0.0, float(nh["x"]), float(nh["y"]), SAFE_DOCK_R, wm.tick,
                    time_value=1.0, fast_detour=False, use_cache=False,
                )
                rec_hub = nh["id"]
            prev_rt = self.rtb_target.get(did)
            if prev_rt != rec_hub:
                if prev_rt in hub_fleet:
                    hub_fleet[prev_rt] = max(0, hub_fleet[prev_rt] - 1)
                if rec_hub in hub_fleet:
                    hub_fleet[rec_hub] += 1
            self.rtb_target[did] = rec_hub
            grazed = self._try_opportunistic_recon(d, rec_hub)
            if grazed is not None:
                actions_by_id[did] = grazed
            else:
                actions_by_id[did] = {
                    "type": "MOVE", "drone_id": did, "x": rec_aim[0], "y": rec_aim[1],
                    "debug_label": f"rtb->{rec_hub}",
                }
            claimed_drones.add(did)

        # --------------------------------------------------------------
        # PHASE 4: Docked ready drones — global auction (batch + relay)
        # --------------------------------------------------------------
        docked_ready = [d for d in all_alive if d["id"] not in claimed_drones and _docked_hub(d) is not None]
        all_candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        drone_prefer_charge: dict[str, bool] = {}

        for d in docked_ready:
            did = d["id"]
            dh = _docked_hub(d)
            if dh is None:
                continue
            hid = dh["id"]
            d_idx = self.drone_index[did]
            pool = [
                o for o in avail_by_hub.get(hid, ())
                if o["id"] not in claimed_orders
                and (hid, o["id"]) not in self.unload_cooldown
                and ((hid, o["id"]) not in unloaded_this_tick or unloaded_this_tick[(hid, o["id"])] < d_idx)
            ]
            batches = self._build_best_batches(d, hid, pool, max_results=6)
            relays = self._build_relay_candidates(d, hid, pool, drones_by_hub, avail_by_hub=avail_by_hub)

            pstat = wm.hub_power_at(hid, wm.tick)
            h_obs_now = wm.hub_map.get(hid)
            b_in_now = h_obs_now.get("blackout_in") if h_obs_now else None
            outage_rescue = (pstat == "OUTAGE") or (pstat == "WARNING" and b_in_now is not None and b_in_now <= 4)
            can_gain_charge = (pstat != "OUTAGE") and (float(d["battery"]) < float(d["max_battery"]) - 2.0)
            best_now_profit = max([b["rate"] for b in batches] + [r["rate"] for r in relays], default=-1e9)
            drone_prefer_charge[did] = False

            # Apples-to-apples Lagrangian check: only wait 3 ticks to charge if net profit strictly rises!
            if can_gain_charge and float(d["battery"]) < 0.72 * float(d["max_battery"]) and (wm.max_ticks - wm.tick) > 28:
                fut_bat = min(float(d["max_battery"]), float(d["battery"]) + 27.0)
                if not batches and not relays:
                    drone_prefer_charge[did] = True
                elif best_now_profit < 1.2:
                    fut_batches = self._build_best_batches(
                        d, hid, pool, battery_override=fut_bat, start_tick_override=wm.tick + 3, max_results=1
                    )
                    if fut_batches:
                        lam_c = wm.tick_shadow_price()
                        fb_profit = fut_batches[0]["rate"] - lam_c * 3.0
                        if fb_profit > best_now_profit + 0.35:
                            drone_prefer_charge[did] = True

            for b in batches:
                sc = b["rate"]
                max_ow = max(float(o["weight"]) for o in b["orders"])
                if d["drone_class"] == "HEAVY":
                    if max_ow > 7.5:
                        sc += 1.0
                    elif len(b["orders"]) == 1 and max_ow <= 4.0:
                        sc -= 1.2
                elif d["drone_class"] == "RUNNER":
                    if 4.0 < max_ow <= 7.5:
                        sc += 0.5
                elif d["drone_class"] == "SCOUT" and any(o.get("perishable") for o in b["orders"]):
                    sc += 0.7
                # Admission control during spawn window preserves capacity/battery for CRITICAL/URGENT!
                # Relax post-spawn (tick >= 195) AND for outage-hub rescue loads (prevents wait_blk traps!).
                if wm.tick >= 195:
                    if b["total_pts"] > 0.0:
                        all_candidates.append((sc, d, b))
                elif outage_rescue and b["total_pts"] > 0.0 and (b["recovery_hub_id"] is None or wm.hub_power_at(b["recovery_hub_id"], b["end_tick"]) != "OUTAGE"):
                    if sc > -1.8:
                        all_candidates.append((sc, d, b))
                else:
                    has_cu = any(o["priority"] in ("CRITICAL", "URGENT") for o in b["orders"])
                    if float(d["battery"]) >= 0.85 * float(d["max_battery"]):
                        floor_sc = -1.25 if has_cu else -1.0
                    else:
                        floor_sc = -0.25 if has_cu else 0.0
                    if sc > floor_sc:
                        all_candidates.append((sc, d, b))

            for r in relays:
                if r["rate"] > -0.30 or (wm.tick >= 195 and r["total_pts"] > 0.0) or (outage_rescue and r["total_pts"] > 0.0 and r["rate"] > -1.4):
                    all_candidates.append((r["rate"], d, r))

        all_candidates.sort(key=lambda x: (-x[0], x[1]["id"], x[2]["order_ids"]))
        for rate, d, cand in all_candidates:
            did = d["id"]
            if did in claimed_drones or drone_prefer_charge.get(did, False):
                continue
            oids = cand["order_ids"]
            if any(oid in claimed_orders for oid in oids):
                continue
            hid = cand["start_hub_id"]
            tot_w = sum(float(o["weight"]) for o in cand["orders"])
            if tot_w > float(d["max_payload"]) + 1e-6:
                continue
            for oid in oids:
                claimed_orders.add(oid)
            claimed_drones.add(did)
            if cand["kind"] == "RELAY_BATCH":
                self.relay_intent[did] = {
                    "target_hub_id": cand["target_hub_id"],
                    "order_ids": set(oids),
                }
                lbl = f"rly{len(oids)}->{cand['target_hub_id']}"
            else:
                lbl = f"ld{len(oids)}_{cand['orders'][0]['priority'][:4]}"
            actions_by_id[did] = {
                "type": "LOAD", "drone_id": did, "hub_id": hid,
                "order_ids": list(oids), "debug_label": lbl,
            }

        # --------------------------------------------------------------
        # PHASE 5: Exact pad contention, blackout evac & hub rebalancing
        # --------------------------------------------------------------
        unassigned_docked = [d for d in docked_ready if d["id"] not in claimed_drones]
        want_charge_by_hub: dict[str, list[dict[str, Any]]] = {hid: [] for hid in wm.hub_ids}

        for d in unassigned_docked:
            did = d["id"]
            dh = _docked_hub(d)
            if dh is None:
                continue
            hid = dh["id"]
            bat = float(d["battery"])
            max_bat = float(d["max_battery"])
            pstat = wm.hub_power_at(hid, wm.tick)
            pads_here = int(wm.hubs_static[hid]["charge_pads"])
            local_waiting = [
                o for o in avail_by_hub.get(hid, ())
                if o["id"] not in claimed_orders and float(o["weight"]) <= float(d["max_payload"])
            ]
            overcrowded_empty = (not local_waiting) and (hub_fleet.get(hid, 0) > pads_here or hub_demand.get(hid, 0.0) < 250.0)

            if (not local_waiting) and (
                bat >= 0.72 * max_bat
                or (pstat == "OUTAGE" and bat >= 0.40 * max_bat)
                or (overcrowded_empty and bat >= 0.35 * max_bat)
            ):
                repo = None
                if d["drone_class"] == "HEAVY" and sum(hub_heavy_demand.values()) > 0:
                    repo = self._best_reposition_action(d, hid, hub_heavy_demand, hub_fleet, avail_by_hub, claimed_orders, allow_low_bat=overcrowded_empty)
                if repo is None:
                    repo = self._best_reposition_action(d, hid, hub_demand, hub_fleet, avail_by_hub, claimed_orders, allow_low_bat=overcrowded_empty)
                if repo is not None:
                    tgt = repo["debug_label"].split("->")[-1]
                    hub_fleet[hid] = max(0, hub_fleet.get(hid, 1) - 1)
                    hub_fleet[tgt] = hub_fleet.get(tgt, 0) + 1
                    actions_by_id[did] = repo
                    claimed_drones.add(did)
                    continue

            if pstat == "WARNING":
                h_obs = wm.hub_map[hid]
                b_in = h_obs.get("blackout_in")
                if b_in is not None and b_in <= 4 and bat < 0.75 * max_bat:
                    evac = self._best_powered_escape_hub(d, hid)
                    if evac is not None:
                        actions_by_id[did] = evac
                        claimed_drones.add(did)
                        continue

            if pstat == "OUTAGE":
                esc = self._best_powered_escape_hub(d, hid)
                if esc is not None and wm.hub_outage_remaining(hid, wm.tick) > 4:
                    actions_by_id[did] = esc
                else:
                    actions_by_id[did] = {"type": "IDLE", "drone_id": did, "debug_label": "wait_blk"}
                claimed_drones.add(did)
                continue

            if bat < max_bat - 0.1:
                want_charge_by_hub[hid].append(d)
            else:
                actions_by_id[did] = {"type": "IDLE", "drone_id": did, "debug_label": "dock_full"}
                claimed_drones.add(did)

        # Simulate EXACT engine pad contention: (battery/max_battery, drone_id)
        for hid, reqs in want_charge_by_hub.items():
            reqs.sort(key=lambda d: (float(d["battery"]) / float(d["max_battery"]), d["id"]))
            pads = int(wm.hubs_static[hid]["charge_pads"])
            for idx, d in enumerate(reqs):
                did = d["id"]
                if idx < pads:
                    actions_by_id[did] = {"type": "CHARGE", "drone_id": did, "hub_id": hid, "debug_label": "chg_pad"}
                else:
                    d_idx = self.drone_index[did]
                    pool = [
                        o for o in avail_by_hub.get(hid, ())
                        if o["id"] not in claimed_orders
                        and (hid, o["id"]) not in self.unload_cooldown
                        and ((hid, o["id"]) not in unloaded_this_tick or unloaded_this_tick[(hid, o["id"])] < d_idx)
                    ]
                    forced = self._build_best_batches(d, hid, pool, max_results=2)
                    if forced:
                        b = forced[0]
                        for oid in b["order_ids"]:
                            claimed_orders.add(oid)
                        actions_by_id[did] = {
                            "type": "LOAD", "drone_id": did, "hub_id": hid,
                            "order_ids": list(b["order_ids"]), "debug_label": f"pad_go_{len(b['order_ids'])}",
                        }
                    else:
                        esc = self._best_powered_escape_hub(d, hid)
                        if esc is not None:
                            esc["debug_label"] = f"pad_esc->{esc['debug_label'].split('>')[-1]}"
                            actions_by_id[did] = esc
                        else:
                            actions_by_id[did] = {"type": "IDLE", "drone_id": did, "debug_label": "wait_pad"}
                claimed_drones.add(did)

        # --------------------------------------------------------------
        # PHASE 6: Single-step Safety Shield & Fleet Order Emit
        # --------------------------------------------------------------
        final_actions: list[dict[str, Any]] = []
        storms_now = wm.storms_at(wm.tick)
        nfzs_now = wm.nfzs_at(wm.tick)
        wx_now, wy_now = wm.wind_at(wm.tick)

        for d in drones:
            if d["crashed"]:
                continue
            did = d["id"]
            act = actions_by_id.get(did) or {"type": "IDLE", "drone_id": did, "debug_label": "idle"}
            final_actions.append(self._safety_shield(d, act, hubs_list, wx_now, wy_now, storms_now, nfzs_now))

        wm.record_actions(final_actions)
        return final_actions

    def _try_opportunistic_recon(self, d: dict[str, Any], rec_hub_id: str) -> dict[str, Any] | None:
        wm = self.wm
        if d["drone_class"] == "HEAVY":
            return None
        sr = float(d["sensor_radius"])
        dx, dy = float(d["x"]), float(d["y"])
        bat = float(d["battery"])
        hr = wm.hubs_static[rec_hub_id]
        hx, hy = float(hr["x"]), float(hr["y"])

        for rz in wm.all_recon.values():
            if rz["scanned"] or not (int(rz["active_tick"]) - 4 <= wm.tick <= int(rz["expire_tick"]) - 2):
                continue
            rx, ry = float(rz["x"]), float(rz["y"])
            if _hypot(dx - rx, dy - ry) <= sr - 1.5:
                continue
            tx, ty = self._recon_rim_target(dx, dy, rz, sr)
            if _hypot(tx - dx, ty - dy) > 220.0:
                continue
            a1, t1, x1, y1, b1, s1, n1, aim1 = self._route_leg(
                d["drone_class"], dx, dy, 0.0, tx, ty, 3.0, wm.tick, time_value=1.5, fast_detour=True
            )
            if not a1 or n1 > 0 or t1 < int(rz["active_tick"]):
                continue
            a2, t2, _x2, _y2, b2, s2, n2, _ = self._route_leg(
                d["drone_class"], x1, y1, 0.0, hx, hy, SAFE_DOCK_R, t1, time_value=1.5, fast_detour=True
            )
            if not a2 or n2 > 0:
                continue
            if bat < b1 + b2 + self._safe_margin(wm.tick, t2, storm_near=(s1 + s2 > 0)):
                continue
            ad, td, *_ = self._route_leg(
                d["drone_class"], dx, dy, 0.0, hx, hy, SAFE_DOCK_R, wm.tick, time_value=1.5, fast_detour=True
            )
            if ad and (t2 - td) <= 4:
                return {"type": "MOVE", "drone_id": d["id"], "x": aim1[0], "y": aim1[1], "debug_label": f"graze_{rz['id']}"}
        return None

    def _best_reposition_action(
        self,
        d: dict[str, Any],
        cur_hub_id: str,
        hub_demand: dict[str, float],
        hub_fleet: dict[str, int],
        avail_by_hub: dict[str, list[dict[str, Any]]],
        claimed_orders: set[str],
        allow_low_bat: bool = False,
    ) -> dict[str, Any] | None:
        wm = self.wm
        dclass = d["drone_class"]
        mp = float(d["max_payload"])
        bat = float(d["battery"])
        sx, sy = float(d["x"]), float(d["y"])
        best_act = None
        best_sc = 0.0
        for hid in wm.hub_ids:
            if hid == cur_hub_id:
                continue
            waiting = [o for o in avail_by_hub.get(hid, ()) if o["id"] not in claimed_orders and float(o["weight"]) <= mp]
            if not waiting:
                continue
            h = wm.hubs_static[hid]
            arrived, end_t, _ex, _ey, leg_bat, st_t, nfz_h, aim = self._route_leg(
                dclass, sx, sy, 0.0, float(h["x"]), float(h["y"]), SAFE_DOCK_R, wm.tick, time_value=1.6, fast_detour=True
            )
            if not arrived or nfz_h > 0:
                continue
            if bat < leg_bat + self._safe_margin(wm.tick, end_t, storm_near=(st_t > 0)):
                continue
            # Require genuine unmet demand per drone at target hub (avoid dogpiling!)
            val_sum = sum(
                float(o["base_reward"]) * PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                for o in waiting if int(o["expire_tick"]) >= end_t + 8
            )
            if val_sum < (450.0 if allow_low_bat else 750.0):
                continue
            target_crowding = max(1.0, float(hub_fleet.get(hid, 0)) + 1.0)
            per_drone_val = val_sum / target_crowding
            min_thresh = 350.0 if allow_low_bat else 550.0
            if per_drone_val < min_thresh:
                continue
            p_bonus = 1.15 if wm.hub_power_at(hid, end_t) != "OUTAGE" else 0.7
            sc = (per_drone_val * p_bonus) / (15.0 + (end_t - wm.tick) * 2.0 + leg_bat)
            if sc > best_sc:
                best_sc = sc
                best_act = {"type": "MOVE", "drone_id": d["id"], "x": aim[0], "y": aim[1], "debug_label": f"repo->{hid}"}
        if best_act is not None:
            self.rtb_target[d["id"]] = best_act["debug_label"].split("->")[-1]
        return best_act

    def _best_powered_escape_hub(self, d: dict[str, Any], cur_hub_id: str) -> dict[str, Any] | None:
        wm = self.wm
        dclass = d["drone_class"]
        bat = float(d["battery"])
        sx, sy = float(d["x"]), float(d["y"])
        best_act = None
        best_sc = 1e18
        for hid in wm.hub_ids:
            if hid == cur_hub_id:
                continue
            h = wm.hubs_static[hid]
            arrived, end_t, _ex, _ey, leg_bat, st_t, nfz_h, aim = self._route_leg(
                dclass, sx, sy, 0.0, float(h["x"]), float(h["y"]), SAFE_DOCK_R, wm.tick, time_value=1.4, fast_detour=True
            )
            if not arrived or nfz_h > 0 or wm.hub_power_at(hid, end_t) == "OUTAGE":
                continue
            if bat < leg_bat + self._safe_margin(wm.tick, end_t, storm_near=(st_t > 0)):
                continue
            sc = leg_bat + 0.8 * (end_t - wm.tick) - 2.5 * float(h["charge_pads"])
            if sc < best_sc:
                best_sc = sc
                best_act = {"type": "MOVE", "drone_id": d["id"], "x": aim[0], "y": aim[1], "debug_label": f"bo_evac->{hid}"}
        return best_act

    def _safety_shield(
        self,
        d: dict[str, Any],
        act: dict[str, Any],
        hubs_list: list[dict[str, Any]],
        wx: float,
        wy: float,
        storms: tuple[tuple[float, float, float, str], ...],
        nfzs: tuple[tuple[float, float, float, str], ...],
    ) -> dict[str, Any]:
        did = d["id"]
        sx, sy = float(d["x"]), float(d["y"])
        bat = float(d["battery"])
        spec = self.drone_specs[d["drone_class"]]
        max_speed = spec["max_speed"]
        base_drain = spec["base_drain"]
        payload_w = float(d["payload_weight"])
        lbl = str(act.get("debug_label", ""))[:32]

        if act["type"] != "MOVE":
            if act["type"] in ("LOAD", "UNLOAD", "CHARGE"):
                h = self.wm.hub_map.get(act["hub_id"])
                if h is None or _hypot(sx - float(h["x"]), sy - float(h["y"])) > HUB_DOCK_RADIUS:
                    return {"type": "IDLE", "drone_id": did, "debug_label": "shld_hub"}
            return act

        tx, ty = _safe_xy(act["x"], act["y"])
        in_nfz_now = _in_any_fast(sx, sy, nfzs, NFZ_R_PAD)
        _nx, _ny, drain, _s_hit, n_hit = _step_physics_fast(
            sx, sy, tx, ty, max_speed, base_drain, payload_w, wx, wy, storms, nfzs, STORM_R_PAD
        )

        if n_hit and not in_nfz_now:
            base_ang = _atan2(ty - sy, tx - sx)
            found_alt = None
            for da in SWEEP_ANGLES[1:]:
                ang = base_ang + da
                atx, aty = _safe_xy(sx + _cos(ang) * max_speed, sy + _sin(ang) * max_speed)
                _anx, _any, adrain, _as, an = _step_physics_fast(
                    sx, sy, atx, aty, max_speed, base_drain, payload_w, wx, wy, storms, nfzs, STORM_R_PAD
                )
                if not an and bat >= adrain + 0.15:
                    found_alt = (atx, aty, adrain)
                    break
            if found_alt is not None:
                tx, ty, drain = found_alt
                lbl = "nfz_avoid"
            else:
                for h in hubs_list:
                    if _hypot(sx - float(h["x"]), sy - float(h["y"])) <= HUB_DOCK_RADIUS:
                        return {"type": "IDLE", "drone_id": did, "debug_label": "nfz_wait"}

        if bat < drain + 0.12:
            for h in hubs_list:
                if _hypot(sx - float(h["x"]), sy - float(h["y"])) <= HUB_DOCK_RADIUS:
                    if self.wm.hub_power_at(h["id"], self.wm.tick) != "OUTAGE":
                        return {"type": "CHARGE", "drone_id": did, "hub_id": h["id"], "debug_label": "shld_chg"}
                    return {"type": "IDLE", "drone_id": did, "debug_label": "shld_dock"}
            nh = min(hubs_list, key=lambda h: _hypot(sx - float(h["x"]), sy - float(h["y"])))
            in_s_now = _in_any_fast(sx, sy, storms, STORM_R_PAD)
            eff_sp = max_speed * (STORM_SPEED_MULT if in_s_now else 1.0) * (NFZ_SPEED_MULT if in_nfz_now else 1.0)
            ax, ay = _crab_aim(sx, sy, float(nh["x"]), float(nh["y"]), eff_sp, wx, wy, SAFE_DOCK_R)
            _nx2, _ny2, adrain, _as2, _an2 = _step_physics_fast(
                sx, sy, ax, ay, max_speed, base_drain, payload_w, wx, wy, storms, nfzs, STORM_R_PAD
            )
            if bat >= adrain + 0.01:
                return {"type": "MOVE", "drone_id": did, "x": ax, "y": ay, "debug_label": "shld_rtb"}
            return {"type": "IDLE", "drone_id": did, "debug_label": "shld_hov"}

        return {"type": "MOVE", "drone_id": did, "x": tx, "y": ty, "debug_label": lbl or "move"}
