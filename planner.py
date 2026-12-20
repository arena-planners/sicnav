"""SICNav (bilevel-MPC) wrapper for the arena_planners bridge.

CollisionAvoidMPC is a pure CasADi/IPOPT bilevel MPC (no learned weights). It
imports matplotlib and rvo2 at module load, so MPLBACKEND must be set to Agg and
Python-RVO2 must be built into the venv (see CMakeLists.txt). Vendored upstream
subtrees (sicnav/, crowd_sim_plus/) live alongside this file and are exposed via
sys.path before any sicnav import.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import configparser
import logging
import pathlib
import sys

import numpy as np
from arena_planners.sdk import load_manifest, main_loop

_HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(_HERE))

from crowd_sim_plus.envs.utils.human_plus import Human  # noqa: E402
from crowd_sim_plus.envs.utils.state_plus import (  # noqa: E402
    FullState,
    FullyObservableJointState,
    JointState,
    ObservableState,
)
from sicnav.policy.campc import CollisionAvoidMPC  # noqa: E402

_TIME_STEP: float = 0.25
_ROBOT_RADIUS: float = 0.3
_HUMAN_RADIUS: float = 0.30
_V_PREF: float = 0.9
_MAX_SPEED: float = 0.95
_WARMUP_NUM_HUMS: int = 2
_DUMMY_HUMAN_DIST: float = 50.0
_DUMMY_HUMAN_SPACING: float = 5.0
_WARMUP_GOAL_DIST: float = 5.0
_REBUILD_DIST: float = 1.0
_wall_range: float = 0.0
_max_walls: int = 0
_max_humans: int = 0
_num_hums: int = _WARMUP_NUM_HUMS

_policy: CollisionAvoidMPC | None = None
_pending_scenario_reset: bool = True
_built: tuple[np.ndarray, np.ndarray, list] | None = None


class _DummyEnv:
    """Minimal stand-in for the gym env that CollisionAvoidMPC.set_env reads.

    set_env consults env.config (a RawConfigParser), env.global_time, and
    env.set_human_observability. No gym machinery is exercised at inference.
    """

    def __init__(self, config: configparser.RawConfigParser) -> None:
        self.config = config
        self.global_time = 0.0
        self.time_step = _TIME_STEP
        self.sim_env = ""

    def set_human_observability(self, _observable: bool) -> None:
        return


def _load_config() -> configparser.RawConfigParser:
    config = configparser.RawConfigParser()
    config.read(str(_HERE / "configs" / "policy.config"))
    config.read(str(_HERE / "configs" / "env.config"))
    return config


def _build_policy(config: configparser.RawConfigParser) -> CollisionAvoidMPC:
    policy = CollisionAvoidMPC()
    policy.configure(config)
    policy.time_step = _TIME_STEP
    policy.set_phase("test")
    policy.set_device("cpu")
    dummy_human = Human(config, section="humans", fully_observable=False)
    policy.dummy_human = dummy_human
    policy.env = _DummyEnv(config)
    return policy


def _dummy_human_state(px: float, py: float, gx: float, gy: float, slot: int) -> ObservableState:
    dx, dy = px - gx, py - gy
    dist = float(np.hypot(dx, dy))
    ux, uy = (1.0, 0.0) if dist < 1e-6 else (dx / dist, dy / dist)
    lateral = _DUMMY_HUMAN_SPACING * slot
    return ObservableState(
        px + ux * _DUMMY_HUMAN_DIST - uy * lateral,
        py + uy * _DUMMY_HUMAN_DIST + ux * lateral,
        0.0,
        0.0,
        _HUMAN_RADIUS,
    )


def _pad_human_states(
    human_states: list[ObservableState], px: float, py: float, gx: float, gy: float
) -> list[ObservableState]:
    padded = list(human_states[:_num_hums])
    while len(padded) < _num_hums:
        padded.append(_dummy_human_state(px, py, gx, gy, len(padded)))
    return padded


def _warm_up_state() -> JointState:
    self_state = FullState(0.0, 0.0, 0.0, 0.0, _ROBOT_RADIUS, _WARMUP_GOAL_DIST, 0.0, _V_PREF, 0.0)
    human_states = _pad_human_states([], 0.0, 0.0, _WARMUP_GOAL_DIST, 0.0)
    return JointState(self_state=self_state, human_states=human_states, static_obs=[])


def _human_tracking_state(policy: CollisionAvoidMPC, joint_state: JointState) -> JointState:
    """Reproduce campc.predict's non-privileged state wrap, for reset_humans calls."""
    if policy.priviledged_info:
        return joint_state
    human_states = [
        FullState(
            px=hum.px,
            py=hum.py,
            vx=hum.vx,
            vy=hum.vy,
            gx=hum.px + hum.vx * 2,
            gy=hum.py + hum.vy * 2,
            v_pref=policy.human_max_speed,
            theta=float(np.arctan2(hum.vy, hum.vx)),
            radius=hum.radius,
        )
        for hum in joint_state.human_states
    ]
    return FullyObservableJointState(
        self_state=joint_state.self_state,
        human_states=human_states,
        static_obs=joint_state.static_obs,
    )


def _ensure_policy() -> CollisionAvoidMPC:
    global _policy
    if _policy is None:
        policy = _build_policy(_load_config())
        policy.predict(_warm_up_state())
        policy.env.global_time = 1.0
        policy.reset_scenario_values()
        _policy = policy
    return _policy


def nearby_walls(walls: np.ndarray | None, px: float, py: float) -> list[list[tuple[float, float]]]:
    """Every wall as the authors pass them, or with `wall_range` the `max_walls` nearest, clipped to that disk."""
    if walls is None or len(walls) == 0:
        return []
    if _wall_range <= 0.0:
        return [[(float(x0), float(y0)), (float(x1), float(y1))] for x0, y0, x1, y1 in np.asarray(walls).reshape(-1, 4)]
    centre = np.array([px, py])
    found: list[tuple[float, list[tuple[float, float]]]] = []
    for x0, y0, x1, y1 in np.asarray(walls, dtype=np.float64).reshape(-1, 4):
        start, direction = np.array([x0, y0]), np.array([x1 - x0, y1 - y0])
        length2 = float(direction @ direction)
        if length2 < 1e-12:
            continue
        t_near = float(np.clip((centre - start) @ direction / length2, 0.0, 1.0))
        dist = float(np.linalg.norm(start + t_near * direction - centre))
        if dist > _wall_range:
            continue
        b = float(direction @ (start - centre))
        c = float((start - centre) @ (start - centre)) - _wall_range**2
        root = np.sqrt(max(b * b - length2 * c, 0.0))
        t0, t1 = max(0.0, (-b - root) / length2), min(1.0, (-b + root) / length2)
        p0, p1 = start + t0 * direction, start + t1 * direction
        found.append((dist, [(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]))
    found.sort(key=lambda item: item[0])
    return [segment for _, segment in (found[:_max_walls] if _max_walls > 0 else found)]


def _make_joint_state(features: dict) -> JointState | None:
    robot_pose = features.get("robot_pose")
    robot_state = features.get("robot_state")
    goal_pose = features.get("goal_pose")
    if robot_pose is None or robot_state is None or goal_pose is None:
        return None
    if len(robot_pose) < 3 or len(goal_pose) < 2:
        return None

    px, py, theta = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    speed = float(robot_state[2])
    vx, vy = speed * np.cos(theta), speed * np.sin(theta)
    gx, gy = float(goal_pose[0]), float(goal_pose[1])

    self_state = FullState(px, py, vx, vy, _ROBOT_RADIUS, gx, gy, _V_PREF, theta)

    humans: list[tuple[float, ObservableState]] = []
    _peds = features.get("pedestrians")
    for ped in (() if _peds is None else _peds):
        hpx, hpy = float(ped[1]), float(ped[2])
        hvx, hvy = float(ped[3]), float(ped[4])
        dist = float(np.hypot(hpx - px, hpy - py))
        humans.append((dist, ObservableState(hpx, hpy, hvx, hvy, _HUMAN_RADIUS)))
    humans.sort(key=lambda t: t[0])
    human_states = _pad_human_states([h for _, h in humans[:_num_hums]], px, py, gx, gy)

    return JointState(
        self_state=self_state,
        human_states=human_states,
        static_obs=nearby_walls(features.get("walls"), px, py),
    )


def episode_num_hums(features: dict) -> int:
    """People the MPC models this episode: `max_humans`, or with 0 everyone present at its start."""
    if _max_humans > 0:
        return _max_humans
    peds = features.get("pedestrians")
    return max(1, 0 if peds is None else len(peds))


def _raw_walls(walls: np.ndarray | None) -> np.ndarray:
    return np.zeros((0, 4)) if walls is None else np.asarray(walls, dtype=np.float64).reshape(-1, 4)


def _needs_rebuild(raw: np.ndarray, px: float, py: float, static_obs: list, episode_start: bool) -> bool:
    built_static = _built[2] if _built is not None else []
    if not static_obs and not built_static:
        return False
    if _built is None or episode_start:
        return True
    built_pose, built_raw, _ = _built
    if raw.shape != built_raw.shape or not np.allclose(raw, built_raw):
        return True
    return _wall_range > 0.0 and float(np.hypot(px - built_pose[0], py - built_pose[1])) > _REBUILD_DIST


def step(features: dict) -> list[float]:
    """Map features to a SICNav bilevel-MPC action, return [v, omega]."""
    global _pending_scenario_reset, _built, _num_hums
    policy = _ensure_policy()

    resize = False
    if _pending_scenario_reset and episode_num_hums(features) != _num_hums:
        _num_hums = policy.num_hums = episode_num_hums(features)
        resize = True

    joint_state = _make_joint_state(features)
    if joint_state is None:
        return [0.0, 0.0]

    px, py = joint_state.self_state.px, joint_state.self_state.py
    raw = _raw_walls(features.get("walls"))
    if resize or _needs_rebuild(raw, px, py, joint_state.static_obs, _pending_scenario_reset):
        policy.init_mpc(_human_tracking_state(policy, joint_state))
        _built = (np.array([px, py]), raw.copy(), joint_state.static_obs)
        logging.info("sicnav: MPC built for %d people with %d of %d walls", _num_hums, len(joint_state.static_obs), len(raw))
        _pending_scenario_reset = True
    joint_state = JointState(
        self_state=joint_state.self_state,
        human_states=joint_state.human_states,
        static_obs=_built[2] if _built is not None else [],
    )

    if _pending_scenario_reset:
        tracking_state = _human_tracking_state(policy, joint_state)
        policy.mpc_env.callback_orca.reset_humans(tracking_state)
        policy.mpc_env.casadi_orca.reset_humans(tracking_state)
        policy.reset_scenario_values()
        _pending_scenario_reset = False

    policy.gen_ref_traj(_human_tracking_state(policy, joint_state))
    action = policy.predict(joint_state)
    omega = float(action.r) / _TIME_STEP
    v = float(action.v)
    if not (np.isfinite(v) and np.isfinite(omega)):
        return [0.0, 0.0]
    return [max(0.0, min(_MAX_SPEED, v)), omega]


def on_init(config: dict) -> None:
    global _wall_range, _max_walls, _max_humans
    _wall_range = float(config.get("wall_range_m", 0.0))
    _max_walls = int(config.get("max_walls", 0))
    _max_humans = int(config.get("max_humans", 0))


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    global _pending_scenario_reset
    _pending_scenario_reset = True


if __name__ == "__main__":
    manifest = load_manifest(_HERE / "planner.yaml")
    _ensure_policy()
    main_loop(step, manifest=manifest, on_reset=on_reset, on_init=on_init)
