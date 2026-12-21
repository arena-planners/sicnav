"""Checks of the walls sicnav hands its MPC."""

import numpy as np
import planner

_WALLS = np.array([[-1.0, 2.0, 1.0, 2.0], [-20.0, -5.0, 20.0, -5.0], [10.0, 0.0, 10.0, 1.0]], dtype=np.float32)


def test_every_wall_reaches_the_mpc_by_default_as_the_authors_pass_them() -> None:
    planner.on_init({"wall_range_m": 0.0, "max_walls": 0})
    assert planner.nearby_walls(_WALLS, 0.0, 0.0) == [
        [(-1.0, 2.0), (1.0, 2.0)],
        [(-20.0, -5.0), (20.0, -5.0)],
        [(10.0, 0.0), (10.0, 1.0)],
    ]


def test_a_wall_range_keeps_the_nearest_walls_clipped_to_it() -> None:
    planner.on_init({"wall_range_m": 6.0, "max_walls": 1})
    ((p0, p1),) = planner.nearby_walls(_WALLS, 0.0, 0.0)
    assert (p0, p1) == ((-1.0, 2.0), (1.0, 2.0))
    planner.on_init({"wall_range_m": 6.0, "max_walls": 0})
    clipped = planner.nearby_walls(_WALLS, 0.0, 0.0)
    assert len(clipped) == 2
    np.testing.assert_allclose(clipped[1], [(-np.sqrt(11.0), -5.0), (np.sqrt(11.0), -5.0)], atol=1e-9)


def test_the_manifest_default_is_every_wall() -> None:
    import yaml

    manifest = yaml.safe_load((planner._HERE / "planner.yaml").read_text())
    assert manifest["config"] == {"wall_range_m": 0.0, "max_walls": 0, "max_humans": 0}
    assert manifest["observations"]["datasources"]["walls"]["type"] == "visualization_msgs/MarkerArray"


def test_people_reach_the_mpc_at_the_radius_of_the_authors_simulator() -> None:
    import configparser

    env = configparser.ConfigParser(inline_comment_prefixes=("#",))
    env.read(planner._HERE / "configs" / "env.config")
    assert planner._HUMAN_RADIUS == env.getfloat("humans", "radius")


def test_the_mpc_models_everyone_present_at_the_episode_start_by_default() -> None:
    peds = np.zeros((3, 5))
    planner.on_init({"max_humans": 0})
    assert planner.episode_num_hums({"pedestrians": peds}) == 3
    assert planner.episode_num_hums({"pedestrians": None}) == 1
    planner.on_init({"max_humans": 2})
    assert planner.episode_num_hums({"pedestrians": peds}) == 2
