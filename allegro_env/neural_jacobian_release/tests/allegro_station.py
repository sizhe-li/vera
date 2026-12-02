"""
Shared test fixture: the Allegro evaluation scene as a camera-free station.

The models are the Allegro hand ``allegro_hand_right`` (16 PD-controlled
joints) and the free cube ``box``; the three floating camera bodies stay in the
plant but render nothing. Used by the q-codec and collision-checker tests.
"""

import dataclasses as dc

from crm.hardware_station.station import MakeHardwareStation, load_scenario
from scenarios.util.scenario_utils import get_default_package_xmls

from neural_jacobian_release.common.paths import SCENARIOS_DIR

ALLEGRO_SCENARIO = SCENARIOS_DIR / "allegro_hand_and_box_3cam.scenario.yaml"
MODEL_NAMES = ["allegro_hand_right", "box"]
CAMERA_BODY_NAMES = ["camera_body_0", "camera_body_1", "camera_body_2"]


def make_allegro_station():
    """Return ``(station, plant, scene_graph)`` for the Allegro scenario."""
    scenario = dc.replace(load_scenario(filename=ALLEGRO_SCENARIO), cameras={})
    station = MakeHardwareStation(
        scenario,
        package_xmls=get_default_package_xmls(),
        hardware=False,
        visualize=False,
        disable_gravity=CAMERA_BODY_NAMES,
    )
    return (
        station,
        station.GetSubsystemByName("plant"),
        station.GetSubsystemByName("scene_graph"),
    )
