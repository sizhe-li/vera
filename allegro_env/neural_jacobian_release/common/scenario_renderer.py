"""
Render recorded plant states through the cameras of another scenario.

An env observation carries the full plant state `qv`. Setting that state on a
station built from a second scenario with the same models gives the images that
scenario's cameras would have recorded, for example the Blender variant of the
env scenario, rendered by a drake-blender server through RenderEngineGltfClient.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydrake.all import RenderEngineGltfClientParams, Simulator

from crm.hardware_station.station import MakeHardwareStation, load_scenario
from scenarios.util.scenario_utils import get_default_package_xmls
from neural_jacobian_release.common.common_env import (
    get_color_image_port_name_from_camera_name,
)


class ScenarioRenderer:
    """
    A station built from `scenario_path`, used only to render color images.

    Args:
    ----
        scenario_path: Scenario YAML. Its plant must have the same positions
            and velocities as the env that recorded the states.
        base_url: If given, replaces the server URL of every
            RenderEngineGltfClient camera.
    """

    def __init__(
        self, scenario_path: str | Path, *, base_url: str | None = None
    ) -> None:
        scenario = load_scenario(filename=scenario_path)
        if base_url is not None:
            for camera in scenario.cameras.values():
                if isinstance(
                    camera.renderer_class, RenderEngineGltfClientParams
                ):
                    camera.renderer_class.base_url = base_url

        self.camera_names = [
            camera.name for camera in scenario.cameras.values()
        ]
        self.station = MakeHardwareStation(
            scenario,
            meshcat=None,
            package_xmls=get_default_package_xmls(),
            hardware=False,
            visualize=False,
            disable_gravity=[
                camera.X_PB.base_frame.split("::")[0]
                for camera in scenario.cameras.values()
            ],
        )
        self.simulator = Simulator(self.station)
        self.simulator.Initialize()
        self.context = self.simulator.get_mutable_context()
        self.plant = self.station.GetSubsystemByName("plant")
        self.plant_context = self.plant.GetMyMutableContextFromRoot(
            self.context
        )
        self.qv_size = self.plant.num_positions() + self.plant.num_velocities()

    def render(
        self,
        qv: npt.NDArray,
        *,
        time: float | None = None,
        camera_names: list[str] | None = None,
    ) -> dict[str, npt.NDArray]:
        """Return RGBA images of the state `qv`, keyed by camera name."""
        qv = np.asarray(qv).reshape(-1)
        if qv.size != self.qv_size:
            raise ValueError(
                f"Expected a qv of size {self.qv_size}, got {qv.size}."
            )
        if time is not None:
            self.context.SetTime(float(time))
        self.plant.SetPositionsAndVelocities(self.plant_context, qv)
        return {
            camera_name: np.array(
                self.station.GetOutputPort(
                    get_color_image_port_name_from_camera_name(camera_name)
                )
                .Eval(self.context)
                .data,
                copy=True,
            )
            for camera_name in (camera_names or self.camera_names)
        }
