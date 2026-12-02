"""
Shared simulation utilities for neural_jacobian environments.

This module provides:
- Helpers for wiring Drake RGB-D cameras into a Gymnasium-compatible interface.
- A thin `DrakeGymEnv` wrapper (`CommonEnv`) that normalizes actions and
  observations across tasks.
- Drake `LeafSystem`s for observations (including optical flow), rewards, and
  action smoothing.
"""

import copy
import dataclasses as dc
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Protocol, SupportsFloat

import gymnasium
import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box, Dict, Tuple
from pydrake.all import (
    BasicVector,
    CameraInfo,
    Context,
    Demultiplexer,
    Diagram,
    Image,
    LogVectorOutput,
    Meshcat,
    MultibodyPlant,
    PassThrough,
    PiecewisePolynomial,
    PixelType,
    RigidTransform,
    RollPitchYaw,
    SceneGraph,
    State,
    Value,
    ValueProducer,
    ZeroOrderHold,
)
from pydrake.geometry import StartMeshcat
from pydrake.gym import DrakeGymEnv
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder, EventStatus, LeafSystem

from crm.hardware_station.station import (
    MakeHardwareStation,
    Scenario,
    load_scenario,
)
from scenarios.util.scenario_utils import (
    get_default_package_xmls,
)
from neural_jacobian_release.common.collision import DrakeCollisionChecker
from neural_jacobian_release.common.optical_flow import (
    calculate_average_optical_flow,
)
from neural_jacobian_release.common.q_codec import QCodec
from neural_jacobian_release.common.runtime import log_runtime
from neural_jacobian_release.common.trajectory import resample
from neural_jacobian_release.common.visualization import AddMeshcatTriad

logger = logging.getLogger(__name__)


def get_color_image_port_name_from_camera_name(camera_name: str) -> str:
    """Return the `HardwareStation` output port name for a camera's color image."""
    return f"color_image_{camera_name}"


def get_depth_image_port_name_from_camera_name(camera_name: str) -> str:
    """Return the `HardwareStation` output port name for a camera's depth image."""
    return f"depth_image_32f_{camera_name}"


def get_label_port_name_from_camera_name(camera_name: str) -> str:
    """Return the `HardwareStation` output port name for a camera's label image."""
    return f"label_image_{camera_name}"


def get_flow_port_name_from_camera_name(camera_name: str) -> str:
    """Return the observation key used for a camera's optical flow image."""
    return f"flow_image_{camera_name}"


def get_model_names_from_scenario(scenario: Scenario) -> list[str]:
    """Return non-world model instance names with drivers, in scenario order."""
    return [
        model_name
        for model_name in scenario.model_drivers.keys()
        if model_name != "WorldModelInstance"
    ]


def split_actuated_and_unactuated_models(
    plant: MultibodyPlant, model_names: list[str]
) -> tuple[list[str], list[str]]:
    """
    Split models into `(robot_names, object_names)` based on actuation.

    A model is considered a robot if it has at least one actuated joint;
    otherwise it is treated as an unactuated "object".
    """
    robot_names: list[str] = []
    object_names: list[str] = []
    for model_name in model_names:
        model_instance = plant.GetModelInstanceByName(model_name)
        if len(plant.GetActuatedJointIndices(model_instance)) > 0:
            robot_names.append(model_name)
        else:
            object_names.append(model_name)
    return robot_names, object_names


def get_joint_limits(
    plant: MultibodyPlant,
    model_names: list[str],
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Return concatenated position limits for the actuated joints of a set of models.

    The returned vectors follow the order of `model_names`. For each model, the
    per-model slice uses Drake's position ordering for that model instance.

    Args:
    ----
        plant: The `MultibodyPlant` containing the models.
        model_names: Model instance names to include.

    Returns:
    -------
        `(lower_limits, upper_limits)` as 1D arrays of shape `(N,)`, where `N`
        is the total number of positions across the provided model instances.
    """
    lower_limits_all = plant.GetPositionLowerLimits()
    upper_limits_all = plant.GetPositionUpperLimits()
    lower_limits = []
    upper_limits = []

    for name in model_names:
        model_instance = plant.GetModelInstanceByName(name)
        lower_limits.append(
            plant.GetPositionsFromArray(model_instance, lower_limits_all)
        )
        upper_limits.append(
            plant.GetPositionsFromArray(model_instance, upper_limits_all)
        )

    lower_limits = np.hstack(lower_limits)
    upper_limits = np.hstack(upper_limits)

    return lower_limits, upper_limits


class _CommonDrakeGymEnv(DrakeGymEnv):
    def __init__(
        self,
        n_action_steps: int,
        n_obs_steps: int,
        time_step_per_action: float,
        observation_update_period: float,
        scenario_path: str | Path,
        time_limit: float = 600,
        visualize: bool = True,
        add_logger: bool = True,
        pad_action_with_curr_u: bool = True,
        pad_action_v_limit: float = 0.2,
        use_cameras: bool = True,
    ) -> None:
        """Construct a `DrakeGymEnv` for an arbitrary simulated scenario."""
        self.log = logging.getLogger(self.__class__.__name__)

        # Parameters for defining observation and action spaces
        self.n_action_steps = n_action_steps
        self.log.debug(f"self.n_action_steps: {self.n_action_steps}")

        self.n_obs_steps = n_obs_steps
        self.log.debug(f"self.n_obs_steps: {self.n_obs_steps}")

        self.time_step_per_action = time_step_per_action
        self.log.debug(
            f"self.time_step_per_action: {self.time_step_per_action}"
        )

        self.observation_update_period = observation_update_period
        self.log.debug(
            f"self.observation_update_period: {self.observation_update_period}"
        )

        self.use_cameras = use_cameras
        self.log.debug(f"self.use_cameras: {self.use_cameras}")

        # Setting up the simulator
        self.scenario = load_scenario(filename=scenario_path)
        self.meshcat: Meshcat | None = StartMeshcat() if visualize else None

        (
            simulator,
            station,
            action_space,
            observation_space,
            plant,
            all_camera_data,
            robot_names,
            object_names,
        ) = make_sim(
            scenario=self.scenario,
            n_action_steps=n_action_steps,
            time_step_per_action=time_step_per_action,
            n_obs_steps=n_obs_steps,
            observation_update_period=self.observation_update_period,
            time_limit=time_limit,
            visualize=visualize,
            meshcat=self.meshcat,
            add_logger=add_logger,
            pad_action_with_curr_u=pad_action_with_curr_u,
            pad_action_v_limit=pad_action_v_limit,
            use_cameras=use_cameras,
        )

        self.station = station
        self.plant = plant

        self.all_camera_data = all_camera_data
        self.log.debug(f"self.all_camera_data: {self.all_camera_data}")

        self.robot_names = robot_names
        self.log.debug(f"self.robot_names: {self.robot_names}")

        self.object_names = object_names
        self.log.debug(f"self.object_names: {self.object_names}")

        super().__init__(
            simulator=simulator,
            time_step=time_step_per_action * n_action_steps,
            action_space=action_space,
            observation_space=observation_space,
            reward="reward",
            action_port_id="actions",
            observation_port_id="observations",
            reset_handler=reset_handler_wrapper(
                all_camera_data=self.all_camera_data,
                robot_names=self.robot_names,
                use_cameras=use_cameras,
            ),
        )

    def get_camera_images(self, camera_name: str) -> dict[str, npt.NDArray]:
        """
        Return rendered images from a particular camera.

        Args:
        ----
            camera_name: Camera name as defined in the scenario.

        Returns:
        -------
            A dict with keys:
            - `"color"`: RGBA image of shape `(H, W, 4)`
            - `"depth"`: depth image of shape `(H, W, 1)`
            - `"label"`: label image of shape `(H, W, 1)`
        """
        assert (
            camera_name in self.all_camera_data
        ), f"Camera {camera_name} not found"
        assert self.use_cameras, "Cameras are not enabled"
        root_context = self.simulator.get_context()

        # Evaluate the camera's output port to get the image.
        camera_subsystem = self.station.GetSubsystemByName(
            f"rgbd_sensor_{camera_name}"
        )
        camera_context = camera_subsystem.GetMyContextFromRoot(root_context)

        color_image = camera_subsystem.color_image_output_port().Eval(
            camera_context
        )
        depth_image = camera_subsystem.depth_image_32F_output_port().Eval(
            camera_context
        )
        label_image = camera_subsystem.label_image_output_port().Eval(
            camera_context
        )

        return {
            "color": deepcopy(color_image.data),
            "depth": deepcopy(depth_image.data),
            "label": deepcopy(label_image.data),
        }

    def set_camera_pose(self, camera_name: str, pose: RigidTransform) -> None:
        """
        Set the floating camera body pose.

        This method only works in simulation (the camera body must be free).

        Args:
        ----
            camera_name: Camera name as defined in the scenario.
            pose: Desired pose of the camera body in the world frame.
        """
        assert (
            camera_name in self.all_camera_data
        ), f"Camera {camera_name} not found"
        assert self.use_cameras, "Cameras are not enabled"
        root_context = self.simulator.get_context()
        plant_context = self.plant.GetMyContextFromRoot(root_context)
        camera_body = self.all_camera_data[camera_name]["body"]
        self.plant.SetFreeBodyPose(plant_context, camera_body, pose)

    def get_camera_pose(self, camera_name: str) -> RigidTransform:
        """
        Get the current camera body pose.

        This method only works in simulation (the camera body must be free).

        Args:
        ----
            camera_name: Camera name as defined in the scenario.

        Returns:
        -------
            The camera body pose in the world frame.
        """
        assert (
            camera_name in self.all_camera_data
        ), f"Camera {camera_name} not found"
        assert self.use_cameras, "Cameras are not enabled"
        root_context = self.simulator.get_context()
        plant_context = self.plant.GetMyContextFromRoot(root_context)
        camera_body = self.all_camera_data[camera_name]["body"]
        return self.plant.GetFreeBodyPose(plant_context, camera_body)


ObsType = list[dict[str, Any]]
ActType = npt.NDArray


@dc.dataclass(frozen=True)
class _DrakeSystemNumericState:
    """Pickleable numeric state snapshot for a single Drake System."""

    continuous_state: npt.NDArray
    discrete_state_groups: list[npt.NDArray]


@dc.dataclass(frozen=True)
class CommonEnvFullState:
    """
    Pickleable snapshot of `CommonEnv` needed for deterministic rollouts.

    This captures enough simulator + wrapper state such that if another
    `CommonEnv` instance is set to the same `full_state`, then advancing both
    environments with the same actions should produce identical trajectories
    (up to floating-point determinism) when the two envs share the same diagram
    structure (same scenario/config).
    """

    # Simulator context time.
    time: float

    # Numeric states for leaf systems in the diagram, keyed by a stable
    # subsystem path (e.g., "HardwareStation/plant"). This intentionally omits
    # abstract state (e.g., images) so that the full state stays lightweight
    # and remains transferable between envs with cameras enabled/disabled.
    subsystem_states: dict[str, _DrakeSystemNumericState]

    # Wrapper-level goal used for termination + observation augmentation.
    q_u_goal: npt.NDArray

    # MultibodyPlant gravity configuration (not stored in the Context).
    gravity_vector: npt.NDArray


class EnvOps(Protocol):
    def sample_q_a_initial(self, rng: np.random.Generator) -> npt.NDArray: ...
    def sample_q_u_initial(self, rng: np.random.Generator) -> npt.NDArray: ...
    def sample_q_u_goal(
        self,
        rng: np.random.Generator,
        q_u_initial: npt.NDArray | None = None,
    ) -> npt.NDArray: ...
    def q_a_within_bounds(self, q_a: npt.NDArray) -> bool: ...
    def q_u_within_bounds(self, q_u: npt.NDArray) -> bool: ...
    def q_u_close_to_goal(
        self, q_u: npt.NDArray, q_u_goal: npt.NDArray
    ) -> bool: ...
    def has_collisions(self, q: npt.NDArray) -> bool: ...


class CommonEnv(gymnasium.Wrapper):
    """
    Simulation-only wrapper with the same high-level interface as
    `Run2dOn3dWrapper` (converter.py).

    Key differences vs the underlying DrakeGymEnv:
    - `step()` accepts actions shaped `(n_action_steps, action_dim)`
    - Observations expose a single concatenated `q` instead of per-model
      `{model_name}.position_measured` keys.
    """

    def __init__(
        self,
        *,
        ops: EnvOps,
        v_limit: float,
        resample_action: bool,
        time_limit: float,
        n_action_steps: int,
        n_obs_steps: int,
        time_step_per_action: float,
        observation_update_period: float,
        scenario_path: str | Path,
        visualize: bool,
        add_logger: bool,
        pad_action_with_curr_u: bool,
        pad_action_v_limit: float,
        use_cameras: bool = True,
    ) -> None:
        """
        Wrap a Drake-based environment with a consistent action/observation API.

        Args:
        ----
            n_action_steps: Number of action knots provided per `step`.
            n_obs_steps: Number of past observations returned in each observation.
            time_step_per_action: Duration (seconds) between consecutive action knots.
            observation_update_period: Period (seconds) between observation snapshots.
            scenario_path: Drake scenario YAML describing the simulated system.
            ops: System-specific operations (sampling + bounds/collision/goal checks).
            v_limit: Velocity limit used for action resampling/padding.
            resample_action: If true, resample incoming action sequences to obey v_limit.
            time_limit: Episode time limit in seconds.
            visualize: If true, starts Meshcat and enables visualization.
            add_logger: If true, adds Drake signal loggers to the diagram.
            pad_action_with_curr_u: If true, prepend the current commanded q_a before
                interpolating, to avoid velocity spikes at the action boundary.
            pad_action_v_limit: Velocity limit used only for the initial padding segment.
                Defaults to v_limit when omitted.
        """
        self.log = logging.getLogger(self.__class__.__name__)

        # System-specific operations (sampling + bounds/collision/goal checks).
        # The implementations of the operations depend on the kind of system,
        # which is why they are injected into CommonEnv rather than
        # implemented here.
        self.ops = ops

        # Parameters
        self.v_limit = v_limit
        self.resample_action = resample_action
        self.time_limit = time_limit
        self.use_cameras = use_cameras

        # Initialize wrapper parent class
        super().__init__(
            _CommonDrakeGymEnv(
                n_action_steps=n_action_steps,
                n_obs_steps=n_obs_steps,
                time_step_per_action=time_step_per_action,
                observation_update_period=observation_update_period,
                scenario_path=scenario_path,
                time_limit=time_limit,
                visualize=visualize,
                add_logger=add_logger,
                pad_action_with_curr_u=pad_action_with_curr_u,
                pad_action_v_limit=pad_action_v_limit,
                use_cameras=use_cameras,
            )
        )

        # Setting up the simulator, diagram, plant
        self.env_simulator = self.env.unwrapped.simulator
        self.env_diagram = self.env_simulator.get_system()
        self.env_plant = self.env.unwrapped.plant
        self.env_meshcat = self.env.unwrapped.meshcat

        # All the model names, in order
        self.model_names = (
            self.env.unwrapped.robot_names + self.env.unwrapped.object_names
        )
        self.log.debug(f"self.model_names: {self.model_names}")

        # Drake-native q codec + collision checker (replaces qsim).
        self.env_scene_graph = self.env.unwrapped.station.GetSubsystemByName(
            "scene_graph"
        )
        self.codec = QCodec(self.env_plant, self.model_names)
        self.q_a_dim = self.codec.q_a_dim
        self.q_u_dim = self.codec.q_u_dim
        self.q_dim = self.codec.q_dim
        self.log.debug(f"q_a_dim: {self.q_a_dim}")
        self.log.debug(f"q_u_dim: {self.q_u_dim}")
        self.log.debug(f"q_dim: {self.q_dim}")

        self.collision_checker = DrakeCollisionChecker(
            diagram=self.env_diagram,
            plant=self.env_plant,
            scene_graph=self.env_scene_graph,
            codec=self.codec,
        )
        # Inject the collision checker into the system-specific ops so that
        # `ops.has_collisions(q)` can run Drake-native queries.
        self.ops.collision_checker = self.collision_checker

        # Action and observation spaces
        self.action_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.env.unwrapped.n_action_steps, self.q_a_dim),
        )

        observation_dict: dict[str, Box] = {
            "q": Box(low=-np.inf, high=np.inf, shape=(self.q_dim,)),
            "time": Box(low=0.0, high=np.inf, shape=()),
            "q_u_goal": Box(low=-np.inf, high=np.inf, shape=(self.q_u_dim,)),
            "qv": Box(
                low=-np.inf,
                high=np.inf,
                shape=(
                    self.env_plant.num_positions()
                    + self.env_plant.num_velocities(),
                ),
            ),
        }

        for (
            camera_name,
            camera_data,
        ) in self.env.unwrapped.all_camera_data.items():
            height = camera_data["info"].height()
            width = camera_data["info"].width()
            observation_dict[
                get_depth_image_port_name_from_camera_name(camera_name)
            ] = Box(low=-np.inf, high=np.inf, shape=(height, width, 1))
            observation_dict[
                get_color_image_port_name_from_camera_name(camera_name)
            ] = Box(low=-np.inf, high=np.inf, shape=(height, width, 4))
            observation_dict[
                get_label_port_name_from_camera_name(camera_name)
            ] = Box(low=-np.inf, high=np.inf, shape=(height, width, 1))
            observation_dict[
                get_flow_port_name_from_camera_name(camera_name)
            ] = Box(low=-np.inf, high=np.inf, shape=(height, width, 2))

        self.observation_space = Tuple(
            [Dict(observation_dict)] * self.env.unwrapped.n_obs_steps
        )

        # Default argument for
        self.q_u_goal = self.ops.sample_q_u_goal(rng=np.random.default_rng(0))

    def _set_state(
        self,
        q: npt.NDArray,
        q_cameras: dict[str, npt.NDArray],
    ) -> None:
        """
        Set plant positions for robot/object models and cameras.

        This also reinitializes the action command ZOH and observation history by
        calling the environment reset handler.

        Args:
        ----
            q: Full configuration vector of shape `(q_dim,)`.
            q_cameras: Mapping from camera name to a 7D pose vector compatible
                with Drake's floating-base position representation.
        """
        assert q.shape == (self.q_dim,)
        if self.ops.has_collisions(q=q):
            self.log.warning(f"Set state configuration is in penetration: {q}")
        for camera_name, q_camera in q_cameras.items():
            assert camera_name in self.env.unwrapped.all_camera_data
            assert q_camera.shape == (7,)

        diagram_context = self.env_simulator.get_context()
        plant_context = self.env_plant.GetMyContextFromRoot(diagram_context)

        # Set multi-body positions
        q_dict = self.codec.q_dict_from_vec(q)
        for model_name in self.model_names:
            env_model_instance_index = self.env_plant.GetModelInstanceByName(
                model_name
            )
            self.log.debug(
                f"Setting {model_name} position to {q_dict[model_name]}"
            )
            self.env_plant.SetPositions(
                plant_context,
                env_model_instance_index,
                q_dict[model_name],
            )

        # Set camera positions
        for camera_name, q_camera in q_cameras.items():
            camera_model = self.env_plant.GetModelInstanceByName(
                self.env.unwrapped.all_camera_data[camera_name]["body_name"]
            )
            self.log.debug(f"Setting {camera_name} position to {q_camera}")
            self.env_plant.SetPositions(plant_context, camera_model, q_camera)

        # Call reset handlers
        reset_handler = reset_handler_wrapper(
            all_camera_data=self.env.unwrapped.all_camera_data,
            robot_names=self.env.unwrapped.robot_names,
            use_cameras=self.use_cameras,
        )
        reset_handler(
            simulator=self.env_simulator,
            diagram_context=diagram_context,
            seed=0,  # unused
        )

    def reset(
        self,
        *,
        q_initial: npt.NDArray | None = None,
        q_u_goal: npt.NDArray | None = None,
        q_cameras: dict[str, npt.NDArray] | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> tuple[ObsType, dict[str, Any]]:
        """
        Reset the environment and set an explicit initial state and goal.

        Args:
        ----
            q_initial: Initial full configuration of shape `(q_dim,)`.
            q_u_goal: Goal unactuated configuration of shape `(q_u_dim,)`.
            q_cameras: Camera poses keyed by camera name.
            **kwargs: Forwarded to the underlying environment's `reset`.

        Returns:
        -------
            `(observation, info)` following the Gymnasium reset API.
        """
        #######
        ### Sanity check inputs
        #######

        if q_initial is not None:
            assert q_initial.shape == (self.q_dim,)
            assert not self.ops.has_collisions(q=q_initial)
        if q_u_goal is not None:
            assert q_u_goal.shape == (self.q_u_dim,)
        if q_cameras is not None:
            for camera_name, q_camera in q_cameras.items():
                assert camera_name in self.env.unwrapped.all_camera_data
                assert q_camera.shape == (7,)

        #######
        ### Set random seed
        #######

        rng = np.random.default_rng(seed)

        #######
        ### Compute initial configuration
        #######

        if q_initial is None:
            # Sample nonpenetrating initial configuration is none is provided
            q_initial = np.zeros(self.q_dim)
            for _ in range(100):
                # Set object pose
                q_u_initial = self.ops.sample_q_u_initial(rng=rng)
                q_initial[self.codec.q_u_indices] = q_u_initial

                # Set robot pose
                q_a_initial = self.ops.sample_q_a_initial(rng=rng)
                q_initial[self.codec.q_a_indices] = q_a_initial

                # Check if it has collisions and quit if it doesnt
                if not self.ops.has_collisions(q=q_initial):
                    break
                else:
                    self.log.info(
                        "Sampled initial configuration in collision,"
                        " resampling..."
                    )
            else:
                raise ValueError(
                    "Couldn't sample a collision-free initial configuration."
                )

        #####
        ### Set up goal configuration
        #####

        q_u_initial = q_initial[self.codec.q_u_indices]
        q_u_goal = (
            self.ops.sample_q_u_goal(rng=rng, q_u_initial=q_u_initial)
            if q_u_goal is None
            else q_u_goal
        )

        #####
        ### Set up camera configuration
        #####

        q_cameras = (
            {
                camera_name: np.array([1, 0, 0, 0, 0, 0, 0])
                for camera_name in self.env.unwrapped.all_camera_data
            }
            if q_cameras is None
            else q_cameras
        )

        #######
        ### Set system configuration and goal
        #######

        # Set the initial configuration and cameras
        _, info = self.env.reset(**kwargs)
        self._set_state(q_initial, q_cameras)

        #######
        ### Check that things are within bounds
        #######

        # Check that the initial object pose is within bounds
        q_u_within_bounds = self.ops.q_u_within_bounds(q_u=q_u_initial)
        info["q_u_within_bounds"] = q_u_within_bounds
        if not q_u_within_bounds:
            self.log.warning(
                f"Initial object pose is out of bounds: {q_u_initial}."
                " Probably a bug."
            )

        # Check that the initial robot configuration is within bonuds
        q_a_initial = q_initial[self.codec.q_a_indices]
        q_a_within_bounds = self.ops.q_a_within_bounds(q_a=q_a_initial)
        info["q_a_within_bounds"] = q_a_within_bounds
        if not q_a_within_bounds:
            self.log.warning(
                f"Initial robot configuration is out of bounds: {q_a_initial}."
                " Probably a bug."
            )

        # Check that the goal object pose is within bounds
        q_u_goal_within_bounds = self.ops.q_u_within_bounds(q_u=q_u_goal)
        info["q_u_goal_within_bounds"] = q_u_goal_within_bounds
        if not q_u_goal_within_bounds:
            self.log.warning(
                f"Goal object pose is out of bounds: {q_u_goal}. Probably"
                " a bug."
            )

        #####
        ### Bookkeeping
        #####

        self.q_u_goal = q_u_goal

        #####
        ### Construct initial observation dict
        #####

        root_context = self.env_simulator.get_context()
        obs_pub = self.env_diagram.GetSubsystemByName("observation_publisher")
        obs_pub_context = obs_pub.GetMyContextFromRoot(root_context)

        # Abstract state slot 0 stores the list[dict] history.
        observation_raw = (
            obs_pub_context.get_state()
            .get_abstract_state()
            .get_value(0)
            .get_value()
        )
        obs = self._convert_observations(observations_raw=observation_raw)

        return obs, info

    def _resample(
        self,
        action_ref: npt.NDArray,
    ) -> npt.NDArray:
        """
        Resample action.

        Resample the given reference trajectories such that
        they obey the configured velocity limit.

        Args:
        ----
            action_ref: Reference knots of the input trajectory.

        Returns:
        -------
            Resampled input trajectories with fixed length.

        """
        assert action_ref.shape == (
            self.env.unwrapped.n_action_steps,
            self.q_a_dim,
        )

        # Compute t knots
        delta_action_ref = action_ref[1:] - action_ref[:-1]
        delta_action_norms = np.linalg.norm(delta_action_ref, axis=1)
        dt = delta_action_norms / self.v_limit
        indices_to_keep = []
        for i in range(len(dt)):
            if dt[i] == 0.0:
                continue
            indices_to_keep.append(i)
        t_knots = np.hstack([[0], np.cumsum(dt[indices_to_keep]).tolist()])
        indices_to_keep.append(len(action_ref) - 1)
        action_processed = action_ref[indices_to_keep]

        self.log.info("Resampled action")

        # resample
        action_resampled = resample(
            x_traj=PiecewisePolynomial.FirstOrderHold(
                t_knots, action_processed.T
            ),
            h=self.time_step_per_action,
        )

        # Truncate action to the desired length if too long
        # Pad with last action if too short
        if len(action_resampled) >= self.env.unwrapped.n_action_steps:
            action_fixed_length = action_resampled[
                : self.env.unwrapped.n_action_steps
            ]
        else:
            last_action = np.repeat(
                [action_resampled[-1]],
                repeats=self.env.unwrapped.n_action_steps
                - len(action_resampled),
                axis=0,
            )
            action_fixed_length = np.vstack([action_resampled, last_action])

        return action_fixed_length

    def _convert_observations(self, observations_raw: list[dict]) -> ObsType:
        """
        Convert raw Drake observations into the wrapper's normalized format.

        In particular, this concatenates per-model `{model}.position_measured`
        vectors into a single `"q"` and adds `"q_u_goal"`.
        """
        observations: ObsType = []
        for obs in observations_raw:
            converted = deepcopy(obs)

            # Convert {model_name}.position_measured into q
            q_dict = {
                model_name: converted.pop(f"{model_name}.position_measured")
                for model_name in self.model_names
            }
            converted["q"] = self.codec.q_vec_from_dict(q_dict)

            converted["q_u_goal"] = self.q_u_goal
            observations.append(converted)
        return observations

    def get_full_state(self) -> CommonEnvFullState:
        """
        Return the full state of the environment.

        If another common env is set to this full state, the dynamics should
        match this environment completely in every aspect, as long as the same
        actions are executed in both environments.
        """
        diagram_context = self.env_simulator.get_context()

        time = float(diagram_context.get_time())

        def iter_system_paths(
            system: Any, prefix: str = ""
        ) -> list[tuple[str, Any]]:
            if not isinstance(system, Diagram):
                return []
            systems_with_paths: list[tuple[str, Any]] = []
            sibling_counts: dict[str, int] = {}
            for subsystem in system.GetSystems():
                base_name = subsystem.get_name().split("@", 1)[0]
                sibling_index = sibling_counts.get(base_name, 0)
                sibling_counts[base_name] = sibling_index + 1
                stable_name = (
                    base_name
                    if sibling_index == 0
                    else f"{base_name}#{sibling_index}"
                )
                path = f"{prefix}/{stable_name}" if prefix else stable_name
                systems_with_paths.append((path, subsystem))
                systems_with_paths.extend(iter_system_paths(subsystem, path))
            return systems_with_paths

        subsystem_states: dict[str, _DrakeSystemNumericState] = {}
        for path, subsystem in iter_system_paths(self.env_diagram):
            # Only snapshot leaf systems; diagrams are just containers.
            if isinstance(subsystem, Diagram):
                continue
            subsystem_context = subsystem.GetMyContextFromRoot(diagram_context)

            continuous_state = np.asarray(
                subsystem_context.get_continuous_state_vector().CopyToVector()
            ).copy()
            discrete_state = subsystem_context.get_discrete_state()
            discrete_state_groups = [
                np.asarray(discrete_state.get_vector(i).CopyToVector()).copy()
                for i in range(discrete_state.num_groups())
            ]

            if continuous_state.size == 0 and len(discrete_state_groups) == 0:
                continue

            subsystem_states[path] = _DrakeSystemNumericState(
                continuous_state=continuous_state,
                discrete_state_groups=discrete_state_groups,
            )

        gravity_vector = np.asarray(
            self.env_plant.gravity_field().gravity_vector()
        ).copy()

        return CommonEnvFullState(
            time=time,
            subsystem_states=subsystem_states,
            q_u_goal=np.asarray(self.q_u_goal).copy(),
            gravity_vector=gravity_vector,
        )

    def set_full_state(self, full_state: CommonEnvFullState) -> None:
        """
        Set the full state of the environment.

        If another common env is set to this full state, the dynamics should
        match this environment completely.
        """
        # Wrapper-level state (not part of the Drake Context).
        self.q_u_goal = np.asarray(full_state.q_u_goal).copy()
        self.env_plant.mutable_gravity_field().set_gravity_vector(
            np.asarray(full_state.gravity_vector).reshape((3,))
        )

        # Root diagram context (time + numeric state).
        diagram_context = self.env_simulator.get_mutable_context()
        diagram_context.SetTime(float(full_state.time))

        def iter_system_paths(system: Any, prefix: str = "") -> dict[str, Any]:
            if not isinstance(system, Diagram):
                return {}
            systems_with_paths: dict[str, Any] = {}
            sibling_counts: dict[str, int] = {}
            for subsystem in system.GetSystems():
                base_name = subsystem.get_name().split("@", 1)[0]
                sibling_index = sibling_counts.get(base_name, 0)
                sibling_counts[base_name] = sibling_index + 1
                stable_name = (
                    base_name
                    if sibling_index == 0
                    else f"{base_name}#{sibling_index}"
                )
                path = f"{prefix}/{stable_name}" if prefix else stable_name
                systems_with_paths[path] = subsystem
                systems_with_paths.update(iter_system_paths(subsystem, path))
            return systems_with_paths

        systems_by_path = iter_system_paths(self.env_diagram)
        for path, snapshot in full_state.subsystem_states.items():
            subsystem = systems_by_path.get(path)
            if subsystem is None or isinstance(subsystem, Diagram):
                continue

            subsystem_context = subsystem.GetMyMutableContextFromRoot(
                diagram_context
            )

            # Continuous state.
            env_continuous_state = (
                subsystem_context.get_mutable_continuous_state_vector()
            )
            if env_continuous_state.size() != snapshot.continuous_state.size:
                raise ValueError(
                    f"continuous_state size mismatch for subsystem '{path}':"
                    f" env has {env_continuous_state.size()} but full_state"
                    f" has {snapshot.continuous_state.size}."
                )
            env_continuous_state.SetFromVector(snapshot.continuous_state)

            # Discrete state.
            env_discrete_state = subsystem_context.get_mutable_discrete_state()
            if env_discrete_state.num_groups() != len(
                snapshot.discrete_state_groups
            ):
                raise ValueError(
                    "discrete_state num_groups mismatch for subsystem"
                    f" '{path}': env has {env_discrete_state.num_groups()} but"
                    f" full_state has {len(snapshot.discrete_state_groups)}."
                )
            for i, group_vec in enumerate(snapshot.discrete_state_groups):
                env_group = env_discrete_state.get_mutable_vector(i)
                if env_group.size() != group_vec.size:
                    raise ValueError(
                        "discrete_state group size mismatch for subsystem "
                        f"'{path}' group {i}: env has {env_group.size()} but "
                        f"full_state has {group_vec.size}."
                    )
                env_group.SetFromVector(group_vec)

        # Drake requires `Simulator.Initialize()` after manually resetting time.
        # This also refreshes internal bookkeeping (e.g., event scheduling).
        self.env_simulator.Initialize()

        # Sync the observation history to the restored state so that the next
        # `step()` immediately returns observations consistent with the restored
        # plant state/time (regardless of whether cameras are enabled).
        initialize_observations(
            simulator=self.env_simulator,
            diagram_context=diagram_context,
            all_camera_data=self.env.unwrapped.all_camera_data,
            use_cameras=self.use_cameras,
        )

    @log_runtime
    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """
        Step the environment with an action sequence.

        Args:
        ----
            action: Array of shape `(n_action_steps, q_a_dim)`.

        Returns:
        -------
            `(obs, reward, terminated, truncated, info)` following Gymnasium's
            step API. `obs` is a length-`n_obs_steps` history.
        """
        assert action.shape == (
            self.env.unwrapped.n_action_steps,
            self.q_a_dim,
        )

        # Resample the action if necessary
        if self.resample_action:
            action = self._resample(action)
            self.log.info("Resampled action")

        flat_action = action.reshape(-1)

        obs_raw_value, reward, terminated, truncated, info = self.env.step(
            flat_action
        )
        obs = self._convert_observations(obs_raw_value.get_value())

        #######
        ### Check termination and truncation
        #######

        # Check time limit
        info["time_limit_exceeded"] = False
        curr_final_time = obs[-1]["time"]
        if curr_final_time >= self.time_limit:
            info["time_limit_exceeded"] = True
            self.log.info(f"Env time limit exceeded: {curr_final_time}")

        # Check whether the object is within bounds
        info["q_u_within_bounds"] = True
        for single_obs in obs:
            q_u = single_obs["q"][self.codec.q_u_indices]
            if not self.ops.q_u_within_bounds(q_u=q_u):
                terminated = True
                info["q_u_within_bounds"] = False
                self.log.info(
                    f"Env terminated due to object outside bounds: {q_u}"
                )
                break

        # Check whether we've reached the goal
        info["has_reached_goal"] = False
        curr_q = self.get_state()
        curr_q_u = curr_q[self.codec.q_u_indices]
        if self.ops.q_u_close_to_goal(q_u=curr_q_u, q_u_goal=self.q_u_goal):
            terminated = True
            info["has_reached_goal"] = True
            self.log.info(
                "Env terminated due to object reaching goal threshold: q_u"
                f" {curr_q_u}, q_u_goal {self.q_u_goal}"
            )

        return (
            obs,
            reward,
            terminated,
            truncated,
            info,
        )

    def get_state(self) -> npt.NDArray:
        """Return the full configuration vector `q`."""
        diagram_context = self.env_simulator.get_context()
        plant_context = self.env_plant.GetMyContextFromRoot(diagram_context)

        q_dict = {}
        for model_name in self.model_names:
            env_model_instance_index = self.env_plant.GetModelInstanceByName(
                model_name
            )
            q_dict[model_name] = self.env_plant.GetPositions(
                plant_context, env_model_instance_index
            )

        return self.codec.q_vec_from_dict(q_dict)

    def get_camera_intrinsics(self, camera_name: str) -> npt.NDArray:
        """Return the 3x3 camera intrinsic matrix."""
        camera_data = self.env.unwrapped.all_camera_data[camera_name]
        return camera_data["info"].intrinsic_matrix()

    def render_from_camera(self, camera_name: str) -> dict[str, npt.NDArray]:
        """Convenience wrapper around `_CommonDrakeGymEnv.get_camera_images`."""
        return self.env.unwrapped.get_camera_images(camera_name)

    def set_gravity(self, gravity_vector: npt.NDArray) -> None:
        """Set gravity."""
        assert gravity_vector.shape == (3,)
        self.env.unwrapped.plant.mutable_gravity_field().set_gravity_vector(
            gravity_vector
        )


class ObservationPublisher(LeafSystem):
    def __init__(
        self,
        plant: MultibodyPlant | None,
        scene_graph: SceneGraph | None,
        all_camera_data: dict[str, dict[str, Any]],
        n_obs_steps: int,
        observation_update_period: float,
        scenario: Scenario,
        use_cameras: bool = True,
        hardware: bool = False,
    ) -> None:
        """
        Define a history-based observation, including camera images and optical flow.

        Args:
        ----
            plant: The `MultibodyPlant` containing the system.
            scene_graph: The associated `SceneGraph`.
            all_camera_data: Camera metadata indexed by camera name.
            n_obs_steps: Number of past snapshots to maintain.
            observation_update_period: Time in seconds between snapshots.
            scenario: Loaded scenario object used to determine model ordering.
            use_cameras: If false, omit camera images and optical flow.
            hardware: If true, use hardware mode with only hand
                joint positions (no full plant state, no label
                images, no analytical optical flow).
        """
        super().__init__()
        self.log = logging.getLogger(self.__class__.__name__)
        self.hardware = hardware

        self.n_obs_steps = n_obs_steps
        self.log.debug(f"self.n_obs_steps: {self.n_obs_steps}")

        self.observation_update_period = observation_update_period
        self.log.debug(
            f"self.observation_update_period: {self.observation_update_period}"
        )

        model_names = get_model_names_from_scenario(scenario)

        self.robot_names, self.object_names = (
            split_actuated_and_unactuated_models(plant, model_names)
        )
        self.log.debug(f"self.robot_names: {self.robot_names}")
        self.log.debug(f"self.object_names: {self.object_names}")

        self.model_names = self.robot_names + self.object_names
        self.log.debug(f"self.model_names: {self.model_names}")

        self.model_position_sizes = {
            model_name: plant.num_positions(
                plant.GetModelInstanceByName(model_name)
            )
            for model_name in self.model_names
        }
        self.log.debug(
            f"self.model_position_sizes: {self.model_position_sizes}"
        )

        # For optical flow
        self.plant = plant
        self.scene_graph = scene_graph
        self.all_camera_data = all_camera_data
        self.log.debug(f"all_camera_data: {all_camera_data}")

        #######
        ### Input ports
        #######

        self.depth_image_input_ports = {}
        self.color_image_input_ports = {}
        self.label_image_input_ports = {}
        self.use_cameras = use_cameras
        self.log.debug(f"self.use_cameras: {self.use_cameras}")
        for camera_name in self.all_camera_data:
            depth_image_port_name = get_depth_image_port_name_from_camera_name(
                camera_name
            )
            color_image_port_name = get_color_image_port_name_from_camera_name(
                camera_name
            )

            self.depth_image_input_ports[camera_name] = (
                self.DeclareAbstractInputPort(
                    depth_image_port_name,
                    model_value=Value(Image[PixelType.kDepth32F]()),
                )
            )
            self.color_image_input_ports[camera_name] = (
                self.DeclareAbstractInputPort(
                    color_image_port_name,
                    model_value=Value(Image[PixelType.kRgba8U]()),
                )
            )
            if not self.hardware:
                label_image_port_name = get_label_port_name_from_camera_name(
                    camera_name
                )
                self.label_image_input_ports[camera_name] = (
                    self.DeclareAbstractInputPort(
                        label_image_port_name,
                        model_value=Value(Image[PixelType.kLabel16I]()),
                    )
                )
        self.log.debug(
            f"self.depth_image_input_ports: " f"{self.depth_image_input_ports}"
        )
        self.log.debug(
            f"self.color_image_input_ports: " f"{self.color_image_input_ports}"
        )
        self.log.debug(
            f"self.label_image_input_ports: " f"{self.label_image_input_ports}"
        )

        if self.hardware:
            robot_position_size = sum(
                self.model_position_sizes[name] for name in self.robot_names
            )
            self.allegro_position_input_port = self.DeclareVectorInputPort(
                "allegro_position_input",
                robot_position_size,
            )
        else:
            self.plant_state_input_port = self.DeclareVectorInputPort(
                "plant_continuous_state",
                self.plant.num_positions() + self.plant.num_velocities(),
            )

        #######
        ### Output ports
        #######

        self.DeclareAbstractOutputPort(
            "observations",
            alloc=lambda: Value([]),
            calc=self.calc_observations,
        )

        #######
        ### State and update
        #######

        self.DeclareAbstractState(Value([{} for _ in range(self.n_obs_steps)]))
        self.DeclarePeriodicUnrestrictedUpdateEvent(
            period_sec=observation_update_period,
            offset_sec=0.0,
            update=self.update_state,
        )

    def update_state(self, context: Context, state: State) -> None:
        """
        Periodically update the observation history.

        Each update captures:
        - current robot/object positions (`{model}.position_measured`)
        - current RGB, depth, and label images for each camera
        - average optical flow between the previous and current state
          (simulation mode only)
        - simulation time
        """
        observations = (
            context.get_state().get_abstract_state().get_value(0).get_value()
        )

        if self.hardware:
            new_observation = self._update_state_hardware(context)
        else:
            new_observation = self._update_state_sim(context, observations)

        # Add simulation time
        new_observation["time"] = context.get_time()
        self.log.debug(f"time: {context.get_time()}")

        self.log.debug(f"new_observation.keys(): {new_observation.keys()}")

        #######
        ### 3. Add observation
        #######

        new_observations = observations[1:] + [new_observation]
        self.log.debug(f"len(new_observations): {len(new_observations)}")

        state.get_mutable_abstract_state().get_value(0).set_value(
            new_observations
        )

    def calc_observations(self, context, output) -> None:
        observations = context.get_state().get_abstract_state().get_value(0)
        output.set_value(observations)

    def _update_state_hardware(
        self,
        context: Context,
    ) -> dict:
        """Build observation snapshot in hardware mode."""
        # Read hand joint positions

        new_observation = {}

        joint_positions = np.asarray(
            self.allegro_position_input_port.Eval(context)
        )
        self.log.debug(f"joint_positions: {joint_positions}")

        # Record per-robot positions
        assert len(self.robot_names) == 1
        position_key = f"{self.robot_names[0]}.position_measured"
        new_observation[position_key] = joint_positions

        # Record camera images (RGB + depth only, no labels)
        for camera_name in self.all_camera_data:
            depth_image_port_name = get_depth_image_port_name_from_camera_name(
                camera_name
            )
            color_image_port_name = get_color_image_port_name_from_camera_name(
                camera_name
            )

            new_observation[depth_image_port_name] = deepcopy(
                self.depth_image_input_ports[camera_name].Eval(context).data
            )
            new_observation[color_image_port_name] = deepcopy(
                self.color_image_input_ports[camera_name].Eval(context).data
            )

        return new_observation

    def _update_state_sim(
        self,
        context: Context,
        observations: list[dict],
    ) -> dict:
        """Build observation snapshot in simulation mode."""
        #######
        ### 1. Grab previous qv
        #######
        new_observation = {}
        if "qv" in observations[-1]:
            prev_qv = observations[-1]["qv"]
        else:
            # For t=0, set prev_qv = curr_qv
            # This causes flow_t = 0 for t=0
            prev_qv = np.asarray(self.plant_state_input_port.Eval(context))
        self.log.debug(f"prev_qv: {prev_qv}")
        self.log.debug(f"prev_qv.shape: {prev_qv.shape}")

        #######
        ### 2. Construct new observation
        #######

        # 1) Record current qv
        qv = np.asarray(self.plant_state_input_port.Eval(context))
        new_observation["qv"] = qv
        self.log.debug(f"curr_qv: {qv}")
        self.log.debug(f"curr_qv.shape: {qv.shape}")

        # 2) Plant contexts with prev and current qv
        plant_context_t0 = self.plant.CreateDefaultContext()
        self.plant.SetPositionsAndVelocities(plant_context_t0, prev_qv)
        plant_context_t1 = self.plant.CreateDefaultContext()
        self.plant.SetPositionsAndVelocities(plant_context_t1, qv)

        # 3) Record current robot and object positions
        for model_name in self.model_names:
            model_instance = self.plant.GetModelInstanceByName(model_name)
            position_key = f"{model_name}.position_measured"
            new_observation[position_key] = self.plant.GetPositions(
                plant_context_t1, model_instance
            )
            self.log.debug(
                f"{position_key}: " f"{new_observation[position_key]}"
            )

        prev_observation = observations[-1]

        # 4) Per-camera rendering data and optical flow
        for camera_name, camera_data in self.all_camera_data.items():
            # 4.1 Fetch depth/RGB/label images
            depth_image_port_name = get_depth_image_port_name_from_camera_name(
                camera_name
            )
            color_image_port_name = get_color_image_port_name_from_camera_name(
                camera_name
            )
            label_image_port_name = get_label_port_name_from_camera_name(
                camera_name
            )

            depth_image = deepcopy(
                self.depth_image_input_ports[camera_name].Eval(context).data
            )
            color_image = deepcopy(
                self.color_image_input_ports[camera_name].Eval(context).data
            )
            label_image = deepcopy(
                self.label_image_input_ports[camera_name].Eval(context).data
            )

            new_observation[depth_image_port_name] = depth_image
            new_observation[color_image_port_name] = color_image
            new_observation[label_image_port_name] = label_image

            source_depth_image = prev_observation.get(
                depth_image_port_name, depth_image
            )
            source_label_image = prev_observation.get(
                label_image_port_name, label_image
            )

            self.log.debug(
                f"[camera: {camera_name}] "
                f"depth_image.shape: {depth_image.shape}"
            )
            self.log.debug(
                f"[camera: {camera_name}] "
                f"color_image.shape: {color_image.shape}"
            )
            self.log.debug(
                f"[camera: {camera_name}] "
                f"label_image.shape: {label_image.shape}"
            )

            # 4.2 Get camera poses at t₀ and t₁
            camera_frame = self.plant.GetFrameByName(
                name=camera_data["parent_frame_name"],
                model_instance=camera_data["body_model_instance_index"],
            )
            X_WC_t0 = camera_frame.CalcPoseInWorld(plant_context_t0)
            X_WC_t1 = camera_frame.CalcPoseInWorld(plant_context_t1)
            camera_info = camera_data["info"]

            # 4.3 Compute average optical flow
            optical_flow = calculate_average_optical_flow(
                plant=self.plant,
                plant_context_t0=plant_context_t0,
                plant_context_t1=plant_context_t1,
                scene_graph=self.scene_graph,
                camera_info=camera_info,
                X_WC_t0=X_WC_t0,
                X_WC_t1=X_WC_t1,
                depth_image=np.asarray(source_depth_image),
                label_image=np.asarray(source_label_image),
                dt=self.observation_update_period,
            )

            self.log.debug(
                f"[camera: {camera_name}] "
                f"optical_flow.shape: {optical_flow.shape}"
            )

            flow_port_name = get_flow_port_name_from_camera_name(camera_name)
            new_observation[flow_port_name] = optical_flow

        return new_observation


class RewardSystem(LeafSystem):
    def __init__(self, plant: MultibodyPlant, observation_length: int) -> None:
        """
        Initialize a placeholder reward system.

        Args:
        ----
            plant: The `MultibodyPlant` containing the system.
            observation_length: Length of the observation sequence.
        """
        super().__init__()
        self.observation_input_port = self.DeclareAbstractInputPort(
            name="observations", model_value=Value([])
        )
        self.DeclareVectorOutputPort("reward", 1, self.calc_reward)

    def calc_reward(self, context, output) -> None:
        reward = 0.0
        output[0] = reward


class ActionSystem(LeafSystem):
    def __init__(
        self,
        n_action_steps: int,
        time_step_per_action: float,
        robot_names: list[str],
        robot_position_sizes: dict[str, int],
        joint_lower_limits: npt.NDArray,
        joint_upper_limits: npt.NDArray,
        pad_action_with_curr_u: bool = True,
        pad_action_v_limit: float = 0.2,
    ) -> None:
        """Convert flattened action sequences into smooth joint commands."""
        super().__init__()
        self.log = logging.getLogger(self.__class__.__name__)

        self.n_action_steps = n_action_steps
        self.log.debug(f"self.n_action_steps: {self.n_action_steps}")

        self.time_step_per_action = time_step_per_action
        self.log.debug(
            f"self.time_step_per_action: {self.time_step_per_action}"
        )

        self.robot_names = robot_names
        self.log.debug(f"self.robot_names: {self.robot_names}")

        self.robot_position_sizes = robot_position_sizes
        self.log.debug(
            f"self.robot_position_sizes: {self.robot_position_sizes}"
        )

        self.total_action_dim = sum(
            self.robot_position_sizes[name] for name in self.robot_names
        )
        self.log.debug(f"self.total_action_dim: {self.total_action_dim}")

        self.joint_lower_limits = joint_lower_limits
        self.log.debug(f"self.joint_lower_limits: {self.joint_lower_limits}")

        self.joint_upper_limits = joint_upper_limits
        self.log.debug(f"self.joint_upper_limits: {self.joint_upper_limits}")

        self.pad_action_with_curr_u = pad_action_with_curr_u
        self.log.debug(
            f"self.pad_action_with_curr_u: {self.pad_action_with_curr_u}"
        )

        self.pad_action_v_limit = pad_action_v_limit
        self.log.debug(f"self.pad_v_limit: {self.pad_action_v_limit}")

        self.flat_action_sequence_input_port = self.DeclareVectorInputPort(
            "flat_action_sequence", n_action_steps * self.total_action_dim
        )

        self.command_input_ports: dict[str, Any] = {}
        for name in self.robot_names:
            self.command_input_ports[name] = self.DeclareVectorInputPort(
                f"{name}.position_commanded",
                self.robot_position_sizes[name],
            )

        self.DeclareVectorOutputPort(
            "position_command",
            self.total_action_dim,
            self.calc_position_command,
        )

        placeholder_polynomial = PiecewisePolynomial(
            np.zeros((self.total_action_dim, 1))
        )
        self._action_trajectory_cache = self.DeclareCacheEntry(
            "action_polynomial_cache",
            ValueProducer(
                allocate=Value(placeholder_polynomial).Clone,
                calc=self.update_action_trajectory,
            ),
            {
                self.input_port_ticket(
                    self.flat_action_sequence_input_port.get_index()
                )
            },
        )

    def update_action_trajectory(
        self, context: Context, abstract_value: Value
    ) -> None:
        # 1) Read the current u
        curr_u = np.hstack(
            [
                self.command_input_ports[name].Eval(context)
                for name in self.robot_names
            ]
        )
        self.log.debug(f"curr_u.shape: {curr_u.shape}")
        self.log.debug(f"curr_u order: {self.robot_names}")

        # 2) Read the current flat_action_knots
        flat_action_knots = self.flat_action_sequence_input_port.Eval(context)
        self.log.debug(f"flat_action_knots.shape: {flat_action_knots.shape}")

        # 3) Reshape the flat action to regular action knots
        raw_action_knots = flat_action_knots.reshape(
            (self.n_action_steps, self.total_action_dim)
        )
        self.log.debug(f"raw_action_knots.shape: {raw_action_knots.shape}")

        # 4) Append the current robot commands to the beginning of the
        # action sequence to avoid large velocity spikes.
        padded_action_knots = (
            np.vstack([curr_u, raw_action_knots])
            if self.pad_action_with_curr_u
            else raw_action_knots
        )
        self.log.debug(
            f"self.pad_action_with_curr_u: {self.pad_action_with_curr_u}"
        )
        self.log.debug(
            f"padded_action_knots.shape: {padded_action_knots.shape}"
        )

        # 5) Compute t_knots
        if self.pad_action_with_curr_u:
            initial_dt = (
                np.linalg.norm(padded_action_knots[1] - padded_action_knots[0])
                / self.pad_action_v_limit
            )
            initial_dt = max(initial_dt, self.time_step_per_action)
            self.log.debug(f"initial_dt: {initial_dt}")
            t_knots = np.hstack(
                [
                    [0.0],
                    initial_dt
                    + np.arange(self.n_action_steps)
                    * self.time_step_per_action,
                ]
            )
        else:
            t_knots = (
                np.arange(self.n_action_steps) * self.time_step_per_action
            )

        self.log.debug(f"t_knots.shape: {t_knots.shape}")
        self.log.debug(f"t_knots.min(): {t_knots.min()}")
        self.log.debug(f"t_knots.max(): {t_knots.max()}")

        t_knots += context.get_time()

        # 6) Create action trajectory
        padded_action_knots = np.clip(
            padded_action_knots,
            self.joint_lower_limits,
            self.joint_upper_limits,
        )
        action_trajectory = PiecewisePolynomial.FirstOrderHold(
            t_knots,
            padded_action_knots.T,
        )
        abstract_value.set_value(action_trajectory)

    def calc_position_command(
        self, context: Context, output: BasicVector
    ) -> None:
        action_trajectory = self.get_cache_entry(
            self._action_trajectory_cache.cache_index()
        ).Eval(context)
        t = context.get_time()
        output.SetFromVector(action_trajectory.value(t).squeeze())


def make_sim(
    scenario: Scenario,
    n_action_steps: int,
    time_step_per_action: float,
    n_obs_steps: int,
    observation_update_period: float,
    add_logger: bool = False,
    time_limit: float | None = None,
    visualize: bool = False,
    meshcat: Meshcat | None = None,
    pad_action_with_curr_u: bool = True,
    pad_action_v_limit: float = 0.2,
    use_cameras: bool = True,
    hardware: bool = False,
) -> tuple[
    Simulator,
    Diagram,
    Box,
    Box,
    MultibodyPlant,
    dict[str, dict[str, Any]],
    list[str],
    list[str],
]:
    """
    Build the Drake diagram, simulator, and Gym spaces for a scenario.

    Returns the constructed simulator and key subsystems/spaces needed by
    `DrakeGymEnv` and `CommonEnv`.
    """
    # Cameras can be disabled to avoid constructing any rendering systems.
    # When cameras are disabled, we still preserve the existing behavior of
    # disabling gravity for any floating camera-body models referenced by the
    # camera configs, since those bodies can still be present via directives.
    camera_body_names = [
        camera.X_PB.base_frame.split("::")[0]
        for camera in scenario.cameras.values()
    ]

    scenario = scenario if use_cameras else dc.replace(scenario, cameras={})
    if hardware:
        scenario_hardware = copy.deepcopy(scenario)
        scenario_hardware.model_drivers.pop("box")

    all_camera_data = {
        camera.name: {
            "body_name": camera.X_PB.base_frame.split("::")[0],
            "parent_frame_name": camera.X_PB.base_frame.split("::")[-1],
            "info": CameraInfo(
                width=camera.width,
                height=camera.height,
                focal_x=camera.focal_x(),
                focal_y=camera.focal_y(),
                center_x=camera.center_x,
                center_y=camera.center_y,
            ),
        }
        for camera in scenario.cameras.values()
    }

    model_names = get_model_names_from_scenario(scenario)
    logger.debug(f"model_names: {model_names}")

    # Build the station
    builder = DiagramBuilder()
    station = builder.AddSystem(
        MakeHardwareStation(
            scenario_hardware if hardware else scenario,
            meshcat=meshcat,
            package_xmls=get_default_package_xmls(),
            hardware=hardware,
            visualize=visualize,
            disable_gravity=camera_body_names,
        )
    )

    ###########################################
    ##### Station Sim, Plant, Scene Graph #####
    ###########################################
    if hardware:
        robot_names = ["allegro_hand_right"]
        object_names = ["box"]
        assert set(model_names) == set(
            robot_names + object_names
        ), "hardware mode only supports Allegro + cameras."

        station_sim = MakeHardwareStation(
            scenario,
            meshcat=None,
            package_xmls=get_default_package_xmls(),
            hardware=False,
            visualize=False,
        )
        # This is needed to extract joint limits from URDF and the q
        # dimensions for the hardware env. Return the introspection plant
        # (the hardware station itself has no Drake plant / scene_graph).
        plant_sim = station_sim.GetSubsystemByName("plant")
        plant = plant_sim
        scene_graph = None
    else:
        plant = station.GetSubsystemByName("plant")
        scene_graph = station.GetSubsystemByName("scene_graph")
        plant_sim = plant

        robot_names, object_names = split_actuated_and_unactuated_models(
            plant, model_names
        )
        logger.debug(f"robot_names: {robot_names}")
        logger.debug(f"object_names: {object_names}")
        assert (
            len(robot_names) > 0
        ), "Scenario must contain at least one robot."

    if meshcat and not hardware:
        # This is hardcoded; will be overridden in reset() of planar_converter.py
        #   when sampling from a target goal pose

        # Goal
        AddMeshcatTriad(
            meshcat=meshcat,
            path="goal/frame",
            length=0.4,
            radius=0.01,
            opacity=0.5,
            X_PT=RigidTransform(RollPitchYaw(0, 0, -np.pi), [0.5, 0, 0.25]),
        )

    # Add the camera bodies to all_camera_data
    if not hardware:
        for camera_data in all_camera_data.values():
            # Model instance index of the camera body
            camera_model_instance = plant.GetModelInstanceByName(
                camera_data["body_name"]
            )
            camera_data["body_model_instance_index"] = camera_model_instance

            # Body index of the camera body
            [camera_body_index] = plant.GetBodyIndices(camera_model_instance)
            camera_data["body_index"] = camera_body_index

            # Body of the camera body
            camera_data["body"] = plant.get_body(camera_body_index)

        logger.debug(f"all_camera_data: {all_camera_data}")

    #########################
    ##### Action system #####
    #########################

    #######
    ### Demux to get current positions
    #######

    robot_position_sizes = {
        name: station.GetOutputPort(f"{name}.position_measured").size()
        for name in robot_names
    }
    action_dims = [robot_position_sizes[name] for name in robot_names]
    total_action_dim = sum(action_dims)
    demux = builder.AddSystem(Demultiplexer(action_dims))

    #######
    ### Action system
    #######

    lower_limits, upper_limits = get_joint_limits(plant_sim, robot_names)

    action_system = ActionSystem(
        n_action_steps=n_action_steps,
        time_step_per_action=time_step_per_action,
        robot_names=robot_names,
        robot_position_sizes=robot_position_sizes,
        joint_lower_limits=lower_limits,
        joint_upper_limits=upper_limits,
        pad_action_with_curr_u=pad_action_with_curr_u,
        pad_action_v_limit=pad_action_v_limit,
    )
    builder.AddNamedSystem("action_system", action_system)

    #######
    ### Zero order hold to break algebraic loop
    #######

    # Add a zero_order_hold system to break the algebraic loop in the sim
    # version of HardwareStation.
    cmd_zoh = builder.AddNamedSystem(
        "command_zoh",
        ZeroOrderHold(
            period_sec=0.005,
            vector_size=total_action_dim,
            offset_sec=0.0,
        ),
    )

    #######
    ### Default commands
    #######

    default_positions_one = np.hstack(
        [
            plant_sim.GetDefaultPositions(
                plant_sim.GetModelInstanceByName(name)
            )
            for name in robot_names
        ]
    )
    default_positions = np.tile(
        default_positions_one, (1, n_action_steps)
    ).squeeze()

    #######
    ### Action command port
    #######

    action_passthrough = builder.AddSystem(PassThrough(default_positions))
    builder.ExportInput(action_passthrough.get_input_port(), "actions")

    #         Sim Interface
    #
    #   Input ports       Sim
    # -----------------------------
    #                |
    #                |
    #                |
    #                |
    #                |
    #    actions ----------> action_passthrough  --> action system --> zoh
    #                |                               ^                   |
    #                |                               |                   v
    #                |                               station   <--   demux
    #                |
    #                |

    #######
    ### Wiring it all together
    #######

    builder.Connect(
        action_passthrough.get_output_port(),
        action_system.flat_action_sequence_input_port,
    )

    for i, name in enumerate(robot_names):
        builder.Connect(
            demux.get_output_port(i),
            station.GetInputPort(f"{name}.position"),
        )
        builder.Connect(
            station.GetOutputPort(f"{name}.position_commanded"),
            action_system.GetInputPort(f"{name}.position_commanded"),
        )

    builder.Connect(action_system.get_output_port(), cmd_zoh.get_input_port())
    builder.Connect(cmd_zoh.get_output_port(), demux.get_input_port())

    ##############################
    ##### Observation System #####
    ##############################

    observation_pub = ObservationPublisher(
        plant=plant_sim,
        scene_graph=scene_graph,
        all_camera_data=all_camera_data,
        n_obs_steps=n_obs_steps,
        observation_update_period=observation_update_period,
        scenario=scenario,
        use_cameras=use_cameras,
        hardware=hardware,
    )
    builder.AddNamedSystem("observation_publisher", observation_pub)

    for camera_name in all_camera_data:
        color_image_port_name = get_color_image_port_name_from_camera_name(
            camera_name
        )
        depth_image_port_name = get_depth_image_port_name_from_camera_name(
            camera_name
        )

        builder.Connect(
            station.GetOutputPort(color_image_port_name),
            observation_pub.color_image_input_ports[camera_name],
        )
        builder.Connect(
            station.GetOutputPort(depth_image_port_name),
            observation_pub.depth_image_input_ports[camera_name],
        )
        if not hardware:
            label_image_port_name = get_label_port_name_from_camera_name(
                camera_name
            )
            builder.Connect(
                station.GetOutputPort(label_image_port_name),
                observation_pub.label_image_input_ports[camera_name],
            )

    if hardware:
        builder.Connect(
            station.GetOutputPort("allegro_hand_right.position_measured"),
            observation_pub.GetInputPort("allegro_position_input"),
        )
    else:
        builder.Connect(
            station.GetOutputPort("plant_continuous_state"),
            observation_pub.GetInputPort("plant_continuous_state"),
        )

    builder.ExportOutput(observation_pub.get_output_port(), "observations")

    #########################
    ##### Reward System #####
    #########################

    reward_system = builder.AddSystem(RewardSystem(plant, n_obs_steps))
    builder.Connect(
        observation_pub.get_output_port(), reward_system.get_input_port(0)
    )
    builder.ExportOutput(reward_system.get_output_port(), "reward")

    ###################
    ##### Loggers #####
    ###################

    if add_logger:
        logging_period = 0.01
        if not hardware:
            state_logger = LogVectorOutput(
                src=station.GetOutputPort("plant_continuous_state"),
                builder=builder,
                publish_period=logging_period,
            )
            state_logger.set_name("state_logger")

        for name in robot_names:
            position_logger = LogVectorOutput(
                src=station.GetOutputPort(f"{name}.position_measured"),
                builder=builder,
                publish_period=logging_period,
            )
            position_logger.set_name(f"{name}_position_logger")
            torque_port = f"{name}.torque_external"
            try:
                torque_logger = LogVectorOutput(
                    src=station.GetOutputPort(torque_port),
                    builder=builder,
                    publish_period=logging_period,
                )
                torque_logger.set_name(f"{name}_external_torque_logger")
            except RuntimeError:
                pass

        action_logger = LogVectorOutput(
            src=action_system.get_output_port(),
            builder=builder,
            publish_period=logging_period,
        )
        action_logger.set_name("action_logger")
        if cmd_zoh is not None:
            action_zoh_logger = LogVectorOutput(
                src=cmd_zoh.get_output_port(),
                builder=builder,
                publish_period=logging_period,
            )
            action_zoh_logger.set_name("action_zoh_logger")

    #####################
    ##### Simulator #####
    #####################

    diagram = builder.Build()
    simulator = Simulator(diagram)

    ######################
    ##### Time Limit #####
    ######################

    time_limit = float("inf") if time_limit is None else time_limit

    def monitor(context):
        if context.get_time() > time_limit:
            return EventStatus.ReachedTermination(diagram, "time limit")
        return EventStatus.Succeeded()

    simulator.set_monitor(monitor)

    #########################################
    ##### Observation and Action Spaces #####
    #########################################

    lower_limits_all = np.tile(lower_limits, (1, n_action_steps)).squeeze()
    upper_limits_all = np.tile(upper_limits, (1, n_action_steps)).squeeze()
    action_space = Box(
        low=np.asarray(lower_limits_all, dtype="float32"),
        high=np.asarray(upper_limits_all, dtype="float32"),
    )

    camera_shapes = {
        camera_name: (
            camera_data["info"].height(),
            camera_data["info"].width(),
        )
        for camera_name, camera_data in all_camera_data.items()
    }

    observation_dict: dict[str, Box] = {
        "time": Box(low=0.0, high=np.inf, shape=()),
    }

    if not hardware:
        observation_dict["qv"] = Box(
            low=-np.inf,
            high=np.inf,
            shape=(plant.num_positions() + plant.num_velocities(),),
        )

    model_names = (
        observation_pub.robot_names
        if hardware
        else observation_pub.model_names
    )
    for model_name in model_names:
        dim = observation_pub.model_position_sizes[model_name]
        observation_dict[f"{model_name}.position_measured"] = Box(
            low=-np.inf, high=np.inf, shape=(dim,)
        )

    for camera_name, (height, width) in camera_shapes.items():
        observation_dict[
            get_depth_image_port_name_from_camera_name(camera_name)
        ] = Box(
            low=-np.inf,
            high=np.inf,
            shape=(height, width, 1),
        )
        observation_dict[
            get_color_image_port_name_from_camera_name(camera_name)
        ] = Box(
            low=-np.inf,
            high=np.inf,
            shape=(height, width, 4),
        )
        if not hardware:
            observation_dict[
                get_label_port_name_from_camera_name(camera_name)
            ] = Box(
                low=-np.inf,
                high=np.inf,
                shape=(height, width, 1),
            )
            observation_dict[
                get_flow_port_name_from_camera_name(camera_name)
            ] = Box(
                low=-np.inf,
                high=np.inf,
                shape=(height, width, 2),
            )

    observation_space = Tuple([Dict(observation_dict)] * n_obs_steps)

    return (
        simulator,
        station,
        action_space,
        observation_space,
        plant,
        all_camera_data,
        robot_names,
        object_names,
    )


def initialize_observations(
    simulator: Simulator,
    diagram_context: Context,
    all_camera_data: dict[str, dict[str, Any]],
    use_cameras: bool = True,
) -> None:
    """
    Initialize the observation history from the current simulator state.

    The observation publisher stores `n_obs_steps` copies of a snapshot
    containing robot/object positions, camera images, zero optical flow, and time.
    """
    diagram = simulator.get_system()
    station = diagram.GetSubsystemByName("HardwareStation")
    station_context = station.GetMyContextFromRoot(diagram_context)

    # Set the initial observation to be copies of the initial configuration q0.
    observation_pub = diagram.GetSubsystemByName("observation_publisher")
    context_observation_pub = observation_pub.GetMyContextFromRoot(
        diagram_context
    )

    observation = {}
    if not use_cameras and all_camera_data:
        raise ValueError(
            "Expected all_camera_data to be empty when use_cameras=False."
        )
    for camera_name, camera_data in all_camera_data.items():
        depth_image_port_name = get_depth_image_port_name_from_camera_name(
            camera_name
        )
        label_image_port_name = get_label_port_name_from_camera_name(
            camera_name
        )
        color_image_port_name = get_color_image_port_name_from_camera_name(
            camera_name
        )

        depth_img = (
            station.GetOutputPort(depth_image_port_name)
            .Eval(station_context)
            .data
        )
        label_img = (
            station.GetOutputPort(label_image_port_name)
            .Eval(station_context)
            .data
        )
        rgb_img = (
            station.GetOutputPort(color_image_port_name)
            .Eval(station_context)
            .data
        )
        observation[depth_image_port_name] = depth_img
        observation[label_image_port_name] = label_img
        observation[color_image_port_name] = rgb_img

        H, W = (
            camera_data["info"].height(),
            camera_data["info"].width(),
        )
        observation[get_flow_port_name_from_camera_name(camera_name)] = (
            np.zeros((H, W, 2))
        )

    qv0 = np.asarray(
        station.GetOutputPort("plant_continuous_state").Eval(station_context)
    )
    observation["qv"] = qv0
    plant_context_t0 = observation_pub.plant.CreateDefaultContext()
    observation_pub.plant.SetPositionsAndVelocities(plant_context_t0, qv0)
    for model_name in observation_pub.model_names:
        model_instance = observation_pub.plant.GetModelInstanceByName(
            model_name
        )
        observation[f"{model_name}.position_measured"] = (
            observation_pub.plant.GetPositions(
                plant_context_t0, model_instance
            )
        )

    observation["time"] = float(diagram_context.get_time())

    context_observation_pub.get_state().get_mutable_abstract_state().get_mutable_value(
        0
    ).set_value(
        [deepcopy(observation) for _ in range(observation_pub.n_obs_steps)]
    )


def reset_handler_wrapper(
    all_camera_data: dict[str, dict[str, Any]],
    robot_names: list[str],
    use_cameras: bool = True,
) -> Callable[[Simulator, Context, int], None]:
    """
    Create a DrakeGymEnv-compatible reset handler.

    The returned handler assumes system state has already been set, and then
    initializes the command ZOH and observation history accordingly.
    """

    def reset_handler(
        simulator: Simulator, diagram_context: Context, seed: int
    ) -> None:
        """
        Reset handler for `DrakeGymEnv`.

        Args:
        ----
            simulator: Drake `Simulator`.
            diagram_context: Root diagram context.
            seed: Random seed (currently unused).
        """
        initialize_command_zero_order_hold(
            simulator=simulator,
            diagram_context=diagram_context,
            robot_names=robot_names,
        )

        initialize_observations(
            simulator=simulator,
            diagram_context=diagram_context,
            all_camera_data=all_camera_data,
            use_cameras=use_cameras,
        )

    return reset_handler


def initialize_command_zero_order_hold(
    simulator: Simulator,
    diagram_context: Context,
    robot_names: list[str],
) -> None:
    """
    Initialize the command ZOH state to the current robot positions.

    This prevents an initial transient where the commanded position differs from
    the current measured position.
    """
    diagram = simulator.get_system()
    station = diagram.GetSubsystemByName("HardwareStation")
    station_context = station.GetMyContextFromRoot(diagram_context)

    # Read the current robot joint positions from output ports
    positions = []
    for name in robot_names:
        pos = station.GetOutputPort(f"{name}.position_measured").Eval(
            station_context
        )
        positions.append(pos)

    # Set those current positions to be the command of the ZOH
    cmd_zoh = diagram.GetSubsystemByName("command_zoh")
    cmd_zoh_context = cmd_zoh.GetMyContextFromRoot(diagram_context)
    q_cmd = np.hstack(positions)
    cmd_zoh.SetVectorState(cmd_zoh_context, q_cmd)

    logger.debug(f"Setting initial command to be {q_cmd}")
