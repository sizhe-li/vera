import dataclasses as dc
import os
import platform
import typing
from pathlib import Path

import numpy as np
from pydrake.all import (
    AddMultibodyPlant,
    ApplyVisualizationConfig,
    CollisionFilterDeclaration,
    Diagram,
    DiagramBuilder,
    GeometrySet,
    Meshcat,
    ModelDirective,
    ModelDirectives,
    ModelInstanceInfo,
    MultibodyPlant,
    MultibodyPlantConfig,
    Parser,
    ProcessModelDirectives,
    RenderEngineGlParams,
    SceneGraph,
    SimulatorConfig,
    VisualizationConfig,
    ZeroForceDriver,
)
from pydrake.common.yaml import yaml_load_typed

try:
    from pydrake.manipulation import ApplyNamedPositionsAsDefaults
except ImportError:
    # Added in Drake 1.40; only used by scenarios that set initial_position.
    ApplyNamedPositionsAsDefaults = None
from pydrake.systems.sensors import ApplyCameraConfig, CameraConfig

from crm.hardware_station.pd_controlled_driver import (
    PdControlledDriver,
    apply_pd_controlled_driver_config_sim,
    apply_pd_controlled_driver_prefinalize,
)
from crm.hardware_station.positions_pass_through_driver import (
    PositionPassThroughDriver,
    apply_position_pass_through_driver_sim,
)
from crm.paths import get_default_package_xml_paths


@dc.dataclass
class Scenario:
    """
    Scenario class.

    Defines the YAML format for a (possibly stochastic) scenario to be
    simulated.
    """

    # Random seed for any random elements in the scenario. The seed is always
    # deterministic in the `Scenario`; a caller who wants randomness must
    # populate this value from their own randomness.
    random_seed: int = 0

    # The maximum simulation time (in seconds). The simulator will attempt to
    # run until this time and then terminate.
    simulation_duration: float = np.inf

    # Simulator configuration (integrator and publisher parameters).
    simulator_config: SimulatorConfig = dc.field(
        default_factory=lambda: SimulatorConfig(
            max_step_size=1e-3,
            accuracy=1.0e-2,
        )
    )

    # Plant configuration (time step and contact parameters).
    plant_config: MultibodyPlantConfig = dc.field(
        default_factory=lambda: MultibodyPlantConfig(
            discrete_contact_approximation="sap"
        )
    )

    # All the fully deterministic elements of the simulation.
    directives: list[ModelDirective] = dc.field(default_factory=list)

    # Collision filters
    # A list of two-element lists, where each two-element list is
    # [body_name_1, body_name_2]
    # Collision pairs between body_name_1 and body_name_2 are excluded from
    #  collision checks.
    # TODO(pang): this does not yet handle cases where one body name appears
    #  in more than one model instances.
    collision_filters: list[list[str]] = dc.field(default_factory=list)

    # For actuated models, specifies the driver attached to each model
    # instance, keyed on the ModelInstance name. More than one item is needed
    # in typing.Union, otherwise typing.Union[foo] collapses to foo.
    model_drivers: typing.Mapping[
        str,
        typing.Union[  # noqa: UP007
            PdControlledDriver,
            ZeroForceDriver,
            PositionPassThroughDriver,
        ],
    ] = dc.field(default_factory=dict)

    # Cameras to add to the scene (and broadcast over LCM). The key for each
    # camera is a helpful mnemonic, but does not serve a technical role. The
    # CameraConfig::name field is still the name that will appear in the
    # Diagram artifacts.
    cameras: typing.Mapping[str, CameraConfig] = dc.field(default_factory=dict)

    # Objects to add to the scene
    objects: typing.Mapping[str, str] = dc.field(default_factory=dict)

    # Per-joint initial positions, applied via ApplyNamedPositionsAsDefaults
    # after ProcessModelDirectives. Map shape:
    #   {model_instance_name: {joint_name: [position_value(s)]}}
    initial_position: typing.Mapping[str, typing.Mapping[str, list[float]]] = (
        dc.field(default_factory=dict)
    )

    visualization: VisualizationConfig = VisualizationConfig()


def load_scenario(
    *,
    filename: str | Path | None = None,
    data: str | None = None,
    scenario_name: str | None = None,
) -> Scenario:
    """
    Implement the command-line handling logic for scenario data.

    Return a Scenario object loaded from the given input arguments.

    Args:
    ----
        filename: A yaml filename to load the scenario from.

        data: A yaml string to load the scenario from. If both
            filename and string are specified, then the filename is parsed
            first, and then the string is _also_ parsed, potentially
            overwriting defaults from the filename.

        scenario_name: The name of the scenario/child to load from
            the yaml file. If None, then the entire file is loaded.
    """
    result = Scenario()
    if filename:
        result = yaml_load_typed(
            schema=Scenario,
            filename=filename,
            child_name=scenario_name,
            defaults=result,
        )
    if data:
        result = yaml_load_typed(schema=Scenario, data=data, defaults=result)
    return result


def make_plant_from_scenario(
    builder: DiagramBuilder,
    scenario: Scenario,
    package_xmls: list[str] | None = None,
    disable_gravity: list[str] | None = None,
) -> tuple[MultibodyPlant, SceneGraph, list[ModelInstanceInfo]]:
    # Create the multibody plant and scene graph.
    sim_plant: MultibodyPlant
    scene_graph: SceneGraph
    sim_plant, scene_graph = AddMultibodyPlant(
        config=scenario.plant_config, builder=builder
    )

    parser = Parser(sim_plant)
    if package_xmls is not None:
        for p in package_xmls:
            parser.package_map().AddPackageXml(p)

    # Add objects. Objects need to be added before the robots, because this is
    #  how it was done in QuasistaticSimulator.
    for object_name, object_sdf_path in scenario.objects.items():
        if os.path.exists(object_sdf_path):
            models = parser.AddModels(object_sdf_path)
        else:
            models = parser.AddModelsFromUrl(object_sdf_path)
        assert len(models) == 1
        sim_plant.RenameModelInstance(models[0], object_name)

    # Add model directives.
    added_models = ProcessModelDirectives(
        directives=ModelDirectives(directives=scenario.directives),
        parser=parser,
    )

    # Override or supplement initial positions, per Drake's hardware_sim pattern.
    if scenario.initial_position:
        if ApplyNamedPositionsAsDefaults is None:
            raise NotImplementedError(
                "Scenario.initial_position needs Drake 1.40 or later."
            )
        ApplyNamedPositionsAsDefaults(
            input=scenario.initial_position, plant=sim_plant
        )

    # Set implicit-PD gains on each PdControlledDriver's actuators
    # (must happen before Finalize).
    apply_pd_controlled_driver_prefinalize(
        model_drivers=scenario.model_drivers, sim_plant=sim_plant
    )

    # Disable gravity for some models if necessary (useful for mobile cameras)
    if disable_gravity is not None:
        for floating_body_model_name in disable_gravity:
            floating_body_model = sim_plant.GetModelInstanceByName(
                floating_body_model_name
            )
            sim_plant.set_gravity_enabled(floating_body_model, False)

    # Now the plant is complete.
    sim_plant.Finalize()

    # Apply collision filters
    apply_collision_filters(
        plant=sim_plant,
        scene_graph=scene_graph,
        scenario=scenario,
    )

    return sim_plant, scene_graph, added_models


def apply_collision_filters(
    plant: MultibodyPlant,
    scene_graph: SceneGraph,
    scenario: Scenario,
) -> None:
    filter_manager = scene_graph.collision_filter_manager()

    for body_A_name, body_B_name in scenario.collision_filters:
        body_A = plant.GetBodyByName(body_A_name)
        body_B = plant.GetBodyByName(body_B_name)
        body_A_gids = plant.GetCollisionGeometriesForBody(body_A)
        body_B_gids = plant.GetCollisionGeometriesForBody(body_B)

        filter_manager.Apply(
            CollisionFilterDeclaration().ExcludeBetween(
                GeometrySet(body_A_gids), GeometrySet(body_B_gids)
            )
        )


def ApplyDriverConfigSim(
    *,
    driver_config: PdControlledDriver
    | ZeroForceDriver
    | PositionPassThroughDriver,
    model_instance_name: str,
    sim_plant: MultibodyPlant,
    builder: DiagramBuilder,
    package_xmls: list[str],
    model_instance_info: ModelInstanceInfo,
) -> None:
    """
    Add controllers and ports for a robot described by driver_config.

    Args:
    ----
        driver_config: driver configuration for one particular robot.
        model_instance_name: name of the model instance of the robot.
        sim_plant: simulated MultibodyPlant.
        builder: The Drake DiagramBuilder connecting all models into one
            diagram.
        package_xmls: paths to drake package files necessary to load model
            files.
        model_instance_info: Contains the directives used for creating
            the robot model.
    """
    if isinstance(driver_config, PdControlledDriver):
        apply_pd_controlled_driver_config_sim(
            driver_config=driver_config,
            builder=builder,
            sim_plant=sim_plant,
            package_xmls=package_xmls,
            model_instance_name=model_instance_name,
            model_instance_info=model_instance_info,
        )
    elif isinstance(driver_config, PositionPassThroughDriver):
        apply_position_pass_through_driver_sim(
            builder=builder,
            model_instance_name=model_instance_name,
            sim_plant=sim_plant,
        )
    elif isinstance(driver_config, ZeroForceDriver):
        # ZeroForceDriver leaves the model's actuation input unconnected,
        # which Drake treats as zero actuation. Nothing to wire.
        pass
    else:
        raise ValueError(
            f"{driver_config} is not one of the supported drivers."
        )


def ApplyDriverConfigsSim(
    *,
    driver_configs: typing.Mapping[
        str,
        typing.Union[  # noqa: UP007
            PdControlledDriver,
            ZeroForceDriver,
            PositionPassThroughDriver,
        ],
    ],
    sim_plant: MultibodyPlant,
    models_from_directives: list[ModelInstanceInfo],
    builder: DiagramBuilder,
    package_xmls: list[str],
) -> None:
    """
    Apply driver configurations specified in the scenario YAML file.

    Args:
    ----
        driver_configs: driver configurations for all bodies.
        sim_plant: the MultibodyPlant used for simulation.
        models_from_directives: Models in the MBP as described by model directives.
        builder: The Drake DiagramBuilder connecting all models into one diagram.
        package_xmls: paths to drake package files necessary to load model files.
    """
    directives_dict = dict(
        [(info.model_name, info) for info in models_from_directives]
    )
    directives_dict["WorldModelInstance"] = None

    for model_instance_name, driver_config in driver_configs.items():
        ApplyDriverConfigSim(
            driver_config=driver_config,  # type: ignore
            model_instance_name=model_instance_name,
            sim_plant=sim_plant,
            builder=builder,
            package_xmls=package_xmls,
            model_instance_info=directives_dict[model_instance_name],
        )


def MakeHardwareStation(
    scenario: Scenario,
    meshcat: Meshcat | None = None,
    *,
    package_xmls: list[str] | None = None,
    hardware: bool = False,
    visualize: bool = True,
    mock_station: bool = False,
    disable_gravity: list[str] | None = None,
) -> Diagram:
    """
    Make HardwareStation diagram.

    If `hardware=False`, (the default) returns a HardwareStation diagram
     containing:
      - A MultibodyPlant with populated via the directives in `scenario`.
      - A SceneGraph
      - The default Drake visualizers
      - Any robot / sensors drivers specified in the YAML description.

    This copy is simulation-only: `hardware=True` raises.

    Args:
    ----
        scenario: A Scenario structure, populated using the `load_scenario`
         method.
        meshcat: If not None, AddDefaultVisualization will be added to
         the subdiagram using this meshcat instance.
        package_xmls: A list of package.xml file paths that will be passed to
         the parser, using Parser.AddPackageXml().
        hardware: Must be False; the hardware interface is not included.
        visualize: whether visualization systems are added to hardware station.
        mock_station: whether the station is made for Mocking. For instance,
            camera publishers are deleted for simulation but not for mocking.

    Returns:
    -------
        diagram: A diagram containing all models and connections for the hardware
         station.
    """
    if hardware:
        raise NotImplementedError(
            "This copy of the station is simulation-only."
        )

    if package_xmls is None:
        package_xmls = get_default_package_xml_paths()

    builder = DiagramBuilder()

    sim_plant, scene_graph, added_models = make_plant_from_scenario(
        builder=builder,
        scenario=scenario,
        package_xmls=package_xmls,
        disable_gravity=disable_gravity,
    )

    # Add drivers.
    ApplyDriverConfigsSim(
        driver_configs=scenario.model_drivers,
        sim_plant=sim_plant,
        models_from_directives=added_models,
        builder=builder,
        package_xmls=package_xmls,
    )

    # Add scene cameras.
    for _, camera_config in scenario.cameras.items():
        if platform.system() == "Darwin" and (
            isinstance(camera_config.renderer_class, RenderEngineGlParams)
            or camera_config.renderer_class == "RenderEngineGl"
        ):
            # RenderEngineGl is not supported on MacOS.
            camera_config.renderer_class = "RenderEngineVtk"
        ApplyCameraConfig(config=camera_config, builder=builder)
        camera_sensor = builder.GetSubsystemByName(
            f"rgbd_sensor_{camera_config.name}"
        )
        for port_name in ["color_image", "depth_image_32f", "label_image"]:
            builder.ExportOutput(
                camera_sensor.GetOutputPort(port_name),
                f"{port_name}_{camera_config.name}",
            )
        # Disable LCM image transmission if not mocking
        if not mock_station:
            camera_publisher = builder.GetSubsystemByName(
                f"LcmPublisherSystem(DRAKE_RGBD_CAMERA_IMAGES_{camera_config.name})"
            )
            builder.RemoveSystem(camera_publisher)

    # Add visualization.
    if visualize and meshcat is not None:
        ApplyVisualizationConfig(
            scenario.visualization, builder, meshcat=meshcat
        )

    # Export "cheat" ports.
    builder.ExportOutput(scene_graph.get_query_output_port(), "query_object")
    builder.ExportOutput(
        sim_plant.get_contact_results_output_port(), "contact_results"
    )
    builder.ExportOutput(
        sim_plant.get_state_output_port(), "plant_continuous_state"
    )
    builder.ExportOutput(sim_plant.get_body_poses_output_port(), "body_poses")

    diagram = builder.Build()
    diagram.set_name("HardwareStation")
    return diagram
