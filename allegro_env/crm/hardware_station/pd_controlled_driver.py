import dataclasses as dc

import numpy as np
from pydrake.all import InputPort, OutputPort
from pydrake.multibody.parsing import ModelInstanceInfo, Parser
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import (
    FixedOffsetFrame,
    JointActuatorIndex,
    ModelInstanceIndex,
    PdControllerGains,
)
from pydrake.systems.controllers import InverseDynamics
from pydrake.systems.framework import DiagramBuilder
from pydrake.systems.primitives import (
    Adder,
    Demultiplexer,
    PassThrough,
    SharedPointerSystem,
    StateInterpolatorWithDiscreteDerivative,
)


def get_actuated_position_indices(
    model_instance: ModelInstanceIndex, plant: MultibodyPlant
) -> list[int]:
    """
    Return the actuated indices of model_instance into the full position
        vector of plant.
    """
    actuated_joint_indices = plant.GetActuatedJointIndices(model_instance)
    indices = []
    for joint_idx in actuated_joint_indices:
        joint = plant.get_joint(joint_idx)
        q_idx_start = joint.position_start()
        num_dofs = joint.num_positions()
        indices.extend(range(q_idx_start, q_idx_start + num_dofs))

    # The indices should be in ascending order.
    for i in range(1, len(indices)):
        assert indices[i] == indices[i - 1] + 1

    return indices


def make_fully_actuated_controller_plant(
    sim_plant: MultibodyPlant,
    package_xmls: list[str],
    model_instance_info: ModelInstanceInfo,
) -> MultibodyPlant:
    controller_plant = MultibodyPlant(time_step=sim_plant.time_step())
    add_model_to_plant(
        plant=controller_plant,
        sim_plant=sim_plant,
        package_xmls=package_xmls,
        model_instance_info=model_instance_info,
    )
    controller_plant.Finalize()

    return controller_plant


@dc.dataclass
class PdControlledDriver:
    """
    PD controller driver class.

    Uses Drake's implicit PD controller via PdControllerGains on each joint
    actuator (set pre-Finalize). The simulator's SAP discrete contact solver
    handles the joint-level PD.
    """

    position_gains: list[float] = dc.field(default_factory=list)
    joint_damping: list[float] = dc.field(default_factory=list)


def apply_pd_controlled_driver_prefinalize(
    model_drivers: dict,
    sim_plant: MultibodyPlant,
) -> None:
    """
    Set implicit-PD gains on every actuator of each PdControlledDriver's
    model instance. Must be called before sim_plant.Finalize().
    """
    for model_instance_name, driver_config in model_drivers.items():
        if not isinstance(driver_config, PdControlledDriver):
            continue

        robot_model = sim_plant.GetModelInstanceByName(model_instance_name)
        joint_stiffness = driver_config.position_gains
        joint_damping = driver_config.joint_damping

        assert len(joint_stiffness) == len(joint_damping), (
            f"Number of joint stiffness terms ({len(joint_stiffness)})"
            " does not match number of joint damping terms"
            f" ({len(joint_damping)})."
        )

        # GetJointActuatorIndices(model_instance) only works post-Finalize, so
        # walk every actuator pre-Finalize and filter by model instance.
        actuator_indices = [
            JointActuatorIndex(i)
            for i in range(sim_plant.num_actuators())
            if sim_plant.get_joint_actuator(JointActuatorIndex(i)).model_instance()
            == robot_model
        ]

        assert len(joint_stiffness) == len(actuator_indices), (
            "Mismatch in the number of controller gain terms"
            f" ({len(joint_stiffness)}) and the number of actuated"
            f" joints ({len(actuator_indices)})."
        )

        for actuator_index, Kp, Kd in zip(
            actuator_indices, joint_stiffness, joint_damping
        ):
            sim_plant.get_joint_actuator(
                actuator_index
            ).set_controller_gains(PdControllerGains(p=Kp, d=Kd))


def apply_pd_controlled_driver_config_sim(
    driver_config: PdControlledDriver,
    builder: DiagramBuilder,
    sim_plant: MultibodyPlant,
    package_xmls: list[str],
    model_instance_name: str,
    model_instance_info: ModelInstanceInfo,
) -> None:
    """
    Wire a fully-actuated PD-controlled robot (iiwa or allegro) into the
    diagram. Adds gravity compensation and exports position/torque ports.
    Gains themselves are applied pre-Finalize via
    apply_pd_controlled_driver_prefinalize.
    """
    model_instance = sim_plant.GetModelInstanceByName(model_instance_name)
    num_actuated_dofs = sim_plant.num_actuated_dofs(model_instance)
    num_positions = sim_plant.num_positions(model_instance)
    num_velocities = sim_plant.num_velocities(model_instance)

    q_default = sim_plant.GetDefaultPositions(model_instance)
    # These are indices into the position vector q of the full system.
    q_a_indices_into_q = get_actuated_position_indices(
        model_instance, sim_plant
    )
    q_a_default = sim_plant.GetDefaultPositions()[q_a_indices_into_q]

    # I need a PassThrough system so that I can export the input port.
    robot_actuated_position = builder.AddSystem(PassThrough(q_a_default))
    builder.ExportInput(
        robot_actuated_position.get_input_port(),
        model_instance_name + ".position",
    )
    builder.ExportOutput(
        robot_actuated_position.get_output_port(),
        model_instance_name + ".position_commanded",
    )

    demux = builder.AddSystem(Demultiplexer([num_positions, num_velocities]))
    builder.Connect(
        sim_plant.get_state_output_port(model_instance),
        demux.get_input_port(),
    )
    builder.ExportOutput(
        demux.get_output_port(0),
        model_instance_name + ".position_measured",
    )
    builder.ExportOutput(
        demux.get_output_port(1),
        model_instance_name + ".velocity_estimated",
    )

    # Export the robot "state" outputs.
    builder.ExportOutput(
        sim_plant.get_state_output_port(model_instance),
        model_instance_name + ".state_estimated",
    )

    # Export feedforward torque input port
    # Use a PassThrough to make the port optional (it will provide zero
    # values if not connected).
    input_torque_passthrough = builder.AddSystem(
        PassThrough(np.zeros(num_actuated_dofs))
    )
    builder.ExportInput(
        input_torque_passthrough.get_input_port(),
        model_instance_name + ".feedforward_torque",
    )

    builder.ExportOutput(
        sim_plant.get_generalized_contact_forces_output_port(model_instance),
        model_instance_name + ".torque_external",
    )

    # This system adds
    #  (i) the feed-forward torque to the torque from the gravity compensation controller, and
    #  (ii) feedforward torque from outside the diagram,
    # and feeds the sum to the actuation port of the model instance in sim_plant.
    adder = builder.AddSystem(Adder(2, num_actuated_dofs))

    builder.Connect(
        input_torque_passthrough.get_output_port(), adder.get_input_port(1)
    )

    builder.Connect(
        adder.get_output_port(),
        sim_plant.get_actuation_input_port(model_instance),
    )

    # Export output ports.
    builder.ExportOutput(
        adder.get_output_port(),
        model_instance_name + ".torque_commanded",
    )
    builder.ExportOutput(
        adder.get_output_port(),
        model_instance_name + ".torque_measured",
    )

    # Make the plant for the robot controller to use.
    controller_plant = make_fully_actuated_controller_plant(
        sim_plant=sim_plant,
        package_xmls=package_xmls,
        model_instance_info=model_instance_info,
    )
    controller_plant.SetDefaultPositions(q_default)

    # Without the SharedPointerSystem, controller_plant will be
    #  garbage-collected, leading to segfaults when InverseDynamics is
    #  used.
    controller_plant_holder = SharedPointerSystem(controller_plant)
    builder.AddNamedSystem(
        f"{model_instance_name}.controller_plant_holder",
        controller_plant_holder,
    )

    add_fully_actuated_gravity_compensator(
        builder=builder,
        controller_plant=controller_plant,
        sim_plant=sim_plant,
        model_instance=model_instance,
        model_instance_name=model_instance_name,
        torque_input_port=adder.get_input_port(0),
        position_command_output_port=robot_actuated_position.get_output_port(),
    )


def add_fully_actuated_gravity_compensator(
    builder: DiagramBuilder,
    controller_plant: MultibodyPlant,
    sim_plant: MultibodyPlant,
    model_instance: ModelInstanceIndex,
    model_instance_name: str,
    torque_input_port: InputPort,
    position_command_output_port: OutputPort,
) -> None:
    """
    Add a gravity compensation controller for a *fully actuated robot* to the builder.
    The controller_plant includes only the robot model.
    """
    # Add in a controller to compute the gravity compensation torques.
    inverse_dynamics_controller = builder.AddSystem(
        InverseDynamics(
            controller_plant,
            InverseDynamics.InverseDynamicsMode.kGravityCompensation,
        )
    )
    inverse_dynamics_controller.set_name(
        model_instance_name + ".gravity_compensation"
    )
    builder.Connect(
        sim_plant.get_state_output_port(model_instance),
        inverse_dynamics_controller.get_input_port_estimated_state(),
    )
    builder.Connect(
        inverse_dynamics_controller.get_output_port_generalized_force(),
        torque_input_port,
    )
    # Add discrete derivative to command velocities.
    desired_state_from_position = builder.AddSystem(
        StateInterpolatorWithDiscreteDerivative(
            controller_plant.num_actuated_dofs(),
            sim_plant.time_step(),
            suppress_initial_transient=True,
        )
    )
    desired_state_from_position.set_name(
        model_instance_name + ".desired_state_from_position"
    )
    builder.Connect(
        desired_state_from_position.get_output_port(),
        sim_plant.get_desired_state_input_port(model_instance),
    )
    builder.Connect(
        position_command_output_port,
        desired_state_from_position.get_input_port(),
    )


def add_model_to_plant(
    plant: MultibodyPlant,
    sim_plant: MultibodyPlant,
    package_xmls: list[str],
    model_instance_info: ModelInstanceInfo,
) -> ModelInstanceIndex:
    """
    Add a model described in `model_instance_info` to a MultibodyPlant.
    Note that this is usually used to build a controller plant from a specific
     model_instance_info, so frames available from sim_plant, which is built
     from a scenario file, most likely do not exist in plant.

    Args:
    ----
        plant: the MultibodyPlant where the model will be added.
        sim_plant: the MBP that includes every model instance. We can query
            where the model instance should be added to plant.
        package_xmls: paths to drake package files necessary to load model
            files.
        model_instance_info: describes the model, its parent frame P,
            the child frame C, and the relative transform X_PC. Crucially, it
            assumes that the parent frame P exists in the plant.

    Returns:
    -------
        model: ModelInstanceIndex to the added model.
    """
    parser = Parser(plant)
    for p in package_xmls:
        parser.package_map().AddPackageXml(p)
    model = parser.AddModels(model_instance_info.model_path)[0]

    # Return if model doesn't need welds
    if not model_instance_info.parent_frame_name:
        return model

    parent_frame = sim_plant.GetFrameByName(
        model_instance_info.parent_frame_name
    )
    # parent_frame must be rigidly attached to the world.
    assert parent_frame.body() is sim_plant.world_body()

    if not plant.HasFrameNamed(model_instance_info.parent_frame_name):
        assert isinstance(parent_frame, FixedOffsetFrame)
        plant.AddFrame(
            FixedOffsetFrame(
                name=model_instance_info.parent_frame_name,
                P=plant.world_frame(),
                X_PF=parent_frame.CalcPoseInWorld(
                    sim_plant.CreateDefaultContext()
                ),
            )
        )

    parent_frame = plant.GetFrameByName(model_instance_info.parent_frame_name)
    child_frame = plant.GetFrameByName(model_instance_info.child_frame_name)
    plant.WeldFrames(
        parent_frame,
        child_frame,
        model_instance_info.X_PC,
    )

    # Add the gripper tip frame if it exists in the sim_plant.
    if sim_plant.HasFrameNamed("gripper_tip"):
        gripper_tip_frame = sim_plant.GetFrameByName("gripper_tip")
        plant.AddFrame(
            FixedOffsetFrame(
                name=gripper_tip_frame.name(),
                P=plant.GetFrameByName(gripper_tip_frame.body().name()),
                X_PF=gripper_tip_frame.GetFixedPoseInBodyFrame(),
            )
        )

    return model
