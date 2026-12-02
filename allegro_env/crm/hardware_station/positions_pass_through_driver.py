import dataclasses as dc

from pydrake.all import Demultiplexer, DiagramBuilder, MultibodyPlant


@dc.dataclass
class PositionPassThroughDriver:
    """
    A dummy driver for exporting the position of a model instance
        to an output port of HardwareStation.
    This driver should not support MockHardwareStation or HardwareStationInterface.
    """

    pass


def apply_position_pass_through_driver_sim(
    builder: DiagramBuilder,
    model_instance_name: str,
    sim_plant: MultibodyPlant,
) -> None:
    model_instance = sim_plant.GetModelInstanceByName(model_instance_name)
    demux = Demultiplexer(
        [
            sim_plant.num_positions(model_instance),
            sim_plant.num_velocities(model_instance),
        ]
    )
    builder.AddSystem(demux)
    builder.Connect(
        sim_plant.get_state_output_port(model_instance),
        demux.get_input_port(),
    )
    builder.ExportOutput(
        demux.get_output_port(0),
        f"{model_instance_name}.position_measured",
    )
