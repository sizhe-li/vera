from vera.training.experiments.base_exp import BaseLightningExperiment


class InverseDynamicsLearningExperiment(BaseLightningExperiment):
    compatible_algorithms = {
        "pure_transformer_action",
    }
    compatible_datasets = {"pusht", "drake_allegro", "robomimic"}
