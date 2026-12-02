from vera.training.experiments.base_exp import BaseLightningExperiment


class JacobianLearningExperiment(BaseLightningExperiment):
    compatible_algorithms = {
        "image_jacobian",
        "latent_jacobian",
        "dino_feature_jacobian",
        "dino_chunk_jacobian",
        "dino_feature_jacobian_imageres",
    }
    compatible_datasets = {
        "pusht",
        "robomimic",
        "drake_allegro",
        "droid",
    }
