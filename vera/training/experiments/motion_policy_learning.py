from vera.training.experiments.base_exp import BaseLightningExperiment


class MotionPolicyLearningExperiment(BaseLightningExperiment):

    compatible_algorithms = {"dfot_motion_policy_joint"}
    compatible_datasets = {"pusht", "robomimic"}
