from xdl.utils.registry import register_callback

from .base import Callback
from .attention_rollout import AttentionRolloutCallback
from .console_callback import ConsoleCallback
from .dashboard_callback import DashboardCallback
from .device_stats_monitor import DeviceStatsMonitor
from .diagnostics_callback import DiagnosticsCallback
from .early_stopping import EarlyStopping
from .feature_capture import FeatureCaptureCallback
from .lambda_callback import LambdaCallback
from .layer_monitor import LayerMonitor
from .learning_rate_monitor import LearningRateMonitor
from .logging_callback import LoggingCallback, SystemStatsCallback
from .memory import ActivationOffloadCallback, GradientCheckpointingCallback
from .model_checkpoint import ModelCheckpoint
from .model_summary import ModelSummary
from .preview import PreviewCallback
from .quantization import QATLifecycleCallback, QATLifecycleState
from .sampling_animation_callback import SamplingAnimationCallback
from .tensorboard_callback import TensorBoardCallback
from .timer import Timer
from .torch_profiler import TorchProfilerCallback
from .tqdm_callback import TqdmCallback
from .wandb_callback import WandbCallback

register_callback("Timer")(Timer)
register_callback("LearningRateMonitor")(LearningRateMonitor)

__all__ = [
    "Callback",
    "AttentionRolloutCallback",
    "DeviceStatsMonitor",
    "DiagnosticsCallback",
    "EarlyStopping",
    "FeatureCaptureCallback",
    "LambdaCallback",
    "LayerMonitor",
    "LearningRateMonitor",
    "ModelCheckpoint",
    "ModelSummary",
    "PreviewCallback",
    "QATLifecycleCallback",
    "QATLifecycleState",
    "SamplingAnimationCallback",
    "ConsoleCallback",
    "DashboardCallback",
    "LoggingCallback",
    "SystemStatsCallback",
    "ActivationOffloadCallback",
    "GradientCheckpointingCallback",
    "TensorBoardCallback",
    "Timer",
    "TorchProfilerCallback",
    "TqdmCallback",
    "WandbCallback",
]
