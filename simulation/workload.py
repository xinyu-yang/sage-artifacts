"""Parallelism profiles and calibrated slowdown curves."""

import json
from pathlib import Path

import numpy as np


def logistic_model(bw, baseline, L, k, x0):
    """Return the iteration time at the given competing bandwidth."""
    return baseline + L / (1 + np.exp(-k * (bw - x0)))


MODEL_PARAMS_BASE_PATH = Path(__file__).resolve().parent / "workloads"

# Model parameter file mapping
# For each model and sensitivity level, specify the JSON file name
MODEL_PARAM_FILES = {
    "DP": {
        "low": "dp-low.json",
        "medium": "dp-medium.json",
        "high": "dp-high.json",
    },
    "PP": {
        "low": "pp-low.json",
        "medium": "pp-medium.json",
        "high": "pp-high.json",
    },
    "EP": {
        "low": "ep-low.json",
        "medium": "ep-medium.json",
        "high": "ep-high.json",
    },
    "vLLM-PP": {
        "low": "vllm-pp-low.json",
        "medium": "vllm-pp-medium.json",
        "high": "vllm-pp-high.json",
    }
}

def load_model_params():
    """Load the exact calibration parameters shipped with the artifact."""
    fields = ("baseline", "L", "k", "x0", "app_throughput", "base_iter_time")
    model_params = {}
    for model, filename_by_intensity in MODEL_PARAM_FILES.items():
        model_params[model] = {}
        for intensity, filename in filename_by_intensity.items():
            path = MODEL_PARAMS_BASE_PATH / filename
            with path.open(encoding="utf-8") as source:
                params = json.load(source)
            try:
                model_params[model][intensity] = tuple(params[field] for field in fields)
            except KeyError as exc:
                raise ValueError(f"Missing calibration field {exc.args[0]!r} in {path}") from exc
    return model_params


MODEL_PARAMS = load_model_params()


def get_model_params(model, network_intensity):
    """Get the model parameters for a given model and network intensity."""
    return MODEL_PARAMS[model][network_intensity]


# Map a job's parallelism pattern to the measured slowdown-curve family. dp_only and 3d both
# contend via DP all-reduce (3d's cross-rack traffic *is* the DP flows), so both use the DP curve;
# 3d_ep uses the EP curve. network_intensity then selects the low/med/high variant.
PATTERN_CURVE = {"dp_only": "DP", "3d": "DP", "3d_ep": "EP"}


class Workload:
    """
    Represents a workload in the simulator, defined by its execution framework,
    parallelism model, and network sensitivity.
    """
    def __init__(self, model, network_intensity):
        """
        Initializes a Workload instance.

        Args:
            model (str): The parallelism model, either "DP", "PP", or "EP".
            network_intensity (str): The network intensity, "low", "medium", or "high".
        """
        if model not in ["DP", "PP", "EP", "vLLM-PP"]:
            raise ValueError(f"Invalid model: {model}")
        if network_intensity not in ["low", "medium", "high"]:
            raise ValueError(f"Invalid network intensity: {network_intensity}")

        self.model = model
        self.network_intensity = network_intensity
        self.contention_bw = 0

        # Load app_throughput and base_iter_time
        params = get_model_params(model, network_intensity)
        self.app_throughput = params[4]
        self.base_iter_time = params[5]
        self._curve = tuple(params[:4])                   # logistic params: baseline, L, k, x0
        self._curve0 = logistic_model(0.0, *self._curve)  # exclusive-usage iteration time (speed=1)

        # Flow profile -- read from the frozen trace via set_flow_profile()/from_profile().
        # Defaults describe a single-flow DP job; overwritten when a profile is attached.
        self.pattern = None
        self.dp = self.tp = self.pp = self.ep = 1
        self.num_flows = 1
        self.flow_size = self.app_throughput
    
    def get_app_throughput(self):
        return self.app_throughput

    def get_base_iter_time(self):
        return self.base_iter_time

    def get_contention_bw(self):
        return self.contention_bw

    def set_contention_bw(self, bw):
        self.contention_bw = bw

    @classmethod
    def from_profile(cls, flow: dict, network_intensity: str) -> "Workload":
        """Build a Workload for a frozen trace row: `pattern` selects the DP/EP curve family,
        `network_intensity` the low/med/high variant; degrees/num_flows are read, not derived."""
        w = cls(PATTERN_CURVE[flow["pattern"]], network_intensity)
        w.set_flow_profile(flow)
        return w

    def set_flow_profile(self, flow: dict) -> None:
        """Read the frozen flow profile from a trace row (no derivation)."""
        self.pattern = flow["pattern"]
        self.dp = int(flow["dp"])
        self.tp = int(flow["tp"])
        self.pp = int(flow["pp"])
        self.ep = int(flow["ep"])
        self.num_flows = int(flow["num_flows"])
        self.flow_size = self.app_throughput
        if self.pattern == "3d":
            # a 3d job whose replica is SPLIT across racks also has cross-rack PP traffic,
            # which is latency-critical (bubbles); its slowdown then follows the harsher of
            # the calibrated DP and PP responses (min speed). Curve loaded once here.
            pp_params = get_model_params("PP", self.network_intensity)
            self._pp_curve = tuple(pp_params[:4])
            self._pp_curve0 = logistic_model(0.0, *self._pp_curve)

    def speed_at(self, competing_bw: float, split_replica: bool = False) -> float:
        """Performance relative to exclusive link usage: curve(0) / curve(competing_bw) in (0, 1].
        competing_bw = inter-job competing bandwidth (Gbps) on the job's most-contended uplink;
        0 -> exclusive -> speed 1. split_replica: the job's model-parallel group crosses racks,
        so cross-rack PP exists -> use min(DP curve, PP curve) (the binding sensitivity)."""
        c = logistic_model(competing_bw, *self._curve)
        speed = min(1.0, self._curve0 / c) if c > 0 else 1.0
        if split_replica and getattr(self, "_pp_curve", None) is not None:
            cp = logistic_model(competing_bw, *self._pp_curve)
            ppSpeed = min(1.0, self._pp_curve0 / cp) if cp > 0 else 1.0
            speed = min(speed, ppSpeed)
        return speed

    def __repr__(self):
        return (
            f"Workload(model='{self.model}', pattern='{self.pattern}', "
            f"network_intensity='{self.network_intensity}', "
            f"num_flows={self.num_flows}, flow_size={self.flow_size}, "
            f"app_throughput={self.get_app_throughput()}, "
            f"base_iter_time={self.get_base_iter_time()}, "
            f"contention_bw={self.contention_bw})")

    def slow_down_factor(self):
        """
        Calculates the slow down factor of the job based on its model, network intensity,
        and the available bandwidth under contention.

        Returns:
            float: The slow down factor, which is the ratio of the time taken by the job
                   with contention to the time taken by the job without contention.
        """

        if self.contention_bw == 0:
            return 0

        # All models now use the same logistic model
        params = get_model_params(self.model, self.network_intensity)
        # The baseline time should be the real iteration time without contention
        t_baseline = self.base_iter_time

        # Time with contention is calculated at the reduced contention bandwidth
        # Note: params[:4] is used to pass only the logistic model parameters
        t_contention = logistic_model(self.contention_bw, *params[:4])

        # Return the slowdown factor
        return max(t_contention / t_baseline - 1, 0)
    
    def test_slow_down_factor(self, tmp_bw: float):
        """
        Test the slow down factor of the job.
        """
        old_bw = self.contention_bw
        self.set_contention_bw(tmp_bw)
        slow_down_factor = self.slow_down_factor()
        self.set_contention_bw(old_bw)
        return slow_down_factor
