"""全書共用的小工具。每一章的程式都會 import 這裡的東西。"""
from .seed import set_seed
from .device import get_device, describe_device
from .timer import Timer
from .params import count_params, param_report

__all__ = ["set_seed", "get_device", "describe_device",
           "Timer", "count_params", "param_report"]
