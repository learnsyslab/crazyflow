"""Implementations of onboard drone controllers in Python.

All controllers are implemented using the array API standard. This means that every controller is
agnostic to the choice of framework and supports e.g. NumPy, JAX, or PyTorch. We also implement all
controllers as pure functions to ensure that users can jit-compile them. All controllers use
broadcasting to support batching of arbitrary leading dimensions.

We reimplement the onboard controller for two reasons:
- We cannot use the C++ bindings of the firmware to differentiate through the onboard controller.
- We need to implement it with JAX to enable efficient, batched computations.
"""

from typing import get_args

__all__ = []

from crazyflow.control.core import load_fn_params, load_params, parametrize
from crazyflow.control.direct import Direct
from crazyflow.control.mellinger import Mellinger


class Controller:
    """All controllers and their control interfaces, e.g. ``Controller.Mellinger.attitude``.

    Each controller is a ``StrEnum`` of its control interfaces. Values are
    ``"<controller>.<mode>"``, so interfaces of different controllers never compare equal.
    ``Controller.Type`` is the type of any control interface.
    """

    Mellinger = Mellinger
    Direct = Direct
    default = Mellinger.attitude
    type Type = Mellinger | Direct  # Just needed for proper type hints


available_controllers: dict[str, Controller.Type] = {
    mode.value: mode for cls in get_args(Controller.Type.__value__) for mode in cls
}
"""All control interfaces of all controllers by value, e.g. ``"mellinger.attitude"``."""


__all__ = ["Controller", "available_controllers", "load_params", "load_fn_params", "parametrize"]
