from importlib.metadata import PackageNotFoundError, version

from . import geometry
from .main import (
    MODEL_SIZES,
    ModelSize,
    bl_x_points,
    get_aero_from_airfoil,
    get_aero_from_coordinates,
    get_aero_from_dat_file,
    get_aero_from_kulfan_parameters,
    get_aero_from_naca,
)

__all__ = [
    "MODEL_SIZES",
    "ModelSize",
    "bl_x_points",
    "get_aero_from_airfoil",
    "get_aero_from_coordinates",
    "get_aero_from_dat_file",
    "get_aero_from_kulfan_parameters",
    "get_aero_from_naca",
    "geometry",
]

try:
    __version__ = version("setuav-neuralfoil")
except PackageNotFoundError:
    __version__ = "unknown"
