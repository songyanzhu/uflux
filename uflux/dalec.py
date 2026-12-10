"""Deprecated module name. The model is now UFLUX-DCM: use ``uflux.dcm`` (DCMForcing, DCM)."""
import warnings
from .dcm import *  # noqa: F401,F403
from .dcm import DCMForcing, DCM, DALECForcing, DALECB  # noqa: F401

warnings.warn("uflux.dalec is renamed to uflux.dcm (UFLUX-DCM); please import from uflux.dcm.",
              DeprecationWarning, stacklevel=2)
