from .baselines import MF, SGL, LightGCN, MostPop, SimGCL
from .st_adagcl import STAdaGCL

MODELS = {
    "mostpop": MostPop,
    "mf": MF,
    "lightgcn": LightGCN,
    "sgl": SGL,
    "simgcl": SimGCL,
    "st_adagcl": STAdaGCL,
}
