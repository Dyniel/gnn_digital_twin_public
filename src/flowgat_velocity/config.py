import yaml
from copy import deepcopy

def load_config(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg

def merge_dict(base, extra):
    if extra is None:
        return base
    out = deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and k in out and isinstance(out[k], dict):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = v
    return out

