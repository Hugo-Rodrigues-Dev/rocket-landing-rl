"""Compatibilité avec rocket_hugo.train_direct."""

import sys
from importlib import import_module

if __name__ == "__main__":
    import_module("rocket_hugo.training.train_direct").main()
else:
    sys.modules[__name__] = import_module("rocket_hugo.training.train_direct")
