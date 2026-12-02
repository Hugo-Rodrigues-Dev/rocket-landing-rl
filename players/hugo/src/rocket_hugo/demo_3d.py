"""Compatibilité avec rocket_hugo.demo_3d."""

import sys
from importlib import import_module

if __name__ == "__main__":
    import_module("rocket_hugo.demos.demo_3d").main()
else:
    sys.modules[__name__] = import_module("rocket_hugo.demos.demo_3d")
