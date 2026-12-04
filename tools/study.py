#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sigmaSPH Study Tool CLI.
Dispatches to warp_sph.study.main.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from warp_sph.study import main

if __name__ == "__main__":
    sys.exit(main())
