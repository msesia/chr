#!/usr/bin/env python
from chr import models
from chr import coverage
from chr import black_boxes
#from chr import black_boxes_r
from chr import methods
from chr import others
try:
    from chr import others_r  # needs rpy2 + R
except ImportError:
    pass
