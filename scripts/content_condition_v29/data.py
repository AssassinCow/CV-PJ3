"""Reuse exact M tickets and existing development pixels; guard V29 test access."""
from scripts.cross_scale_v28.data import Development, loader, role, training_loader
from scripts.cross_scale_v28.data import TestImages as PreviousTestImages
from scripts.content_condition_v29 import common as c


class TestImages(PreviousTestImages):
    def __init__(self):
        c.require((c.RUN/'decisions/one_submission_before_test.json').exists(), 'V29 test before single freeze')
        super().__init__()
