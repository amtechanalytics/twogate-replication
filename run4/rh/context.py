"""Stand-in for the orchestration layer, which is not part of this package. The study code only needs the name."""


class Stage:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
