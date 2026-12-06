"""Reserved extension point for explicitly reviewed custom models."""


class CustomAdapter:
    def __init__(self, model, workdir):
        raise NotImplementedError("custom adapter requires a reviewed implementation; no fallback used")
