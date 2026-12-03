"""Pipeline recorder: collects each intermediate image plus the params that
produced it, so the UI can render the whole pipeline instead of only the
final output.

Task handlers build one around the input image and pass it to cvlib
functions via `pipe=`; a handler then returns `pipe.steps` as the third
item of its result tuple.
"""


class Pipeline:
    def __init__(self, img, title="Input"):
        self.steps = [{"title": title, "image": img, "params": {}}]

    def add(self, title, image, **params):
        """Record a step; returns `image` so calls can be chained inline."""
        self.steps.append({"title": title, "image": image, "params": params})
        return image
