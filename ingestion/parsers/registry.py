"""Select one explicitly named backend and keep optional environments separate."""
import os

from .fast import PyMuPDFParser
from .specialized import SpecializedParser


class ParserRegistry:
    def __init__(self, environments=None):
        env = os.environ if environments is None else environments
        self.backends = {"pymupdf": PyMuPDFParser()}
        for name, version in (("docling", "2.153.0"), ("mineru", "4.2.3")):
            prefix = f"QRESEARCH_{name.upper()}_"
            self.backends[name] = SpecializedParser(name, version, env.get(prefix+"PYTHON"),
                                                    env.get(prefix+"MODELS"))

    def get(self, name):
        if name not in self.backends:
            raise ValueError(f"Unknown parser backend: {name}")
        return self.backends[name]
