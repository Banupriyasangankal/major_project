from typing import Protocol
class Detector(Protocol):
    name: str
    def predict(self, image):
        """Return list of dictionaries: type,label,confidence,bbox=[x1,y1,x2,y2]."""
