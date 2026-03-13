"""Pre-built state machine configurations for UK personal lines products.

- IP4StateModel: Income Protection (Healthy/Sick/Recovered/Dead)
- MotorNCDModel: Motor with No Claims Discount states
"""

from .income_protection import IP4StateModel
from .motor_ncd import MotorNCDModel

__all__ = ["IP4StateModel", "MotorNCDModel"]
