from layer_2.src.rmfuser.src.sensor import Sensor, ComputerVision, SimpleSensor, ScalarSensor
from layer_2.src.rmfuser.src.states import State, StateMeasured
from layer_2.src.rmfuser.src.environment import Environment
from layer_2.src.rmfuser.src.fusion import FusionLibrary

import time

def get_from_influx():
    pass # TODO

def get_computer_vision_sensors() -> list[Sensor]:
    pass # TODO

def get_IoT_sensors() -> list[Sensor]:
    pass # TODO

def get_states() -> list[State]:
    # those probabilities are very mock
    return [
        State("idle", 0.950),
        State("bird", 0.045),
        State("other", 0.005)
    ]

def run_fusion(
    cooldown_in_seconds : int = 60,
    fusion_methods=None,
    verbose=True
):
    states = get_states()
    sensors = get_computer_vision_sensors() + get_IoT_sensors()
    env = Environment(states)
    library = FusionLibrary().methods

    if fusion_methods is None:
        fusion_methods = list(library.keys())
        fusion_methods.pop("classical Bayes")    # need to have more a priori data to run Bayes
    else:
        for method in fusion_methods:
            assert method in library, f"{method} is not in the library"

    while True:
        for s in sensors:
            pass # TODO
        time.sleep(cooldown_in_seconds)



