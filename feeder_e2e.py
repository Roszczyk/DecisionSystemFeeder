from layer_2.src.rmfuser.src.sensor import Sensor, ComputerVision, SimpleSensor, ScalarSensor
from layer_2.src.rmfuser.src.states import State, StateMeasured
from layer_2.src.rmfuser.src.environment import Environment
from layer_2.src.rmfuser.src.fusion import FusionLibrary
from tools.influx_getter.data_acquisition import InfluxAcquire, AcquiredData

import time

class InfluxGetter:
    def __init__(self, url, org, bucket):
        self.influx = InfluxAcquire(url, org, bucket)

    def get_from_influx(self) -> list[AcquiredData]:
        data = [x for x in self.influx.acquire_data(60) if not x.is_metadata()]
        # TODO: Filter the data to return only the last record for each metric. 
        return data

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



