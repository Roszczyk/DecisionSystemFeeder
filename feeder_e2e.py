from layer_2.src.rmfuser.src.sensor import Sensor, ComputerVision, SimpleSensor, ScalarSensor, LabelThreshold
from layer_2.src.rmfuser.src.states import State, StateMeasured
from layer_2.src.rmfuser.src.environment import Environment
from layer_2.src.rmfuser.src.fusion import FusionLibrary
from layer_1.layer1_utils import cv_detect, CV_Det
from tools.influx_getter.data_acquisition import InfluxAcquire, AcquiredData

import time

CONF_THRESHOLD_RGB = 0.5
CONF_THRESHOLD_IR = 0.7
CONF_THRESHOLD_RGB2 = 0.5

class InfluxGetter:
    def __init__(self, url, org, bucket):
        self.influx = InfluxAcquire(url, org, bucket)

    def get_from_influx(self, minutes=60) -> dict[str, AcquiredData]:
        data = [x for x in self.influx.acquire_data(minutes) if not x.is_metadata()]
        original_values = {}
        for d in data:
            if d.name not in original_values.keys() or \
                    original_values[d.name].time < d.time:
                original_values[d.name] = d
        return original_values

def get_computer_vision_sensors() -> list[Sensor]:
    from layer_1.layer1_assets import MODEL_IR, MODEL_RGB, CAMERA_IR, CAMERA_RGB, CAMERA_RGB_2
    states = get_states()
    cv_sensor_statemeasured = [StateMeasured([states[0], states[2]], friendly_name="no-bird"),
                                    StateMeasured([states[1]], friendly_name="bird")]
    def detecting_ir(env):
        cv_det = cv_detect(CAMERA_IR, MODEL_IR, CONF_THRESHOLD_IR, False, True)
        #TODO
    def detecting_rgb1(env):
        cv_det = cv_detect(CAMERA_RGB, MODEL_RGB, CONF_THRESHOLD_RGB, True, False)
        #TODO    
    def detecting_rgb2(env):
        cv_det = cv_detect(CAMERA_RGB_2, MODEL_RGB, CONF_THRESHOLD_RGB2, False, False)
        #TODO

    ir_camera = ComputerVision("IR", detecting_ir, ..., states)
    rgb1_camera = ComputerVision("RGB1", detecting_rgb1, ..., states)
    rgb2_camera = ComputerVision("RGB2", detecting_rgb2, ..., states)
    

def get_IoT_sensors(influx_getter : InfluxGetter) -> list[Sensor]:
    states = get_states()
    simple_sensor_statemeasured = [StateMeasured([states[0]], friendly_name="idle"),
                                    StateMeasured(states[1:], friendly_name="movement")]
    def acquire_movement(env):
        all_results = influx_getter.get_from_influx()
        if "Movement/trigger_indicator_int" not in all_results.keys() or\
                all_results["Movement/trigger_indicator_int"].value == 0:
            return simple_sensor_statemeasured[0]
        return simple_sensor_statemeasured[1]

    movement_sensor = SimpleSensor("movement", simple_sensor_statemeasured, acquire_movement, 0.8)

    vibrations_labels = [LabelThreshold(simple_sensor_statemeasured[0], 0, 5),
                        LabelThreshold(simple_sensor_statemeasured[1], 5, 100)]

    def acquire_vibrations(env):
        all_results = influx_getter.get_from_influx()
        if "Vibrations/strength" in all_results.keys():
            return all_results["Vibrations/strength"].value
        return 0

    vibrations_sensor = ScalarSensor("vibrations", acquire_vibrations, 0, 1, 
                                     vibrations_labels)

    return [movement_sensor, vibrations_sensor]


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
    library = FusionLibrary().methods
    influx = InfluxGetter("http://100.98.147.29:8086/", "FeederPW", "Feeder")
    states = get_states()
    env = Environment(states)
    sensors = get_computer_vision_sensors() + get_IoT_sensors(influx)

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

run_fusion()

