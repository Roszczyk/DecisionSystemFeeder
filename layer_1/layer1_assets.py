from ultralytics import YOLO
from pathlib import Path

from .layer1_utils import get_camera_config
from .thirdparty.geti.utils import load_model

config = get_camera_config(Path(__file__).parent / "config.json")
CAMERA_RGB = config["RGBCAM"]
CAMERA_IR = config["IRCAM"]
CAMERA_RGB_2 = config["RGBCAM2"]

CONF_THRESHOLD_RGB = 0.5
CONF_THRESHOLD_IR = 0.7
CONF_THRESHOLD_RGB2 = 0.5

IR_MODEL_PATH = Path(__file__).parent / "CV_InfraredCamera/Infrared_Bird_Detection/ir_birds_detection_ver1.xml"

MODEL_RGB = YOLO("yolov8n.pt")
MODEL_IR = load_model(IR_MODEL_PATH)