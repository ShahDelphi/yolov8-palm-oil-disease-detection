import os
import shutil
import distutils.dir_util
from google.colab import drive

drive.mount('/content/drive')

# Install library
get_ipython().system('pip install ultralytics roboflow --prefer-binary -q')

import yaml
from ultralytics import YOLO
from roboflow import Roboflow

base_dir = '/content/drive/MyDrive/TA/Model/V10'
dataset_dir = os.path.join(base_dir, 'dataset')

if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

# Download dataset dari Roboflow
try:
    rf = Roboflow(api_key="YOUR_API_KEY")
    project = rf.workspace("deteksibercakdaun").project("deteksi-bercak-daun-kelapa-sawit-yrm1f")
    version = project.version(11)
    dataset = version.download("yolov8")

    distutils.dir_util.copy_tree(dataset.location, dataset_dir)

    yaml_path = os.path.join(dataset_dir, 'data.yaml')
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    data['path'] = dataset_dir
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f)

except Exception as e:
    print(f"Error Dataset: {e}")

# Training model
model = YOLO('yolov8l-seg.pt')

results = model.train(
    data=os.path.join(dataset_dir, 'data.yaml'),
    epochs=60,
    imgsz=1280,
    batch=4,
    patience=20,
    name='yolov8l_default_training',
    project=os.path.join(base_dir, 'runs'),
    save=True,
    plots=True
)
