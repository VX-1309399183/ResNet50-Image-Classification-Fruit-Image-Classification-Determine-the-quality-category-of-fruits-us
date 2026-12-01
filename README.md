# 构建一个用于水果检测和质量分类的深度学习模型。我们将使用YOLOv5（You Only Look Once version 5）进行目标检测，并结合ResNet50进行图像分类以确定水果的质量类别。

那么这个怎么处理？

水果质量数据集(用于水果检测和质量分类的自定义数据集）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ae96afd5dd804f7596e690f7583ca162.png)

数据集概述：
图像总数：1,968 张图像
训练集：1,852 张图像
验证集：116 张图像
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/67a75ccbb9ac4b57926f0c58a49aff2a.png)

水果种类：苹果、香蕉、番石榴、酸橙、橙子、石榴

质量类别：该数据集将水果分为不同的成熟阶段，捕捉了广泛的成熟条件：
质量差
质量好
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/956da96bb2d54676a03e92cc370d1f75.png)

用例：
此数据集特别适用于：
水果品质分类：旨在区分水果的质量，这在农业技术、质量控制和食品工业中有应用。
AI 和计算机视觉项目：非常适合训练深度学习模型以检测水果图像中的成熟度。
农业研究：促进对水果质量和成熟度自动识别的研究，这是食品物流和减少浪费的关键因素。
数据集详细信息：
图像尺寸：图像的大小主要为 256x256 像素，来自不同的真实环境，在不同的照明条件和背景（例如，俯视图、前视图、旋转方向）下捕获。
注释：每张图像都标有边界框坐标，用于检测水果，便于完成对象检测任务以及成熟度分类。

**

## *备注：文章代码仅供参考！*

**了解了您的数据集详细信息后，我们可以开始构建一个用于水果检测和质量分类的深度学习模型。我们将使用YOLOv5（You Only Look Once version 5）进行目标检测，并结合ResNet50进行图像分类以确定水果的质量类别。

以下是详细的步骤：

1. **环境准备**：
   - 安装必要的库。
   - 下载并组织数据集。

2. **数据预处理**：
   - 将数据集分为训练集、验证集和测试集。
   - 格式化标签文件以便于YOLOv5使用。

3. **模型定义与训练**：
   - 使用YOLOv5进行目标检测。
   - 使用ResNet50进行质量分类。

4. **评估与可视化**：
   - 评估模型性能。
   - 可视化结果。

### 环境准备

首先，我们需要安装YOLOv5和一些其他的依赖项。您可以使用以下命令来设置环境：

```bash
pip install torch torchvision torchaudio pyyaml opencv-python-headless seaborn pandas matplotlib scikit-learn
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

### 数据预处理

假设您的数据集已经下载并存储在`datasets/fruits`目录中，其中包含`train`、`val`和`test`子目录，每个子目录下又有`images`和`labels`子目录。`labels`子目录中的每个`.txt`文件对应一个图像文件，格式如下：

```
<class_id> <x_center> <y_center> <width> <height>
```

例如，如果有一张名为`apple_1.jpg`的图像，对应的标签文件`apple_1.txt`可能包含以下内容：

```
0 0.5 0.5 0.2 0.2
```

这意味着图像中有一个苹果（类ID为0），其边界框中心点在(0.5, 0.5)，宽度和高度均为图像尺寸的20%。

接下来，我们将编写一个脚本来检查数据集的有效性，并生成YOLOv5所需的配置文件。

```python
[<title="Data Preparation Script for Fruit Detection and Quality Classification">]
import os
import json
from pathlib import Path

# Define paths
base_path = Path('datasets/fruits')
train_images = base_path / 'train/images'
train_labels = base_path / 'train/labels'
val_images = base_path / 'val/images'
val_labels = base_path / 'val/labels'

# Function to check if corresponding label files exist
def check_dataset(images_dir, labels_dir):
    image_files = set([f.stem for f in images_dir.glob('*')])
    label_files = set([f.stem for f in labels_dir.glob('*')])
    
    missing_labels = image_files - label_files
    missing_images = label_files - image_files
    
    if missing_labels:
        print(f"Missing labels for the following images: {missing_labels}")
    if missing_images:
        print(f"Missing images for the following labels: {missing_images}")
    else:
        print("All images have corresponding labels.")

check_dataset(train_images, train_labels)
check_dataset(val_images, val_labels)

# Create YOLOv5 configuration file
config = {
    "train": str(train_images),
    "val": str(val_images),
    "nc": 6,
    "names": ["apple", "banana", "guava", "lime", "orange", "pomegranate"]
}

with open(base_path / 'fruits.yaml', 'w') as f:
    yaml.dump(config, f)

print("Dataset checked and YOLOv5 config created.")
```

### 模型定义与训练

#### 目标检测 (YOLOv5)

我们将使用YOLOv5进行目标检测。以下是训练脚本 `train_detection.py`:

```python
[<title="Training Script for Fruit Detection using YOLOv5">]
import subprocess

# Run YOLOv5 training command
command = [
    'python', 'train.py',
    '--img', '256',          # Image size
    '--batch', '16',         # Batch size
    '--epochs', '50',        # Number of epochs
    '--data', '../datasets/fruits/fruits.yaml',  # Path to dataset YAML file
    '--cfg', './models/yolov5s.yaml',            # Model configuration
    '--weights', 'yolov5s.pt',                     # Pretrained weights
    '--project', '../runs/train',                 # Project directory
    '--name', 'fruit_detection'                    # Experiment name
]

subprocess.run(command)
```

#### 图像分类 (ResNet50)

我们将使用ResNet50进行图像分类以确定水果的质量类别。以下是训练脚本 `train_classification.py`:

```python
[<title="Training Script for Fruit Quality Classification using ResNet50">]
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Paths
train_dir = 'datasets/fruits/train/images'
validation_dir = 'datasets/fruits/val/images'

# Data generators
datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(256, 256),
    batch_size=32,
    class_mode='binary'
)

validation_generator = datagen.flow_from_directory(
    validation_dir,
    target_size=(256, 256),
    batch_size=32,
    class_mode='binary'
)

# Load ResNet50 model without top layer
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(256, 256, 3))

# Add custom layers on top
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)

# Combine with base model
model = Model(inputs=base_model.input, outputs=predictions)

# Freeze convolutional base
for layer in base_model.layers:
    layer.trainable = False

# Compile the model
model.compile(optimizer=Adam(lr=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Callbacks
checkpoint = ModelCheckpoint('best_quality_model.h5', monitor='val_loss', save_best_only=True, mode='min')
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=50,
    callbacks=[checkpoint, early_stopping],
    verbose=1
)

# Save training history
np.save('quality_training_history.npy', history.history)
```

### 评估与可视化

#### 目标检测评估

使用YOLOv5自带的评估脚本来评估目标检测模型。

```python
[<title="Evaluation Script for Fruit Detection using YOLOv5">]
import subprocess

# Run YOLOv5 evaluation command
command = [
    'python', 'val.py',
    '--data', '../datasets/fruits/fruits.yaml',  # Path to dataset YAML file
    '--weights', '../runs/train/fruit_detection/weights/best.pt',  # Path to best model weights
    '--img', '256',                             # Image size
    '--conf', '0.5',                            # Confidence threshold
    '--iou-thres', '0.45',                      # IoU threshold
    '--task', 'val',                            # Task type
    '--save-json',                               # Save JSON results
    '--project', '../runs/val',                   # Project directory
    '--name', 'fruit_detection_val'              # Experiment name
]

subprocess.run(command)
```

#### 图像分类评估

编写评估脚本 `evaluate_classification.py` 来计算准确率、混淆矩阵和其他指标，并绘制相应的图表。

```python
[<title="Evaluation Script for Fruit Quality Classification">]
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths
validation_dir = 'datasets/fruits/val/images'

# Data generator
datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

validation_generator = datagen.flow_from_directory(
    validation_dir,
    target_size=(256, 256),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# Load the best model
model = tf.keras.models.load_model('best_quality_model.h5')

# Predictions
y_pred = model.predict(validation_generator)
y_pred_classes = (y_pred > 0.5).astype(int)

# True labels
y_true = validation_generator.classes

# Classification report
class_report = classification_report(y_true, y_pred_classes, target_names=['Poor Quality', 'Good Quality'])
print(class_report)

# Confusion matrix
conf_mat = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', xticklabels=['Poor Quality', 'Good Quality'], yticklabels=['Poor Quality', 'Good Quality'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.savefig('quality_confusion_matrix.png')
plt.show()

# Training history
history = np.load('quality_training_history.npy', allow_pickle=True).item()
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history['loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Loss')

plt.subplot(1, 2, 2)
plt.plot(history['accuracy'], label='Train Accuracy')
plt.plot(history['val_accuracy'], label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Accuracy')

plt.tight_layout()
plt.savefig('quality_training_history.png')
plt.show()
```

### 用户界面

我们将使用 PyQt5 创建一个简单的 GUI 来加载和运行模型进行实时预测。以下是用户界面脚本 `ui.py`:

```python
[<title="PyQt5 Main Window for Fruit Detection and Quality Classification">]
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
import ultralytics.yolo.engine.model
from PIL import ImageDraw, ImageFont

# Load models
detection_model = ultralytics.yolo.engine.model.Model(cfg='./models/yolov5s.yaml').load('runs/train/fruit_detection/weights/best.pt')
classification_model = tf.keras.models.load_model('best_quality_model.h5')

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Fruit Detection and Quality Classification System")
        self.setGeometry(100, 100, 800, 600)

        self.initUI()

    def initUI(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout()

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.image_label)

        self.load_image_button = QPushButton("Load Image", self)
        self.load_image_button.clicked.connect(self.load_image)
        self.layout.addWidget(self.load_image_button)

        self.start_prediction_button = QPushButton("Start Prediction", self)
        self.start_prediction_button.clicked.connect(self.start_prediction)
        self.layout.addWidget(self.start_prediction_button)

        self.stop_prediction_button = QPushButton("Stop Prediction", self)
        self.stop_prediction_button.clicked.connect(self.stop_prediction)
        self.layout.addWidget(self.stop_prediction_button)

        self.central_widget.setLayout(self.layout)

        self.image_path = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "", "Images (*.png *.jpg *.jpeg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            self.display_image(file_name)

    def display_image(self, path):
        pixmap = QPixmap(path)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

    def start_prediction(self):
        if self.image_path is not None and not self.timer.isActive():
            self.timer.start(30)  # Update frame every 30 ms

    def stop_prediction(self):
        if self.timer.isActive():
            self.timer.stop()
            self.image_label.clear()

    def update_frame(self):
        original_image = cv2.imread(self.image_path)
        image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

        # Detection
        detection_results = detection_model(image_rgb, size=256)[0].boxes.data.cpu().numpy()
        for result in detection_results:
            x1, y1, x2, y2, conf, cls = result
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cls = int(cls)

            # Draw bounding box
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Get quality prediction
            crop = image_rgb[y1:y2, x1:x2]
            crop_resized = cv2.resize(crop, (256, 256))
            crop_preprocessed = preprocess_input(np.expand_dims(crop_resized, axis=0))
            quality_pred = classification_model.predict(crop_preprocessed)
            quality_label = 'Good Quality' if quality_pred >= 0.5 else 'Poor Quality'

            # Put text
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(image_rgb, f'{detection_model.names[cls]} ({quality_label})', (x1, y1 - 10), font, 0.9, (0, 255, 0), 2)

        h, w, ch = image_rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

请确保将路径替换为您实际的路径。

### 使用说明

1. **配置路径**：
   - 确保 `datasets/fruits` 目录结构正确，并且包含 `train` 和 `val` 子目录。
   - 确保 `runs/train/fruit_detection/weights/best.pt` 是训练好的 YOLOv5 模型权重路径。
   - 确保 `best_quality_model.h5` 是训练好的 ResNet50 模型权重路径。

2. **运行脚本**：
   - 在终端中运行 `data_preparation.py` 脚本来检查数据集的有效性并创建 YOLOv5 配置文件。
   - 在终端中运行 `train_detection.py` 脚本来训练目标检测模型。
   - 在终端中运行 `train_classification.py` 脚本来训练图像分类模型。
   - 在终端中运行 `evaluate_detection.py` 来评估目标检测模型性能。
   - 在终端中运行 `evaluate_classification.py` 来评估图像分类模型性能。
   - 在终端中运行 `ui.py` 来启动 GUI 应用程序。

3. **注意事项**：
   - 确保所有必要的工具箱已安装，特别是 TensorFlow 和 PyQt5。
   - 根据需要调整参数，如 `epochs` 和 `batch_size`。

### 示例

假设您的数据文件夹结构如下：
```
datasets/
└── fruits/
    ├── train/
    │   ├── images/
    │   └── labels/
    └── val/
        ├── images/
        └── labels/
```

并且每个数据集中包含相应的图像和标签文件。运行 `ui.py` 后，您可以点击按钮来加载图像并进行水果检测和质量分类。


