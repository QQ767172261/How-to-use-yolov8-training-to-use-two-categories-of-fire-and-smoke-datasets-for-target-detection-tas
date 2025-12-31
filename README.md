如何训练使用 Fire和Smoke两种类别，自带yaml文件。整套数据集近一万张图片，训练集、验证集与测试集均已按比例划分完成，数据标记为txt格式，标签与图片一一对应，实现目标检测任务![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/89a9a3d124854022b132bbd17d235a92.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0d575d11eeec41f3956392d3524fe3d0.png)
火焰烟雾数据集 内含Fire和Smoke两种类别，自带yaml文件。整套数据集近一万张图片，训练集、验证集与测试集均已按比例划分完成，数据标记为txt格式，标签与图片一一对应，适用于YOLO系列模型训练，无需进行任何处理即可直接用于训练，![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eb086eeaf78b49558fd0b1d05d9abb4d.png)
，我们将使用火焰数据集（包含近一万张图像和YOLO格式的标注文件）来训练一个目标检测模型。我们将使用YOLOv8架构来进行目标检测任务。以下是完整的步骤和代码示例。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/12c03d07b24140e18336046c7f57a90d.png)


### 项目结构

```
fire_smoke_detection/
├── main.py
├── train.py
├── evaluate.py
├── infer.py
├── visualize.py
├── datasets/
│   ├── fire_smoke_images/
│   │   ├── images/
│   │   ├── labels/
│   │   ├── train.txt
│   │   ├── val.txt
│   │   └── test.txt
├── best_fire_smoke_model.pt
├── requirements.txt
└── data.yaml
```

### 文件内容

#### requirements.txt
```plaintext
opencv-python==4.5.3.56
torch==2.0.0+cu117
matplotlib
numpy
pandas
albumentations
ultralytics
```

#### data.yaml
假设你的数据集自带 `data.yaml` 文件，其内容应类似于：
```yaml
train: ./datasets/fire_smoke_images/images/train
val: ./datasets/fire_smoke_images/images/val
test: ./datasets/fire_smoke_images/images/test

nc: 2
names: ['Fire', 'Smoke']
```

### 数据准备

1. **确认数据集目录结构**:
    确保你的数据集已经按照以下结构组织好：
    ```
    datasets/
    └── fire_smoke_images/
        ├── images/
        │   ├── train/
        │   ├── val/
        │   └── test/
        ├── labels/
        │   ├── train/
        │   ├── val/
        │   └── test/
        ├── train.txt
        ├── val.txt
        └── test.txt
    ```

2. **检查 `data.yaml` 文件**:
    确认 `data.yaml` 文件中的路径和类别信息正确无误。

### 训练脚本

#### train.py
```python
from ultralytics import YOLO

# 设置随机种子以保证可重复性
import torch
torch.manual_seed(42)

# 定义数据集路径
dataset_config = 'data.yaml'

# 加载预训练的YOLOv8模型
model = YOLO('yolov8n.pt')

# 训练模型
results = model.train(
    imgsz=640,
    batch=16,
    epochs=50,
    data=dataset_config,
    weights='yolov8n.pt',
    name='fire_smoke_detection',
    project='runs/train'
)

# 打印训练结果
print(results)
```

### 评估脚本

#### evaluate.py
```python
from ultralytics import YOLO

# 初始化YOLOv8模型
model_path = 'runs/train/fire_smoke_detection/weights/best.pt'

# 加载模型
model = YOLO(model_path)

# 评估模型
metrics = model.val(data='data.yaml', imgsz=640)

# 打印评估结果
print(metrics)
```

### 推理脚本

#### infer.py
```python
from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 初始化YOLOv8模型
model_path = 'runs/train/fire_smoke_detection/weights/best.pt'
model = YOLO(model_path)

def detect_and_visualize(image_path):
    results = model.predict(source=image_path, conf=0.25, iou=0.45, agnostic_nms=False)
    
    for result in results:
        boxes = result.boxes.cpu().numpy()
        im_array = result.orig_img
        
        for box in boxes:
            r = box.xyxy[0].astype(int)
            cls = int(box.cls[0])
            conf = box.conf[0]
            label = f'{model.names[cls]} {conf:.2f}'
            
            # 绘制边界框
            cv2.rectangle(im_array, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)
            # 绘制标签
            cv2.putText(im_array, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # 显示图像
        plt.imshow(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

if __name__ == "__main__":
    image_path = 'path/to/your/image.jpg'  # 替换为你的图像路径
    detect_and_visualize(image_path)
```

### 可视化脚本

#### visualize.py
```python
from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

# 初始化YOLOv8模型
model_path = 'runs/train/fire_smoke_detection/weights/best.pt'
model = YOLO(model_path)

def visualize_dataset(dataset_path, num_samples=5):
    with open(dataset_path, 'r') as f:
        lines = f.readlines()
    
    sample_paths = random.sample(lines, num_samples)
    
    for path in sample_paths:
        path = path.strip()
        results = model.predict(source=path, conf=0.25, iou=0.45, agnostic_nms=False)
        
        for result in results:
            boxes = result.boxes.cpu().numpy()
            im_array = result.orig_img
            
            for box in boxes:
                r = box.xyxy[0].astype(int)
                cls = int(box.cls[0])
                conf = box.conf[0]
                label = f'{model.names[cls]} {conf:.2f}'
                
                # 绘制边界框
                cv2.rectangle(im_array, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)
                # 绘制标签
                cv2.putText(im_array, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # 显示图像
            plt.imshow(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.show()

if __name__ == "__main__":
    dataset_path = 'datasets/fire_smoke_images/val.txt'  # 替换为你的验证集路径
    visualize_dataset(dataset_path)
```

### 运行步骤总结

1. **克隆项目仓库（如果有的话）**:
    ```bash
    git clone https://github.com/yourusername/fire_smoke_detection.git
    cd fire_smoke_detection
    ```

2. **安装依赖项**:
    ```bash
    conda create --name fire_det_env python=3.8
    conda activate fire_det_env
    pip install -r requirements.txt
    ```

3. **准备数据集**:
    - 确保你的数据集已经按照上述结构组织好。
    - 确认 `data.yaml` 文件中的路径和类别信息正确无误。

4. **训练模型**:
    ```bash
    python train.py
    ```

5. **评估模型**:
    ```bash
    python evaluate.py
    ```

6. **运行推理**:
    ```bash
    python infer.py
    ```

7. **可视化数据集**:
    ```bash
    python visualize.py
    ```

### 操作界面

- **选择图片进行检测**: 修改 `infer.py` 中的 `image_path` 变量指向你要检测的图片路径，然后运行 `python infer.py`。
- **批量检测**: 在 `visualize.py` 中设置 `dataset_path` 为你想要可视化的数据集路径，然后运行 `python visualize.py`。

### 详细解释

#### requirements.txt
列出项目所需的所有Python包及其版本。

#### data.yaml
配置数据集路径和类别信息，用于YOLOv8模型训练。

#### train.py
加载预训练的YOLOv8模型并使用自定义数据集进行训练。训练完成后打印训练结果。

#### evaluate.py
加载训练好的YOLOv8模型并对验证集进行评估，打印评估结果。

#### infer.py
对单张图像进行预测并可视化检测结果。

#### visualize.py
对数据集中的一些样本进行预测并可视化检测结果。

希望这些详细的信息和代码能够帮助你顺利实施和优化你的火焰和烟雾检测系统
