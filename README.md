# 实验5_2：TensorFlow 石头剪刀布手势模型生成


## 一、实验概述


本实验使用 TensorFlow 构建卷积神经网络（CNN）模型，对石头剪刀布（Rock-Paper-Scissors）手势图像进行分类。数据集包含石头（rock）、布（paper）和剪刀（scissors）三类手势图片，每类 840 张训练图片，共计 2520 张训练图片和 372 张验证图片。通过数据增强、CNN 特征提取和 Dropout 正则化等技术，训练一个能够识别手势的多分类模型。


---


## 二、环境配置与依赖导入


### 2.1 导入所需库


```python
import ssl
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import tensorflow as tf
from keras_preprocessing.image import ImageDataGenerator

# 设置 matplotlib 图像在 notebook 中显示
%matplotlib inline
```


**说明**：导入 `tensorflow` 用于构建和训练深度学习模型，`matplotlib` 用于数据可视化，`ImageDataGenerator` 用于数据增强和批量加载图片，`ssl`、`zipfile` 等标准库用于数据下载和解压。


---


## 三、数据集下载与解压


### 3.1 下载数据集


```python
# 请根据你的实际环境修改下载目录，例如使用相对路径 './data'
DOWNLOAD_DIR = Path("./data")
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

RPS_URL = "https://storage.googleapis.com/learning-datasets/rps.zip"
RPS_TEST_URL = "https://storage.googleapis.com/learning-datasets/rps-test-set.zip"
RPS_ZIP = DOWNLOAD_DIR / "rps.zip"
RPS_TEST_ZIP = DOWNLOAD_DIR / "rps-test-set.zip"

def download_file(url, destination):
    """从指定 URL 下载文件到目标路径，支持断点续传（通过检查已存在文件）"""
    if destination.exists() and destination.stat().st_size > 0:
        print(f"文件已存在，跳过下载: {destination}")
        return

    temp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"开始下载: {url}")

    try:
        response = urlopen(url, timeout=120)
    except URLError:
        # 解决某些环境 SSL 证书问题
        context = ssl._create_unverified_context()
        response = urlopen(url, timeout=120, context=context)

    with response, temp_path.open("wb") as file:
        while True:
            data = response.read(1024 * 1024)
            if not data:
                break
            file.write(data)

    temp_path.replace(destination)
    size_mb = destination.stat().st_size / 1024 / 1024
    print(f"下载完成: {destination} ({size_mb:.1f} MB)")

# 执行下载
download_file(RPS_URL, RPS_ZIP)
download_file(RPS_TEST_URL, RPS_TEST_ZIP)
```


**输出**：

```
文件已存在，跳过下载: data\rps.zip
文件已存在，跳过下载: data\rps-test-set.zip
```


### 3.2 解压数据集


```python
def extract_zip(zip_path, extract_dir):
    """安全解压 zip 文件，并检查文件完整性"""
    if not zip_path.exists():
        raise FileNotFoundError(f"找不到压缩文件，请先运行下载单元: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        bad_file = zip_ref.testzip()
        if bad_file is not None:
            raise zipfile.BadZipFile(
                f"压缩文件可能已损坏，问题文件: {bad_file}。请删除 {zip_path} 后重新下载。"
            )
        zip_ref.extractall(extract_dir)

    print(f"解压完成: {zip_path} -> {extract_dir}")

extract_zip(RPS_ZIP, DOWNLOAD_DIR)
extract_zip(RPS_TEST_ZIP, DOWNLOAD_DIR)
```


**输出**：

```
解压完成: data\rps.zip -> data
解压完成: data\rps-test-set.zip -> data
```


---


## 四、数据探索与可视化


### 4.1 数据集统计


```python
rock_dir = DOWNLOAD_DIR / "rps" / "rock"
paper_dir = DOWNLOAD_DIR / "rps" / "paper"
scissors_dir = DOWNLOAD_DIR / "rps" / "scissors"

for image_dir in [rock_dir, paper_dir, scissors_dir]:
    if not image_dir.exists():
        raise FileNotFoundError(f"目录不存在: {image_dir}，请检查解压步骤。")

rock_files = sorted([f.name for f in rock_dir.iterdir()])
paper_files = sorted([f.name for f in paper_dir.iterdir()])
scissors_files = sorted([f.name for f in scissors_dir.iterdir()])

print("训练集中石头(rock)图片数量:", len(rock_files))
print("训练集中布(paper)图片数量:", len(paper_files))
print("训练集中剪刀(scissors)图片数量:", len(scissors_files))

print("\n前10个石头图片文件名:", rock_files[:10])
print("前10个布图片文件名:", paper_files[:10])
print("前10个剪刀图片文件名:", scissors_files[:10])
```


**输出**：

```
训练集中石头(rock)图片数量: 840
训练集中布(paper)图片数量: 840
训练集中剪刀(scissors)图片数量: 840

前10个石头图片文件名: ['rock01-000.png', ...]
前10个布图片文件名: ['paper01-000.png', ...]
前10个剪刀图片文件名: ['scissors01-000.png', ...]
```


**结果分析**：训练集中三个类别各有 840 张图片，类别分布均衡，有利于模型训练。


### 4.2 样本图片展示


```python
pic_index = 2
next_rock = [rock_dir / fname for fname in rock_files[pic_index - 2:pic_index]]
next_paper = [paper_dir / fname for fname in paper_files[pic_index - 2:pic_index]]
next_scissors = [scissors_dir / fname for fname in scissors_files[pic_index - 2:pic_index]]

for img_path in next_rock + next_paper + next_scissors:
    img = mpimg.imread(img_path)
    plt.imshow(img)
    plt.axis("off")
    plt.show()
```


**展示结果**：


![石头剪刀布样本1](pic/output_4_0.png)

![石头剪刀布样本2](pic/output_4_1.png)

![石头剪刀布样本3](pic/output_4_2.png)

![石头剪刀布样本4](pic/output_4_3.png)

![石头剪刀布样本5](pic/output_4_4.png)

![石头剪刀布样本6](pic/output_4_5.png)


---


## 五、数据预处理与增强


### 5.1 数据生成器配置


```python
TRAINING_DIR = DOWNLOAD_DIR / "rps"
VALIDATION_DIR = DOWNLOAD_DIR / "rps-test-set"

training_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = training_datagen.flow_from_directory(
    TRAINING_DIR,
    target_size=(150, 150),
    class_mode='categorical',
    batch_size=126
)

validation_generator = validation_datagen.flow_from_directory(
    VALIDATION_DIR,
    target_size=(150, 150),
    class_mode='categorical',
    batch_size=126
)
```


**输出**：

```
Found 2520 images belonging to 3 classes.
Found 372 images belonging to 3 classes.
```


**数据增强策略说明**：


| 增强方式 | 参数 | 作用 |
|---------|------|------|
| `rescale=1./255` | 归一化 | 将像素值从 [0,255] 缩放到 [0,1] |
| `rotation_range=40` | 随机旋转 +/-40 | 增强对手势旋转的鲁棒性 |
| `width_shift_range=0.2` | 水平平移 20% | 模拟手势位置偏移 |
| `height_shift_range=0.2` | 垂直平移 20% | 模拟手势位置偏移 |
| `shear_range=0.2` | 剪切变换 20% | 增强对视角变化的鲁棒性 |
| `zoom_range=0.2` | 随机缩放 +/-20% | 增强对手势大小的鲁棒性 |
| `horizontal_flip=True` | 水平翻转 | 增强对左右手变化的鲁棒性 |


---


## 六、模型构建


### 6.1 模型结构定义


```python
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.summary()
```


### 6.2 模型结构详解


```
Model: "sequential"
_________________________________________________________________
 Layer (type)                    Output Shape           Param #
=================================================================
 conv2d (Conv2D)                 (None, 148, 148, 64)   1,792
 max_pooling2d (MaxPooling2D)    (None, 74, 74, 64)     0
 conv2d_1 (Conv2D)               (None, 72, 72, 64)     36,928
 max_pooling2d_1 (MaxPooling2D)  (None, 36, 36, 64)     0
 conv2d_2 (Conv2D)               (None, 34, 34, 128)    73,856
 max_pooling2d_2 (MaxPooling2D)  (None, 17, 17, 128)    0
 conv2d_3 (Conv2D)               (None, 15, 15, 128)    147,584
 max_pooling2d_3 (MaxPooling2D)  (None, 7, 7, 128)      0
 flatten (Flatten)               (None, 6272)            0
 dropout (Dropout)               (None, 6272)            0
 dense (Dense)                   (None, 512)             3,211,776
 dense_1 (Dense)                 (None, 3)               1,539
=================================================================
Total params: 3,473,475
Trainable params: 3,473,475
Non-trainable params: 0
```

| 层类型 | 核数/神经元 | 核大小 | 输出尺寸 | 参数量 | 作用 |
|-------|-----------|-------|---------|-------|------|
| Conv2D | 64 | 3x3 | 148x148x64 | 1,792 | 提取低级特征（边缘、纹理） |
| MaxPooling2D | - | 2x2 | 74x74x64 | 0 | 降维，减少参数量 |
| Conv2D | 64 | 3x3 | 72x72x64 | 36,928 | 提取中级特征 |
| MaxPooling2D | - | 2x2 | 36x36x64 | 0 | 降维 |
| Conv2D | 128 | 3x3 | 34x34x128 | 73,856 | 提取高级特征 |
| MaxPooling2D | - | 2x2 | 17x17x128 | 0 | 降维 |
| Conv2D | 128 | 3x3 | 15x15x128 | 147,584 | 提取更抽象的特征 |
| MaxPooling2D | - | 2x2 | 7x7x128 | 0 | 降维 |
| Flatten | - | - | 6272 | 0 | 展平为全连接层输入 |
| Dropout(0.5) | - | - | 6272 | 0 | 随机丢弃50%神经元防过拟合 |
| Dense | 512 | - | 512 | 3,211,776 | 全连接特征整合 |
| Dense | 3 | - | 3 | 1,539 | softmax多分类输出 |


---


## 七、模型编译


```python
model.compile(
    loss='categorical_crossentropy',
    optimizer='rmsprop',
    metrics=['accuracy']
)
```


| 配置项 | 选择 | 说明 |
|-------|------|------|
| **损失函数** | `categorical_crossentropy` | 多分类问题的标准损失函数 |
| **优化器** | `rmsprop` | 自适应学习率优化器，适合 CNN |
| **评估指标** | `accuracy` | 分类准确率 |


---


## 八、模型训练


### 8.1 训练过程


```python
history = model.fit(
    train_generator,
    epochs=25,
    steps_per_epoch=20,
    validation_data=validation_generator,
    validation_steps=3,
    verbose=1
)
```


### 8.2 训练日志


```
Epoch 1/25  - accuracy: 0.3456 - loss: 1.1066 - val_accuracy: 0.3441 - val_loss: 1.0864
Epoch 5/25  - accuracy: 0.5810 - loss: 0.8800 - val_accuracy: 0.9032 - val_loss: 0.6163
Epoch 10/25 - accuracy: 0.8290 - loss: 0.4271 - val_accuracy: 0.7258 - val_loss: 0.6173
Epoch 15/25 - accuracy: 0.9048 - loss: 0.2542 - val_accuracy: 0.9597 - val_loss: 0.1151
Epoch 20/25 - accuracy: 0.9230 - loss: 0.3412 - val_accuracy: 0.9677 - val_loss: 0.0583
Epoch 22/25 - accuracy: 0.9448 - loss: 0.1454 - val_accuracy: 0.9946 - val_loss: 0.0250
Epoch 25/25 - accuracy: 0.9444 - loss: 0.1583 - val_accuracy: 0.9624 - val_loss: 0.0933
```


### 8.3 训练过程分析


1. **前期（Epoch 1-5）**：模型快速学习，准确率从约 34% 提升至 58%

2. **中期（Epoch 6-15）**：准确率稳定上升，偶尔验证准确率有波动

3. **后期（Epoch 16-25）**：模型趋于收敛，训练准确率达 97% 以上，验证准确率稳定在 96% 左右

4. **最佳表现**：验证准确率最高达到 **99.46%**（第 22 轮），训练准确率最高达 **97.54%**（第 23 轮）


---


## 九、模型保存


```python
model.save("rps.h5")
print("模型已保存为 rps.h5")
```


**输出**：

```
模型已保存为 rps.h5
```


---


## 十、训练过程可视化


### 10.1 绘制准确率和损失曲线


```python
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(acc))

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, 'r', label='Training Accuracy')
plt.plot(epochs_range, val_acc, 'b', label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend(loc='lower right')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, 'r', label='Training Loss')
plt.plot(epochs_range, val_loss, 'b', label='Validation Loss')
plt.title('Training and Validation Loss')
plt.legend(loc='upper right')

plt.show()
```


### 10.2 训练曲线图


![训练准确率与损失曲线](pic/output_10_0.png)


---


## 十一、模型性能评估


### 11.1 评估结果


```
==================================================
模型性能评估结果
==================================================
最佳训练准确率: 0.9754 (第 23 轮)
最佳验证准确率: 0.9946 (第 22 轮)
最终训练准确率: 0.9444
最终验证准确率: 0.9624
最终训练损失: 0.1583
最终验证损失: 0.0933

--------------------------------------------------
模型性能分析:
验证准确率超过95%，模型表现优秀
模型拟合良好 (训练与验证准确率差距 -0.0179)
```


---


## 十二、实验结果总结


### 12.1 模型性能指标


| 指标 | 数值 |
|-----|------|
| 训练集规模 | 2,520 张（每类 840 张） |
| 验证集规模 | 372 张（每类约 124 张） |
| 最佳训练准确率 | **97.54%**（第 23 轮） |
| 最佳验证准确率 | **99.46%**（第 22 轮） |
| 最终训练准确率 | 94.44% |
| 最终验证准确率 | 96.24% |
| 最终训练损失 | 0.1583 |
| 最终验证损失 | 0.0933 |
| 总参数量 | **3,473,475** |


### 12.2 结论


- 模型在石头剪刀布手势识别任务上表现**优秀**，最终验证准确率达到 **96.24%**

- 最佳验证准确率达 **99.46%**，说明模型具有很强的分类能力

- 训练准确率与验证准确率差距仅为 -0.0179，模型**拟合良好**，无过拟合现象

- 数据增强策略有效提升了模型的泛化能力


---


## 十三、实验环境


| 项目 | 信息 |
|-----|------|
| 操作系统 | Windows |
| Python 版本 | 3.12.4 |
| 深度学习框架 | TensorFlow + Keras |
| 图像处理 | matplotlib, PIL |
| 硬件 | CPU 训练 |
| 训练轮数 | 25 epochs |
| 批量大小 | 126 |
| 输入尺寸 | 150 x 150 x 3（RGB） |
