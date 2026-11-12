# import torch
# from torchvision import transforms
# from torchvision.datasets import ImageFolder
# from torch.utils.data import DataLoader
# from torchvision.models import shufflenet_v2_x0_5
# import torch.nn as nn
# # 数据增强和标准化
# # 数据增强和标准化
# train_transform = transforms.Compose([
#     transforms.Resize((480, 480)),  # 调整大小到480x480
#     transforms.ToTensor(),
#     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

# val_transform = transforms.Compose([
#     transforms.Resize((480, 480)),  # 调整大小到480x480
#     transforms.ToTensor(),
#     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

# # 加载数据集
# train_dataset = ImageFolder(root='dataset/new_belt/train', transform=train_transform)
# val_dataset = ImageFolder(root='dataset/new_belt/valid', transform=val_transform)

# # 创建 DataLoader
# batch_size = 64
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
# val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)


# # 加载预训练模型（不加载分类头）
# model = shufflenet_v2_x0_5(pretrained=True)

# # 修改分类头（二分类任务）
# num_features = model.fc.in_features
# model.fc = nn.Linear(num_features, 2)  # 输出层改为2个节点

# # 将模型移动到GPU（可选）
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# model = model.to(device)
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# # 学习率调度器（可选）
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
# num_epochs = 200

# for epoch in range(num_epochs):
#     model.train()
#     train_loss = 0.0
#     correct = 0
#     total = 0

#     for images, labels in train_loader:
#         images, labels = images.to(device), labels.to(device)
        
#         optimizer.zero_grad()
#         outputs = model(images)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()

#         train_loss += loss.item()
#         _, predicted = outputs.max(1)
#         total += labels.size(0)
#         correct += predicted.eq(labels).sum().item()

#     # 更新学习率
#     scheduler.step()

#     # 计算训练集准确率
#     train_acc = 100.0 * correct / total

#     # 验证集评估
#     model.eval()
#     val_loss = 0.0
#     val_correct = 0
#     val_total = 0

#     with torch.no_grad():
#         for images, labels in val_loader:
#             images, labels = images.to(device), labels.to(device)
#             outputs = model(images)
#             loss = criterion(outputs, labels)
#             val_loss += loss.item()
#             _, predicted = outputs.max(1)
#             val_total += labels.size(0)
#             val_correct += predicted.eq(labels).sum().item()

#     val_acc = 100.0 * val_correct / val_total

#     # 打印日志
#     print(f'Epoch [{epoch+1}/{num_epochs}], '
#           f'Train Loss: {train_loss/len(train_loader):.4f}, '
#           f'Train Acc: {train_acc:.2f}%, '
#           f'Val Loss: {val_loss/len(val_loader):.4f}, '
#           f'Val Acc: {val_acc:.2f}%')
#     if epoch % 20 == 0:
#         torch.save(model.state_dict(), f'shufflenet_v2_0.5x_std_{epoch}.pth')
# # # 保存模型权重
# # torch.save(model.state_dict(), 'shufflenet_v2_0.5x_classifier.pth')

# # 加载模型进行推理
# model.load_state_dict(torch.load('shufflenet_v2_0.5x_std.pth'))
# model.eval()
# from PIL import Image

# def predict(image_path):
#     image = Image.open(image_path).convert('RGB')
#     image = val_transform(image).unsqueeze(0).to(device)
#     with torch.no_grad():
#         output = model(image)
#         prob = torch.nn.functional.softmax(output[0], dim=0)
#     class_idx = output.argmax().item()
#     return class_idx, prob[class_idx].item()

# # 示例：预测单张图像
# image_path = 'test.jpg'
# class_idx, confidence = predict(image_path)
# print(f'Predicted class: {class_idx}, Confidence: {confidence:.4f}')
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision.models import shufflenet_v2_x0_5
import torch.nn as nn
import os
# 2. 数据预处理
val_transform = transforms.Compose([
    transforms.Resize((320, 240)),   # MobileNetV3 输入尺寸 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
train_transform = transforms.Compose([
    #transforms.RandomResizedCrop((320, 240)),  # 随机裁剪并缩放
    transforms.Resize((320, 240)), # HxW调整为320x240
    #transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    # transforms.RandomRotation(15),  # 随机旋转 ±15 度
    # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 颜色增强
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
# # 数据增强和标准化
# train_transform = transforms.Compose([
#     transforms.Resize((320, 240)),  # 调整大小到480x480
#     transforms.ToTensor(),
#     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

# val_transform = transforms.Compose([
#     transforms.Resize((320, 240)),  # 调整大小到480x480
#     transforms.ToTensor(),
#     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

# 加载数据集dataset/belt_augv3
train_dataset = ImageFolder(root='/home/hgl/apple/ShuffleNetV2/dataset/belt_augV4/train', transform=train_transform)
val_dataset = ImageFolder(root='/home/hgl/apple/ShuffleNetV2/dataset/belt_augV4/val', transform=val_transform)

# 创建 DataLoader
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

# 加载预训练模型（不加载分类头）
model = shufflenet_v2_x0_5(pretrained=True)

# 修改分类头（二分类任务）
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)  # 输出层改为2个节点

# 将模型移动到GPU（可选）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# 学习率调度器（可选）
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
num_epochs = 200

# 创建日志文件
log_file = 'trainingincarbeltv6aug_log.txt'
with open(log_file, 'w') as f:
    f.write('Epoch, Train Loss, Train Acc, Val Loss, Val Acc\n')

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    # 更新学习率
    scheduler.step()

    # 计算训练集准确率
    train_acc = 100.0 * correct / total

    # 验证集评估
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    val_acc = 100.0 * val_correct / val_total

    # 打印日志并写入文件
    log_message = (f'Epoch [{epoch+1}/{num_epochs}], '
                   f'Train Loss: {train_loss/len(train_loader):.4f}, '
                   f'Train Acc: {train_acc:.2f}%, '
                   f'Val Loss: {val_loss/len(val_loader):.4f}, '
                   f'Val Acc: {val_acc:.2f}%')
    print(log_message)
    with open(log_file, 'a') as f:
        f.write(f'{epoch+1}, {train_loss/len(train_loader):.4f}, {train_acc:.2f}%, {val_loss/len(val_loader):.4f}, {val_acc:.2f}%\n')

    if epoch % 4 == 0:
        torch.save(model.state_dict(), f'carinbelt_augv6/shufflenet_{epoch}_{val_acc:.2f}.pth')

# 保存模型权重
# torch.save(model.state_dict(), 'carinbelt_modelv2/shufflenet_v2_0.5x_classifier.pth')

# # 加载模型进行推理
# model.load_state_dict(torch.load('shufflenet_v2_0.5x_classifier.pth'))
# model.eval()
# from PIL import Image

# def predict(image_path):
#     image = Image.open(image_path).convert('RGB')
#     image = val_transform(image).unsqueeze(0).to(device)
#     with torch.no_grad():
#         output = model(image)
#         prob = torch.nn.functional.softmax(output[0], dim=0)
#     class_idx = output.argmax().item()
#     return class_idx, prob[class_idx].item()

# # 示例：预测单张图像
# image_path = 'test.jpg'
# class_idx, confidence = predict(image_path)
# print(f'Predicted class: {class_idx}, Confidence: {confidence:.4f}')