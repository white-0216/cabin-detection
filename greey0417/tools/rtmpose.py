import onnxruntime as ort
import cv2
import numpy as np

class RTMPose:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        
        # 模型输入尺寸
        self.input_shape = (256, 192)  # height, width
        
        # 归一化参数
        self.mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def preprocess(self, image, bbox):
        """
        对图像进行预处理，包括裁剪、缩放和归一化。
        """
        x1, y1, x2, y2 = map(int, bbox)
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        center_x = x1 + bbox_w / 2
        center_y = y1 + bbox_h / 2

        # 扩展边界框
        pad_w = bbox_w * 1.5
        pad_h = bbox_h * 1.5
        ratio = max(pad_w / self.input_shape[1], pad_h / self.input_shape[0]) * 200.0
        trans_ratio = 200.0 / ratio

        # 计算仿射变换矩阵
        affine_mat = cv2.getRotationMatrix2D((center_x, center_y), 0, trans_ratio)
        affine_mat[0, 2] += self.input_shape[1] * 0.5 - center_x
        affine_mat[1, 2] += self.input_shape[0] * 0.5 - center_y

        # 应用仿射变换
        warped = cv2.warpAffine(image, affine_mat, self.input_shape[::-1],
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0))

        # 转换为 RGB 并归一化
        warped = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB).astype(np.float32)
        normalized = (warped - self.mean) / self.std

        # 转换为 CHW 格式并扩展 batch 维度
        input_tensor = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]
        return input_tensor

    def postprocess(self, simcc_x, simcc_y, center, ratio):
        """
        后处理输出结果，提取关键点坐标。
        """
        joint_num = simcc_x.shape[1]
        extend_width = simcc_x.shape[2]
        extend_height = simcc_y.shape[2]

        keypoints = []
        for i in range(joint_num):
            # 处理 X 坐标
            x_probs = simcc_x[0, i]
            max_x_idx = np.argmax(x_probs)
            pose_x = max_x_idx / 2  # simcc_split_ratio = 2
            score_x = x_probs[max_x_idx]

            # 处理 Y 坐标
            y_probs = simcc_y[0, i]
            max_y_idx = np.argmax(y_probs)
            pose_y = max_y_idx / 2  # simcc_split_ratio = 2
            score_y = y_probs[max_y_idx]

            score = min(score_x, score_y)
            if score > 0.3:  # 关键点阈值
                # 反变换回原始图像坐标
                orig_x = pose_x / ratio + center[0] - self.input_shape[1] * 0.5 / ratio
                orig_y = pose_y / ratio + center[1] - self.input_shape[0] * 0.5 / ratio
                keypoints.append((orig_x, orig_y))
            else:
                keypoints.append((np.nan, np.nan))
        return keypoints

    def estimate_pose(self, image, bbox):
        """
        进行姿态估计。
        """
        # 预处理
        input_tensor = self.preprocess(image, bbox)

        # 推理
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        simcc_x, simcc_y = outputs

        # 提取边界框中心
        x1, y1, x2, y2 = map(int, bbox)
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        pad_w = bbox_w * 1.5
        pad_h = bbox_h * 1.5
        ratio = max(pad_w / self.input_shape[1], pad_h / self.input_shape[0]) * 200.0
        trans_ratio = 200.0 / ratio

        # 后处理
        keypoints = self.postprocess(simcc_x, simcc_y, center, trans_ratio)
        return keypoints

# 示例使用
if __name__ == "__main__":
    model_path = "path/to/rtmpose_model.onnx"
    rtmpose = RTMPose(model_path)

    # 加载图像和边界框
    image = cv2.imread("path/to/image.jpg")
    bbox = [100, 100, 300, 400]  # 示例边界框 [x1, y1, x2, y2]

    # 姿态估计
    keypoints = rtmpose.estimate_pose(image, bbox)
    print("Estimated Keypoints:", keypoints)