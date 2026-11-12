import os

# 定义目录路径
no_belt_dir = "/home/xdu/智能座舱项目/mmdeploy-main/rknn-toolkit2/belt_cls/no_belt"
belt_dir = "/home/xdu/智能座舱项目/mmdeploy-main/rknn-toolkit2/belt_cls/belt"
output_file = "/home/xdu/智能座舱项目/mmdeploy-main/rknn-toolkit2/belt_cls/calib.txt"

# 获取两个目录下的所有图片文件
def get_image_paths(directory):
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_paths = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                full_path = os.path.abspath(os.path.join(root, file))
                image_paths.append(full_path)
    
    return image_paths

# 获取两个目录中的图片路径
no_belt_images = get_image_paths(no_belt_dir)
belt_images = get_image_paths(belt_dir)

# 合并所有图片路径
all_image_paths = no_belt_images + belt_images

# 将所有路径写入 calib.txt 文件
with open(output_file, 'w') as f:
    for path in all_image_paths:
        f.write(path + '\n')

print(f"已将 {len(all_image_paths)} 张图片的路径写入 {output_file}")