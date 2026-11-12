#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图片分类整理脚本
功能：
1. 将 debug_out/age_gender 目录下的图片按照年龄类别和性别分类存储
2. 将 debug_out/belt 目录下的图片按照安全带状态分类存储
"""

import os
import shutil
import re
from pathlib import Path


def parse_age_gender_filename(filename):
    """
    解析 age_gender 目录下的文件名
    格式示例：f002387_p1_age_18-100_0.9281_gender_female_0.7594_face.png
    返回：(age_range, gender) 如：('18-100', 'female')
    """
    # 提取年龄范围
    age_match = re.search(r'age_(\d+-\d+)', filename)
    age_range = age_match.group(1) if age_match else 'unknown'
    
    # 提取性别
    gender_match = re.search(r'gender_(male|female)', filename)
    gender = gender_match.group(1) if gender_match else 'unknown'
    
    return age_range, gender


def parse_belt_filename(filename):
    """
    解析 belt 目录下的文件名
    格式示例：f002128_p0_belt_0.7641.png, f002116_p1_no_belt_0.9930.png, f002116_p0_waist_only_0.9896.png
    返回：belt_status 如：'belt', 'no_belt', 'waist_only'
    """
    if '_belt_' in filename and '_no_belt_' not in filename:
        return 'belt'
    elif '_no_belt_' in filename:
        return 'no_belt'
    elif '_waist_only_' in filename:
        return 'waist_only'
    else:
        return 'unknown'


def organize_age_gender_images(source_dir, output_dir):
    """
    整理 age_gender 目录下的图片
    按年龄类别和性别分类：output_dir/age_{age_range}/gender_{gender}/filename
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    if not source_path.exists():
        print(f"错误：源目录 {source_dir} 不存在")
        return
    
    # 统计信息
    stats = {'total': 0, 'organized': 0, 'failed': 0}
    
    # 遍历所有图片文件
    for img_file in source_path.glob('*.png'):
        stats['total'] += 1
        filename = img_file.name
        
        try:
            # 解析文件名获取年龄和性别
            age_range, gender = parse_age_gender_filename(filename)
            
            # 创建目标目录
            target_dir = output_path / f"age_{age_range}" / f"gender_{gender}"
            target_dir.mkdir(parents=True, exist_ok=True)
            
            # 复制文件到目标目录
            target_file = target_dir / filename
            shutil.copy2(img_file, target_file)
            
            stats['organized'] += 1
            print(f"✓ 已分类：{filename} -> age_{age_range}/gender_{gender}/")
            
        except Exception as e:
            stats['failed'] += 1
            print(f"✗ 处理失败 {filename}: {str(e)}")
    
    # 打印统计信息
    print(f"\n===== Age & Gender 图片分类完成 =====")
    print(f"总文件数：{stats['total']}")
    print(f"成功分类：{stats['organized']}")
    print(f"失败：{stats['failed']}")
    print(f"输出目录：{output_path}\n")


def organize_belt_images(source_dir, output_dir):
    """
    整理 belt 目录下的图片
    按安全带状态分类：output_dir/{belt_status}/filename
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    if not source_path.exists():
        print(f"错误：源目录 {source_dir} 不存在")
        return
    
    # 统计信息
    stats = {'total': 0, 'organized': 0, 'failed': 0}
    status_stats = {'belt': 0, 'no_belt': 0, 'waist_only': 0, 'unknown': 0}
    
    # 遍历所有图片文件
    for img_file in source_path.glob('*.png'):
        stats['total'] += 1
        filename = img_file.name
        
        try:
            # 解析文件名获取安全带状态
            belt_status = parse_belt_filename(filename)
            
            # 创建目标目录
            target_dir = output_path / belt_status
            target_dir.mkdir(parents=True, exist_ok=True)
            
            # 复制文件到目标目录
            target_file = target_dir / filename
            shutil.copy2(img_file, target_file)
            
            stats['organized'] += 1
            status_stats[belt_status] += 1
            print(f"✓ 已分类：{filename} -> {belt_status}/")
            
        except Exception as e:
            stats['failed'] += 1
            print(f"✗ 处理失败 {filename}: {str(e)}")
    
    # 打印详细统计信息
    print(f"\n===== Belt 图片分类完成 =====")
    print(f"总文件数：{stats['total']}")
    print(f"成功分类：{stats['organized']}")
    print(f"失败：{stats['failed']}")
    print(f"分类统计:")
    print(f"  - 系安全带 (belt): {status_stats['belt']} 张")
    print(f"  - 未系安全带 (no_belt): {status_stats['no_belt']} 张")
    print(f"  - 仅腰部 (waist_only): {status_stats['waist_only']} 张")
    if status_stats['unknown'] > 0:
        print(f"  - 未知状态 (unknown): {status_stats['unknown']} 张")
    print(f"输出目录：{output_path}\n")


def main():
    """主函数"""
    # 设置基础目录 - debug_out 在项目根目录下，不在 tools 目录下
    base_dir = Path(__file__).parent.parent / 'debug_out'
    
    print("=" * 60)
    print("图片分类整理工具")
    print("=" * 60)
    print()
    
    # 1. 处理 age_gender 图片
    print("[1/2] 开始处理 age_gender 图片...")
    print("-" * 60)
    age_gender_source = base_dir / 'age_gender'
    age_gender_output = base_dir / 'age_gender_organized'
    organize_age_gender_images(age_gender_source, age_gender_output)
    
    # 2. 处理 belt 图片
    print("[2/2] 开始处理 belt 图片...")
    print("-" * 60)
    belt_source = base_dir / 'belt'
    belt_output = base_dir / 'belt_organized'
    organize_belt_images(belt_source, belt_output)
    
    print("=" * 60)
    print("所有图片分类整理完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
