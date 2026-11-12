# RK3576 部署说明

## 避免 CMakeCache 路径冲突

不要把电脑端生成的 `build/`、`build_onnx/`、`build_rknn/` 目录作为板端构建缓存继续使用。
这些目录里的 `CMakeCache.txt` 会记录旧路径，例如：

```text
/home/ubuntu/Documents/greey0417
```

项目拷贝到 RK3576 后路径通常会变成：

```text
/home/kickpi/greey0717_V1/greey0417
```

如果继续执行 `cd build && cmake ..`，CMake 会报源码路径不一致。

## 推荐打包方式

在电脑端项目目录执行：

```bash
cd /home/ubuntu/Documents/greey0417
./prepare_rk3576_package.sh
```

该脚本会生成一个 `greey0417_rk3576_时间.tar.gz`，并自动排除所有 `build*` 缓存目录、调试图像和输出视频。

## 板端运行方式

把压缩包复制到 RK3576 后：

```bash
tar -xzf greey0417_rk3576_*.tar.gz
cd greey0417
./rknn.sh
```

`rknn.sh` 会重新生成板端自己的 `build_rknn`，并且会自动检测旧 `CMakeCache.txt`。如果发现缓存里记录的源码路径不是当前项目路径，会把旧目录改名成：

```text
build_rknn.stale_时间
```

然后重新配置构建。

## 不推荐

不要在板端直接使用从电脑拷贝来的旧 build 目录：

```bash
cd build
cmake ..
```

如需手动构建，先备份旧缓存目录：

```bash
mv build build.stale_$(date +%Y%m%d_%H%M%S) 2>/dev/null || true
mv build_onnx build_onnx.stale_$(date +%Y%m%d_%H%M%S) 2>/dev/null || true
mv build_rknn build_rknn.stale_$(date +%Y%m%d_%H%M%S) 2>/dev/null || true
```
