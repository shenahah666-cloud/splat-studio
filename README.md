# SplatStudio

SplatStudio 是一个本地运行的 3D 高斯泼溅建模台。它支持导入多视角照片或视频，进行前景分割、相机位姿估计和 3DGS 训练，在浏览器里查看重建结果。可以检查视角盲区、分批追加拍摄素材，并导出 PLY 或 SPLAT 模型。

## 在 Windows 上启动

需要 Git、Node.js 和 Python。本项目在 Node.js 24、Python 3.10 和 NVIDIA RTX 5060 Laptop GPU 环境运行过。VGGT 路线需要支持 CUDA 的 NVIDIA GPU。完整重建还需要 Brush。

1. 克隆仓库后，在仓库根目录取出 VGGT 子模块。

   ```powershell
   git submodule update --init --recursive
   ```

2. 在 Python 环境中安装适配显卡和驱动的 CUDA 版 PyTorch 和 torchvision，再安装后端依赖。本机运行环境使用 PyTorch 2.13.0+cu132 和 torchvision 0.28.0+cu132。安装选项见 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)。

   ```powershell
   python -m pip install -r backend/requirements.txt
   ```

3. 从 [Brush v0.3.0 发布页](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) 下载 Windows x64 版，将解压出的可执行文件放到项目的 `bin/brush/brush_app.exe`。首次使用去背景或 VGGT 时可能需要下载模型权重。

4. 在一个 PowerShell 窗口里启动后端。

   ```powershell
   cd backend
   python -m uvicorn main:app --host 127.0.0.1 --port 8000
   ```

5. 在另一个 PowerShell 窗口里从仓库根目录启动前端。

   ```powershell
   cd frontend
   npm ci
   npm run dev
   ```

打开 [SplatStudio](http://localhost:5175/)。可通过 [后端状态接口](http://127.0.0.1:8000/api/health) 检查 CUDA、Brush 和 pycolmap。重建时可以上传 JPG、PNG、MP4 或 MOV 素材。

## 项目结构

- `frontend/` 使用 React、Vite 和 GaussianSplats3D 实现工作台和模型预览。
- `backend/` 使用 FastAPI 管理重建任务，调用 pycolmap、VGGT 和 Brush。
- `workspace/` 由程序在本机创建，保存素材和重建结果。新克隆的仓库从空项目库启动。
