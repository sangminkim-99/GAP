"""Record relevant effective package versions, including inherited packages."""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform

if __name__ == "__main__":
    packages = ["torch", "torchvision", "numpy", "h5py", "robomimic", "robosuite", "mujoco", "diffusers",
                "transformers", "huggingface-hub", "numba", "llvmlite", "matplotlib", "imageio", "imageio-ffmpeg",
                "Pillow", "pytest", "psutil", "tensorboard", "tensorboardX", "gym", "opencv-python"]
    lines = [f"# Python {platform.python_version()}; {platform.platform()}", "# Selected effective package versions; not a complete solver lockfile."]
    for p in packages:
        try: lines.append(f"{p}=={version(p)}")
        except PackageNotFoundError: lines.append(f"# {p}: not installed")
    Path("results/environment.txt").write_text("\n".join(lines) + "\n")
