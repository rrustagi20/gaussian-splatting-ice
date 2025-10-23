# 3D Gaussian Splatting for Real-Time Radiance Field Rendering

Work by Bernhard Kerbl*, Georgios Kopanas*, Thomas Leimkühler, George Drettakis (* indicates equal contribution)<br>
| [Webpage](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | [Full Paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_high.pdf) | [Video](https://youtu.be/T_kXY43VZnk) | [Other GRAPHDECO Publications](http://www-sop.inria.fr/reves/publis/gdindex.php) | [FUNGRAPH project page](https://fungraph.inria.fr) |<br>
| [T&T+DB COLMAP (650MB)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip) | [Pre-trained Models (14 GB)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip) | [Viewers for Windows (60MB)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/binaries/viewers.zip) | [Evaluation Images (7 GB)](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/evaluation/images.zip) |<br>
![Teaser image](assets/teaser.png)

## Step-by-step Tutorial

Jonathan Stephens made a fantastic step-by-step tutorial for setting up Gaussian Splatting on your machine, along with instructions for creating usable datasets from videos. Check it out [here](https://www.youtube.com/watch?v=UXtuigy_wYc).

### HPC Setup

Below are instructions to setup 3DGS repo on an HPC cluster. These were run on a H200 cluster.

### Setup Instructions

1. Setup `miniconda` : `anaconda3` on a system-wide shared account causes issues.
```bash
cd ~
mkdir -p ~/miniconda3

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p ~/miniconda3

source ~/miniconda3/etc/profile.d/conda.sh
conda init bash

source ~/.bashrc

# NEW in miniconda
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```
2. Load neccessary modules.

```bash
module load cuda/12.1.1
```

While its recommended to use cu11.8 for gsplatting, there were no issues seen while using cu12.1. Avalaible gcc version is not supported for cu11.8 on HPCs and therefore...

3. Setup the repo!

```bash
git clone git@github.com:rrustagi20/gaussian-splatting-ice.git

conda create -n gaussian_splatting python=3.10 -y
conda activate gaussian_splatting

conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

conda install -c conda-forge tqdm plyfile

# Install submodules
git submodule update --init --recursive

pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
pip install submodules/fused-ssim
```
4. Install dependencies
```bash
conda install conda-forge::colmap
conda install conda-forge::ffmpeg #if already not installed
conda install -c conda-forge imagemagick
```



