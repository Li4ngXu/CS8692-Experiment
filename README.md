Setup environment:
```
# 1. install PyTorch 2.4 + CUDA 12.1
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# 2. install PyG and extension
pip install torch-geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.4.0+cu121.html

# 3. other packages
pip install openmm
pip install -r requirements.txt
```
Main file: ```run_md17.py```

Parameter sweep: ```sweep.py```

The diffusion model and EGNN are modified based on [PMDM](https://github.com/Layne-Huang/PMDM).