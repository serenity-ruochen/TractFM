# TractFM

This repository releases the source code for TractFM.

## License

The contents of this repository are released under an [Slicer](LICENSE) license.

## Dependencies

The environment test was performed on A100 (80GB)

`conda create --name TractFM python=3.8`

`conda activate TractFM`

`conda install pytorch==1.12.1 torchvision==0.13.1 cudatoolkit=11.3 -c pytorch`

`conda install -c fvcore -c iopath -c conda-forge fvcore iopath`

`conda install -c bottler nvidiacub`

`pip install pytorch3d==0.3.0 h5py==3.11.0 seaborn==0.13.2 scikit-learn==1.3.2 openpyxl==3.1.5 vtk==9.5.2`

`pip install git+https://github.com/SlicerDMRI/whitematteranalysis.git`

## Training and testing script

The ORG atlas used in training is available at http://dmri.slicer.org/atlases/. You can directly download our processed data at https://github.com/SlicerDMRI/TractCloud/releases (1 million streamlines, 800 clusters & 800 outliers).
1. Download `TrainData_800clu800ol.zip` to `./` and `tar -xzvf TrainData_800clu800ol.zip`
2. See `train_test/saved/tractfm.sh`

## Repository layout

- `train_test/train.py`: current training entrypoint.
- `train_test/test.py`: current checkpoint evaluation entrypoint.
- `scripts/inference/`: feature, label, attention, and qualitative example export scripts.
- `scripts/visualization/`: embedding, attention-weight, and VTK visualization utilities.

## Acknowledgement

[WMA](https://github.com/SlicerDMRI/whitematteranalysis), [TractCloud](https://github.com/SlicerDMRI/TractCloud), [DeepWMA](https://github.com/zhangfanmark/DeepWMA).
