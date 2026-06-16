import sys
from pathlib import Path
"""
python models/cal_model_size.py \
  --encoder_cfg_type pointnet2 \
  --encoder_cfg_dims 64 128 \
  --encoder_cfg_final_embedding_dim 128 \
  --feat_encoder_cfg_attn_num_head 8 \
  --feat_encoder_num_blocks 1 \
  --model_name attnexcgclassifier \
  --classifier_cfg_dims 512 256
"""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.tractfm_model import ModelWrapper
from utils.cli import create_parser


def count_all_parameters(model):
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return "number of params: {:.1f}M".format(n_parameters / 1024**2)


def print_tractfm(num_classes=1600, device='cpu'):
    parser = create_parser()
    args = parser.parse_args()
    if args.encoder_cfg_dims is None:
        args.encoder_cfg_dims = [64, 128]
    if args.classifier_cfg_dims == [256, 128]:
        args.classifier_cfg_dims = [1024, 512]
    if args.feat_encoder_num_blocks == 6:
        args.feat_encoder_num_blocks = 10
    model = ModelWrapper(args, num_classes, device)
    print(count_all_parameters(model))
    if hasattr(model.model, 'feat_encoder') and model.model.feat_encoder is not None:
        print('feat_encoder', f'{len(model.model.feat_encoder)} block(s)', count_all_parameters(model.model.feat_encoder))


if __name__ == "__main__":
    print_tractfm()
