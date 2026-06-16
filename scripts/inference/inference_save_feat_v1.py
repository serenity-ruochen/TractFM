import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import torch
import torch.nn.parallel
import torch.utils.data

from utils.logger import create_logger
from datasets.dataset import SubjectWiseBatchSampler
from utils.funcs import (
    unify_path,
    makepath,
    fix_seed,
    obtain_TractClusterMapping,
)
from utils.cli import create_parser, load_args, adaptive_args
from train_test.train import load_datasets, load_model


# ============================================================
# Config
# ============================================================

DATASET_NAMES = ("ADNI", "ABIDEII", "CNP", "PPMI")


# ============================================================
# CLI helpers
# ============================================================

def _parser_has_option(parser, option_name):
    for action in parser._actions:
        if option_name in action.option_strings:
            return True
    return False


def _add_arg_if_missing(parser, *flags, **kwargs):
    for flag in flags:
        if flag.startswith("--") and _parser_has_option(parser, flag):
            return
    parser.add_argument(*flags, **kwargs)


def _cli_has_flag(flag):
    """
    Support:
        --flag value
        --flag=value
    """
    return any(x == flag or x.startswith(flag + "=") for x in sys.argv[1:])


def infer_method_and_dataset_from_input_path(input_path):
    """
    Expected:

        .../processed_pickle/UKF_1/ABIDEII
        .../processed_pickle/UKF_2/ADNI
        .../processed_pickle/UKF_3/CNP
        .../processed_pickle/dsi_studio_1/PPMI
        .../processed_pickle/ifod2_1/ABIDEII

    Returns:
        method_name, dataset_name
    """
    if input_path is None:
        return None, None

    p = os.path.normpath(input_path)
    dataset_name = os.path.basename(p)
    method_name = os.path.basename(os.path.dirname(p))

    return method_name, dataset_name


def infer_feat_out_base_from_log_path(out_log_path):
    """
    Infer feature-output base dir from args.out_log_path.

    Example:
        args.out_log_path =
            /home/.../final_model/log_Feat_Inference

    Return:
            /home/.../final_model/Feats_Inference
    """
    out_log_path = os.path.normpath(out_log_path)
    parent = os.path.dirname(out_log_path)
    return os.path.join(parent, "Feats_Inference")


# ============================================================
# Forward
# ============================================================

def feat_inference_forward(
    idx_data,
    data,
    net,
    state,
    total_loss,
    labels_lst,
    predicted_lst,
    args,
    device,
    num_classes,
    epoch=-1,
    num_batch=-1,
    use_amp=False,
    scaler=None,
):
    # points [B, N_point, 3], label [B, 1], subject_id [B]
    points, label, subject_id = data

    assert subject_id.max() == subject_id.min()

    label = label[:, 0]

    points = points.transpose(2, 1)  # [B, N_point, 3] -> [B, 3, N_point]
    points, label = points.to(device), label.to(device)

    net = net.eval()

    with torch.no_grad():
        points = net.model.streamline_encoder(points)
        features = net.model.feat_encoder(points)

    return subject_id[0].item(), features.cpu().numpy()


# ============================================================
# Data loading
# ============================================================

def load_batch_data():
    """
    Load train / val / test from args.input_path.

    args.input_path should be one dataset folder, e.g.
        .../processed_pickle/UKF_1/ADNI
        .../processed_pickle/UKF_1/ABIDEII
        .../processed_pickle/UKF_1/CNP
        .../processed_pickle/UKF_1/PPMI
    """
    eval_state = 'test'
    _, test_dataset = load_datasets(
        eval_split=eval_state,
        args=args,
        test=True,
        logger=logger,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_sampler=SubjectWiseBatchSampler(
            test_dataset.new_subidx.flatten(),
            samples_per_subject=args.num_fiber_per_brain,
            num_subjects_per_batch=args.num_subjects_per_batch,
            shuffle=True,
        ),
        num_workers=16,
        pin_memory=True,
    )

    eval_state = 'val'
    train_dataset, val_dataset = load_datasets(
        eval_split=eval_state,
        args=args,
        test=False,
        logger=logger,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=SubjectWiseBatchSampler(
            train_dataset.new_subidx.flatten(),
            samples_per_subject=args.num_fiber_per_brain,
            num_subjects_per_batch=args.num_subjects_per_batch,
            shuffle=True,
        ),
        num_workers=16,
        pin_memory=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_sampler=SubjectWiseBatchSampler(
            val_dataset.new_subidx.flatten(),
            samples_per_subject=args.num_fiber_per_brain,
            num_subjects_per_batch=args.num_subjects_per_batch,
            shuffle=True,
        ),
        num_workers=16,
        pin_memory=True,
    )

    if args.use_tracts_training:
        label_names = list(ordered_tract_cluster_mapping_dict.keys())
    else:
        label_names = test_dataset.label_names

    num_classes = len(np.unique(label_names))

    # Keep original behavior.
    num_classes = 1600

    return train_loader, val_loader, test_loader, num_classes


# ============================================================
# Inference
# ============================================================

def test_DL_net(net):
    """
    Extract features for train / val / test.

    results:
        dict[subject_id] = list[features]

    If aug_times = 30, each subject should have 31 feature entries.
    """
    total_test_loss = 0
    test_labels_lst, test_predicted_lst = [], []

    results = {}

    with torch.no_grad():
        for loader_name, loader in [
            ("train", train_loader),
            ("val", val_loader),
            ("test", test_loader),
        ]:
            logger.info("Start feature inference on {} loader".format(loader_name))

            for j, data in enumerate(loader, start=0):
                subject_id, features = feat_inference_forward(
                    j,
                    data,
                    net,
                    'test',
                    total_test_loss,
                    test_labels_lst,
                    test_predicted_lst,
                    args,
                    device,
                    num_classes,
                    epoch=1,
                )

                results.setdefault(subject_id, [])
                results[subject_id].append(features)

    return results


# ============================================================
# Paths
# ============================================================

def prepare_paths(args):
    """
    Original log path:
        args.out_log_path = {args.out_path_base}/log_Feat_Inference

    New feature output path:
        args.feat_out_path =
            sibling folder of args.out_log_path:
            {parent_of_log_Feat_Inference}/Feats_Inference/{method_name}
    """
    args.input_path = unify_path(args.input_path)
    args.out_path_base = unify_path(args.out_path_base)
    args.out_path = os.path.join(args.out_path_base)

    args.out_log_path = os.path.join(args.out_path, 'log_Feat_Inference')
    makepath(args.out_log_path)

    args.feat_out_base = infer_feat_out_base_from_log_path(args.out_log_path)
    args.feat_out_path = os.path.join(args.feat_out_base, args.method_name)
    makepath(args.feat_out_path)

    return args


def validate_args_for_feat_inference(args):
    if args.input_path is None or len(str(args.input_path).strip()) == 0:
        raise ValueError(
            "args.input_path is empty. Pass it from shell, e.g. "
            "--input_path /path/to/processed_pickle/UKF_1/ABIDEII"
        )

    if not os.path.isdir(args.input_path):
        raise FileNotFoundError("input_path does not exist: {}".format(args.input_path))

    if args.method_name is None or len(str(args.method_name).strip()) == 0:
        raise ValueError("method_name is empty and cannot be inferred from input_path.")

    if args.dataset_name is None or len(str(args.dataset_name).strip()) == 0:
        raise ValueError("dataset_name is empty and cannot be inferred from input_path.")

    if args.dataset_name not in DATASET_NAMES:
        raise ValueError(
            "Unknown dataset_name: {}. Expected one of {}. "
            "You can explicitly pass --dataset_name ADNI/ABIDEII/CNP/PPMI."
            .format(args.dataset_name, DATASET_NAMES)
        )

    if not os.path.exists(args.weight_path):
        raise FileNotFoundError("weight_path does not exist: {}".format(args.weight_path))


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    # ------------------------------------------------------------
    # GPU
    # ------------------------------------------------------------
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------
    # Parse args
    # ------------------------------------------------------------
    parser = create_parser()

    _add_arg_if_missing(parser, "--input_path", type=str, default=None)
    _add_arg_if_missing(parser, "--method_name", type=str, default=None)
    _add_arg_if_missing(parser, "--dataset_name", type=str, default=None)

    cmd_args, unknown_args = parser.parse_known_args()

    # Save command-line values before load_args(),
    # because load_args(cli_args.txt) may overwrite inference-time args.
    cli_out_path_base = cmd_args.out_path_base
    cli_input_path = cmd_args.input_path
    cli_method_name = cmd_args.method_name
    cli_dataset_name = cmd_args.dataset_name

    cli_aug_times = cmd_args.aug_times if _cli_has_flag("--aug_times") else None

    cli_input_path_given = _cli_has_flag("--input_path")
    cli_method_name_given = _cli_has_flag("--method_name")
    cli_dataset_name_given = _cli_has_flag("--dataset_name")

    # ------------------------------------------------------------
    # Load training args
    # ------------------------------------------------------------
    args_path = os.path.join(cli_out_path_base, 'cli_args.txt')
    args = load_args(args_path, cmd_args)

    # Restore inference-time args after load_args().
    args.out_path_base = cli_out_path_base

    if cli_input_path_given:
        args.input_path = cli_input_path

    if cli_aug_times is not None:
        args.aug_times = cli_aug_times

    inferred_method_name, inferred_dataset_name = infer_method_and_dataset_from_input_path(args.input_path)

    if cli_method_name_given:
        args.method_name = cli_method_name
    else:
        args.method_name = inferred_method_name

    if cli_dataset_name_given:
        args.dataset_name = cli_dataset_name
    else:
        args.dataset_name = inferred_dataset_name

    # ------------------------------------------------------------
    # Seed and adaptive args
    # ------------------------------------------------------------
    fix_seed(args.manualSeed)
    args = adaptive_args(args)

    # Restore again after adaptive_args().
    args.out_path_base = cli_out_path_base

    if cli_input_path_given:
        args.input_path = cli_input_path

    if cli_aug_times is not None:
        args.aug_times = cli_aug_times

    inferred_method_name, inferred_dataset_name = infer_method_and_dataset_from_input_path(args.input_path)

    if cli_method_name_given:
        args.method_name = cli_method_name
    else:
        args.method_name = inferred_method_name

    if cli_dataset_name_given:
        args.dataset_name = cli_dataset_name
    else:
        args.dataset_name = inferred_dataset_name

    # ------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------
    args = prepare_paths(args)

    # ------------------------------------------------------------
    # Tract cluster mapping
    # ------------------------------------------------------------
    ordered_tract_cluster_mapping_dict = obtain_TractClusterMapping()

    # ------------------------------------------------------------
    # Logger
    # ------------------------------------------------------------
    logger = create_logger(args.out_log_path)
    logger.info('=' * 55)
    logger.info(args)
    logger.info('=' * 55)

    logger.info("Feature inference input_path: {}".format(args.input_path))
    logger.info("Feature inference method_name: {}".format(args.method_name))
    logger.info("Feature inference dataset_name: {}".format(args.dataset_name))
    logger.info("Feature inference out_log_path: {}".format(args.out_log_path))
    logger.info("Feature inference feat_out_base: {}".format(args.feat_out_base))
    logger.info("Feature inference feat_out_path: {}".format(args.feat_out_path))
    logger.info("Feature inference aug_times: {}".format(args.aug_times))

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    train_loader, val_loader, test_loader, num_classes = load_batch_data()

    # ------------------------------------------------------------
    # Feature inference
    # ------------------------------------------------------------
    time_start = time.time()

    weight_prefix_lst = ['org']

    for weight_prefix in weight_prefix_lst:
        args.weight_path = os.path.join(
            args.out_path,
            'best_{}_{}_model.pth'.format(weight_prefix, args.best_metric),
        )

        validate_args_for_feat_inference(args)

        logger.info("Load best {} {} model".format(weight_prefix, args.best_metric))
        logger.info("Weight path: {}".format(args.weight_path))

        DL_model = load_model(args, num_classes, device, test=True)

        results = test_DL_net(DL_model)

        for k, v in results.items():
            assert len(v) == args.aug_times + 1, (
                "Subject {} has {} feature entries, expected {}."
                .format(k, len(v), args.aug_times + 1)
            )

        save_name = 'feat_inference_{}_results_{}.npy'.format(
            weight_prefix,
            args.dataset_name,
        )

        save_path = os.path.join(args.feat_out_path, save_name)

        np.save(save_path, results)

        logger.info("Saved feature inference results to: {}".format(save_path))

    # ------------------------------------------------------------
    # Total time
    # ------------------------------------------------------------
    time_end = time.time()
    total_time = round(time_end - time_start, 2)

    logger.info('Test on {}'.format(args.out_path))
    logger.info('Total processing time is {}s'.format(total_time))
