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
from utils.funcs import unify_path, makepath, fix_seed, obtain_TractClusterMapping
from utils.cli import create_parser, load_args, adaptive_args
from train_test.train import load_datasets, load_model


def feat_inference_forward(idx_data, data, net, state, total_loss, labels_lst, predicted_lst, args, device, num_classes, epoch=-1, num_batch=-1, use_amp=False, scaler=None):
    # points [B, N_point, 3], label [B,1], subject_id [B]
    points, label, subject_id = data
    assert subject_id.max() == subject_id.min()
    label = label[:,0]  # [B,1] to [B]
    # points
    points = points.transpose(2, 1)  # points [B, 3, N_point]
    points, label = points.to(device), label.to(device)
    
    net = net.eval() 
    with torch.no_grad():
        points = net.model.streamline_encoder(points)
        features = net.model.feat_encoder(points)

    return subject_id[0].item(), features.cpu().numpy()
    

def load_batch_data():
    """load test data"""
    eval_state = 'test'
    _, test_dataset = load_datasets(eval_split=eval_state, args=args, test=True, logger=logger)
    test_loader = torch.utils.data.DataLoader( test_dataset, batch_sampler=SubjectWiseBatchSampler(test_dataset.new_subidx.flatten(), samples_per_subject=args.num_fiber_per_brain, num_subjects_per_batch=args.num_subjects_per_batch, shuffle=True), num_workers=16, pin_memory=True)

    eval_state = 'val'
    train_dataset, val_dataset = load_datasets(eval_split=eval_state, args=args, test=False, logger=logger)
    train_loader = torch.utils.data.DataLoader( train_dataset, batch_sampler=SubjectWiseBatchSampler(train_dataset.new_subidx.flatten(), samples_per_subject=args.num_fiber_per_brain, num_subjects_per_batch=args.num_subjects_per_batch, shuffle=True), num_workers=16, pin_memory=True)
    val_loader = torch.utils.data.DataLoader( val_dataset, batch_sampler=SubjectWiseBatchSampler(val_dataset.new_subidx.flatten(), samples_per_subject=args.num_fiber_per_brain, num_subjects_per_batch=args.num_subjects_per_batch, shuffle=True), num_workers=16, pin_memory=True)

    # load label names
    if args.use_tracts_training:
        label_names =  list(ordered_tract_cluster_mapping_dict.keys()) 
    else:
        label_names = test_dataset.label_names
    num_classes = len(np.unique(label_names))
    num_classes = 1600
    return train_loader, val_loader, test_loader, num_classes


def test_DL_net(net):
    """test the network"""
    total_test_loss = 0
    test_labels_lst, test_predicted_lst = [], []
    # test
    results = {}
    with torch.no_grad():
        for loader in [train_loader, val_loader, test_loader]:
            for j, data in enumerate(loader, start=0):
                subject_id, features = \
                    feat_inference_forward(j, data, net, 'test', total_test_loss, test_labels_lst, test_predicted_lst, 
                                        args, device, num_classes, epoch=1)
                results.setdefault(subject_id, [])
                results[subject_id].append(features)  # save features for each subject
    
    return results
    
    
def test_paths():
    # paths
    args.input_path = unify_path(args.input_path)
    args.out_path_base = unify_path(args.out_path_base)
    args.out_path = os.path.join(args.out_path_base)
    out_log_path_base = os.path.join(args.out_path, 'log_Feat_Inference')
    args.out_log_path = os.path.join(out_log_path_base)
    makepath(args.out_log_path)


if __name__ == '__main__':
    # GPU check
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Variable Space
    parser = create_parser()
    args = parser.parse_args()
    # input from the current inference CLI
    args_path = args.out_path_base + '/cli_args.txt'
    # input from train.py, in cli_args.txt
    args = load_args(args_path, args)
    # fix seed
    fix_seed(args.manualSeed)
    # adaptively change the args
    args = adaptive_args(args)
    # paths
    test_paths()
    args.input_path = '/home/chen_guikun/projects26/trackcloud/downstream_data/fan/processed_pickle/PPMI'  # NOTE: set input path here
    # Tract cluster mapping
    ordered_tract_cluster_mapping_dict = obtain_TractClusterMapping()  # {'tract name': ['cluster_xxx','cluster_xxx', ... 'cluster_xxx']} 
    # Record the training process and values
    logger = create_logger(args.out_log_path)
    logger.info('=' * 55)
    logger.info(args)
    logger.info('=' * 55)
    # load data
    train_loader, val_loader, test_loader, num_classes = load_batch_data()
    
    # Test on best org and tract weights separately
    time_start = time.time()
    weight_prefix_lst = ['org']
    for weight_prefix in weight_prefix_lst:  # load best weight one by one
        # model setting
        args.weight_path = os.path.join(args.out_path, 'best_{}_{}_model.pth'.format(weight_prefix, args.best_metric))
        logger.info("Load best {} {} model".format(weight_prefix, args.best_metric))
        DL_model = load_model(args, num_classes, device, test=True)
        results = test_DL_net(DL_model)
        for k, v in results.items():
            assert len(v) == args.aug_times + 1
        np.save(os.path.join(args.out_log_path, 'feat_inference_{}_results.npy'.format(weight_prefix)), results)

    # total processing time
    time_end = time.time() 
    total_time = round(time_end-time_start, 2)
    logger.info('Test on {}'.format(args.out_path))
    logger.info('Total processing time is {}s'.format(total_time))
