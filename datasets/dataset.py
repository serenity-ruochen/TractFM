from __future__ import print_function
import torch.utils.data as data
import torch
import numpy as np
import random
from collections import defaultdict
from torch.utils.data.sampler import Sampler
import pickle
import sys
import os
from pathlib import Path
import whitematteranalysis as wma
from pytorch3d.transforms import RotateAxisAngle, Scale, Translate

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.funcs import obtain_TractClusterMapping, cluster2tract_label,\
    get_rot_axi, array2vtkPolyData, makepath


class unrelatedHCP_PatchData(data.Dataset):
    def __init__(self, root, out_path, logger, split='train', num_fiber_per_brain=10000, num_point_per_fiber=15, 
                 use_tracts_training=False, rot_ang_lst=[0,0,0], scale_ratio_range=[0,0], trans_dis=0.0,
                 aug_axis_lst=['LR','AP', 'SI'], aug_times=10, recenter=False, include_org_data=False):        
        self.root = root
        self.out_path = out_path
        self.split = split
        self.logger = logger
        self.num_fiber = num_fiber_per_brain
        self.num_point = num_point_per_fiber
        self.use_tracts_training = use_tracts_training
        self.rot_ang_lst = rot_ang_lst
        self.scale_ratio_range = scale_ratio_range
        self.trans_dis = trans_dis
        self.aug_axis_lst = aug_axis_lst
        self.aug_times = aug_times
        self.recenter = recenter
        self.include_org_data = include_org_data
        
        # data save for debugging
        self.save_aug_data = False
                
        # load data
        with open(os.path.join(root, '{}.pickle'.format(split)), 'rb') as file:
            # Load the data from the file
            data_dict = pickle.load(file)
        self.features = data_dict['feat']
        self.labels = data_dict['label']
        self.label_names = data_dict['label_name']
        self.subject_ids = data_dict['subject_id']
        self.logger.info('Load {} data'.format(self.split))
        
        # calculate brain-level features  [n_subject, n_fiber, n_point, n_feat], labels [n_subject, n_fiber, n_point or 1]
        self.brain_features, self.brain_labels = self._cal_brain_feat()
        
        self.org_feat, self.org_label, self.new_subidx = self._cal_fiber_data()

    def __getitem__(self, index):
        point_set = self.org_feat[index]
        label = self.org_label[index]
        new_subidx = self.new_subidx[index]

        if point_set.dtype == 'float32':
            point_set = torch.from_numpy(point_set)
        else:
            point_set = torch.from_numpy(point_set.astype(np.float32))
            print('Feature is not in float32 format')

        if label.dtype == 'int64':
            label = torch.from_numpy(label)
            if new_subidx[0] >= len(self.unique_subject_ids_lst):
                raise ValueError(f"new_subidx value {new_subidx[0]} is out of bounds for unique_subject_ids_lst with length {len(self.unique_subject_ids_lst)}")
            new_subidx = torch.tensor(self.unique_subject_ids_lst[new_subidx[0]], dtype=torch.int64)
            
            # new_subidx = torch.from_numpy(new_subidx)
        else:
            label = torch.from_numpy(label.astype(np.int64))
            new_subidx = torch.tensor(self.unique_subject_ids_lst[new_subidx[0]], dtype=torch.int64)
            # new_subidx = torch.from_numpy(new_subidx.astype(np.int64))
            print('Label is not in int64 format')

        return point_set, label, new_subidx

    def __len__(self):
        return self.org_feat.shape[0]

    def _cal_brain_feat(self):
        """Process data for classification and segmentation. Get data in both brain and streamline level.
           Brain features keep streamlines grouped by subject before flattening.

        Args (self):
            features (array):[n_fiber, n_point, n_feat] original feature in fiber-level 
            subject_ids (array): [n_fiber] subject id for streamlines
            num_fiber_per_brain (int): number of fiber per brain
            num_point_per_fiber (int): number of point per fiber
            use_tracts_training (bool): whether to use tract label for training
        Returns:
            brain_feature (array):[n_subject, n_fiber, n_point, n_feat] feature in brain-level 
            brain_label (array): [n_subject, n_fiber, n_point or 1] label in brain-level
        """ 
        
        num_feat_per_point = self.features.shape[2]
        unique_subject_ids = np.unique(self.subject_ids)
        num_subject = len(unique_subject_ids)
        
        if self.aug_times > 0: # augmented data
            brain_features = np.zeros((num_subject*self.aug_times, self.num_fiber, self.num_point, num_feat_per_point),dtype=np.float32)
            brain_labels = np.zeros((num_subject*self.aug_times, self.num_fiber,1), dtype=np.int64)
            aug_matrices = np.zeros((num_subject, self.aug_times, 4, 4), dtype=np.float32)
        else:  # non-augmented data
            brain_features = np.zeros((num_subject, self.num_fiber, self.num_point, num_feat_per_point),dtype=np.float32)
            brain_labels = np.zeros((num_subject, self.num_fiber,1), dtype=np.int64)
                
        # import pdb; pdb.set_trace()
        self.unique_subject_ids_lst = []
        for i_subject, unique_id in enumerate(unique_subject_ids):  # for each subject
            self.unique_subject_ids_lst.extend([unique_id]*self.aug_times)
            cur_idxs = np.where(self.subject_ids == unique_id)[0]
            np.random.shuffle(cur_idxs)
            cur_select_idxs = cur_idxs[:self.num_fiber]
            cur_features = self.features[cur_select_idxs,:,:]  # [num_fiber_per_brain, num_point_per_fiber, num_feat_per_point]
            cur_labels = self.labels[cur_select_idxs, None]
            
            if self.aug_times > 0:
                # Augmentation the brain. Note that torch.from_numpy and .numpy() return data sharing the same memory location
                cur_features = torch.from_numpy(cur_features)  # numpy to tensor
                aug_features = np.zeros((self.aug_times, *cur_features.shape))  # (aug_times, num_fiber_per_brain, num_point_per_fiber, num_feat_per_point)  
                for i_aug in range(self.aug_times):
                    trot = None
                    cur_angles = []
                    # rotations
                    for i, rot_ang in enumerate(self.rot_ang_lst):
                        angle = ((torch.rand(1) - 0.5)*2*rot_ang).item()  # random angle between [-rot_ang, rot_ang] 
                        rot_axis_name = get_rot_axi(self.aug_axis_lst[i])
                        cur_trot = RotateAxisAngle(angle=angle, axis=rot_axis_name, degrees=True)  #  rotate around the axis by the angle
                        cur_angles.append(round(angle,1))
                        if trot is None:
                            trot = cur_trot
                        else:
                            trot = trot.compose(cur_trot)
                            
                    # scales
                    if self.scale_ratio_range[0] == 0 and self.scale_ratio_range[1] == 0:
                        scale_r = 1.0
                    else:
                        scale_r = torch.distributions.Uniform(1-self.scale_ratio_range[0], 1+self.scale_ratio_range[1]).sample().item()  # random scale between [1-scale_ratio_range[0], 1+scale_ratio_range[1]]
                    cur_trot = Scale(scale_r) 
                    trot = trot.compose(cur_trot)
                        
                    # translations
                    LR_trans = ((torch.rand(1) - 0.5)*2*self.trans_dis).item() # random translation between [-trans_dis, +trans_dis]
                    AP_trans = ((torch.rand(1) - 0.5)*2*self.trans_dis).item() # random translation between [-trans_dis, +trans_dis] 
                    SI_trans = ((torch.rand(1) - 0.5)*2*self.trans_dis).item() # random translation between [-trans_dis, +trans_dis]
                    cur_trot = Translate(LR_trans, AP_trans, SI_trans)
                    trot = trot.compose(cur_trot)
                        
                    aug_matrices[i_subject,i_aug,:,:] = np.array(trot.get_matrix())
                    aug_feat = trot.transform_points(cur_features).numpy()  # rotate and then convert tensor to numpy
                    
                    scale_r, LR_trans, AP_trans, SI_trans = round(scale_r,3),round(LR_trans,1),round(AP_trans,1),round(SI_trans,1)
                    if self.recenter:
                        aug_feat = center_tractography(self.root, aug_feat)
                        self.logger.info('Subject idx {} (unique ID {}, aug {}): rotation {}, scale {}, translation {} (centered). Aug axis order: {}'
                                        .format(i_subject, unique_id, i_aug, cur_angles, scale_r, [LR_trans, AP_trans, SI_trans], self.aug_axis_lst))
                    else:
                        self.logger.info('Subject idx {} (unique ID {}, aug {}): rotation {}, scale {}, translation {}. Aug axis order: {}'
                                        .format(i_subject, unique_id, i_aug, cur_angles, scale_r, [LR_trans, AP_trans, SI_trans], self.aug_axis_lst))
                    aug_features[i_aug,...] = aug_feat
                    # save augmented data
                    if self.save_aug_data and i_subject < 5: # only save the first 5 subjects
                        aug_data_save_path = os.path.join(self.out_path,'AugmentedData',self.split)
                        makepath(aug_data_save_path)
                        aug_feat_pd = array2vtkPolyData(aug_feat)
                        if self.recenter:
                            aug_feat_name = 'SubID{}Aug{}_RotR{}A{}S{}_Scale{}_TransR{}A{}S{}_Recenter'\
                                .format(i_subject, i_aug, cur_angles[0],cur_angles[1],cur_angles[2],
                                        scale_r, LR_trans, AP_trans, SI_trans)
                        else:
                            aug_feat_name = 'SubID{}Aug{}_RotR{}A{}S{}_Scale{}_TransR{}A{}S{}'\
                                .format(i_subject, i_aug, cur_angles[0],cur_angles[1],cur_angles[2],
                                        scale_r, LR_trans, AP_trans, SI_trans)                           
                        aug_feat_name = aug_feat_name.replace('.', '`') + '.vtk'
                        wma.io.write_polydata(aug_feat_pd, os.path.join(aug_data_save_path,aug_feat_name))  
                        print('Save augmented data to {}'.format(os.path.join(aug_data_save_path,aug_feat_name)))
    
                brain_features[i_subject*self.aug_times:(i_subject+1)*self.aug_times, :,:,:] = aug_features
            
            else:
                brain_features[i_subject,:,:,:] = cur_features
            
            if self.use_tracts_training:
                # map cluster label to tract label
                ordered_tract_cluster_mapping_dict = obtain_TractClusterMapping()  # {'tract name': ['cluster_xxx','cluster_xxx', ... 'cluster_xxx']} 
                cur_labels = cluster2tract_label(cur_labels, ordered_tract_cluster_mapping_dict, output_lst=False)
            if self.aug_times > 0:
                brain_labels[i_subject*self.aug_times:(i_subject+1)*self.aug_times,...] = cur_labels[None,...].repeat(self.aug_times, axis=0)  # [aug_times, num_fiber_per_brain, num_point_per_fiber or 1]
            else:
                brain_labels[i_subject,...] = cur_labels
        
        if self.aug_times > 0:      
            # save augmentation matrices
            np.save(os.path.join(self.out_path, '{}_aug_matrices.npy'.format(self.split)), aug_matrices)
            if self.include_org_data:
                assert self.num_fiber == 10000 # only support 10000 fibers for now, since each original brain has 10000 fibers
                org_features = self.features.reshape(num_subject, self.num_fiber, self.num_point, num_feat_per_point)
                org_labels = self.labels.reshape(num_subject, self.num_fiber, 1) 
                brain_features = np.concatenate((brain_features, org_features), axis=0)
                brain_labels = np.concatenate((brain_labels, org_labels), axis=0)
                self.logger.info('Include {} original data in the {} data.'.format(org_features.shape[0], self.split))
        self.unique_subject_ids_lst.extend(self.subject_ids[0::self.num_fiber])
        
        return brain_features, brain_labels
          
    def _cal_fiber_data(self):
        """
        Flatten subject-level arrays into streamline-level arrays.

        Returns:
            fiber_feat: [n_subject*n_fiber, n_point, n_feat]
            fiber_label: [n_subject*n_fiber, 1]
            new_subidx: [n_subject*n_fiber, 1], augmented subject index used by samplers
        """
        num_subjects = self.brain_features.shape[0]
        num_feat_per_point = self.brain_features.shape[-1]
        new_subidx = np.zeros((num_subjects, self.num_fiber), dtype=np.int64)

        for cur_idx in range(num_subjects):
            cur_subidx = np.ones((self.num_fiber,), dtype=np.int64) * cur_idx
            if self.aug_times > 0:
                self.logger.info('Subject {} Aug {} with {} fibers loaded'
                                .format(cur_idx//self.aug_times, cur_idx%self.aug_times, self.num_fiber))
            else:
                self.logger.info('Subject {} (No Aug) with {} fibers loaded'
                                .format(cur_idx, self.num_fiber))
            new_subidx[cur_idx, ...] = cur_subidx

        fiber_feat = self.brain_features.reshape(-1, self.num_point, num_feat_per_point)
        fiber_label = self.brain_labels.reshape(-1, 1)
        new_subidx = new_subidx.reshape(-1, 1)

        return fiber_feat, fiber_label, new_subidx


class SubjectWiseBatchSampler(Sampler):
    """
    Custom batch sampler to group data from a specified number of subjects into each batch.

    This sampler generates batches of indices. Each batch corresponds to all
    streamlines from `num_subjects_per_batch` subjects. The order of subjects is
    shuffled at the beginning of each epoch if shuffle=True.

    Args:
        subject_ids (list or np.array): A list or array of the same length as the dataset.
                                       `subject_ids[i]` is the subject ID for the i-th sample.
        samples_per_subject (int): The expected number of streamlines per subject. This is used
                                   as a validation check to ensure data integrity.
        num_subjects_per_batch (int): The number of subjects to include in each batch.
        shuffle (bool): If True, the order of subjects (and samples within each subject)
                        is shuffled at the beginning of each epoch.
    """
    def __init__(self, subject_ids, samples_per_subject, num_subjects_per_batch=6, shuffle=True):
        if not isinstance(subject_ids, (list, np.ndarray)):
            raise TypeError("subject_ids must be a list or a numpy array.")
        if not isinstance(num_subjects_per_batch, int) or num_subjects_per_batch <= 0:
            raise ValueError("num_subjects_per_batch must be a positive integer.")

        self.subject_ids = subject_ids
        self.samples_per_subject = samples_per_subject
        self.num_subjects_per_batch = num_subjects_per_batch
        self.shuffle = shuffle

        # Group indices by subject ID
        self.subject_indices = defaultdict(list)
        for idx, sub_id in enumerate(self.subject_ids):
            self.subject_indices[sub_id].append(idx)
        
        self.unique_subjects = list(self.subject_indices.keys())

        # Validate that each subject has the expected number of samples
        for sub_id in self.unique_subjects:
            num_fibers = len(self.subject_indices[sub_id])
            if num_fibers != self.samples_per_subject:
                raise ValueError(
                    f"Subject {sub_id} has {num_fibers} samples, but "
                    f"{self.samples_per_subject} were expected."
                )

    def __iter__(self):
        subject_order = self.unique_subjects[:]  # Make a copy
        if self.shuffle:
            random.shuffle(subject_order)
        
        # Iterate over the subject_order list in chunks of num_subjects_per_batch
        for i in range(0, len(subject_order), self.num_subjects_per_batch):
            subject_group = subject_order[i:i + self.num_subjects_per_batch]
            
            batch_indices = []
            for sub_id in subject_group:
                indices = self.subject_indices[sub_id][:] # Make a copy
                if self.shuffle:
                    random.shuffle(indices)
                # Extend the batch with indices from the current subject. This ensures
                # that all samples for a subject are contiguous within the batch.
                batch_indices.extend(indices)
            
            if batch_indices:
                yield batch_indices

    def __len__(self):
        """Returns the total number of batches."""
        # Ceiling division to account for the last batch, which might be smaller
        return (len(self.unique_subjects) + self.num_subjects_per_batch - 1) // self.num_subjects_per_batch


def center_tractography(input_path, feat_RAS, out_path=None, logger=None, tractography_name=None,save_data=False):
    """Recenter the tractography to atlas center
        feat_RAS: [n_fiber, n_point, n_feat]"""
    HCP_center = np.load(os.path.join(input_path, 'HCP_mass_center.npy'))  # (15(n_point),3(n_feat)) from 100 unrelated HCP subjects (atlas). The calculation function is in func_intra.py
    test_subject_center = np.mean(feat_RAS, axis=0)
    displacement = HCP_center - test_subject_center
    c_feat_RAS = feat_RAS + displacement  # recenter the tractography to HCP atlas center
    if save_data:
        recenter_path = os.path.join(out_path, 'recentered_tractography')
        makepath(recenter_path)
        feat_RAS_pd = array2vtkPolyData(c_feat_RAS)
        wma.io.write_polydata(feat_RAS_pd, os.path.join(recenter_path, 'recentered_{}'.format(tractography_name)))
        logger.info('Saved recentered tractography to {}'.format(recenter_path))
    return c_feat_RAS
