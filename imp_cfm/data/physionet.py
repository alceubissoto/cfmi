import os
import re
import wget
import tarfile

import numpy as np
import pandas as pd
import torch
import torch.utils.data as data

#
# Adapted from: https://github.com/ermongroup/CSDI/blob/main/dataset_physio.py
#

# 35 attributes which contains enough non-values
attributes = ['DiasABP', 'HR', 'Na', 'Lactate', 'NIDiasABP', 'PaO2', 'WBC', 'pH', 'Albumin', 'ALT', 'Glucose', 'SaO2',
              'Temp', 'AST', 'Bilirubin', 'HCO3', 'BUN', 'RespRate', 'Mg', 'HCT', 'SysABP', 'FiO2', 'K', 'GCS',
              'Cholesterol', 'NISysABP', 'TroponinT', 'MAP', 'TroponinI', 'PaCO2', 'Platelets', 'Urine', 'NIMAP',
              'Creatinine', 'ALP']


def get_patientid_list(root):
    patient_id = []
    for filename in os.listdir(f"{root}/set-a"):
        match = re.search("\d{6}", filename)
        if match:
            patient_id.append(match.group())
    patient_id = np.sort(patient_id)
    return patient_id

def parse_data(x):
    # extract the last value for each attribute
    x = x.set_index("Parameter").to_dict()["Value"]

    values = []

    for attr in attributes:
        if x.__contains__(attr):
            values.append(x[attr])
        else:
            values.append(np.nan)
    return values

def parse_patient_data(root, id_):
    data = pd.read_csv("{}/set-a/{}.txt".format(root, id_))

    # set hour
    def extract_hour(x):
        h, _ = map(int, x.split(":"))
        return h
    data["Time"] = data["Time"].apply(lambda x: extract_hour(x))

    # create data for 48 hours x 35 attributes
    observed_values = []
    for h in range(48):
        observed_values.append(parse_data(data[data["Time"] == h]))
    observed_values = np.array(observed_values)
    observed_masks = ~np.isnan(observed_values)

    observed_values = np.nan_to_num(observed_values)

    return observed_values, observed_masks

def load_and_process_dataset(root):
    if not os.path.isdir(root) or not os.path.isfile(os.path.join(root, 'set-a-processed.npz')):
        if not os.path.isdir(root):
            os.makedirs(root)
        # Download the dataset
        if not os.path.isfile(os.path.join(root, 'set-a.tar.gz')):
            url = "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz?download"
            wget.download(url, out=os.path.join(root, 'set-a.tar.gz'))
        # Extract data
        if not os.path.isdir(os.path.join(root, 'set-a')):
            with tarfile.open(os.path.join(root, "set-a.tar.gz"), "r:gz") as t:
                t.extractall(path=root)

        observed_values = []
        observed_masks = []
        idlist = get_patientid_list(root)
        for id_ in idlist:
            try:
                observed_values_id, observed_masks_id = parse_patient_data(
                    root, id_
                )
                observed_values.append(observed_values_id)
                observed_masks.append(observed_masks_id)
            except Exception as e:
                print(id_, e)
                continue
        observed_values = np.array(observed_values)
        observed_masks = np.array(observed_masks)

        # Whiten the data
        # calc mean and std and normalize values
        # (it is the same normalization as Cao et al. (2018) (https://github.com/caow13/BRITS))
        tmp_values = observed_values.reshape(-1, 35)
        tmp_masks = observed_masks.reshape(-1, 35)
        mean = np.zeros(35)
        std = np.zeros(35)
        for k in range(35):
            c_data = tmp_values[:, k][tmp_masks[:, k] == 1]
            mean[k] = c_data.mean()
            std[k] = c_data.std()
        observed_values = (
            (observed_values - mean) / std * observed_masks
        )
        observed_values = observed_values.astype(np.float32)

        np.savez_compressed(os.path.join(root, 'set-a-processed.npz'),
                            observed_values=observed_values,
                            observed_masks=observed_masks)
    else:
        data = np.load(os.path.join(root, 'set-a-processed.npz'))
        observed_values = data['observed_values']
        observed_masks = data['observed_masks']

    return observed_values, observed_masks

def load_and_split_dataset(root, *, test_fold, split_seed):
    # Similar split to Tashiro et al (2021)
    assert test_fold in [0, 1, 2, 3, 4], "test_fold must be in [0, ..., 4]"

    observed_values, observed_masks = load_and_process_dataset(root)

    # Split the data into test_folds, choose 1 as test, use the rest as train and val
    indlist = np.arange(len(observed_values))

    rng = np.random.default_rng(split_seed)
    rng.shuffle(indlist)

    # 5-fold test
    start = (int)(test_fold * 0.2 * len(observed_values))
    end = (int)((test_fold + 1) * 0.2 * len(observed_values))
    test_index = indlist[start:end]
    remain_index = np.delete(indlist, np.arange(start, end))

    rng = np.random.default_rng(split_seed)
    rng.shuffle(remain_index)

    num_train = (int)(len(observed_values) * 0.7)
    train_index = remain_index[:num_train]
    valid_index = remain_index[num_train:]

    # Split samples
    observed_values_train = observed_values[train_index]
    observed_values_val = observed_values[valid_index]
    observed_values_test = observed_values[test_index]
    observed_masks_train = observed_masks[train_index]
    observed_masks_val = observed_masks[valid_index]
    observed_masks_test = observed_masks[test_index]

    return (observed_values_train, observed_values_val, observed_values_test,
            observed_masks_train, observed_masks_val, observed_masks_test)


class PhysioNetDataset(data.Dataset):
    def __init__(self,
                 root: str,
                 test_fold: int,
                 *,
                 split_seed: int):
        """
        Args:
            root:           root directory that contains all data
            test_fold:      which test fold to use (0-4)

        Kwargs:
            split_seed:     seed for the random split

        """
        super().__init__()

        self.root = os.path.join(os.path.expanduser(root), 'physionet')
        self.test_fold = test_fold
        self.split_seed = split_seed

    def setup(self, split, *, rng: torch.Generator = None):
        # Load PhysioNet dataset
        train, val, test, train_mask, val_mask, test_mask \
                = load_and_split_dataset(self.root, test_fold=self.test_fold, split_seed=self.split_seed)
        if split == 'train':
            self.data = train
            self.mask = train_mask
        elif split == 'val':
            self.data = val
            self.mask = val_mask
        elif split == 'test':
            self.data = test
            self.mask = test_mask

    def __getitems__(self, index):
        """
        This method enables using batched data loaders, which can be much faster then the standard data loader.
        Args:
            index: index of sample
        Returns:
            x: dataset sample
        """
        return self.__getitem__(index)

    def __getitem__(self, index):
        """
        Args:
            index: index of sample
        Returns:
            x: dataset sample
        """
        return self.data[index], self.mask[index]

    def __len__(self):
        return self.data.shape[0]
