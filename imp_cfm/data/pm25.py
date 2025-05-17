import os
import wget
import zipfile
import pickle

import numpy as np
import pandas as pd
import torch
import torch.utils.data as data

#
# Adapted from: https://github.com/ermongroup/CSDI/blob/main/dataset_pm25.py
#

def load_dataset(root):
    if not os.path.isdir(root):
        os.makedirs(root)

    # Download the dataset
    filename = os.path.join(root, "STMVL-Release.zip")
    if not os.path.exists(filename):
        url = "https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/STMVL-Release.zip"
        wget.download(url, out=filename)
    if not os.path.exists(os.path.join(root, 'data')):
        with zipfile.ZipFile(filename) as z:
            z.extractall(os.path.join(root, 'data'))

    # Compute standardisation statistics
    if not os.path.exists(os.path.join(root, "data", "pm25_meanstd.pk")):
        def create_normalizer_pm25():
            df = pd.read_csv(
                os.path.join(root, "data/Code/STMVL/SampleData/pm25_ground.txt"),
                index_col="datetime",
                parse_dates=True,
            )
            test_month = [3, 6, 9, 12]
            for i in test_month:
                df = df[df.index.month != i]
            mean = df.describe().loc["mean"].values
            std = df.describe().loc["std"].values
            path = os.path.join(root, "data/pm25_meanstd.pk")
            with open(path, "wb") as f:
                pickle.dump([mean, std], f)
        create_normalizer_pm25()

    #
    # Load data
    #

    path = os.path.join(root, "data/pm25_meanstd.pk")
    with open(path, "rb") as f:
        train_mean, train_std = pickle.load(f)

    df = pd.read_csv(
        os.path.join(root, "data/Code/STMVL/SampleData/pm25_ground.txt"),
        index_col="datetime",
        parse_dates=True,
    )
    df_gt = pd.read_csv(
        os.path.join(root, "data/Code/STMVL/SampleData/pm25_missing.txt"),
        index_col="datetime",
        parse_dates=True,
    )

    return df, df_gt, train_mean, train_std


class PM25Dataset(data.Dataset):
    def __init__(self,
                 root: str,
                 *,
                 eval_length: int = 36,
                 validindex: int = 0):
        """
        Args:
            root:           root directory that contains all data

        Kwargs:
            eval_length:    length of the evaluation target
            validindex:     index of the month to be used for validation
        """
        super().__init__()

        self.root = os.path.join(os.path.expanduser(root), 'pm25')
        self.eval_length = eval_length
        self.validindex = validindex

    def setup(self, split, *, rng: torch.Generator = None):
        assert split in ["train", "val", "test"], "Invalid split: {}".format(split)
        # Load PM25 dataset
        df, df_gt, self.train_mean, self.train_std = load_dataset(self.root)

        if split == "train":
            month_list = [1, 2, 4, 5, 7, 8, 10, 11]
            # 1st,4th,7th,10th months are excluded from histmask (since the months are used for creating missing patterns in test dataset)
            flag_for_histmask = [0, 1, 0, 1, 0, 1, 0, 1]
            month_list.pop(self.validindex)
            flag_for_histmask.pop(self.validindex)
        elif split == "val":
            month_list = [1, 2, 4, 5, 7, 8, 10, 11]
            month_list = month_list[self.validindex : self.validindex + 1]
        elif split == "test":
            month_list = [3, 6, 9, 12]
        self.month_list = month_list

        # create data for batch
        self.observed_data = []  # values (separated into each month)
        self.observed_mask = []  # masks (separated into each month)
        self.gt_mask = []  # ground-truth masks (separated into each month)
        self.index_month = []  # indicate month
        self.position_in_month = []  # indicate the start position in month (length is the same as index_month)
        self.valid_for_histmask = []  # whether the sample is used for histmask
        self.use_index = []  # to separate train/valid/test
        self.cut_length = []  # excluded from evaluation targets

        for i in range(len(month_list)):
            current_df = df[df.index.month == month_list[i]]
            current_df_gt = df_gt[df_gt.index.month == month_list[i]]
            current_length = len(current_df) - self.eval_length + 1

            last_index = len(self.index_month)
            self.index_month += np.array([i] * current_length).tolist()
            self.position_in_month += np.arange(current_length).tolist()
            if split == "train":
                self.valid_for_histmask += np.array(
                    [flag_for_histmask[i]] * current_length
                ).tolist()

            # mask values for observed indices are 1
            c_mask = 1 - current_df.isnull().values
            c_gt_mask = 1 - current_df_gt.isnull().values
            c_data = (
                (current_df.fillna(0).values - self.train_mean) / self.train_std
            ) * c_mask

            self.observed_mask.append(c_mask.astype(bool))
            self.gt_mask.append(c_gt_mask.astype(bool))
            self.observed_data.append(c_data.astype(np.float32))

            if split == "test":
                n_sample = len(current_df) // self.eval_length
                # interval size is eval_length (missing values are imputed only once)
                c_index = np.arange(
                    last_index, last_index + self.eval_length * n_sample, self.eval_length
                )
                self.use_index += c_index.tolist()
                self.cut_length += [0] * len(c_index)
                if len(current_df) % self.eval_length != 0:  # avoid double-count for the last time-series
                    self.use_index += [len(self.index_month) - 1]
                    self.cut_length += [self.eval_length - len(current_df) % self.eval_length]

        if split != "test":
            self.use_index = np.arange(len(self.index_month))
            self.cut_length = [0] * len(self.use_index)

        # masks for 1st,4th,7th,10th months are used for creating missing patterns in test data,
        # so these months are excluded from histmask to avoid leakage
        if split == "train":
            ind = -1
            self.index_month_histmask = []
            self.position_in_month_histmask = []

            for i in range(len(self.index_month)):
                while True:
                    ind += 1
                    if ind == len(self.index_month):
                        ind = 0
                    if self.valid_for_histmask[ind] == 1:
                        self.index_month_histmask.append(self.index_month[ind])
                        self.position_in_month_histmask.append(
                            self.position_in_month[ind]
                        )
                        break
        else:  # dummy (histmask is only used for training)
            self.index_month_histmask = self.index_month
            self.position_in_month_histmask = self.position_in_month

        self.use_index = np.array(self.use_index)
        self.index_month = np.array(self.index_month)
        self.position_in_month = np.array(self.position_in_month)
        self.index_month_histmask = np.array(self.index_month_histmask)
        self.position_in_month_histmask = np.array(self.position_in_month_histmask)
        # self.observed_data = np.array(self.observed_data)
        # self.observed_mask = np.array(self.observed_mask)
        # self.gt_mask = np.array(self.gt_mask)
        self.cut_length = np.array(self.cut_length)

    def __getitems__(self, org_index):
        # This method enables using batched data loaders, which can be much faster then the standard data loader.
        return self.__getitem__(org_index)

    def __getitem__(self, org_index):
        index = self.use_index[org_index]
        c_month = self.index_month[index]
        c_index = self.position_in_month[index]
        hist_month = self.index_month_histmask[index]
        hist_index = self.position_in_month_histmask[index]

        if isinstance(index, np.ndarray):
            observed_data = []
            observed_mask = []
            gt_mask = []
            hist_mask = []
            for i in range(len(c_month)):
                observed_data.append(self.observed_data[c_month[i]][c_index[i] : c_index[i] + self.eval_length])
                observed_mask.append(self.observed_mask[c_month[i]][c_index[i] : c_index[i] + self.eval_length])
                gt_mask.append(self.gt_mask[c_month[i]][c_index[i] : c_index[i] + self.eval_length])
                hist_mask.append(self.observed_mask[hist_month[i]][hist_index[i] : hist_index[i] + self.eval_length])
            cut_length = self.cut_length[org_index]
            observed_data = np.array(observed_data)
            observed_mask = np.array(observed_mask)
            gt_mask = np.array(gt_mask)
            hist_mask = np.array(hist_mask)
        else:
            cut_length = self.cut_length[org_index]
            observed_data = self.observed_data[c_month][c_index : c_index + self.eval_length]
            observed_mask = self.observed_mask[c_month][c_index : c_index + self.eval_length]
            gt_mask = self.gt_mask[c_month][c_index : c_index + self.eval_length]
            hist_mask = self.observed_mask[hist_month][hist_index : hist_index + self.eval_length]

        return observed_data, observed_mask, gt_mask, hist_mask, cut_length

    def __len__(self):
        return len(self.use_index)
