# Copyright (c) Medical AI Lab, Alibaba DAMO Academy
# Written by Xiaoyu Bai

import numpy as np
import logging
import csv
from mmdet.datasets.builder import DATASETS
from mmdet.datasets.pipelines import Compose
import pickle
import random

@DATASETS.register_module()
class RefineDataset3dsam(object):
    CLASSES = None

    def __init__(
            self, pipeline=None, test_mode=False, multisets=False, set_length=1000):
        self.data_dir="/Volumes/csbdeep18/A_Shota_nak/CT_seg/nnUNet/nnUnet_raw/Dataset003_kidneyp/imagesTr"
        self.filename=[
            "M3_003_0000.nii.gz",
            "M12_012_0000.nii.gz",
            "M13_013_0000.nii.gz",
            "M14_014_0000.nii.gz",
            "M15_015_0000.nii.gz",
            "M16_016_0000.nii.gz",
            "M17_017_0000.nii.gz",
            "M18_018_0000.nii.gz",
            "M20_020_0000.nii.gz",
        ]
        self.point_json_path=[
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M3/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M12/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M13/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M14/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M15/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M16/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M17/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M18/8-shot/point_data.json",
            "/Volumes/csbdeep11/A_SHOAT/20251012_baseline_for_M1_Refine/MatchingResult_checkpoint_M20/8-shot/point_data.json"
        ]
        self.multisets = multisets
        self.sample = False
        self.num_niis = len(self.filename)
        if self.multisets:
            self.set_length = set_length
        self.pipline = pipeline
        self.test_mode = test_mode
        self.pipline = Compose(pipeline)
        self._set_group_flag()
        self.logger = logging.getLogger(__name__)

        # self.data_path = data_dir
        # self.with_mask = False
        # if not mask_dir is None:
        #     self.with_mask = True
        #     self.mask_path = mask_dir
        # self.loaddatalist(index_file)
        # self.classes = ['lesion']
        # self.num_classes = len(self.classes)
        # self.num_niis = len(self.filename)
        # self.multisets = multisets
        # self.sample = False
        # if self.multisets:
        #     self.set_length = set_length
        # if not annot == None:
        #     self.loadannot(annot)
        # self.pipline = pipeline
        # self.test_mode = test_mode
        # self.pipline = Compose(pipeline)
        # self._set_group_flag()
        # self.logger = logging.getLogger(__name__)

    def __len__(self):
        if self.multisets:
            return self.set_length
        else:
            return self.num_niis

    def _set_group_flag(self):
        """Set flag according to image aspect ratio.
        Images with aspect ratio greater than 1 will be set as group 1,
        otherwise group 0.
        """
        self.flag = np.zeros(len(self), dtype=np.uint8)

    def pre_pipeline(self, results):
        return results

    def __getitem__(self, index):
        if self.multisets:
            loc = np.random.randint(0, self.num_niis)
        else:
            loc = index
        image_fn = self.filename[loc]
        json_path=self.point_json_path[loc]
        point_index=random.randint(1, 50)
        point_id=f"F-{point_index}"
        if self.test_mode:
            data = self.prepare_test_img(self.data_path, image_fn,lm_id=point_id,json_path=json_path,lm_index=point_index)
            return data
        while True:
            
            data = self.prepare_train_img(self.data_dir, image_fn,lm_id=point_id,json_path=json_path,lm_index=point_index)
            return data

    def prepare_train_img(self, data_path, image_fn,lm_id,json_path,lm_index):
        data = {
            'data_path': data_path,
            'image_fn': image_fn,
            "lm_id":lm_id,
            "json_path":json_path,
            "lm_index":lm_index-1
        }
        data = self.pipline(data)
        return data

    def prepare_test_img(self, data_path, image_fn,lm_id,json_path,lm_index):
        data = {
            'data_path': data_path,
            'image_fn': image_fn,
            "lm_id":lm_id,
            "json_path":json_path,
            "lm_index":lm_index-1
        }
        data = self.pipline(data)
        return data

    def loaddatalist(self, path):
        info = []
        with open(path) as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                info.append(row)
        info = info[1:]
        self.filename = np.array([row[0] for row in info])

    def loadannot(self, annot):
        f = open(annot, 'rb')
        self.annot = pickle.load(f)
        self.sample = True
