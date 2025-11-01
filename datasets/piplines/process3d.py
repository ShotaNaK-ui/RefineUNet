# Xiaoyu Bai, Medical AI Lab, Alibaba DAMO Academy

from mmdet.datasets.builder import PIPELINES
import torchio as tio
import numpy as np
from mmdet.datasets.pipelines import Compose
import copy
import torch
import os
import nibabel as nib
from skimage import measure
from scipy import ndimage
from skimage import morphology
from skimage import segmentation


class Crop_mod(tio.Crop):
    def apply_transform(self, sample):
        low = self.bounds_parameters[::2]
        high = self.bounds_parameters[1::2]
        index_ini = low
        index_fin = high
        # index_fin = np.array(sample.spatial_shape) - high
        for image in self.get_images(sample):
            new_origin = nib.affines.apply_affine(image.affine, index_ini)
            new_affine = image.affine.copy()
            new_affine[:3, 3] = new_origin
            i0, j0, k0 = index_ini
            i1, j1, k1 = index_fin
            image.set_data(image.data[:, i0:i1, j0:j1, k0:k1].clone())
            image.affine = new_affine
        return sample


def get_range(mask, margin=0):
    """Get up, down, left, right extreme coordinates of a binary mask"""
    idx = np.nonzero(mask)
    u = max(0, idx[0].min() - margin)
    d = min(mask.shape[0] - 1, idx[0].max() + margin)
    l = max(0, idx[1].min() - margin)
    r = min(mask.shape[1] - 1, idx[1].max() + margin)
    return [u, d, l, r]


def meshgrid3d(shape, spacing):
    y_ = np.linspace(0., (shape[1] - 1) * spacing[0], shape[1])
    x_ = np.linspace(0., (shape[2] - 1) * spacing[1], shape[2])
    z_ = np.linspace(0., (shape[3] - 1) * spacing[2], shape[3])

    x, y, z = np.meshgrid(x_, y_, z_, indexing='xy')
    return [y, x, z]


def makelabel(shape):
    all_ = np.ones((1, shape[1] * shape[2] * shape[3]))
    all = all_.reshape(-1, shape[1], shape[2], shape[3])
    all[0, int(shape[1] / 2), int(shape[2] / 2), int(shape[3] / 2)] = 0
    return all


@PIPELINES.register_module()
class RemoveCTBed():
    def __init__(self, thres=-900):
        self.thres = thres

    def __call__(self, data):
        subject = data['subject']
        img = subject.image.data
        # img = img[:,:,:,:-1] # tio resample may generate allzero slice at the end
        mask = img > self.thres
        mask_np = mask[0, :, :, :].data.numpy()
        mask_processed = np.copy(mask_np)
        for i in range(mask_np.shape[2]):
            mask_processed[:, :, i] = morphology.closing(mask_np[:, :, i], morphology.disk(3))
            mask_processed[:, :, i] = morphology.opening(mask_processed[:, :, i], morphology.disk(3))
            mask_processed[:, :, i] = morphology.remove_small_holes(
                morphology.remove_small_objects(mask_processed[:, :, i], min_size=2000), area_threshold=40000)

        # mask_np = ndimage.binary_opening(mask_np, structure=np.ones((3, 3, 3)))
        # # mask_np = ndimage.binary_erosion(mask_np, structure=np.ones((5, 5, 5)))
        # mask_np = ndimage.binary_fill_holes(mask_np)
        # l, n = measure.label(mask_np, return_num=True)
        # regions = measure.regionprops(l)
        # max_area = 0
        # max_l = 0
        # for region in regions:
        #     if region.area > max_area:
        #         max_area = region.area
        #         max_l = region.label
        # ind = 1 - (l == max_l)
        # mask_np[ind == 1] = 0

        mask_np = mask_processed[np.newaxis, :, :, :]

        data['body_mask'] = mask_np

        # subject_new = tio.Subject(
        #     image=subject.image,
        #     label=tio.LabelMap(tensor=mask_np, affine=subject.image.affine)
        # )
        subject['body_mask'] = tio.LabelMap(tensor=mask_np, affine=subject.image.affine)
        #
        # l,n = measure.label(mask_np,return_num =True)
        # regions = measure.regionprops(l)
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class RandomElasticDeformation():
    def __call__(self, data):
        subject = data['subject']
        random_elastic_transform = tio.RandomElasticDeformation(locked_borders=1)
        subject = random_elastic_transform(subject)
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class MultiBranch(object):
    def __init__(self, **transform_group):
        self.transform_group = {k: Compose(v) for k, v in transform_group.items()}

    def __call__(self, data):
        multi_results = []
        for k, v in self.transform_group.items():
            res = v(copy.deepcopy(data))
            if res is None:
                return None
            # res["img_metas"]["tag"] = k
            multi_results.append(res)
        return multi_results


@PIPELINES.register_module()
class LoadTestTioImage:
    """Load image as torchio subject.
    """

    def __init__(self, re_orient=True, landmark=False, suffix=None):
        self.re_orient = re_orient
        self.landmark = landmark
        if suffix is not None:
            self.suffix = suffix
        else:
            self.suffix = None

    def __call__(self, data):
        # time1 = time.time()
        data_path = data['data_path']
        image_fn = data['image_fn']
        if self.landmark:  # the fold structure of ChestCT landmark dataset is /fold/casefold/casenii
            if self.suffix is not None:
                img_tio = tio.ScalarImage(os.path.join(data_path, image_fn.split('.', 1)[0], image_fn + self.suffix))
                data['image_fn'] = image_fn + self.suffix
            else:
                img_tio = tio.ScalarImage(os.path.join(data_path, image_fn.split('.', 1)[0], image_fn))
        else:
            img_tio = tio.ScalarImage(data_path + image_fn)
        ToCanonical = tio.ToCanonical()
        img_tio = ToCanonical(img_tio)
        img_tio.data = torch.flip(img_tio.data, (1, 2))
        img_tio.affine = np.array(
            [-img_tio.affine[0, :], -img_tio.affine[1, :], img_tio.affine[2, :], img_tio.affine[3, :]])

        if self.re_orient:
            img_data = img_tio.data
            img_tio.data = img_data.permute(0, 2, 1, 3)
            img_tio.affine = np.array(
                [img_tio.affine[1, :], img_tio.affine[0, :], img_tio.affine[2, :], img_tio.affine[3, :]])
        img_tio_shape = img_tio.data.shape  # tio use lazy loading, so we read image shape from data.shape to force it load image here
        img_tio_spacing = img_tio.spacing
        subject = tio.Subject(
            image=img_tio
        )
        data['subject'] = subject
        # time2 = time.time()
        # print('load image info time cost:',time2-time1)
        return data


# @PIPELINES.register_module()
# class LoadTioImageWithMask:
#     """Load image as torchio subject.
#     """
#
#     def __init__(self, re_orient=True):
#         self.re_orient = re_orient
#
#     def __call__(self, data):
#         # time1 = time.time()
#         data_path = data['data_path']
#         image_fn = data['image_fn']
#         if 'mask' in data.keys():
#             mask_path = data['mask_path']
#             mask_tio = tio.LabelMap(os.path.join(mask_path, image_fn))
#
#         img_tio = tio.ScalarImage(os.path.join(data_path, image_fn))
#
#         # for NIH lymph node dataset covert orientation to PLS+
#         if self.re_orient:
#             img_data = img_tio.data
#             img_tio.data = img_data.permute(0, 2, 1, 3)
#             img_tio.affine = np.array(
#                 [img_tio.affine[1, :], img_tio.affine[0, :], img_tio.affine[2, :], img_tio.affine[3, :]])
#             if 'mask' in data.keys():
#                 mask_data = mask_tio.data
#                 mask_tio.data = mask_data.permute(0, 2, 1, 3)
#                 mask_tio.affine = np.array(
#                     [mask_tio.affine[1, :], mask_tio.affine[0, :], mask_tio.affine[2, :], mask_tio.affine[3, :]])
#         img_tio_shape = img_tio.data.shape  # tio use lazy loading, so we read image shape from data.shape to force it load image here
#         img_tio_spacing = img_tio.spacing
#         meshs = meshgrid3d(img_tio_shape, img_tio_spacing)
#         labels = makelabel(img_tio_shape)
#         if 'mask' in data.keys():
#             subject = tio.Subject(
#                 image=img_tio,
#                 mask=mask_tio,
#                 label_tio_y=tio.ScalarImage(
#                     tensor=meshs[0].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
#                     affine=img_tio.affine),
#                 label_tio_x=tio.ScalarImage(
#                     tensor=meshs[1].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
#                     affine=img_tio.affine),
#                 label_tio_z=tio.ScalarImage(
#                     tensor=meshs[2].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
#                     affine=img_tio.affine),
#                 labels_map=tio.LabelMap(tensor=labels, affine=img_tio.affine)
#                 # labels_map=tio.ScalarImage(tensor=labels, affine=img_tio.affine)
#             )
#         else:
#             subject = tio.Subject(
#                 image=img_tio,
#                 label_tio_y=tio.ScalarImage(
#                     tensor=meshs[0].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
#                     affine=img_tio.affine),
#                 label_tio_x=tio.ScalarImage(
#                     tensor=meshs[1].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
#                     affine=img_tio.affine),
#                 label_tio_z=tio.ScalarImage(
#                     tensor=meshs[2].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
#                     affine=img_tio.affine),
#                 labels_map=tio.LabelMap(tensor=labels, affine=img_tio.affine)
#                 # labels_map=tio.ScalarImage(tensor=labels, affine=img_tio.affine)
#             )
#         data['subject'] = subject
#         return data


@PIPELINES.register_module()
class GeneratePairedImagesInfo:
    def __call__(self, data):
        data1 = {'data_path': data['data_path'], 'image_fn': data['image_fn1']}
        data2 = {'data_path': data['data_path'], 'image_fn': data['image_fn2']}
        data['paired'] = [data['image_fn1'], data['image_fn2']]
        data['data1'] = data1
        data['data2'] = data2
        return data


@PIPELINES.register_module()
class SeperateInfoByImage:
    def __call__(self, data):
        assert 'tag' in data.keys()
        paired = data['paired']
        tag = data['tag']
        anchor = data['anchor']
        mask_path = data['mask_path']
        if data['tag'] == 'im1':
            data = data['data1']
        elif data['tag'] == 'im2':
            data = data['data2']
        else:
            return NotImplementedError
        data['paired'] = paired
        data['tag'] = tag
        data['anchor'] = anchor
        data['mask_path'] = mask_path
        return data


@PIPELINES.register_module()
class LoadTioImage:
    """Load image as torchio subject.
    """

    def __init__(self, re_orient=True, with_mesh=True):
        self.re_orient = re_orient
        self.with_mesh = with_mesh

    def __call__(self, data):
        # time1 = time.time()
        data_path = data['data_path']
        image_fn = data['image_fn']
        img_tio = tio.ScalarImage(os.path.join(data_path, image_fn))
        # for NIH lymph node dataset covert orientation to PLS+
        if self.re_orient:
            img_data = img_tio.data
            img_tio.data = img_data.permute(0, 2, 1, 3)
            img_tio.affine = np.array(
                [img_tio.affine[1, :], img_tio.affine[0, :], img_tio.affine[2, :], img_tio.affine[3, :]])
        img_tio_shape = img_tio.data.shape  # tio use lazy loading, so we read image shape from data.shape to force it load image here
        img_tio_spacing = img_tio.spacing
        if self.with_mesh:
            meshs = meshgrid3d(img_tio_shape, img_tio_spacing)
            labels = makelabel(img_tio_shape)
            subject = tio.Subject(
                image=img_tio,
                label_tio_y=tio.ScalarImage(
                    tensor=meshs[0].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
                    affine=img_tio.affine),
                label_tio_x=tio.ScalarImage(
                    tensor=meshs[1].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
                    affine=img_tio.affine),
                label_tio_z=tio.ScalarImage(
                    tensor=meshs[2].reshape(1, img_tio_shape[1], img_tio_shape[2], img_tio_shape[3]),
                    affine=img_tio.affine),
                labels_map=tio.LabelMap(tensor=labels, affine=img_tio.affine)
                # labels_map=tio.ScalarImage(tensor=labels, affine=img_tio.affine)
            )
        else:
            subject = tio.Subject(
                image=img_tio,
            )
        data['subject'] = subject

        #subject = data["subject"]                # LoadTioImage/LoadTestTioImage の直後など
        orig_affine = subject["image"].affine.copy()
        data["orig_affine"] = orig_affine
        return data


@PIPELINES.register_module()
class ExtraAttrs(object):
    def __init__(self, **attrs):
        self.attrs = attrs

    def __call__(self, data):
        for k, v in self.attrs.items():
            assert k not in data
            data[k] = v
        return data


@PIPELINES.register_module()
class RandomBlur3d():
    def __init__(self, std=(0, 4)):
        self.std = std

    def __call__(self, data):
        subject = data['subject']
        image = subject.image
        randomblur_transform = tio.RandomBlur(std=self.std)
        image = randomblur_transform(image)
        subject.image.data = image.data
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class RandomBiasField():
    def __init__(self, coefficients=0.5, order=3):
        self.coefficients = coefficients
        self.order = order

    def __call__(self, data):
        subject = data['subject']
        image = subject.image
        randombias_transform = tio.RandomBiasField(coefficients=self.coefficients, order=self.order)
        image = randombias_transform(image)
        subject.image.data = image.data
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class RandHistogramShift_block():
    """
    Apply random nonlinear transform to the image's intensity histogram.
    Args:
        num_control_points: number of control points governing the nonlinear intensity mapping.
            a smaller number of control points allows for larger intensity shifts. if two values provided, number of
            control points selecting from range (min_value, max_value).
        prob: probability of histogram shift.
    """

    def __init__(self, num_control_points=(5, 15), prob: float = 0.6) -> None:

        if isinstance(num_control_points, int):
            if num_control_points <= 2:
                raise ValueError("num_control_points should be greater than or equal to 3")
            self.num_control_points = (num_control_points, num_control_points)
        else:
            if len(num_control_points) != 2:
                raise ValueError("num_control points should be a number or a pair of numbers")
            if min(num_control_points) <= 2:
                raise ValueError("num_control_points should be greater than or equal to 3")
            self.num_control_points = (min(num_control_points), max(num_control_points))
        self.prob = prob

    def interp(self, x, xp, fp):
        ns = torch if isinstance(x, torch.Tensor) else np
        if isinstance(x, np.ndarray):
            # approx 2x faster than code below for ndarray
            return np.interp(x, xp, fp)

        m = (fp[1:] - fp[:-1]) / (xp[1:] - xp[:-1])
        b = fp[:-1] - (m * xp[:-1])

        indices = ns.searchsorted(xp.reshape(-1), x.reshape(-1)) - 1
        indices = ns.clip(indices, 0, len(m) - 1)

        f = (m[indices] * x.reshape(-1) + b[indices]).reshape(x.shape)
        f[x < xp[0]] = fp[0]
        f[x > xp[-1]] = fp[-1]
        return f

    def randomize(self, flag, is_mri=False) -> None:
        num_control_point = np.random.randint(self.num_control_points[0], self.num_control_points[1] + 1)
        random_s = np.random.uniform(0.1, 0.5)
        random_e = np.random.uniform(0.6, 0.8)
        if flag == 0:
            if is_mri:
                reference_control_points = np.linspace(0., 1., num_control_point)
            else:
                # reference_control_points = np.linspace(0.17, 0.5, num_control_point)
                # reference_control_points_start = np.linspace(0., 0.17, 5)
                # reference_control_points_end = np.linspace(0.5, 1., 5)
                reference_control_points = np.linspace(random_s, random_e, num_control_point)
                reference_control_points_start = np.linspace(0., random_s, 5)
                reference_control_points_end = np.linspace(random_e, 1., 5)
        else:
            if is_mri:
                reference_control_points = np.linspace(0., 1., num_control_point)
            else:
                # reference_control_points = np.linspace(0.5, 0.67, num_control_point)
                # reference_control_points_start = np.linspace(0., 0.5, 5)
                # reference_control_points_end = np.linspace(0.67, 1., 5)
                reference_control_points = np.linspace(random_s, random_e, num_control_point)
                reference_control_points_start = np.linspace(0., random_s, 5)
                reference_control_points_end = np.linspace(random_e, 1., 5)
        if is_mri:
            self.reference_control_points = reference_control_points
        else:
            self.reference_control_points = np.concatenate(
                [reference_control_points_start[:-1], reference_control_points, reference_control_points_end[1:]])
        self.floating_control_points = np.copy(self.reference_control_points)
        for i in range(1, num_control_point - 1):
            self.floating_control_points[i] = np.random.uniform(
                self.floating_control_points[i - 1], self.floating_control_points[i + 1]
            )

    def __call__(self, data, is_mri=False):
        if np.random.rand() < self.prob:
            img_t = data['subject'].image.data
            img_mask = data['subject'].mask.data
            modality = data['mod']
            if modality == 'mri':
                is_mri = True
            all_parts = img_mask.max()
            if all_parts < 1:
                return data
            img_t_flip = 1 - img_t
            img_min, img_max = img_t.min(), img_t.max()
            img_flip_min, img_flip_max = img_t_flip.min(), img_t_flip.max()
            xps = []
            yps = []
            reference_control_points_scaled_all = []
            floating_control_points_scaled_all = []
            flip_flags = []
            for i in range(all_parts):
                if np.random.rand() < 0.3:
                    flag = 1
                    use_min = img_flip_min
                    use_max = img_flip_max
                else:
                    flag = 0
                    use_min = img_min
                    use_max = img_max
                flip_flags.append(flag)
                self.randomize(flag, is_mri=is_mri)
                xp = torch.tensor(self.reference_control_points, dtype=img_t.dtype)
                yp = torch.tensor(self.floating_control_points, dtype=img_t.dtype)
                xps.append(xp)
                yps.append(yp)

                if np.random.rand() < 0.2:  # contrast strength
                    reference_control_points_scaled = xp * (use_max - use_min) + use_min
                    floating_control_points_scaled = yp * (use_max - use_min) + use_min
                else:
                    reference_control_points_scaled = xp
                    floating_control_points_scaled = yp
                reference_control_points_scaled_all.append(reference_control_points_scaled)
                floating_control_points_scaled_all.append(floating_control_points_scaled)

            img_final = torch.zeros_like(img_t)
            img_final = torch.where(img_mask > 0, img_final, img_t)
            for i in range(all_parts):
                if flip_flags[i] == 0:
                    img_ted = self.interp(img_t, reference_control_points_scaled_all[i],
                                          floating_control_points_scaled_all[i])
                else:
                    img_ted = self.interp(img_t_flip, reference_control_points_scaled_all[i],
                                          floating_control_points_scaled_all[i])
                img_final = torch.where(img_mask == i + 1, img_ted, img_final)
            # import matplotlib.pyplot as plt
            # plt.imshow(img_t[0, :, :, 90], cmap='gray', vmin=0, vmax=1)
            # plt.show()
            data['subject'].image.data = img_final
        return data


@PIPELINES.register_module()
class RandHistogramShift():
    """
    Apply random nonlinear transform to the image's intensity histogram.
    Args:
        num_control_points: number of control points governing the nonlinear intensity mapping.
            a smaller number of control points allows for larger intensity shifts. if two values provided, number of
            control points selecting from range (min_value, max_value).
        prob: probability of histogram shift.
    """

    def __init__(self, num_control_points=(5, 15), prob: float = 0.9) -> None:

        if isinstance(num_control_points, int):
            if num_control_points <= 2:
                raise ValueError("num_control_points should be greater than or equal to 3")
            self.num_control_points = (num_control_points, num_control_points)
        else:
            if len(num_control_points) != 2:
                raise ValueError("num_control points should be a number or a pair of numbers")
            if min(num_control_points) <= 2:
                raise ValueError("num_control_points should be greater than or equal to 3")
            self.num_control_points = (min(num_control_points), max(num_control_points))
        self.prob = prob

    def interp(self, x, xp, fp):
        ns = torch if isinstance(x, torch.Tensor) else np
        if isinstance(x, np.ndarray):
            # approx 2x faster than code below for ndarray
            return np.interp(x, xp, fp)

        m = (fp[1:] - fp[:-1]) / (xp[1:] - xp[:-1])
        b = fp[:-1] - (m * xp[:-1])

        indices = ns.searchsorted(xp.reshape(-1), x.reshape(-1)) - 1
        indices = ns.clip(indices, 0, len(m) - 1)

        f = (m[indices] * x.reshape(-1) + b[indices]).reshape(x.shape)
        f[x < xp[0]] = fp[0]
        f[x > xp[-1]] = fp[-1]
        return f

    def randomize(self) -> None:
        num_control_point = np.random.randint(self.num_control_points[0], self.num_control_points[1] + 1)
        self.reference_control_points = np.linspace(0, 1, num_control_point)
        self.floating_control_points = np.copy(self.reference_control_points)
        for i in range(1, num_control_point - 1):
            self.floating_control_points[i] = np.random.uniform(
                self.floating_control_points[i - 1], self.floating_control_points[i + 1]
            )

    def __call__(self, data):
        if np.random.rand() < self.prob:
            img_t = data['subject'].image.data
            img_mask = data['subject'].mask.data
            self.randomize()
            if self.reference_control_points is None or self.floating_control_points is None:
                raise RuntimeError("please call the `randomize()` function first.")
            if np.random.rand() < 0.3:  # flip intensity
                img_t2 = 1 - img_t
            else:
                img_t2 = img_t

            img_min, img_max = img_t2.min(), img_t2.max()
            xp = torch.tensor(self.reference_control_points, dtype=img_t.dtype)
            yp = torch.tensor(self.floating_control_points, dtype=img_t.dtype)
            if np.random.rand() < 0.3:  # contrast strength
                reference_control_points_scaled = xp * (img_max - img_min) + img_min
                floating_control_points_scaled = yp * (img_max - img_min) + img_min
            else:
                reference_control_points_scaled = xp
                floating_control_points_scaled = yp
            img_ted = self.interp(img_t2, reference_control_points_scaled, floating_control_points_scaled)
            img_t = torch.where(img_mask > 0, img_ted, img_t)
            # import matplotlib.pyplot as plt
            # plt.imshow(img_t[0, :, :, 90], cmap='gray', vmin=0, vmax=1)
            # plt.show()
            data['subject'].image.data = img_t
        return data


@PIPELINES.register_module()
class RandomGamma():
    def __init__(self, log_gamma=(-1, 1)):
        self.log_gamma = log_gamma

    def __call__(self, data):
        subject = data['subject']
        image = subject.image
        randomgamma_transform = tio.RandomGamma(log_gamma=self.log_gamma)
        image = randomgamma_transform(image)
        subject.image.data = image.data
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class RandomNoise3d():
    def __init__(self, std=(0, 0.001)):
        self.std = std

    def __call__(self, data):
        subject = data['subject']
        image = subject.image
        randomnoise_transform = tio.RandomNoise(mean=0, std=self.std)
        image = randomnoise_transform(image)
        subject.image.data = image.data
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class Resample():
    def __init__(self, norm_spacing=(2., 2., 2.), intra_volume=True, crop_artifacts=True, dynamic_spacing=False):
        self.norm_spacing = norm_spacing
        self.intra_volume = intra_volume
        self.crop_artifacts = crop_artifacts
        self.dynamic_spacing = dynamic_spacing

    def __call__(self, data):
        subject = data['subject']
        #print("before resample size is ",subject.shape)
        keys = list(data.keys())
        if 'tag' in keys and self.intra_volume:
            tag = data['tag']
            spacing_matrix = data['spacing_matrix']
            if tag == 'view1':
                spacing = spacing_matrix[0]
            else:
                spacing = spacing_matrix[1]
        elif self.dynamic_spacing:
            spacing = data['resample_spacing']
        else:
            spacing = np.array(self.norm_spacing)
        resample_transform = tio.Resample(target=spacing)
        subject = resample_transform(subject)
        if self.crop_artifacts:
            img_data = subject['image'].data
            crop_flag = 0
            crop_info = np.array(subject.shape[1:]).astype(int)
            if (img_data[0, :, :, -1] == 0).all():
                crop_flag = 1
                # crop_info[-1] = crop_info[-1] - 1
                crop_info[2] = crop_info[2] - 1
            if (img_data[0, :, -1, :] == 0).all():
                crop_flag = 1
                # crop_info[-1] = crop_info[-1] - 1
                crop_info[1] = crop_info[1] - 1
            if (img_data[0, -1, :, :] == 0).all():
                crop_flag = 1
                # crop_info[-1] = crop_info[-1] - 1
                crop_info[0] = crop_info[0] - 1
            if crop_flag == 1:
                crop_transform = Crop_mod([0, crop_info[0], 0, crop_info[1], 0, crop_info[2]])  # y1y2x1x2z1z2
                subject = crop_transform(subject)
        data['subject'] = subject
        #print("after resample size is ",subject.shape)
        return data


import time, os, csv as _csv
from mmdet.datasets.pipelines.compose import Compose  # 内部で t を組むのに使う

@PIPELINES.register_module()
class TimeIt(object):
    """任意の Transform t を1個ラップして経過時間を測る（mmdet 2.x 向け）"""
    def __init__(self, t, name=None, every_n=50, csv_path=None):
        # t は dict でもクラスでもOK。Compose([t]) に任せるのが mmdet 2.x では安全
        self.inner = Compose([t])
        self.name = name or (t.get('type') if isinstance(t, dict) else getattr(t, '__name__', str(t)))
        self.every_n = int(every_n) if every_n else 0
        self.csv_path = csv_path
        self._n = 0

    def __call__(self, results):
        start = time.perf_counter()
        out = self.inner(results)
        dur = time.perf_counter() - start

        td = out.setdefault('_time', {})
        td[self.name] = td.get(self.name, 0.0) + dur

        self._n += 1
        if self.every_n and (self._n % self.every_n == 0) and os.getenv('LOCAL_RANK','0') == '0':
            print(f"[TimeIt pid={os.getpid()}] {self.name}: {dur:.3f}s")

        if self.csv_path:
            try:
                with open(self.csv_path, 'a', newline='') as f:
                    _csv.writer(f).writerow([os.getpid(), self.name, f"{dur:.6f}"])
            except Exception:
                pass
        return out



@PIPELINES.register_module()
class GenerateMeshGrid():
    def __call__(self, data):
        sub = data['subject']
        image = sub.image.data
        y_sub = sub.label_tio_y.data
        x_sub = sub.label_tio_x.data
        z_sub = sub.label_tio_z.data
        pos_mm = torch.cat((y_sub, x_sub, z_sub), axis=0)
        # pos1_mm = pos1_mm.transpose((1, 2, 3, 0))
        sub_valid = sub.labels_map.data
        data['img'] = image.permute(0, 3, 1, 2).contiguous()
        data['meshgrid'] = pos_mm.permute(0, 3, 1, 2).contiguous()
        data['valid'] = sub_valid.permute(0, 3, 1, 2).contiguous()
        data['spacing'] = (sub.image.spacing[2],sub.image.spacing[0],sub.image.spacing[1])
        return data


@PIPELINES.register_module()
class GenerateMetaInfo():
    def __init__(self, is_train=True, with_mask=False):
        self.is_train = is_train
        self.with_mask = with_mask

    def __call__(self, data):
        data['filename'] = data['image_fn']
        keys = list(data.keys())
        if 'tag' in keys and 'crop_matrix_origin' in keys:
            tag = data['tag']
            if tag == 'view1':
                data['crop_info'] = data['crop_matrix_origin'][0:2, :]
            else:
                data['crop_info'] = data['crop_matrix_origin'][2:, :]
        if 'img' not in keys:
            sub = data['subject']
            true_point=data["true_point"]
            image = sub.image.data
            if self.is_train:
                data['img'] = image.permute(0, 3, 1, 2).contiguous()
                data["true_point"] = true_point.permute(2,0,1).contiguous()
                
            else:
                data['img'] = [image.permute(0, 3, 1, 2).contiguous()]
                data["true_point"] = true_point.permute(2,0,1).contiguous()
        if self.with_mask:
            sub = data['subject']
            mask = sub.mask.data
            data['mask'] = mask.permute(0, 3, 1, 2).contiguous()
        data['volume_size'] = data['img'][0].shape

        return data


@PIPELINES.register_module()
class ComputeCorrespond():
    def __init__(self, shape=(96, 96, 24)):
        self.shape = shape

    def __call__(self, data):
        subject = data['subject']
        resize_transform = tio.Resize(self.shape)
        subject = resize_transform(subject)
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class Resize3d():
    def __init__(self, shape=(96, 96, 24)):
        self.shape = shape

    def __call__(self, data):
        subject = data['subject']
        resize_transform = tio.Resize(self.shape)
        subject = resize_transform(subject)
        data['subject'] = subject

        return data




# class Cropz:
#     def __init__(self, x_slice=100, y_slice=100, z_slice=100, margin=10):
#         self.x_slice = x_slice
#         self.y_slice = y_slice
#         self.z_slice = z_slice
#         self.margin = margin

#     def __call__(self, data):
#         import numpy as np
#         import torchio as tio  # TorchIOのSubject/Image前提

#         subject = data['subject']
#         # このコードでは (C, Y, X, Z) として扱う前提（TorchIO実体は (C, W, H, D)）
#         C, Ymax, Xmax, Zmax = subject.image.shape

#         # --- 条件付きランダムCrop（元の仕様を踏襲） ---
#         # crop_info = [y1, y2, x1, x2, z1, z2]
#         crop_info = [0, Ymax, 0, Xmax, 0, Zmax]
#         flag = False

#         if Zmax > self.z_slice + self.margin:
#             seedz = np.random.randint(0, Zmax - self.z_slice + 1)  # +1 で端まで許容
#             crop_info[4] = seedz
#             crop_info[5] = seedz + self.z_slice
#             flag = True

#         if Ymax > self.y_slice + self.margin:
#             seedy = np.random.randint(0, Ymax - self.y_slice + 1)
#             crop_info[0] = seedy
#             crop_info[1] = seedy + self.y_slice
#             flag = True

#         if Xmax > self.x_slice + self.margin:
#             seedx = np.random.randint(0, Xmax - self.x_slice + 1)
#             crop_info[2] = seedx
#             crop_info[3] = seedx + self.x_slice
#             flag = True

#         if flag:
#             crop_info = np.asarray(crop_info, dtype=int)  # y1 y2 x1 x2 z1 z2
#             crop_transform = Crop_mod(crop_info)  # 既存の実装を使用
#             subject = crop_transform(subject)

#         # --- （任意）右/下/奥のみゼロで埋める：既存仕様を維持 ---
#         C, cur_y, cur_x, cur_z = subject.image.shape
#         pad_y = max(0, self.y_slice - cur_y)
#         pad_x = max(0, self.x_slice - cur_x)
#         pad_z = max(0, self.z_slice - cur_z)
#         if pad_y or pad_x or pad_z:
#             # TorchIO Pad は (W_left,W_right,H_top,H_bottom,D_front,D_back)
#             # この前提では X→W, Y→H, Z→D
#             padding = (0, pad_x, 0, pad_y, 0, pad_z)
#             subject = tio.Pad(
#                 padding=padding,
#                 padding_mode=0
#             )(subject)

#         # --- 最終保証：必ず (x_slice, y_slice, z_slice) に矯正 ---
#         # TorchIO CropOrPad は target_shape=(W,H,D) なので (X,Y,Z) を渡す
#         subject = tio.CropOrPad(
#             target_shape=(self.x_slice, self.y_slice, self.z_slice),
#             padding_mode=0
#         )(subject)

#         data['subject'] = subject
#         return data

import numpy as np
import torch.nn.functional as F

@PIPELINES.register_module()
class Cropzx():
    def __init__(self, x_slice=100, y_slice=100, z_slice=100, max_tries=128, require_all_mask_labels=True):
        self.x_slice = x_slice
        self.y_slice = y_slice
        self.z_slice = z_slice
        self.max_tries = max_tries
        self.require_all_mask_labels = require_all_mask_labels

    def __call__(self, data):
        import numpy as np
        import torch

        subject = data['subject']
        shape = subject.image.shape  # (C, Y, X, Z)

        # ---- マスク取得（C次元は潰す）----
        try:
            mask = subject.mask.data
        except Exception:
            # マスクが無ければ通常処理
            mask = None

        if mask is not None:
            if mask.dim() == 4 and mask.shape[0] == 1:
                mask_vol = mask[0]            # (Y, X, Z)
            else:
                mask_vol = mask.squeeze()     # (Y, X, Z) を想定
        else:
            mask_vol = None

        # ---- クロップ情報生成ヘルパ ----
        Y, X, Z = shape[1], shape[2], shape[3]

        def clamp_start(maxlen, slicelen):
            """軸ごとの開始位置サンプリング用（範囲: [0, max(0, maxlen - slicelen)]）"""
            if maxlen <= slicelen:
                return 0
            return np.random.randint(0, maxlen - slicelen + 1)

        def make_crop_info(y1, x1, z1):
            # endはボリューム端でクリップ（小さい軸は後段のPadで補完）
            y2 = min(y1 + self.y_slice, Y)
            x2 = min(x1 + self.x_slice, X)
            z2 = min(z1 + self.z_slice, Z)
            return [int(y1), int(y2), int(x1), int(x2), int(z1), int(z2)]

        def crop_unique_labels(ci):
            if mask_vol is None:
                return set()
            y1, y2, x1, x2, z1, z2 = ci
            m = mask_vol[y1:y2, x1:x2, z1:z2]
            return set(torch.unique(m).to(dtype=torch.int64).tolist())

        # ---- (A) 全ラベルを含むランダムCropのサンプリング ----
        sampled_ci = None
        if self.require_all_mask_labels and (mask_vol is not None):
            present_labels = set(torch.unique(mask_vol).to(dtype=torch.int64).tolist())
            if len(present_labels) > 0:
                need_zero = (0 in present_labels)
                # 背景0は探索制約に使わず、後でチェックだけする
                fg_labels = sorted([int(l) for l in present_labels if l != 0])

                # まずは「前景が存在する」場合だけ強制条件を使う
                if len(fg_labels) > 0:
                    # 事前に各ラベルの全座標（インデックス）を取っておく
                    coords_per_label = {}
                    for l in fg_labels:
                        ys, xs, zs = (mask_vol == l).nonzero(as_tuple=True)
                        if ys.numel() == 0:
                            # ラベルが存在しない（理論上ここには来ないはず）
                            coords_per_label[l] = None
                        else:
                            coords_per_label[l] = (ys, xs, zs)

                    # 最大 max_tries 回、各ラベルから1点ずつサンプリングして
                    # それらを同時に含む開始座標の可行区間を作ってサンプル
                    for _ in range(self.max_tries):
                        # 各前景ラベルからランダムに1ボクセル選ぶ
                        picked = []
                        infeasible = False
                        for l in fg_labels:
                            tup = coords_per_label.get(l, None)
                            if tup is None:
                                infeasible = True
                                break
                            ys, xs, zs = tup
                            idx = np.random.randint(0, ys.numel())
                            picked.append((int(ys[idx]), int(xs[idx]), int(zs[idx])))
                        if infeasible or len(picked) != len(fg_labels):
                            continue

                        # 選んだ点群の各軸のmin/maxをパッチが内包できるか判定
                        ys = [p[0] for p in picked]
                        xs = [p[1] for p in picked]
                        zs = [p[2] for p in picked]
                        y_min, y_max = min(ys), max(ys)
                        x_min, x_max = min(xs), max(xs)
                        z_min, z_max = min(zs), max(zs)

                        # そのスパンがスライスに収まる必要（収まらなければこのサンプルは不可能）
                        if (y_max - y_min + 1) > self.y_slice or \
                           (x_max - x_min + 1) > self.x_slice or \
                           (z_max - z_min + 1) > self.z_slice:
                            continue

                        # 各軸の開始位置の可行区間 [low, high]
                        # high は「min座標」まで、low は「max座標 - slice + 1」から
                        def feasible_interval(min_i, max_i, size_i, S_i):
                            if size_i <= S_i:
                                # 開始は0固定
                                low = 0
                                high = 0
                            else:
                                low = max(0, max_i - S_i + 1)
                                high = min(min_i, size_i - S_i)
                            return low, high

                        y_low, y_high = feasible_interval(y_min, y_max, Y, self.y_slice)
                        x_low, x_high = feasible_interval(x_min, x_max, X, self.x_slice)
                        z_low, z_high = feasible_interval(z_min, z_max, Z, self.z_slice)

                        if (y_low > y_high) or (x_low > x_high) or (z_low > z_high):
                            # 可行区間が無い
                            continue

                        # 区間からランダムサンプリング
                        y1 = np.random.randint(y_low, y_high + 1) if y_low != y_high else y_low
                        x1 = np.random.randint(x_low, x_high + 1) if x_low != x_high else x_low
                        z1 = np.random.randint(z_low, z_high + 1) if z_low != z_high else z_low

                        ci = make_crop_info(y1, x1, z1)
                        uniq = crop_unique_labels(ci)

                        # 全ラベルが入っているかチェック（0は存在すれば必須）
                        must = set(present_labels)
                        if 0 in must:
                            # 0は「結果に0が含まれること」を確認（通常はTrue）
                            if 0 not in uniq:
                                continue
                        if not (must <= uniq):
                            continue

                        sampled_ci = ci
                        break

                # 前景が無い（＝全て0）場合や、上の方法で見つからなかった場合は、
                # ランダムCropを複数回試して「全ラベル入り」を探す
                if sampled_ci is None and len(present_labels) > 0:
                    for _ in range(self.max_tries):
                        y1 = clamp_start(Y, self.y_slice)
                        x1 = clamp_start(X, self.x_slice)
                        z1 = clamp_start(Z, self.z_slice)
                        ci = make_crop_info(y1, x1, z1)
                        uniq = crop_unique_labels(ci)
                        must = set(present_labels)
                        if must <= uniq:
                            sampled_ci = ci
                            break

        # ---- (B) 最終フォールバック（通常のランダムCrop）----
        if sampled_ci is None:
            y1 = clamp_start(Y, self.y_slice)
            x1 = clamp_start(X, self.x_slice)
            z1 = clamp_start(Z, self.z_slice)
            sampled_ci = make_crop_info(y1, x1, z1)

        # ---- クロップの適用 ----
        crop_info = np.array(sampled_ci, dtype=int)  # [y1,y2,x1,x2,z1,z2]
        # 必要なときだけCrop（端一杯なら省略してもOK）
        need_crop = (crop_info[0] > 0 or crop_info[1] < Y or
                     crop_info[2] > 0 or crop_info[3] < X or
                     crop_info[4] > 0 or crop_info[5] < Z)
        if need_crop:
            crop_transform = Crop_mod(crop_info)  # y1y2x1x2z1z2
            subject = crop_transform(subject)

        # ---- パディングで所定サイズに揃える（右側のみ）----
        cur_shape = subject.image.shape  # (C, Y, X, Z)
        pad_y = max(0, self.y_slice - cur_shape[1])
        pad_x = max(0, self.x_slice - cur_shape[2])
        pad_z = max(0, self.z_slice - cur_shape[3])

        if pad_y or pad_x or pad_z:
            try:
                images = subject.get_images_dict().values()
            except Exception:
                images = [subject.image]

            for img in images:
                # F.pad (z_left, z_right, x_left, x_right, y_left, y_right)
                padded = F.pad(img.data,
                               (0, int(pad_z), 0, int(pad_x), 0, int(pad_y)),
                               mode='constant', value=0)
                try:
                    img.set_data(padded)
                except Exception:
                    img.data = padded

        data['subject'] = subject
        return data
from mmdet.datasets.builder import PIPELINES

@PIPELINES.register_module()
class MonaiEfficientCrop3D:
    """
    subject.image: (C, Y, X, Z)
    subject.mask:  (1, Y, X, Z) or (Y, X, Z) を想定
    """
    def __init__(self, x_slice=100, y_slice=100, z_slice=100,
                 require_all_mask_labels=False,  # True なら「全ラベル入り」を軽量に試行
                 pos=1.0, neg=0.0,               # 前景/背景のサンプリング比
                 max_tries=16):                  # 全ラベル時の最大試行
        self.roi = (y_slice, x_slice, z_slice)
        self.require_all = require_all_mask_labels
        self.pos = float(pos)
        self.neg = float(neg)
        self.max_tries = int(max_tries)

        # MONAI transforms（辞書版）
        from monai.transforms import (
            RandCropByPosNegLabeld, RandSpatialCropd, SpatialPadd, Compose
        )
        keys = ["image", "label"]

        self.try_posneg = RandCropByPosNegLabeld(
            keys=keys, label_key="label", spatial_size=self.roi,
            pos=self.pos, neg=self.neg, num_samples=1, image_key="image"
        )
        self.try_random = RandSpatialCropd(keys=keys, roi_size=self.roi, random_center=True, random_size=False)

        # 右パディングで固定サイズへ
        self.pad = SpatialPadd(keys=keys, spatial_size=self.roi, method="end")

        self.compose = Compose  # 後で必要なものだけ組む

    def _to_dict(self, subject):
        import torch
        img = subject.image.data if hasattr(subject.image, "data") else subject.image
        lbl = None
        if hasattr(subject, "mask") and subject.mask is not None:
            lbl = subject.mask.data if hasattr(subject.mask, "data") else subject.mask

        # (Y,X,Z) を (1,Y,X,Z) に昇次
        if lbl is not None and lbl.dim() == 3:
            lbl = lbl.unsqueeze(0)
        # image は (C,Y,X,Z) のまま
        return {"image": img, "label": lbl} if lbl is not None else {"image": img}

    def _from_dict(self, subject, d):
        # image と label を subject に書き戻し（Pad 後のサイズで統一）
        new_img = d["image"]
        subject.image.data = new_img
        if "label" in d and hasattr(subject, "mask") and subject.mask is not None:
            subject.mask.data = d["label"]
        return subject

    def __call__(self, data):
        import torch
        d = self._to_dict(data["subject"])

        has_mask = ("label" in d) and (d["label"] is not None)
        tfms = []

        if has_mask:
            # ---- (A) マスクあり：前景バイアスで高速に1発サンプル
            #      require_all=True の場合だけ、軽量ループで全ラベル入りを探す
            if not self.require_all:
                out = self.try_posneg(d)
                if isinstance(out, list):  # num_samples=1 でも list の場合があるのでケア
                    out = out[0]
            else:
                # 事前に「現存ラベル集合」を取得
                present = torch.unique(d["label"]).to(dtype=torch.int64).tolist()
                must = set(present)
                # 背景0は基本含まれるので特に制約しない
                found = None
                for _ in range(self.max_tries):
                    cand = self.try_posneg(d)
                    cand = cand[0] if isinstance(cand, list) else cand
                    uniq = torch.unique(cand["label"]).to(dtype=torch.int64).tolist()
                    if must.issubset(set(uniq)):
                        found = cand
                        break
                out = found if found is not None else self.try_random(d)
                if isinstance(out, list):
                    out = out[0]
        else:
            # ---- (B) マスクなし：純ランダム Crop
            out = self.try_random(d)
            if isinstance(out, list):
                out = out[0]

        # ---- Pad で (y_slice,x_slice,z_slice) に右詰め
        out = self.pad(out)

        # 書き戻し
        data["subject"] = self._from_dict(data["subject"], out)
        return data


@PIPELINES.register_module()
class Cropz():
    def __init__(self, x_slice=100, y_slice=100, z_slice=100,
                 include_background=True,   # 0 も必ず含めたい場合 True
                 max_trials=0):             # 使わないが互換用
        self.x_slice = x_slice
        self.y_slice = y_slice
        self.z_slice = z_slice
        self.include_background = include_background

    def _choose_axis_window(self, min_a, max_a, dim_size, slice_size, margin_bg=1):
        """
        [min_a, max_a]（両端含む）を必ず覆う長さ slice_size の窓 [start, end)
        を返す。dim_size < slice_size のときは [0, dim_size) を返す。
        返り値: start, end, feasible  （feasible=True なら厳密に覆えている）
        """
        if dim_size <= slice_size:
            return 0, dim_size, True

        span = max_a - min_a + 1
        if span <= slice_size:
            # この範囲なら必ず覆える。背景を入れやすいように margin を優先。
            lo = max(0, max_a - slice_size + 1)        # 覆うための開始下限
            hi = min(min_a, dim_size - slice_size)     # 覆うための開始上限

            # 左側に余白（背景）を入れたい
            start = min(max(min_a - margin_bg, lo), hi)
            # 左が無理なら右側に余白
            if start == lo and min_a == 0 and max_a < dim_size - 1:
                start = min(max(max_a - slice_size + 1 - margin_bg, lo), hi)

            end = start + slice_size
            return int(start), int(end), True
        else:
            # 物理的に覆えない（1パッチに全クラスは理論的に不可）
            center = (min_a + max_a) // 2
            start = max(0, min(center - slice_size // 2, dim_size - slice_size))
            end = start + slice_size
            return int(start), int(end), False

    def __call__(self, data):
        import numpy as np
        import torch
        import torch.nn.functional as F

        subject = data['subject']
        shape = subject.image.shape  # (C, Y, X, Z)

        # ── マスク取得（C,Y,X,Z か (Y,X,Z) を想定） ───────────────────────────
        mask = subject.mask.data
        if mask.dim() == 4:
            mask3d = mask[0]       # (Y,X,Z)
        elif mask.dim() == 3:
            mask3d = mask
        else:
            raise ValueError("mask tensor shape should be (C,Y,X,Z) or (Y,X,Z)")

        ydim, xdim, zdim = mask3d.shape

        uniq = torch.unique(mask3d).tolist()
        uniq_set = set(int(u) for u in uniq)

        # 背景0は「必ず含める」対象だが、BBox 計算からは除外する（でないと全域になる）
        pos_labels = [u for u in uniq_set if u != 0]
        require_bg = self.include_background and (0 in uniq_set)

        # 正例が全く無い（= 全て0）の場合は従来のランダム＆パディングでOK
        if len(pos_labels) == 0:
            # 既存の安全ランダムクロップ（>= 判定）
            crop_info = [0, ydim, 0, xdim, 0, zdim]
            flag = False

            if zdim >= self.z_slice:
                max_start = zdim - self.z_slice
                seedz = 0 if max_start == 0 else np.random.randint(0, max_start + 1)
                crop_info[4] = seedz
                crop_info[5] = seedz + self.z_slice
                flag = True
            if ydim >= self.y_slice:
                max_start = ydim - self.y_slice
                seedy = 0 if max_start == 0 else np.random.randint(0, max_start + 1)
                crop_info[0] = seedy
                crop_info[1] = seedy + self.y_slice
                flag = True
            if xdim >= self.x_slice:
                max_start = xdim - self.x_slice
                seedx = 0 if max_start == 0 else np.random.randint(0, max_start + 1)
                crop_info[2] = seedx
                crop_info[3] = seedx + self.x_slice
                flag = True

            if flag:
                crop_info = np.array(crop_info).astype(int)
                crop_transform = Crop_mod(crop_info)  # y1y2x1x2z1z2
                subject = crop_transform(subject)

            # パディング（従来通り）
            cur_shape = subject.image.shape
            pad_y = max(0, self.y_slice - cur_shape[1])
            pad_x = max(0, self.x_slice - cur_shape[2])
            pad_z = max(0, self.z_slice - cur_shape[3])

            if pad_y or pad_x or pad_z:
                try:
                    images = subject.get_images_dict().values()
                except Exception:
                    images = [subject.image]

# class Cropz():
#     def __init__(self, x_slice=100, y_slice=100, z_slice=100,margin=10):
#         self.x_slice = x_slice
#         self.y_slice = y_slice
#         self.z_slice = z_slice
#         self.margin = margin

#     def __call__(self, data):
#         import numpy as np
#         import torchio as tio  # TorchIOのSubject/Image前提

#         subject = data['subject']
#         shape = subject.image.shape  # TorchIOは (C, W, H, D) だが、このコードでは [1]=Y, [2]=X, [3]=Z として扱ってきた前提に合わせる。:contentReference[oaicite:0]{index=0}

#         # --- 可能ならランダムCrop（元の実装） ---
#         flag = False
#         # crop_info = [y1, y2, x1, x2, z1, z2]
#         crop_info = [0, shape[1], 0, shape[2], 0, shape[3]]

#         if shape[3] > self.z_slice + self.margin:
#             seedz = np.random.randint(0, shape[3] - self.z_slice - 1)
#             crop_info[4] = seedz
#             crop_info[5] = seedz + self.z_slice
#             flag = True
#         if shape[1] > self.y_slice + self.margin:
#             seedy = np.random.randint(0, shape[1] - self.y_slice - 1)
#             crop_info[0] = seedy
#             crop_info[1] = seedy + self.y_slice
#             flag = True
#         if shape[2] > self.x_slice + self.margin:
#             seedx = np.random.randint(0, shape[2] - self.x_slice - 1)
#             crop_info[2] = seedx
#             crop_info[3] = seedx + self.x_slice
#             flag = True

#         if flag:
#             crop_info = np.array(crop_info).astype(int)  # y1 y2 x1 x2 z1 z2
#             crop_transform = Crop_mod(crop_info)
#             subject = crop_transform(subject)

#         # --- ここから不足分を0パディングして必ず目標サイズにそろえる ---
#         # TorchIOのPadは (W,H,D) それぞれ (左,右,上,下,前,後) の並びで指定する。:contentReference[oaicite:1]{index=1}
#         C, cur_y, cur_x, cur_z = subject.image.shape  # 既存の軸扱いに合わせて取得
#         # 目標サイズとの差分（足りない分だけ右・下・奥に埋める）
#         pad_y = max(0, self.y_slice - cur_y)
#         pad_x = max(0, self.x_slice - cur_x)
#         pad_z = max(0, self.z_slice - cur_z)

#         if pad_y or pad_x or pad_z:
#             # TorchIOのPadは (W,H,D) 基準なので X→W, Y→H, Z→D にマッピング
#             padding = (0, pad_x, 0, pad_y, 0, pad_z)  # (W_left,W_right,H_top,H_bottom,D_front,D_back)
#             subject = tio.Pad(padding=padding, padding_mode=0)(subject)

#         # メタ更新
#         data['subject'] = subject
#         return data
# @PIPELINES.register_module()
# class Cropz():
#     def __init__(self, x_slice=100, y_slice=100, z_slice=100):
#         self.x_slice = x_slice
#         self.y_slice = y_slice
#         self.z_slice = z_slice

#     def __call__(self, data):
#         subject = data['subject']
#         shape = subject.image.shape
#         flag = False
#         crop_info = [0, shape[1],
#                      0, shape[2],
#                      0, shape[3]]
#         if shape[3] > self.z_slice + 10:
#             seedz = np.random.randint(0, shape[3] - self.z_slice - 1)
#             crop_info[4] = seedz
#             crop_info[5] = seedz + self.z_slice
#             flag = True
#         if shape[1] > self.y_slice + 10:
#             seedy = np.random.randint(0, shape[1] - self.y_slice - 1)
#             crop_info[0] = seedy
#             crop_info[1] = seedy + self.y_slice
#             flag = True
#         if shape[2] > self.x_slice + 10:
#             seedx = np.random.randint(0, shape[2] - self.x_slice - 1)
#             crop_info[2] = seedx
#             crop_info[3] = seedx + self.x_slice
#             flag = True
#         if flag:
#             crop_info = np.array(crop_info).astype(int)
#             crop_transform = Crop_mod(crop_info)  # y1y2x1x2z1z2
#             subject = crop_transform(subject)
#             data['subject'] = subject

#         # 追加：最終的に必ず (y, x, z) = (self.y_slice, self.x_slice, self.z_slice) に揃える
#          # TorchIOのCropOrPadは不足分はパディング、超過分は中央からクロップします

#         # ★追加：TorchIOが要求する「同一空間」へ正規化（origin/spacing/direction/shapeを揃える）
#         #   1) RAS+ へ正規化, 2) 'image' を基準に他の画像（例：mask）をリサンプリング
#         # 1) RAS+ へ正規化  2) 'image' 空間へリサンプリング  3) 残る微小差をアフィン強制コピー
#         subject = tio.ToCanonical()(subject)              # 推奨: 空間の正規化（RAS+）。:contentReference[oaicite:3]{index=3}
#         subject = tio.Resample(target='image')(subject)   # 画像・マスクを 'image' の空間へ。:contentReference[oaicite:4]{index=4}
#         subject = tio.CopyAffine(target='image')(subject) # origin 等の微小差を強制的に一致。:contentReference[oaicite:5]{index=5}
#         # 4) どのデータでも必ず同じ体積サイズへ（不足はPad、過剰は中心Crop）
#         # ★追加：最終的に必ず (y, x, z) = (self.y_slice, self.x_slice, self.z_slice) に揃える
        
#         target_shape = (self.y_slice, self.x_slice, self.z_slice)  # (W, H, D)順
#         subject = tio.CropOrPad(target_shape)(subject)
#         data['subject'] = subject
#         return data


@PIPELINES.register_module()
class CropBackground():
    def __init__(self, thres=-500, by_mask=False):
        self.thres = thres
        self.by_mask = by_mask

    def __call__(self, data):
        subject = data['subject']
        img = subject.image.data
        if not self.by_mask:
            # img = img[:,:,:,:-1] # tio resample may generate allzero slice at the end
            mask = img > self.thres
        else:
            mask = subject['body_mask'].data
        foreground_region = torch.where(mask == 1)
        crop_info = (foreground_region[1].min(), foreground_region[1].max(),
                     foreground_region[2].min(), foreground_region[2].max(),
                     foreground_region[3].min(),
                     foreground_region[3].max())

        crop_info = np.array(crop_info).astype(int)
        crop_transform = Crop_mod(crop_info)  # y1y2x1x2z1z2
        subject = crop_transform(subject)
        data['subject'] = subject
        data['crop_info'] = crop_info
        return data


@PIPELINES.register_module()
class RandomCrop3d():
    def __init__(self, thres=0.99, min_z=18, max_z=32):
        self.thres = thres
        self.min_z = min_z
        self.max_z = max_z

    def __call__(self, data):
        subject = data['subject']
        img_shape = subject.image.shape
        p = np.random.uniform(0, 1)
        z_use = np.random.randint(self.min_z, self.max_z)
        if p < self.thres and (img_shape[3] - z_use - 1) > 0:
            seed = np.random.randint(0, img_shape[3] - z_use - 1)
            crop_info = np.array([0, img_shape[1], 0, img_shape[2], seed, seed + z_use])
            crop_transform = Crop_mod(crop_info)  # y1y2x1x2z1z2
            subject = crop_transform(subject)
            data['subject'] = subject
        return data


@PIPELINES.register_module()
class Crop():
    def __init__(self, switch='origin', by_view=True, fix_size=(96, 96, 32)):
        self.switch = switch
        self.fix_size = fix_size
        self.by_view = by_view
        assert self.switch in ['origin', 'fix']

    def __call__(self, data):
        # time1 = time.time()
        subject = data['subject']
        if 'crop_matrix_origin' in data.keys():
            crop_matrix_origin = data['crop_matrix_origin']
        if 'tag' in data.keys():
            tag = data['tag']
            if tag == 'view1':
                view = 0
            else:
                view = 2
        if self.switch == 'origin':
            if self.by_view:
                crop_info = (crop_matrix_origin[view][0],
                             crop_matrix_origin[view + 1][0],
                             crop_matrix_origin[view][1],
                             crop_matrix_origin[view + 1][1],
                             crop_matrix_origin[view][2],
                             crop_matrix_origin[view + 1][2])
            else:
                crop_info = (crop_matrix_origin[0][0],
                             crop_matrix_origin[1][0],
                             crop_matrix_origin[0][1],
                             crop_matrix_origin[1][1],
                             crop_matrix_origin[0][2],
                             crop_matrix_origin[1][2])
        else:
            subject_shape = subject.shape[1:]
            assert subject_shape >= self.fix_size, print(data['image_fn'])

            crop_info = (int(subject_shape[0] / 2) - self.fix_size[0] / 2,
                         int(subject_shape[0] / 2) + self.fix_size[0] / 2,
                         int(subject_shape[1] / 2) - self.fix_size[1] / 2,
                         int(subject_shape[1] / 2) + self.fix_size[1] / 2,
                         int(subject_shape[2] / 2) - self.fix_size[2] / 2,
                         int(subject_shape[2] / 2) + self.fix_size[2] / 2)
        crop_info = np.array(crop_info).astype(int)
        crop_transform = Crop_mod(crop_info)  # y1y2x1x2z1z2
        subject = crop_transform(subject)
        data['subject'] = subject
        return data

    
import numpy as np

@PIPELINES.register_module()
class Crop_v2():
    """
    前景（mask>0）を必ず含み、かつ最小限の背景も含むようにクロップする版。
    - fg_only=True: 前景BBを基準に fixed size の窓を置く
    - ensure_bg=True: パッチ内に背景ボクセルを最低 min_bg_voxels 個は含むよう微調整
    - mask が無い/前景ゼロのときは従来ロジックでフォールバック
    形状: subject.shape == (C, Y, X, Z), Crop_mod は (y1,y2,x1,x2,z1,z2)
    """
    def __init__(
        self,
        switch='origin',            # 'origin' or 'fix'
        by_view=True,
        fix_size=(96, 96, 32),
        fg_only=True,
        mask_key='mask',
        margin=(0, 0, 0),
        random_center=True,
        min_fg_voxels=1,
        # 追加: 背景も確保するための設定
        ensure_bg=True,
        min_bg_voxels=64,
        bg_margin=(8, 8, 4),
        max_adjust_iters=8,
    ):
        self.switch = switch
        self.fix_size = tuple(int(v) for v in fix_size)
        self.by_view = by_view
        self.fg_only = fg_only
        self.mask_key = mask_key
        self.margin = tuple(int(v) for v in margin)
        self.random_center = random_center
        self.min_fg_voxels = int(min_fg_voxels)
        print("AHdhgsagghjhfjsd")
        # 背景確保
        self.ensure_bg = ensure_bg
        self.min_bg_voxels = int(min_bg_voxels if min_bg_voxels > 0 else 1)
        self.min_bg_voxels = int(min_bg_voxels)  # 前景の閾値
        self.min_bg_voxels = int(min_bg_voxels)  # (保持: 互換)
        self.min_bg_voxels_bg = int(min_bg_voxels)  # (互換保持)
        self.min_bg_voxels = int(min_bg_voxels)  # 念のため
        self.min_bg_voxels_bg = int(min_bg_voxels)  # 念のため
        self.min_bg_voxels = int(min_bg_voxels)
        self.min_bg_voxels_bg = int(min_bg_voxels)

        self.min_bg_voxels = int(min_bg_voxels)  # typo対策で重ねて明示
        self.min_bg_voxels_bg = int(min_bg_voxels)

        self.min_bg_voxels = int(min_bg_voxels)
        self.bg_margin = tuple(int(v) for v in bg_margin)
        self.max_adjust_iters = int(max_adjust_iters)

        assert self.switch in ['origin', 'fix']

    def __call__(self, data):
        subject = data['subject']
        print("subject shape is　",subject.shape)
        # 1) 前景クロップを試みる
        crop_info = None
        mask = None
        if self.fg_only:
            mask = self._extract_mask(data, subject)
            if mask is not None:
                crop_info = self._crop_info_from_mask(
                    mask_bool=(mask > 0),
                    vol_shape=subject.shape[1:],  # (Y,X,Z)
                    fix_size=self.fix_size,
                    margin=self.margin,
                    random_center=self.random_center,
                    min_fg_voxels=self.min_fg_voxels,
                    ensure_bg=self.ensure_bg,
                    min_bg_voxels=self.min_bg_voxels_bg if hasattr(self, 'min_bg_voxels_bg') else 64,
                    bg_margin=self.bg_margin,
                    max_adjust_iters=self.max_adjust_iters
                )

        # 2) フォールバック（従来ロジック）
        if crop_info is None:
            crop_info = self._fallback_crop_info(data, subject)

        # ---- 既存の crop_matrix_origin を「元の形・dtypeのまま」更新（in-place）----
        y1, y2, x1, x2, z1, z2 = [int(v) for v in crop_info]
        if 'crop_matrix_origin' in data:
            cmo = data['crop_matrix_origin']
            # 整数dtypeを強制（float混入を避ける）
            if not np.issubdtype(cmo.dtype, np.integer):
                cmo = cmo.astype(np.int64, copy=False)
            if self.by_view and cmo.shape == (4, 3):
                tag = data.get('tag', 'view1')
                view = 0 if tag == 'view1' else 2
                cmo[view,     0] = y1; cmo[view,     1] = x1; cmo[view,     2] = z1  # min
                cmo[view + 1, 0] = y2; cmo[view + 1, 1] = x2; cmo[view + 1, 2] = z2  # max
            elif (not self.by_view) and cmo.shape == (2, 3):
                cmo[0, 0] = y1; cmo[0, 1] = x1; cmo[0, 2] = z1  # min
                cmo[1, 0] = y2; cmo[1, 1] = x2; cmo[1, 2] = z2  # max
            data['crop_matrix_origin'] = cmo

        # 3) 実際のクロップ
        # 3) 実際のクロップ
        crop_info_arr = np.array([y1, y2, x1, x2, z1, z2], dtype=int)
        subject = Crop_mod(crop_info_arr)(subject)
        if isinstance(subject.image.data, torch.Tensor) and not subject.image.data.is_contiguous():
            subject.image.data = subject.image.data.contiguous()
        # ここで連続化（NumPy / Torch 両対応）
        #subject = subject.contiguous()
        data['subject'] = subject
        return data


    # ------------------ helpers ------------------ #

    def _extract_mask(self, data, subject):
        """
        data もしくは subject からマスク配列を取り出して numpy (Y,X,Z) に整形。
        見つからなければ None。
        """
        m = None
        if self.mask_key in data:
            m = data[self.mask_key]
        elif isinstance(subject, dict) and 'mask' in subject:
            m = subject['mask']
        elif hasattr(subject, 'mask'):
            m = getattr(subject, 'mask')

        if m is None:
            return None

        # torch / numpy 両対応
        try:
            import torch
            if isinstance(m, torch.Tensor):
                m = m.detach().cpu().numpy()
        except Exception:
            pass

        m = np.asarray(m)
        # 形状整形: (C,Y,X,Z) -> (Y,X,Z)
        if m.ndim == 4:
            m = m.max(axis=0)  # 複数チャネルなら最大値（どれか前景）
        elif m.ndim != 3:
            return None
        return m

    def _crop_info_from_mask(
        self, mask_bool, vol_shape, fix_size, margin, random_center,
        min_fg_voxels, ensure_bg, min_bg_voxels, bg_margin, max_adjust_iters
    ):
        """
        前景マスクから (y1,y2,x1,x2,z1,z2) を計算。
        fix_size を満たすようにBB内/周辺で中心を選び、境界はクリップ。
        ensure_bg=True の場合、パッチ内に背景を最低 min_bg_voxels 個含むように微調整。
        """
        if mask_bool.sum() < min_fg_voxels:
            return None

        ys, xs, zs = np.where(mask_bool)
        if ys.size == 0:
            return None

        y1, y2 = ys.min(), ys.max() + 1
        x1, x2 = xs.min(), xs.max() + 1
        z1, z2 = zs.min(), zs.max() + 1

        # margin で前景BBを少し拡張
        y1 = max(0, y1 - margin[0]); y2 = min(vol_shape[0], y2 + margin[0])
        x1 = max(0, x1 - margin[1]); x2 = min(vol_shape[1], x2 + margin[1])
        z1 = max(0, z1 - margin[2]); z2 = min(vol_shape[2], z2 + margin[2])

        fy, fx, fz = fix_size

        # 固定サイズで切るモード
        if self.switch == 'fix' or all(v > 0 for v in (fy, fx, fz)):
            # 前景BB内で fix_size が成立する中心の許容範囲
            cy_min = y1 + fy // 2
            cy_max = y2 - (fy - fy // 2)
            cx_min = x1 + fx // 2
            cx_max = x2 - (fx - fx // 2)
            cz_min = z1 + fz // 2
            cz_max = z2 - (fz - fz // 2)

            def _choose(cmin, cmax, fallback):
                if cmin <= cmax:
                    return np.random.randint(cmin, cmax + 1) if random_center else (cmin + cmax) // 2
                else:
                    return fallback  # BBがfix_size未満のとき

            cy = _choose(cy_min, cy_max, (y1 + y2) // 2)
            cx = _choose(cx_min, cx_max, (x1 + x2) // 2)
            cz = _choose(cz_min, cz_max, (z1 + z2) // 2)

            # 左右端を決定
            y1c = cy - fy // 2; y2c = y1c + fy
            x1c = cx - fx // 2; x2c = x1c + fx
            z1c = cz - fz // 2; z2c = z1c + fz

            # 画像外にはみ出したら詰める
            y1c, y2c = self._fit_interval(y1c, y2c, vol_shape[0], fy)
            x1c, x2c = self._fit_interval(x1c, x2c, vol_shape[1], fx)
            z1c, z2c = self._fit_interval(z1c, z2c, vol_shape[2], fz)

            if ensure_bg:
                # まず margin を足して背景を取り込みやすく（必要なら再フィット）
                y1c = max(0, y1c - bg_margin[0]); y2c = min(vol_shape[0], y2c + bg_margin[0])
                x1c = max(0, x1c - bg_margin[1]); x2c = min(vol_shape[1], x2c + bg_margin[1])
                z1c = max(0, z1c - bg_margin[2]); z2c = min(vol_shape[2], z2c + bg_margin[2])

                y1c, y2c = self._fit_interval(y1c, y2c, vol_shape[0], fy)
                x1c, x2c = self._fit_interval(x1c, x2c, vol_shape[1], fx)
                z1c, z2c = self._fit_interval(z1c, z2c, vol_shape[2], fz)

                # 背景が一定数入るまでランダムシフト（上限あり）
                it = 0
                best = (y1c, y2c, x1c, x2c, z1c, z2c)  # 退避
                while it < max_adjust_iters:
                    mp = mask_bool[y1c:y2c, x1c:x2c, z1c:z2c]
                    fg = int((mp > 0).sum())
                    bg = int((mp == 0).sum())
            
                    # 目標: 背景も一定数、かつ前景も最低限残す
                    if bg >= min_bg_voxels and fg >= min_fg_voxels:
                        break
            
                    # 候補シフトを作って「改善したら採用」方式にする
                    dy = np.random.randint(-bg_margin[0], bg_margin[0] + 1) if bg_margin[0] > 0 else 0
                    dx = np.random.randint(-bg_margin[1], bg_margin[1] + 1) if bg_margin[1] > 0 else 0
                    dz = np.random.randint(-bg_margin[2], bg_margin[2] + 1) if bg_margin[2] > 0 else 0
            
                    y1p, y2p = self._fit_interval(y1c + dy, y2c + dy, vol_shape[0], fy)
                    x1p, x2p = self._fit_interval(x1c + dx, x2c + dx, vol_shape[1], fx)
                    z1p, z2p = self._fit_interval(z1c + dz, z2c + dz, vol_shape[2], fz)
            
                    mp2 = mask_bool[y1p:y2p, x1p:x2p, z1p:z2p]
                    fg2 = int((mp2 > 0).sum())
                    bg2 = int((mp2 == 0).sum())
            
                    # 前景が消える候補は捨てる
                    if fg2 >= min_fg_voxels and bg2 >= bg:
                        y1c, y2c, x1c, x2c, z1c, z2c = y1p, y2p, x1p, x2p, z1p, z2p
                        best = (y1c, y2c, x1c, x2c, z1c, z2c)
            
                    it += 1
            
                # 念のため最終チェック。前景が無ければ初期位置（best）に戻す
                mp_final = mask_bool[y1c:y2c, x1c:x2c, z1c:z2c]
                if (mp_final > 0).sum() < min_fg_voxels:
                    y1c, y2c, x1c, x2c, z1c, z2c = best

            return (int(y1c), int(y2c), int(x1c), int(x2c), int(z1c), int(z2c))

        # 可変サイズ（BB）で切る
        return (int(y1), int(y2), int(x1), int(x2), int(z1), int(z2))

    def _fit_interval(self, a, b, upper, length):
        """[a,b) を [0,upper] に収めつつ長さを length に保つ"""
        if a < 0:
            a = 0; b = length
        if b > upper:
            b = upper; a = upper - length
        a = max(0, a); b = min(upper, b)
        # 万一 upper < length の場合は全域
        if b - a != length:
            a = 0; b = min(upper, length)
        return a, b

    def _fallback_crop_info(self, data, subject):
        """従来ロジック（crop_matrix_origin/by_view or 画像中心 fix）"""
        crop_matrix_origin = data.get('crop_matrix_origin', None)
        view = 0
        if 'tag' in data:
            view = 0 if data['tag'] == 'view1' else 2

        if self.switch == 'origin' and crop_matrix_origin is not None:
            if self.by_view and crop_matrix_origin.shape == (4, 3):
                return (int(crop_matrix_origin[view][0]),
                        int(crop_matrix_origin[view + 1][0]),
                        int(crop_matrix_origin[view][1]),
                        int(crop_matrix_origin[view + 1][1]),
                        int(crop_matrix_origin[view][2]),
                        int(crop_matrix_origin[view + 1][2]))
            elif (not self.by_view) and crop_matrix_origin.shape == (2, 3):
                return (int(crop_matrix_origin[0][0]),
                        int(crop_matrix_origin[1][0]),
                        int(crop_matrix_origin[0][1]),
                        int(crop_matrix_origin[1][1]),
                        int(crop_matrix_origin[0][2]),
                        int(crop_matrix_origin[1][2]))

        # 画像中心 fix
        sy, sx, sz = subject.shape[1:]
        fy, fx, fz = self.fix_size
        fy = min(fy, sy); fx = min(fx, sx); fz = min(fz, sz)

        cy, cx, cz = sy // 2, sx // 2, sz // 2
        y1 = cy - fy // 2; y2 = y1 + fy
        x1 = cx - fx // 2; x2 = x1 + fx
        z1 = cz - fz // 2; z2 = z1 + fz

        y1, y2 = self._fit_interval(y1, y2, sy, fy)
        x1, x2 = self._fit_interval(x1, x2, sx, fx)
        z1, z2 = self._fit_interval(z1, z2, sz, fz)
        return (int(y1), int(y2), int(x1), int(x2), int(z1), int(z2))


@PIPELINES.register_module()
class RandomAffine3d():
    def __init__(self, scales=0, degrees=(-10, 10, -10, 10, -10, 10), translation=0):
        self.scales = scales
        self.degrees = degrees
        self.translation = translation

    def __call__(self, data):
        subject = data['subject']
        random_affine_transform = tio.RandomAffine(scales=self.scales, degrees=self.degrees,
                                                   translation=self.translation)
        subject = random_affine_transform(subject)
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class DynamicRescaleIntensity():
    def __init__(self, out_min_max=(0, 255), bias=50):
        self.out_min_max = out_min_max
        self.bias = bias

    def __call__(self, data):
        subject = data['subject']
        img = subject.image.data.type(torch.FloatTensor)
        img_numpy = img.numpy()
        # in_min_max = torch.quantile(img.type(torch.FloatTensor), torch.tensor([0.05,0.99])) # torch quantile like np.quantile not np.percentail
        in_min_max = np.percentile(img_numpy, (0.2, 99.8))
        if in_min_max[1] < 1:  # we found for some normalized MR, we should not re-normalize the intensity
            in_min_max[1] = 1
        img[img < in_min_max[0]] = in_min_max[0]
        img[img > in_min_max[1]] = in_min_max[1]
        subject.image.data = img
        rescale_transform = tio.RescaleIntensity(out_min_max=self.out_min_max,
                                                 in_min_max=(int(in_min_max[0]), int(in_min_max[1])))
        image = rescale_transform(subject.image)
        subject.image.data = image.data - self.bias
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class RescaleIntensity_modality():
    def __init__(self, out_min_max=(0, 255), in_min_max=(-1024, 3071), bias=50):
        self.out_min_max = out_min_max
        self.in_min_max = in_min_max
        self.bias = bias

    def __call__(self, data):
        subject = data['subject']
        modality = data['mod']
        img = subject.image.data.type(torch.FloatTensor)
        img_numpy = img.numpy()
        if modality == 'ct':
            img[img < self.in_min_max[0]] = self.in_min_max[0]
            img[img > self.in_min_max[1]] = self.in_min_max[1]
            subject.image.data = img
            rescale_transform = tio.RescaleIntensity(out_min_max=self.out_min_max, in_min_max=self.in_min_max)

        elif modality == 'mri':
            in_min_max = np.percentile(img_numpy, (0.2, 99.8))
            img[img < in_min_max[0]] = in_min_max[0]
            img[img > in_min_max[1]] = in_min_max[1]
            subject.image.data = img
            rescale_transform = tio.RescaleIntensity(out_min_max=self.out_min_max,
                                                     in_min_max=(int(in_min_max[0]), int(in_min_max[1])))
        image = rescale_transform(subject.image)
        subject.image.data = image.data - self.bias
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class RescaleIntensity():
    def __init__(self, out_min_max=(0, 255), in_min_max=(-1024, 3071), bias=50):
        self.out_min_max = out_min_max
        self.in_min_max = in_min_max
        self.bias = bias

    def __call__(self, data):
        subject = data['subject']
        img = subject.image.data
        img[img < self.in_min_max[0]] = self.in_min_max[0]
        img[img > self.in_min_max[1]] = self.in_min_max[1]
        subject.image.data = img
        rescale_transform = tio.RescaleIntensity(out_min_max=self.out_min_max, in_min_max=self.in_min_max)
        image = rescale_transform(subject.image)
        subject.image.data = image.data - self.bias
        data['subject'] = subject
        return data


@PIPELINES.register_module()
class ComputeAugParam_sample():
    def __init__(self, scale=(0.8, 1.2), standard_spacing=(2., 2., 2.), patch_size=(96, 96, 32)):
        self.scale = scale
        self.standard_spacing = standard_spacing
        self.patch_size = patch_size
        # self.sample = sample

    def __call__(self, data):
        if 'anno' in data.keys():
            sample = True
        else:
            sample = False
        if 'mask' in data['subject'].keys():
            sample_by_mask = True
        else:
            sample_by_mask = False
        view1_scale = np.random.uniform(self.scale[0], self.scale[1])
        view2_scale = np.random.uniform(self.scale[0], self.scale[1])
        # view2_scale = view1_scale
        origin_spacing = data['subject'].image.spacing
        origin_size = data['subject'].image.shape
        # print(origin_size)
        standard_size = [np.floor(origin_spacing[0] / self.standard_spacing[0] * origin_size[1]).astype(int),
                         np.floor(origin_spacing[1] / self.standard_spacing[1] * origin_size[2]).astype(int),
                         np.floor(origin_spacing[2] / self.standard_spacing[2] * origin_size[3]).astype(int)]

 
        
        view1_patch_size = np.ceil(np.array(self.patch_size) * view1_scale).astype(int)  # y,x,z
        view2_patch_size = np.ceil(np.array(self.patch_size) * view2_scale).astype(int)
        affine_standard_to_origin = np.array([self.standard_spacing[0] / origin_spacing[0], 0, 0, 0,
                                              0, self.standard_spacing[1] / origin_spacing[1], 0, 0,
                                              0, 0, self.standard_spacing[2] / origin_spacing[2], 0,
                                              0, 0, 0, 1]).reshape(4, 4).transpose()
        view1_crop_size = np.ceil(view1_patch_size * 1.05).astype(int)
        view2_crop_size = np.ceil(view2_patch_size * 1.05).astype(int)
        margin_x = 1
        margin_y = 1
        margin_z = 1
        rangex_min = margin_x
        rangex_max = standard_size[1] - margin_x
        rangey_min = margin_y
        rangey_max = standard_size[0] - margin_y
        rangez_min = margin_z
        rangez_max = standard_size[2] - margin_z

        

        
        p_intersect = np.random.rand(1)
        if p_intersect <= 0.2:
            view1_left_up = (np.random.randint(rangey_min, rangey_max - view1_crop_size[0]),
                             np.random.randint(rangex_min, rangex_max - view1_crop_size[1]),
                             np.random.randint(rangez_min, rangez_max - view1_crop_size[2]))
            view1_left_up = np.asarray(view1_left_up)
            view2_left_up = (np.random.randint(rangey_min, rangey_max - view2_crop_size[0]),
                             np.random.randint(rangex_min, rangex_max - view2_crop_size[1]),
                             np.random.randint(rangez_min, rangez_max - view2_crop_size[2]))
            view2_left_up = np.asarray(view2_left_up)
        else:
            if sample == True:
                crop_info = data['crop_info']
                p_sample = np.random.rand(1)
                anno = data['anno']
                anno_cropped = {}
                for key in anno.keys():
                    anno_cropped[int((key - crop_info[4]) * origin_spacing[0] / self.standard_spacing[0])] = []
                    for bbx in anno[key]:
                        bbx_tmp = np.array(bbx)
                        bbx_tmp = bbx_tmp - [crop_info[2], crop_info[0]] * 2
                        bbx_tmp = bbx_tmp * ([origin_spacing[1] / self.standard_spacing[1],
                                              origin_spacing[0] / self.standard_spacing[0]] * 2)
                        anno_cropped[int((key - crop_info[4]) * origin_spacing[0] / self.standard_spacing[0])].append(
                            bbx_tmp.tolist())

                zs = list(anno_cropped.keys())
                zs = [z for z in zs if z > 1 and z < standard_size[2] - 1]
                seed_ind = np.random.randint(0, zs.__len__())
                boxes_len = anno_cropped[zs[seed_ind]].__len__()
                box_ind = np.random.randint(0, boxes_len)
            else:
                p_sample = 0.1

            
            if p_sample < 0.5:
                seed_margin_xy = 10
                seed_margin_z = 4
                seed_point = (np.random.randint(rangey_min + seed_margin_xy, rangey_max - seed_margin_xy),
                              np.random.randint(rangex_min + seed_margin_xy, rangex_max - seed_margin_xy),
                              np.random.randint(rangez_min + seed_margin_z, rangez_max - seed_margin_z))
                seed_point = np.array(seed_point)
            else:
                bbx = anno_cropped[zs[seed_ind]][box_ind]
                seed_point = ((bbx[1] + bbx[3]) / 2, (bbx[0] + bbx[2]) / 2, zs[seed_ind])
                seed_point = np.array(seed_point, dtype=int)

            assert max(seed_point[2] - view1_crop_size[2], rangez_min) < min(rangez_max - view1_crop_size[2],
                                                                             seed_point[2]), data['image_fn']


            y_low = max(seed_point[0] - view1_crop_size[0], rangey_min)
            y_high = min(rangey_max - view1_crop_size[0], seed_point[0])
            # if y_low >= y_high:
            #     with open("debag.txt", "w", encoding="utf-8") as f:
            #         print("************************************************************************************",file=f)
            #         print("origin_spacing       =", origin_spacing,file=f)
            #         print("origin_size (z,y,x)  =", origin_size[1], origin_size[2], origin_size[3],file=f)
            #         print("standard_size (y,x,z)=", standard_size,file=f)
            #         print("view1_scale        =", view1_scale, ", view2_scale =", view2_scale,file=f)
            #         print("view1_patch_size   =", view1_patch_size, "(y,x,z)",file=f)
            #         print("view2_patch_size   =", view2_patch_size, "(y,x,z)",file=f)
            #         print("view1_crop_size    =", view1_crop_size, "(余裕5% を含む)",file=f)
            #         print("view2_crop_size    =", view2_crop_size, "(余裕5% を含む)",file=f)
            #         print("rangey_min, rangey_max =", rangey_min, rangey_max,file=f)
            #         print("rangex_min, rangex_max =", rangex_min, rangex_max,file=f)
            #         print("rangez_min, rangez_max =", rangez_min, rangez_max,file=f)
            #         print("p_sample is ",p_sample,file=f)
            #         print("seed point is",seed_point,file=f)
            #         print("view1_left_up_y is ", max(seed_point[0] - view1_crop_size[0], rangey_min),"~", min(rangey_max - view1_crop_size[0], seed_point[0]),file=f)
            #         print("view1_left_up_x is ", max(seed_point[1] - view1_crop_size[1], rangex_min),"~", min(rangex_max - view1_crop_size[1], seed_point[1]),file=f)
            #         print("view1_left_up_z is ", max(seed_point[2] - view1_crop_size[2], rangez_min),"~", min(rangez_max - view1_crop_size[2], seed_point[2]),file=f)
            #         print("************************************************************************************",file=f)
            #     raise ValueError(f"Invalid y range: {y_low} >= {y_high}")
            view1_left_up = (np.random.randint(max(seed_point[0] - view1_crop_size[0], rangey_min),
                                               min(rangey_max - view1_crop_size[0], seed_point[0])),
                             np.random.randint(max(seed_point[1] - view1_crop_size[1], rangex_min),
                                               min(rangex_max - view1_crop_size[1], seed_point[1])),
                             np.random.randint(max(seed_point[2] - view1_crop_size[2], rangez_min),
                                               min(rangez_max - view1_crop_size[2], seed_point[2])))
            view1_left_up = np.asarray(view1_left_up)


            # with open("debag2.txt", "w", encoding="utf-8") as f:
            #     print("************************************************************************************",file=f)
            #     print("origin_spacing       =", origin_spacing,file=f)
            #     print("origin_size (z,y,x)  =", origin_size[1], origin_size[2], origin_size[3],file=f)
            #     print("standard_size (y,x,z)=", standard_size,file=f)
            #     print("view1_scale        =", view1_scale, ", view2_scale =", view2_scale,file=f)
            #     print("view1_patch_size   =", view1_patch_size, "(y,x,z)",file=f)
            #     print("view2_patch_size   =", view2_patch_size, "(y,x,z)",file=f)
            #     print("view1_crop_size    =", view1_crop_size, "(余裕5% を含む)",file=f)
            #     print("view2_crop_size    =", view2_crop_size, "(余裕5% を含む)",file=f)
            #     print("rangey_min, rangey_max =", rangey_min, rangey_max,file=f)
            #     print("rangex_min, rangex_max =", rangex_min, rangex_max,file=f)
            #     print("rangez_min, rangez_max =", rangez_min, rangez_max,file=f)
            #     print("seed point is",seed_point,file=f)
            #     print("view1_left_up_y is ", max(seed_point[0] - view2_crop_size[0], rangey_min),"~", min(rangey_max - view2_crop_size[0], seed_point[0]),file=f)
            #     print("view1_left_up_x is ", max(seed_point[1] - view2_crop_size[1], rangex_min),"~", min(rangex_max - view2_crop_size[1], seed_point[1]),file=f)
            #     print("view1_left_up_z is ", max(seed_point[2] - view2_crop_size[2], rangez_min),"~", min(rangez_max - view2_crop_size[2], seed_point[2]),file=f)
            #     print("************************************************************************************",file=f)
            view2_left_up = (np.random.randint(max(seed_point[0] - view2_crop_size[0], rangey_min),
                                               min(rangey_max - view2_crop_size[0], seed_point[0])),
                             np.random.randint(max(seed_point[1] - view2_crop_size[1], rangex_min),
                                               min(rangex_max - view2_crop_size[1], seed_point[1])),
                             np.random.randint(max(seed_point[2] - view2_crop_size[2], rangez_min),
                                               min(rangez_max - view2_crop_size[2], seed_point[2])))
            view2_left_up = np.asarray(view2_left_up)

        view1_y1x1z1_crop = view1_left_up
        view1_y2x2z2_crop = view1_left_up + view1_crop_size
        view2_y1x1z1_crop = view2_left_up
        view2_y2x2z2_crop = view2_left_up + view2_crop_size

        crop_matrix = np.array([view1_y1x1z1_crop, view1_y2x2z2_crop, view2_y1x1z1_crop, view2_y2x2z2_crop])

        crop_matrix_origin = np.dot(crop_matrix, affine_standard_to_origin[:3, :3])
        crop_matrix_origin[::2, :] = np.floor(crop_matrix_origin[::2, :])
        crop_matrix_origin[1::2, :] = np.ceil(crop_matrix_origin[1::2, :])
        crop_matrix_origin = crop_matrix_origin.astype(int)
        view1_spacing = np.array(self.standard_spacing) * view1_scale
        view2_spacing = np.array(self.standard_spacing) * view2_scale
        spacing_matrix = np.array([view1_spacing, view2_spacing])

        data['crop_matrix_origin'] = crop_matrix_origin
        data['spacing_matrix'] = spacing_matrix
        return data


@PIPELINES.register_module()
class ComputeAugParam_masksample():
    def __init__(self, scale=(0.8, 1.2), standard_spacing=(2., 2., 2.), patch_size=(96, 96, 32)):
        self.scale = scale
        self.standard_spacing = standard_spacing
        self.patch_size = patch_size
        # self.sample = sample

    def __call__(self, data):
        if 'mask' in data['subject'].keys():
            sample_by_mask = True
        else:
            sample_by_mask = False
        view1_scale = np.random.uniform(self.scale[0], self.scale[1])
        view2_scale = np.random.uniform(self.scale[0], self.scale[1])
        # view2_scale = view1_scale
        origin_spacing = data['subject'].image.spacing
        origin_size = data['subject'].image.shape
        # print(origin_size)
        standard_size = [np.floor(origin_spacing[0] / self.standard_spacing[0] * origin_size[1]).astype(int),
                         np.floor(origin_spacing[1] / self.standard_spacing[1] * origin_size[2]).astype(int),
                         np.floor(origin_spacing[2] / self.standard_spacing[2] * origin_size[3]).astype(int)]
        view1_patch_size = np.ceil(np.array(self.patch_size) * view1_scale).astype(int)  # y,x,z
        view2_patch_size = np.ceil(np.array(self.patch_size) * view2_scale).astype(int)
        affine_standard_to_origin = np.array([self.standard_spacing[0] / origin_spacing[0], 0, 0, 0,
                                              0, self.standard_spacing[1] / origin_spacing[1], 0, 0,
                                              0, 0, self.standard_spacing[2] / origin_spacing[2], 0,
                                              0, 0, 0, 1]).reshape(4, 4).transpose()
        view1_crop_size = np.ceil(view1_patch_size * 1.05).astype(int)
        view2_crop_size = np.ceil(view2_patch_size * 1.05).astype(int)

        margin_x = 1
        margin_y = 1
        margin_z = 1
        rangex_min = margin_x
        rangex_max = standard_size[1] - margin_x
        rangey_min = margin_y
        rangey_max = standard_size[0] - margin_y
        rangez_min = margin_z
        rangez_max = standard_size[2] - margin_z


        p_intersect = np.random.rand(1)
        if p_intersect <= 0.1:
            view1_left_up = (np.random.randint(rangey_min, rangey_max - view1_crop_size[0]),
                             np.random.randint(rangex_min, rangex_max - view1_crop_size[1]),
                             np.random.randint(rangez_min, rangez_max - view1_crop_size[2]))
            view1_left_up = np.asarray(view1_left_up)
            view2_left_up = (np.random.randint(rangey_min, rangey_max - view2_crop_size[0]),
                             np.random.randint(rangex_min, rangex_max - view2_crop_size[1]),
                             np.random.randint(rangez_min, rangez_max - view2_crop_size[2]))
            view2_left_up = np.asarray(view2_left_up)
        else:
            if sample_by_mask == True:
                p_sample = np.random.rand(1)
                mask = data['subject']['mask'].data[0, :, :, :].clone().numpy()
                # print(mask.shape)
            else:
                p_sample = 0.1
            if p_sample <= 0.1:
                seed_margin_xy = 10
                seed_margin_z = 4
                seed_point = (np.random.randint(rangey_min + seed_margin_xy, rangey_max - seed_margin_xy),
                              np.random.randint(rangex_min + seed_margin_xy, rangex_max - seed_margin_xy),
                              np.random.randint(rangez_min + seed_margin_z, rangez_max - seed_margin_z))
                seed_point = np.array(seed_point)
            else:
                mask[:, :, :5] = 0
                mask[:, :, -5::1] = 0
                mask[:5, :, :] = 0
                mask[-5::1, :, :] = 0
                mask[:, :5, :] = 0
                mask[:, -5::1, :] = 0
                ys, xs, zs = np.where(mask > 0)
                body_len = ys.shape[0]
                ind = np.random.randint(0, body_len - 1)
                seed_point = np.array([ys[ind], xs[ind], zs[ind]], dtype=int)
                seed_point = np.dot(seed_point, np.linalg.inv(affine_standard_to_origin[:3, :3])).astype(int)

            assert max(seed_point[2] - view1_crop_size[2], rangez_min) < min(rangez_max - view1_crop_size[2],
                                                                             seed_point[2]), [rangez_max, seed_point[2],
                                                                                              view1_crop_size[2],data['image_fn']]
            assert max(seed_point[1] - view1_crop_size[1], rangex_min) < min(rangex_max - view1_crop_size[1],
                                                                             seed_point[1]), [rangex_max,data['image_fn']]
            assert max(seed_point[0] - view1_crop_size[0], rangey_min) < min(rangey_max - view1_crop_size[0],
                                                                             seed_point[0]), [rangey_max,view1_crop_size,data['image_fn']]

            assert max(seed_point[2] - view2_crop_size[2], rangez_min) < min(rangez_max - view2_crop_size[2],
                                                                             seed_point[2]), [rangez_max, seed_point[2],
                                                                                              [view2_crop_size[2]],data['image_fn']]
            assert max(seed_point[1] - view2_crop_size[1], rangex_min) < min(rangex_max - view2_crop_size[1],
                                                                             seed_point[1]), [rangex_max,data['image_fn']]
            assert max(seed_point[0] - view2_crop_size[0], rangey_min) < min(rangey_max - view2_crop_size[0],
                                                                             seed_point[0]), [rangey_max,view1_crop_size,data['image_fn']]

            view1_left_up = (np.random.randint(max(seed_point[0] - view1_crop_size[0], rangey_min),
                                               min(rangey_max - view1_crop_size[0], seed_point[0])),
                             np.random.randint(max(seed_point[1] - view1_crop_size[1], rangex_min),
                                               min(rangex_max - view1_crop_size[1], seed_point[1])),
                             np.random.randint(max(seed_point[2] - view1_crop_size[2], rangez_min),
                                               min(rangez_max - view1_crop_size[2], seed_point[2])))
            view1_left_up = np.asarray(view1_left_up)

            view2_left_up = (np.random.randint(max(seed_point[0] - view2_crop_size[0], rangey_min),
                                               min(rangey_max - view2_crop_size[0], seed_point[0])),
                             np.random.randint(max(seed_point[1] - view2_crop_size[1], rangex_min),
                                               min(rangex_max - view2_crop_size[1], seed_point[1])),
                             np.random.randint(max(seed_point[2] - view2_crop_size[2], rangez_min),
                                               min(rangez_max - view2_crop_size[2], seed_point[2])))
            view2_left_up = np.asarray(view2_left_up)

        view1_y1x1z1_crop = view1_left_up
        view1_y2x2z2_crop = view1_left_up + view1_crop_size
        view2_y1x1z1_crop = view2_left_up
        view2_y2x2z2_crop = view2_left_up + view2_crop_size

        crop_matrix = np.array([view1_y1x1z1_crop, view1_y2x2z2_crop, view2_y1x1z1_crop, view2_y2x2z2_crop])

        crop_matrix_origin = np.dot(crop_matrix, affine_standard_to_origin[:3, :3])
        crop_matrix_origin[::2, :] = np.floor(crop_matrix_origin[::2, :])
        crop_matrix_origin[1::2, :] = np.ceil(crop_matrix_origin[1::2, :])
        crop_matrix_origin = crop_matrix_origin.astype(int)
        view1_spacing = np.array(self.standard_spacing) * view1_scale
        view2_spacing = np.array(self.standard_spacing) * view2_scale
        spacing_matrix = np.array([view1_spacing, view2_spacing])

        data['crop_matrix_origin'] = crop_matrix_origin
        data['spacing_matrix'] = spacing_matrix
        return data


@PIPELINES.register_module()
class ComputeAugParam():
    def __init__(self, scale=(0.8, 1.2), standard_spacing=(2., 2., 2.), patch_size=(96, 96, 32)):
        self.scale = scale
        self.standard_spacing = standard_spacing
        self.patch_size = patch_size
        # self.sample = sample

    def __call__(self, data):
        if 'anno' in data.keys():
            sample = True
        else:
            sample = False
        view1_scale = np.random.uniform(self.scale[0], self.scale[1])
        view2_scale = np.random.uniform(self.scale[0], self.scale[1])
        # view2_scale = view1_scale
        origin_spacing = data['subject'].image.spacing
        origin_size = data['subject'].image.shape
        # print(origin_size)
        standard_size = [np.floor(origin_spacing[0] / self.standard_spacing[0] * origin_size[1]).astype(int),
                         np.floor(origin_spacing[1] / self.standard_spacing[1] * origin_size[2]).astype(int),
                         np.floor(origin_spacing[2] / self.standard_spacing[2] * origin_size[3]).astype(int)]
        view1_patch_size = np.ceil(np.array(self.patch_size) * view1_scale).astype(int)  # y,x,z
        view2_patch_size = np.ceil(np.array(self.patch_size) * view2_scale).astype(int)
        affine_standard_to_origin = np.array([self.standard_spacing[0] / origin_spacing[0], 0, 0, 0,
                                              0, self.standard_spacing[1] / origin_spacing[1], 0, 0,
                                              0, 0, self.standard_spacing[2] / origin_spacing[2], 0,
                                              0, 0, 0, 1]).reshape(4, 4).transpose()
        view1_crop_size = np.ceil(view1_patch_size * 1.05).astype(int)
        view2_crop_size = np.ceil(view2_patch_size * 1.05).astype(int)

        margin_x = 1
        margin_y = 1
        margin_z = 1
        rangex_min = margin_x
        rangex_max = standard_size[1] - margin_x
        rangey_min = margin_y
        rangey_max = standard_size[0] - margin_y
        rangez_min = margin_z
        rangez_max = standard_size[2] - margin_z

        y_interval = rangey_max - rangey_min - (view1_crop_size[0] + view2_crop_size[0])
        x_interval = rangex_max - rangex_min - (view1_crop_size[1] + view2_crop_size[1])
        z_interval = rangez_max - rangez_min - (view1_crop_size[2] + view2_crop_size[2])

        if y_interval >= 2:
            p = np.random.rand(1)
            if p <= 0.8:
                intersection_y = np.random.randint(20, min(view1_crop_size[0], view2_crop_size[0]) - 2)
            else:
                intersection_y = np.random.randint(-y_interval + 1, -y_interval + 10)
        else:
            intersection_y = np.random.randint(-y_interval + 1, min(view1_crop_size[0], view2_crop_size[0]) - 1)

        if x_interval >= 2:
            p = np.random.rand(1)
            if p <= 0.8:
                intersection_x = np.random.randint(20, min(view1_crop_size[1], view2_crop_size[1]) - 2)
            else:
                intersection_x = np.random.randint(-x_interval + 1, -x_interval + 10)
        else:
            intersection_x = np.random.randint(-x_interval + 5, min(view1_crop_size[1], view2_crop_size[1]) - 2)

        if z_interval > 2:
            p = np.random.rand(1)
            if p <= 0.8:
                intersection_z = np.random.randint(5, min(view1_crop_size[2], view2_crop_size[2]) - 2)
            else:
                intersection_z = np.random.randint(-z_interval + 1, -1)
        else:
            intersection_z = np.random.randint(-z_interval + 1, min(view1_crop_size[2], view2_crop_size[2]))

        overall_crop_size_y = (view1_crop_size[0] + view2_crop_size[0]) - intersection_y
        overall_crop_size_x = (view1_crop_size[1] + view2_crop_size[1]) - intersection_x
        overall_crop_size_z = (view1_crop_size[2] + view2_crop_size[2]) - intersection_z

        overall_x_min_left_up_corner = rangex_min
        overall_x_max_left_up_corner = rangex_max - overall_crop_size_x
        overall_y_min_left_up_corner = rangey_min
        overall_y_max_left_up_corner = rangey_max - overall_crop_size_y
        overall_z_min_left_up_corner = rangez_min
        overall_z_max_left_up_corner = rangez_max - overall_crop_size_z
        assert overall_x_min_left_up_corner <= overall_x_max_left_up_corner and \
               overall_y_min_left_up_corner <= overall_y_max_left_up_corner and \
               overall_z_min_left_up_corner <= overall_z_max_left_up_corner, \
            data['image_fn']

        overall_crop_left_up = (np.random.randint(overall_y_min_left_up_corner, overall_y_max_left_up_corner),
                                np.random.randint(overall_x_min_left_up_corner, overall_x_max_left_up_corner),
                                np.random.randint(overall_z_min_left_up_corner, overall_z_max_left_up_corner))
        overall_crop_left_up = np.asarray(overall_crop_left_up)

        view1_x_min = 0
        view1_x_max = overall_crop_size_x - view1_crop_size[1]
        view1_y_min = 0
        view1_y_max = overall_crop_size_y - view1_crop_size[0]
        view1_z_min = 0
        view1_z_max = overall_crop_size_z - view1_crop_size[2]

        assert view1_z_min < view1_z_max and view1_y_min < view1_y_max and view1_x_min < view1_x_max, data[
            'image_fn']

        view2_x_min = 0
        view2_x_max = overall_crop_size_x - view2_crop_size[1]
        view2_y_min = 0
        view2_y_max = overall_crop_size_y - view2_crop_size[0]
        view2_z_min = 0
        view2_z_max = overall_crop_size_z - view2_crop_size[2]

        assert view2_z_min < view2_z_max and view2_y_min < view2_y_max and view2_x_min < view2_x_max, data[
            'image_fn']

        view1_left_up = (np.random.randint(view1_y_min, view1_y_max),
                         np.random.randint(view1_x_min, view1_x_max),
                         np.random.randint(view1_z_min, view1_z_max))
        view1_left_up = np.asarray(view1_left_up)

        view2_left_up = (np.random.randint(view2_y_min, view2_y_max),
                         np.random.randint(view2_x_min, view2_x_max),
                         np.random.randint(view2_z_min, view2_z_max))
        view2_left_up = np.asarray(view2_left_up)
        view1_y1x1z1_crop = view1_left_up + overall_crop_left_up
        view1_y2x2z2_crop = view1_left_up + overall_crop_left_up + view1_crop_size
        view2_y1x1z1_crop = view2_left_up + overall_crop_left_up
        view2_y2x2z2_crop = view2_left_up + overall_crop_left_up + view2_crop_size

        crop_matrix = np.array([view1_y1x1z1_crop, view1_y2x2z2_crop, view2_y1x1z1_crop, view2_y2x2z2_crop])

        crop_matrix_origin = np.dot(crop_matrix, affine_standard_to_origin[:3, :3])
        crop_matrix_origin[::2, :] = np.floor(crop_matrix_origin[::2, :])
        crop_matrix_origin[1::2, :] = np.ceil(crop_matrix_origin[1::2, :])
        crop_matrix_origin = crop_matrix_origin.astype(int)
        view1_spacing = np.array(self.standard_spacing) * view1_scale
        view2_spacing = np.array(self.standard_spacing) * view2_scale
        spacing_matrix = np.array([view1_spacing, view2_spacing])

        data['crop_matrix_origin'] = crop_matrix_origin
        data['spacing_matrix'] = spacing_matrix
        return data


@PIPELINES.register_module()
class compute_crop_patch():
    def __init__(self, standard_spacing=(2., 2., 2.), patch_size=(96, 96, 96), aspect_ratio=[0.5, 1.5]):  # yxz
        self.standard_spacing = standard_spacing
        self.standard_patch_size = patch_size
        self.aspect_ratio = aspect_ratio

    def __call__(self, data):
        origin_spacing = data['subject'].image.spacing
        origin_size = data['subject'].image.shape
        standard_size = [np.floor(origin_spacing[0] / self.standard_spacing[0] * origin_size[1]).astype(int),
                         np.floor(origin_spacing[1] / self.standard_spacing[1] * origin_size[2]).astype(int),
                         np.floor(origin_spacing[2] / self.standard_spacing[2] * origin_size[3]).astype(int)]
        # print(standard_size)
        affine_standard_to_origin = np.array([self.standard_spacing[0] / origin_spacing[0], 0, 0, 0,
                                              0, self.standard_spacing[1] / origin_spacing[1], 0, 0,
                                              0, 0, self.standard_spacing[2] / origin_spacing[2], 0,
                                              0, 0, 0, 1]).reshape(4, 4).transpose()

        patchsize_y = self.standard_patch_size[0] * np.random.uniform(self.aspect_ratio[0], self.aspect_ratio[1])
        patchsize_x = self.standard_patch_size[1] * np.random.uniform(self.aspect_ratio[0], self.aspect_ratio[1])
        patchsize_z = self.standard_patch_size[0] * self.standard_patch_size[1] * self.standard_patch_size[
            2] / patchsize_y / patchsize_x
        patchsize_y = int(patchsize_y)
        patchsize_x = int(patchsize_x)
        patchsize_z = int(patchsize_z)
        patchsize_y = min(standard_size[0] - 12, patchsize_y)
        patchsize_x = min(standard_size[1] - 12, patchsize_x)
        patchsize_z = min(standard_size[2] - 12, patchsize_z)
        use_patch_size = (patchsize_y, patchsize_x, patchsize_z)

        left_up = np.array((np.random.randint(5, standard_size[0] - patchsize_y - 5),
                            np.random.randint(5, standard_size[1] - patchsize_x - 5),
                            np.random.randint(5, standard_size[2] - patchsize_z - 5)))
        right_bottom = left_up + np.array(use_patch_size)
        crop_matrix = np.array([left_up, right_bottom])
        crop_matrix_remap = np.dot(crop_matrix, affine_standard_to_origin[:3, :3])
        crop_matrix_remap[0, :] = np.floor(crop_matrix_remap[0, :]).astype('int')
        crop_matrix_remap[1, :] = np.ceil(crop_matrix_remap[1, :]).astype('int')
        data['crop_matrix_origin'] = crop_matrix_remap
        center = np.array((crop_matrix_remap[0, :] + crop_matrix_remap[1, :]) / 2).astype(int)
        data['subject']['labels_map'].data[0, center[0], center[1], center[2]] = 0
        return data


@PIPELINES.register_module()
class ComputeAugParamSAMV2():
    def __init__(self, scale=(0.8, 1.2), standard_spacing=(4., 4., 4.)):
        self.scale = scale
        self.standard_spacing = standard_spacing

    def __call__(self, data):
        view1_scale = np.random.uniform(self.scale[0], self.scale[1])
        view2_scale = np.random.uniform(self.scale[0], self.scale[1])
        # view1_scale = 0.8
        # view2_scale = 1.2
        view1_spacing = np.array(self.standard_spacing) * view1_scale
        view2_spacing = np.array(self.standard_spacing) * view2_scale
        spacing_matrix = np.array([view1_spacing, view2_spacing])
        data['spacing_matrix'] = spacing_matrix
        return data
