
_base_ = [
    #'../_base_/datasets/deeplesion_sam.py',
    '../_base_/default_runtime.py'
]

model = dict(
    type='TinyRefineUNet3D',
    num_landmarks=50,
    in_ch_image=2,
    base_ch=8,
    cond_emb_dim=8,
    heatmap_loss=dict(
        type="LandmarkLoss3D",
        sigma=2.0, 
        use_focal=True,
        focal_alpha=0.25,
        focal_gamma=2.0,
        w_heatmap=1.0,
        w_coord=1.0,
    ))

refine_train_pipeline = [
    dict(type='LoadTioImage'),
    # dict(type='RescaleIntensity'),
    # dict(type='Crop100'),
    dict(type='Resample', norm_spacing=(0.5, 0.5, 0.5)),
    dict(type='RescaleIntensity'),
    dict(type="RandomNoise3d"),
    dict(type="CropFromJSON", patch_size=(64, 64, 64),sigma_vox=3,center_mode="distribution"),
    # dict(type="RandomBlur3d"),
    dict(type="GenerateMeshGrid"),
    dict(type="GenerateMetaInfo"),
    dict(type='Collect3d',
         keys=['img'],
         meta_keys=('filename',"lm_index","true_point")
        ),
]

test_pipeline = [
    dict(type='LoadTestTioImage', landmark=False),
    dict(type='Resample', norm_spacing=(2., 2., 2.)),
    dict(type='RescaleIntensity'),
    dict(type="GenerateMetaInfo", is_train=False),
    # dict(type='DefaultFormatBundle3d'),
    dict(type='Collect3d',
         keys=['img',"true_point"],
         meta_keys=('filename',"lm_index")
        ),
]

refine_data_set = dict(
    type='RefineDataset3dsam',
    multisets=True,
    set_length=20,
    pipeline=refine_train_pipeline,
)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=3,
    train=refine_data_set
)
#     data_dir=landmark_n_eval_data_root,
#     index_file=anno_root + 'landmark.csv',
#     pipeline=test_pipeline,
# ), )
find_unused_parameters = True

# optimizer
optimizer = dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001)
optimizer_config = dict(grad_clip=None)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=50,
    warmup_ratio=0.01,
    step=[])
runner = dict(type="IterBasedRunner", max_iters=200)
checkpoint_config = dict(by_epoch=False, interval=10, max_keep_ckpts=20)
fp16 = dict(loss_scale="dynamic")
