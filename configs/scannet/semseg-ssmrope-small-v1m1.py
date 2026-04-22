_base_ = ["./semseg-litept-small-v1m1.py"]

save_path = "exp/scannet/semseg-ssmrope-small-v1m1"

model = dict(
    backbone_out_channels=64,
    backbone=dict(
        type="SSMRopePT",
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        enc_conv=(True, True, False, False, False),
        enc_mamba=(False, False, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_bases=((50.0, 100.0, 500.0, 2000.0),) * 5,
        enc_rope_base_z_scale=0.3,
        enc_rope_learnable_gate=True,
        dec_mamba=(False, False, False, False),
        dec_rope_bases=None,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
    )
)
