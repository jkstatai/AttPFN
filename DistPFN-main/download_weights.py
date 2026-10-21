from huggingface_hub import hf_hub_download

for f in ['tabpfn-v3-classifier-v3_20260417_binary.ckpt',
          'tabpfn-v3-classifier-v3_20260417_multiclass.ckpt']:
    path = hf_hub_download(
        repo_id='Prior-Labs/tabpfn_3',
        filename=f,
        local_dir='/scratch/jk201/tabpfn3_weights'
    )
    print('Downloaded:', path)
